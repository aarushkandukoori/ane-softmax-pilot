// handoff.swift - hand the Neural Engine's output to the GPU on an Apple silicon Mac, with public APIs only
// (Core ML, CoreVideo, IOSurface, Metal, MPSGraph), and time each way of doing it.
//
// The work is one attention block of the SmolVLM2-500M vision encoder (layer 0, real weights), cut in two:
//   stage A on the Neural Engine (Core ML model blk_stageA): layer norm, Q/K/V, scores S = Q K^T * scale
//   stage B on the GPU (MPSGraph): O = softmax(S) V, softmax and the matmul in fp32
// S is 24 MiB per 512x512 tile in fp16, so it is the data that has to move from the Neural Engine to the GPU.
//
// Ways to hand S (and V) over (--mode):
//   copy32   model with fp32 outputs (the coremltools default); Core ML returns new arrays; the app copies them
//            into Metal buffers (the usual path)
//   copy16   model with fp16 outputs; Core ML returns new arrays; the app copies them into Metal buffers
//   plain    fp16 outputs written by Core ML straight into the app's Metal buffers (output backings that wrap
//            ordinary shared Metal memory); no copy in the app
//   surface  fp16 outputs written by Core ML into IOSurface-backed pixel buffers (output backings made with
//            MLMultiArray(pixelBuffer:shape:)); the GPU reads the same IOSurface memory through a Metal buffer made
//            with makeBuffer(bytesNoCopy:) on the surface's base address; no copy in the app
// Core ML references (no GPU stage of ours):
//   full     the whole block in one Core ML model on the Neural Engine (blk_full, CPU_AND_NE)
//   cmsplit  the whole block in one Core ML model with softmax and P V kept in fp32, compute units ALL, so Core ML
//            itself runs them on the GPU (blk_cmsplit)
//   stageA   stage A alone, default outputs, nothing else (how long the Neural Engine part takes by itself)
//
// A run streams --tiles tiles in chunks of --chunk tiles. --schedule seq runs each chunk on the Neural Engine and
// then on the GPU; --schedule pipe double-buffers: the Neural Engine works on chunk i+1 while the GPU works on
// chunk i. Every chunk's tiles use rotating inputs, and every GPU result of the last iteration is checked against
// the fp32 reference, so a stale or half-written buffer shows up as a wrong answer.
//
// Build: swiftc -O -swift-version 5 handoff.swift -o handoff
// Usage: handoff run --pilot <dir> --mode surface --chunk 17 --tiles 17 --schedule seq --warmup 5 --iters 20
//        handoff compile --pilot <dir>          (compiles models/*.mlpackage to models/compiled/*.mlmodelc)
//        handoff probe                          (machine, limits, buffer layouts)
import CoreML
import CoreVideo
import Foundation
import IOSurface
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

// MARK: - helpers

func nowNs() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
func cpuNs() -> UInt64 { clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) }
func ms(_ ns: UInt64) -> Double { Double(ns) / 1e6 }

func footprintMiB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1048576.0 : -1
}

func die(_ s: String) -> Never {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
    exit(1)
}

func arg(_ name: String, _ def: String? = nil) -> String {
    let a = CommandLine.arguments
    if let i = a.firstIndex(of: "--" + name), i + 1 < a.count { return a[i + 1] }
    if let d = def { return d }
    die("missing --\(name)")
}

let TOK = 1024, HID = 768, HEADS = 12, HD = 64, TILES = 17
let sShape: [NSNumber] = [1, 12, 1024, 1024]
let vShape: [NSNumber] = [1, 12, 1024, 64]
let xShape: [NSNumber] = [1, 1024, 768]
let sCount = HEADS * TOK * TOK          // 12,582,912 elements
let vCount = HEADS * TOK * HD           // 786,432
let xCount = TOK * HID                  // 786,432

func contiguousStrides(_ shape: [NSNumber]) -> [NSNumber] {
    var st = [Int](repeating: 1, count: shape.count)
    for i in stride(from: shape.count - 2, through: 0, by: -1) { st[i] = st[i + 1] * shape[i + 1].intValue }
    return st.map { NSNumber(value: $0) }
}

func readFile(_ path: String, bytes: Int) -> Data {
    guard let d = FileManager.default.contents(atPath: path) else { die("cannot read \(path)") }
    if d.count != bytes { die("\(path): \(d.count) bytes, expected \(bytes)") }
    return d
}

/// Cosine, relative L2 and max abs difference of an fp16 tensor (contiguous) against an fp32 reference.
func agreement(_ y: UnsafePointer<Float16>, _ ref: UnsafePointer<Float>, _ n: Int) -> [String: Double] {
    var dot = 0.0, yy = 0.0, rr = 0.0, dd = 0.0, mx = 0.0
    var finite = true
    for i in 0..<n {
        let a = Double(Float(y[i])), b = Double(ref[i])
        if !a.isFinite { finite = false }
        dot += a * b; yy += a * a; rr += b * b
        let d = a - b
        dd += d * d
        mx = max(mx, abs(d))
    }
    return ["cosine": dot / (yy.squareRoot() * rr.squareRoot()), "rel_l2": dd.squareRoot() / rr.squareRoot(),
            "max_abs_diff": mx, "finite": finite ? 1 : 0]
}

/// Copies an fp16 MLMultiArray (any strides) into a contiguous fp16 destination.
func copyStrided(_ a: MLMultiArray, to dst: UnsafeMutableRawPointer, count: Int) {
    let shape = a.shape.map { $0.intValue }
    let strides = a.strides.map { $0.intValue }
    if strides == contiguousStrides(a.shape).map({ $0.intValue }) {
        a.withUnsafeBytes { src in _ = memcpy(dst, src.baseAddress!, count * a.dataType.byteSize) }
        return
    }
    let esz = a.dataType.byteSize
    let rowLen = shape.last!
    let rows = count / rowLen
    a.withUnsafeBytes { src in
        var idx = [Int](repeating: 0, count: shape.count - 1)
        for r in 0..<rows {
            var off = 0
            for d in 0..<(shape.count - 1) { off += idx[d] * strides[d] }
            memcpy(dst + r * rowLen * esz, src.baseAddress! + off * esz, rowLen * esz)
            var d = shape.count - 2
            while d >= 0 { idx[d] += 1; if idx[d] < shape[d] { break }; idx[d] = 0; d -= 1 }
        }
    }
}

extension MLMultiArrayDataType {
    var byteSize: Int { self == .float32 ? 4 : (self == .float16 ? 2 : 8) }
}

func makeSurfacePB(width: Int, height: Int) -> CVPixelBuffer {
    var pb: CVPixelBuffer?
    let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                                kCVPixelBufferMetalCompatibilityKey as String: true]
    let r = CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_OneComponent16Half, attrs as CFDictionary, &pb)
    if r != kCVReturnSuccess || pb == nil { die("CVPixelBufferCreate \(width)x\(height) failed: \(r)") }
    return pb!
}

func jsonWrite(_ obj: Any, _ path: String) {
    let d = try! JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
    try! d.write(to: URL(fileURLWithPath: path))
}

// MARK: - probe

func probe() {
    let dev = MTLCreateSystemDefaultDevice()!
    var info: [String: Any] = [
        "gpu": dev.name, "unified_memory": dev.hasUnifiedMemory, "page_size": Int(getpagesize()),
        "recommended_max_working_set_mib": Double(dev.recommendedMaxWorkingSetSize) / 1048576.0,
        "iosurface_max_width": IOSurfaceGetPropertyMaximum(kIOSurfaceWidth),
        "iosurface_max_height": IOSurfaceGetPropertyMaximum(kIOSurfaceHeight),
        "iosurface_bytes_per_row_alignment": IOSurfaceGetPropertyAlignment(kIOSurfaceBytesPerRow),
        "os": ProcessInfo.processInfo.operatingSystemVersionString,
    ]
    var layouts: [[String: Any]] = []
    for (w, h, shape) in [(1024, 12288, sShape), (64, 12288, vShape)] {
        let pb = makeSurfacePB(width: w, height: h)
        let surf = CVPixelBufferGetIOSurface(pb)!.takeUnretainedValue()
        let ma = try! MLMultiArray(pixelBuffer: pb, shape: shape)
        let base = IOSurfaceGetBaseAddress(surf)
        let buf = dev.makeBuffer(bytesNoCopy: base, length: shape.reduce(1) { $0 * $1.intValue } * 2,
                                 options: .storageModeShared, deallocator: nil)
        layouts.append(["pixel_buffer": "\(w)x\(h) OneComponent16Half", "bytes_per_row": CVPixelBufferGetBytesPerRow(pb),
                        "iosurface_alloc_size": IOSurfaceGetAllocSize(surf),
                        "base_page_aligned": Int(bitPattern: base) % Int(getpagesize()) == 0,
                        "multiarray_shape": ma.shape.map { $0.intValue }, "multiarray_strides": ma.strides.map { $0.intValue },
                        "multiarray_dtype_float16": ma.dataType == .float16,
                        "metal_buffer_no_copy_ok": buf != nil,
                        "metal_buffer_contents_is_surface_base": buf?.contents() == base])
    }
    info["layouts"] = layouts
    let d = try! JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
    print(String(data: d, encoding: .utf8)!)
}

// MARK: - compile

func compileAll(pilot: String) {
    let models = pilot + "/models"
    let out = models + "/compiled"
    try? FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
    for name in ["blk_stageA", "blk_stageA_fp32io", "blk_full", "blk_cmsplit", "blk_stageA_noS"] {
        if !FileManager.default.fileExists(atPath: "\(models)/\(name).mlpackage") { continue }
        let src = URL(fileURLWithPath: "\(models)/\(name).mlpackage")
        let t0 = nowNs()
        let tmp = try! MLModel.compileModel(at: src)
        let dst = URL(fileURLWithPath: "\(out)/\(name).mlmodelc")
        try? FileManager.default.removeItem(at: dst)
        try! FileManager.default.moveItem(at: tmp, to: dst)
        print(name, "compiled in", String(format: "%.1f s", ms(nowNs() - t0) / 1000))
    }
}

// MARK: - run

final class Runner {
    let pilot: String, mode: String, schedule: String
    let chunk: Int, tiles: Int, warmup: Int, iters: Int, gap: Double
    let dev: MTLDevice
    let queue: MTLCommandQueue
    var model: MLModel!
    var exe: MPSGraphExecutable?
    var feedOrder: [Int] = []       // index 0 = s, 1 = v, in the order the executable wants them
    let slots: Int
    var inputs: [MLFeatureProvider] = []
    // per slot
    var pbS: [CVPixelBuffer] = [], pbV: [CVPixelBuffer] = []
    var maS: [MLMultiArray] = [], maV: [MLMultiArray] = []
    var sBuf: [MTLBuffer] = [], vBuf: [MTLBuffer] = [], oBuf: [MTLBuffer] = []
    var sTD: [MPSGraphTensorData] = [], vTD: [MPSGraphTensorData] = [], oTD: [MPSGraphTensorData] = []
    var opts: [MLPredictionOptions] = []
    let plainOpts = MLPredictionOptions()
    var refO: Data
    var notes: [String: Any] = [:]
    var lastOutputs: [Int: MLMultiArray] = [:]   // Core ML reference modes: slot -> o of the last iteration
    var seedProbe = false                        // warm-up only: read the IOSurface modification seeds around predict
    var seedDeltas: [[Int]] = []

    var usesGPUStage: Bool { ["copy32", "copy16", "plain", "surface"].contains(mode) }
    // surfaceA / plainA: the same output backings as surface / plain, Neural Engine stage only (no GPU stage)
    var backMode: String { mode == "surfaceA" ? "surface" : (mode == "plainA" ? "plain" : mode) }
    var isRef: Bool { ["full", "cmsplit", "stageA", "noS"].contains(mode) }
    var single: Bool { CommandLine.arguments.contains("--single") }   // reference modes: one predict per tile
    var refOutput: String { mode == "stageA" ? "s" : (mode == "noS" ? "v" : "o") }
    var f32: Bool { mode == "copy32" }

    init() {
        pilot = arg("pilot"); mode = arg("mode"); schedule = arg("schedule", "seq")
        chunk = Int(arg("chunk"))!; tiles = Int(arg("tiles"))!
        warmup = Int(arg("warmup", "5"))!; iters = Int(arg("iters", "20"))!; gap = Double(arg("gap", "0"))!
        dev = MTLCreateSystemDefaultDevice()!
        queue = dev.makeCommandQueue()!
        slots = chunk * (schedule == "pipe" ? 2 : 1)
        refO = readFile(pilot + "/data/ref_o_f32.bin", bytes: TILES * vCount * 4)
        if schedule == "pipe" && !usesGPUStage { die("--schedule pipe needs a GPU stage") }
    }

    func loadModel() {
        let name: String, units: MLComputeUnits
        switch mode {
        case "copy32": name = "blk_stageA_fp32io"; units = .cpuAndNeuralEngine
        case "copy16", "plain", "surface", "stageA", "surfaceA", "plainA": name = "blk_stageA"; units = .cpuAndNeuralEngine
        case "noS": name = "blk_stageA_noS"; units = .cpuAndNeuralEngine
        case "full": name = "blk_full"; units = .cpuAndNeuralEngine
        case "cmsplit": name = "blk_cmsplit"; units = .all
        default: die("unknown mode \(mode)")
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        let t0 = nowNs()
        model = try! MLModel(contentsOf: URL(fileURLWithPath: "\(pilot)/models/compiled/\(name).mlmodelc"), configuration: cfg)
        notes["model"] = name
        notes["compute_units"] = units == .all ? "ALL" : "CPU_AND_NE"
        notes["load_ms"] = ms(nowNs() - t0)
    }

    func makeInputs() {
        let bytesPer = xCount * (f32 ? 4 : 2)
        let d = readFile(pilot + (f32 ? "/data/tiles_x_f32.bin" : "/data/tiles_x_f16.bin"), bytes: TILES * bytesPer)
        for t in 0..<TILES {
            let a = try! MLMultiArray(shape: xShape, dataType: f32 ? .float32 : .float16)
            a.withUnsafeMutableBytes { p, _ in
                d.withUnsafeBytes { src in _ = memcpy(p.baseAddress!, src.baseAddress! + t * bytesPer, bytesPer) }
            }
            inputs.append(try! MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: a)]))
        }
    }

    func makeBuffers() {
        guard usesGPUStage || backMode == "surface" || backMode == "plain" else { return }
        let esz = f32 ? 4 : 2
        let dtype: MPSDataType = f32 ? .float32 : .float16
        for _ in 0..<slots {
            switch backMode {
            case "surface":
                let ps = makeSurfacePB(width: 1024, height: 12 * 1024), pv = makeSurfacePB(width: 64, height: 12 * 1024)
                pbS.append(ps); pbV.append(pv)
                let ms_ = try! MLMultiArray(pixelBuffer: ps, shape: sShape), mv = try! MLMultiArray(pixelBuffer: pv, shape: vShape)
                maS.append(ms_); maV.append(mv)
                let ss = CVPixelBufferGetIOSurface(ps)!.takeUnretainedValue(), sv = CVPixelBufferGetIOSurface(pv)!.takeUnretainedValue()
                guard let bs = dev.makeBuffer(bytesNoCopy: IOSurfaceGetBaseAddress(ss), length: sCount * 2, options: .storageModeShared, deallocator: nil),
                      let bv = dev.makeBuffer(bytesNoCopy: IOSurfaceGetBaseAddress(sv), length: vCount * 2, options: .storageModeShared, deallocator: nil)
                else { die("makeBuffer(bytesNoCopy:) on the IOSurface failed") }
                sBuf.append(bs); vBuf.append(bv)
                let o = MLPredictionOptions(); o.outputBackings = ["s": ms_, "v": mv]; opts.append(o)
            case "plain":
                let bs = dev.makeBuffer(length: sCount * 2, options: .storageModeShared)!
                let bv = dev.makeBuffer(length: vCount * 2, options: .storageModeShared)!
                sBuf.append(bs); vBuf.append(bv)
                let ms_ = try! MLMultiArray(dataPointer: bs.contents(), shape: sShape, dataType: .float16, strides: contiguousStrides(sShape), deallocator: nil)
                let mv = try! MLMultiArray(dataPointer: bv.contents(), shape: vShape, dataType: .float16, strides: contiguousStrides(vShape), deallocator: nil)
                maS.append(ms_); maV.append(mv)
                let o = MLPredictionOptions(); o.outputBackings = ["s": ms_, "v": mv]; opts.append(o)
            default:  // copy16, copy32
                sBuf.append(dev.makeBuffer(length: sCount * esz, options: .storageModeShared)!)
                vBuf.append(dev.makeBuffer(length: vCount * esz, options: .storageModeShared)!)
            }
            let ob = dev.makeBuffer(length: vCount * 2, options: .storageModeShared)!
            oBuf.append(ob)
            sTD.append(MPSGraphTensorData(sBuf.last!, shape: sShape, dataType: dtype))
            vTD.append(MPSGraphTensorData(vBuf.last!, shape: vShape, dataType: dtype))
            oTD.append(MPSGraphTensorData(ob, shape: vShape, dataType: .float16))
        }
    }

    func buildGraph() {
        guard usesGPUStage else { return }
        let g = MPSGraph()
        let inType: MPSDataType = f32 ? .float32 : .float16
        let sPh = g.placeholder(shape: sShape, dataType: inType, name: "s")
        let vPh = g.placeholder(shape: vShape, dataType: inType, name: "v")
        let s32 = f32 ? sPh : g.cast(sPh, to: .float32, name: "s32")
        let v32 = f32 ? vPh : g.cast(vPh, to: .float32, name: "v32")
        let p = g.softMax(with: s32, axis: 3, name: "p")
        let o32 = g.matrixMultiplication(primary: p, secondary: v32, name: "o32")
        let o = g.cast(o32, to: .float16, name: "o")
        let t0 = nowNs()
        exe = g.compile(with: MPSGraphDevice(mtlDevice: dev),
                        feeds: [sPh: MPSGraphShapedType(shape: sShape, dataType: inType),
                                vPh: MPSGraphShapedType(shape: vShape, dataType: inType)],
                        targetTensors: [o], targetOperations: nil, compilationDescriptor: nil)
        notes["graph_compile_ms"] = ms(nowNs() - t0)
        feedOrder = exe!.feedTensors!.map { $0 === sPh ? 0 : 1 }
    }

    // Neural Engine stage for one slot (tile t). Returns (predict wall ns, predict CPU ns, copy ns).
    func aneStage(slot j: Int, tile t: Int) -> (UInt64, UInt64, UInt64) {
        var seeds: [UInt32] = []
        if seedProbe && backMode == "surface" {
            seeds = [IOSurfaceGetSeed(CVPixelBufferGetIOSurface(pbS[j])!.takeUnretainedValue()),
                     IOSurfaceGetSeed(CVPixelBufferGetIOSurface(pbV[j])!.takeUnretainedValue())]
        }
        let c0 = cpuNs()
        let t0 = nowNs()
        let out: MLFeatureProvider
        switch backMode {
        case "surface", "plain": out = try! model.prediction(from: inputs[t], options: opts[j])
        default: out = try! model.prediction(from: inputs[t], options: plainOpts)
        }
        let t1 = nowNs()
        let c1 = cpuNs()
        if !seeds.isEmpty {
            let a = IOSurfaceGetSeed(CVPixelBufferGetIOSurface(pbS[j])!.takeUnretainedValue())
            let b = IOSurfaceGetSeed(CVPixelBufferGetIOSurface(pbV[j])!.takeUnretainedValue())
            seedDeltas.append([Int(a) - Int(seeds[0]), Int(b) - Int(seeds[1])])
        }
        switch backMode {
        case "copy16", "copy32":
            let s = out.featureValue(for: "s")!.multiArrayValue!, v = out.featureValue(for: "v")!.multiArrayValue!
            copyStrided(s, to: sBuf[j].contents(), count: sCount)
            copyStrided(v, to: vBuf[j].contents(), count: vCount)
            if notes["default_output"] == nil {
                notes["default_output"] = ["s_strides": s.strides.map { $0.intValue }, "s_dtype_bytes": s.dataType.byteSize,
                                           "s_is_pixel_buffer_backed": s.pixelBuffer != nil,
                                           "v_is_pixel_buffer_backed": v.pixelBuffer != nil]
            }
        case "surface", "plain":
            if notes["backing_check"] == nil {
                let s = out.featureValue(for: "s")!.multiArrayValue!, v = out.featureValue(for: "v")!.multiArrayValue!
                var c: [String: Any] = ["s_returned_object_is_backing": s === maS[j], "v_returned_object_is_backing": v === maV[j]]
                s.withUnsafeBytes { p in c["s_data_pointer_is_metal_buffer"] = p.baseAddress! == UnsafeRawPointer(sBuf[j].contents()) }
                if backMode == "surface" {
                    c["s_pixel_buffer_is_ours"] = s.pixelBuffer === pbS[j]
                    c["v_pixel_buffer_is_ours"] = v.pixelBuffer === pbV[j]
                }
                notes["backing_check"] = c
            }
        case "stageA", "full", "cmsplit", "noS":
            lastOutputs[j] = out.featureValue(for: refOutput)!.multiArrayValue!
        default: break
        }
        return (t1 - t0, c1 - c0, nowNs() - t1)
    }

    func encodeGPU(slots js: [Int]) -> MPSCommandBuffer {
        let cb = MPSCommandBuffer(from: queue)
        for j in js {
            let ins = feedOrder.map { $0 == 0 ? sTD[j] : vTD[j] }
            _ = exe!.encode(to: cb, inputs: ins, results: [oTD[j]], executionDescriptor: nil)
        }
        cb.commit()
        return cb
    }

    struct IterStats { var wall: UInt64 = 0, ane: UInt64 = 0, aneCpu: UInt64 = 0, copy: UInt64 = 0, encode: UInt64 = 0
        var gpuWait: UInt64 = 0, cpu: UInt64 = 0, gpuExec: Double = 0, gpuCalls: Int = 0 }

    // GPU time of one finished command buffer: from the start of the first underlying Metal command buffer to the end
    // of the last one (MPSGraph may commit and continue inside one MPSCommandBuffer).
    func gpuSpan(_ cb: MPSCommandBuffer) -> Double {
        let a = cb.rootCommandBuffer.gpuStartTime, b = cb.commandBuffer.gpuEndTime
        return (a > 0 && b >= a) ? (b - a) : 0
    }

    // One pass over the stream of tiles. `rot` rotates which input tile goes to which position.
    func pass(rot: Int, record: inout [Int: Int]) -> IterStats {
        var st = IterStats()
        let c0 = cpuNs(), w0 = nowNs()
        let nChunks = (tiles + chunk - 1) / chunk
        var inflight: MPSCommandBuffer? = nil
        var inflightSlots: [Int] = []
        for ci in 0..<nChunks {
            let n = min(chunk, tiles - ci * chunk)
            let base = schedule == "pipe" ? (ci % 2) * chunk : 0
            let js = (0..<n).map { base + $0 }
            if isRef {
                if chunk == 1 || single {
                    for k in 0..<n {
                        let (a, ac, _) = aneStage(slot: k, tile: (ci * chunk + k + rot) % TILES)
                        st.ane += a; st.aneCpu += ac
                        record[k] = (ci * chunk + k + rot) % TILES
                    }
                } else {
                    let provs = (0..<n).map { inputs[(ci * chunk + $0 + rot) % TILES] }
                    let c0 = cpuNs(), t0 = nowNs()
                    let outs = try! model.predictions(from: MLArrayBatchProvider(array: provs), options: plainOpts)
                    st.ane += nowNs() - t0; st.aneCpu += cpuNs() - c0
                    for k in 0..<n {
                        lastOutputs[k] = outs.features(at: k).featureValue(for: refOutput)!.multiArrayValue!
                        record[k] = (ci * chunk + k + rot) % TILES
                    }
                }
                continue
            }
            for (k, j) in js.enumerated() {
                let t = (ci * chunk + k + rot) % TILES
                let (a, ac, c) = aneStage(slot: j, tile: t)
                st.ane += a; st.aneCpu += ac; st.copy += c
                record[j] = t
            }
            if !usesGPUStage { continue }       // surfaceA / plainA: Neural Engine stage only
            if schedule == "pipe" {
                let tw = nowNs()
                if let f = inflight { f.waitUntilCompleted(); st.gpuExec += gpuSpan(f); _ = inflightSlots }
                st.gpuWait += nowNs() - tw
                let te = nowNs()
                inflight = encodeGPU(slots: js)
                st.encode += nowNs() - te
                st.gpuCalls += 1
                inflightSlots = js
            } else {
                let te = nowNs()
                let cb = encodeGPU(slots: js)
                let tw = nowNs()
                st.encode += tw - te
                cb.waitUntilCompleted()
                st.gpuWait += nowNs() - tw
                st.gpuExec += gpuSpan(cb)
                st.gpuCalls += 1
            }
        }
        if let f = inflight {
            let tw = nowNs()
            f.waitUntilCompleted()
            st.gpuWait += nowNs() - tw
            st.gpuExec += gpuSpan(f)
        }
        st.wall = nowNs() - w0
        st.cpu = cpuNs() - c0
        return st
    }

    func check(record: [Int: Int]) -> [String: Any] {
        var worstCos = 1.0, worstRel = 0.0, maxAbs = 0.0, allFinite = true
        var n = 0
        refO.withUnsafeBytes { refRaw in
            let ref = refRaw.bindMemory(to: Float.self)
            for (j, t) in record {
                var a: [String: Double]
                if usesGPUStage {
                    let p = oBuf[j].contents().bindMemory(to: Float16.self, capacity: vCount)
                    a = agreement(p, ref.baseAddress! + t * vCount, vCount)
                } else if ["stageA", "noS", "surfaceA", "plainA"].contains(mode) {
                    continue
                } else {
                    let o = lastOutputs[j]!
                    var tmp = [Float16](repeating: 0, count: vCount)
                    tmp.withUnsafeMutableBytes { dst in copyStrided(o, to: dst.baseAddress!, count: vCount) }
                    a = tmp.withUnsafeBufferPointer { agreement($0.baseAddress!, ref.baseAddress! + t * vCount, vCount) }
                }
                worstCos = min(worstCos, a["cosine"]!); worstRel = max(worstRel, a["rel_l2"]!)
                maxAbs = max(maxAbs, a["max_abs_diff"]!); allFinite = allFinite && a["finite"]! == 1
                n += 1
            }
        }
        return ["tiles_checked": n, "worst_cosine": worstCos, "worst_rel_l2": worstRel, "max_abs_diff": maxAbs,
                "all_finite": allFinite]
    }

    func run() {
        loadModel(); makeInputs(); makeBuffers(); buildGraph()
        let fp0 = footprintMiB()
        var record: [Int: Int] = [:]
        seedProbe = true
        for i in 0..<warmup {
            _ = pass(rot: i, record: &record)
            if gap > 0 { Thread.sleep(forTimeInterval: gap) }
        }
        seedProbe = false
        if backMode == "surface" {
            notes["seed_check"] = ["calls": seedDeltas.count,
                                   "s_seed_changed_calls": seedDeltas.filter { $0[0] != 0 }.count,
                                   "v_seed_changed_calls": seedDeltas.filter { $0[1] != 0 }.count,
                                   "what": "IOSurfaceGetSeed before and after each warm-up predict; the seed goes up when the surface is locked for writing"]
        }
        var rows: [[String: Double]] = []
        var maxFp = 0.0
        for i in 0..<iters {
            if gap > 0 { Thread.sleep(forTimeInterval: gap) }
            let s = pass(rot: warmup + i, record: &record)
            maxFp = max(maxFp, footprintMiB())
            rows.append(["wall_ms": ms(s.wall), "ane_ms": ms(s.ane), "ane_cpu_ms": ms(s.aneCpu), "copy_ms": ms(s.copy),
                         "encode_ms": ms(s.encode), "gpu_wait_ms": ms(s.gpuWait), "gpu_exec_ms": s.gpuExec * 1000,
                         "gpu_calls": Double(s.gpuCalls), "cpu_ms": ms(s.cpu)])
        }
        let chk = check(record: record)
        let walls = rows.map { $0["wall_ms"]! }.sorted()
        let med = walls.count % 2 == 1 ? walls[walls.count / 2] : (walls[walls.count / 2 - 1] + walls[walls.count / 2]) / 2
        var res: [String: Any] = ["mode": mode, "schedule": schedule, "chunk": chunk, "tiles": tiles, "warmup": warmup,
                                  "iters": iters, "gap_s": gap, "iterations": rows, "check": chk,
                                  "footprint_after_setup_mib": fp0, "footprint_max_mib": maxFp,
                                  "median_wall_ms": med, "median_wall_ms_per_tile": med / Double(tiles),
                                  "started_unix": Date().timeIntervalSince1970, "os": ProcessInfo.processInfo.operatingSystemVersionString]
        for (k, v) in notes { res[k] = v }
        let out = arg("out")
        jsonWrite(res, out)
        print(String(format: "%@ %@ chunk %d tiles %d: median %.2f ms (%.3f ms/tile)  worst cos %.6f  fp max %.0f MiB",
                     mode, schedule, chunk, tiles, med, med / Double(tiles), chk["worst_cosine"] as! Double, maxFp))
    }
}

// MARK: - main

let cmd = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "help"
switch cmd {
case "probe": probe()
case "compile": compileAll(pilot: arg("pilot"))
case "run": Runner().run()
default: print("usage: handoff probe | compile --pilot <dir> | run --pilot <dir> --mode <m> --chunk <c> --tiles <n> [--schedule seq|pipe] --out <json>")
}
