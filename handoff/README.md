# Neural Engine to GPU hand-off on an Apple M4 - zero copy and a pipeline (pilot)

The first part of this repository found that moving softmax or the attention core from the Apple Neural Engine (ANE)
to the GPU through Core ML paid off with all 17 tiles of an image in one call, but not with one tile per call. This
part tests two ways to cut or hide the cost of moving data between the two units, with Apple's public APIs only (Core
ML, CoreVideo and IOSurface, Metal, MPSGraph; no private interface):

1. **Zero-copy hand-off.** Core ML writes the engine's output into memory the GPU reads in place.
2. **A two-stage pipeline.** The engine works on the next chunk of tiles while the GPU finishes the current one.

Setup - one attention block of the SmolVLM2-500M vision encoder (layer 0, real weights), one 512x512 tile = 1024
tokens, 12 heads, cut in two. Stage A is a Core ML model on the engine (MLComputePlan puts all 12 of its ops there):
layer norm, Q, K, V and the scores S = QK^T/8. Stage B is an MPSGraph on the GPU: softmax(S) V in fp32. S is 24 MiB
per tile in fp16, V is 1.5 MiB. Inputs rotate through 17 different tiles (one SmolVLM2 image). In every run that
computes the whole block, the outputs still in the output buffers after the last pass (every tile of the call in the
hand-off test, the last one or two chunks in the pipeline test) are checked against an fp32 PyTorch reference: worst
cosine similarity 0.999999 on every path with a GPU stage, 0.999992 for the engine-only model. Machine - Apple M4
MacBook Pro (10-core GPU, 24 GB), macOS 26.5.2, Swift 6.2, coremltools 9.0. Unless noted, runs are back to back with 5
warm-up and 30 measured passes, one process per setting, and the tables give medians.

This is a pilot with one block and one laptop (shared with other jobs while it ran), and two rounds for the pipeline
test.

![Hand-off and pipeline results](figures/fig_handoff.png)

## Results

### 1. Hand-off, one call at a time (ms per tile; the middle columns are parts of the 17-tile total)

| How S and V reach the GPU | Total, 17 tiles per call | Engine predict | CPU time in predict | App copy | GPU wait | Total, 1 tile per call |
|---|---|---|---|---|---|---|
| App copy, fp32 outputs (the usual path) | 4.94 | 1.48 | 0.17 | 1.41 | 1.97 | 6.13 |
| App copy, fp16 outputs | 3.74 | 1.42 | 0.10 | 0.63 | 1.62 | 4.96 |
| Core ML writes into a plain Metal buffer (output backing) | 3.73 | 2.07 | 0.76 | none | 1.63 | 7.07 |
| **Zero copy** (IOSurface-backed output backing) | **3.20** | 1.47 | 0.16 | none | 1.69 | 6.31 |
| Engine only, one model (reference) | 3.37 | | 0.11 | | | 3.58 |
| Core ML's own split, one model (reference) | 2.14 | | 1.43 | | | 4.26 |

"Engine only" is the whole block in one Core ML model on the engine. "Core ML's own split" is the same model with
softmax and PV kept in fp32 (coremltools `FP16ComputePrecision` with an `op_selector`) and all compute units allowed,
so Core ML itself places them on the GPU (MLComputePlan puts the casts, softmax, PV and one transpose there).

### 2. Pipeline, a stream of 4 images (ms per image, mean of two rounds)

| Tiles per chunk | 1 | 2 | 4 | 8 | 17 |
|---|---|---|---|---|---|
| Zero copy, one stage after the other | 69.0 | 67.4 | 70.6 | 60.6 | 63.3 |
| **Zero copy, pipelined** | **48.6** | **46.9** | **51.8** | **51.9** | **54.4** |
| App copy fp16, one stage after the other | 83.2 | 76.9 | 83.9 | 78.7 | 81.9 |
| App copy fp16, pipelined | 71.4 | 78.0 | 82.5 | 101.7 | 79.8 |
| Engine only, one model | 65.4 | 66.0 | 63.3 | 61.5 | 59.7 |
| Core ML's own split, one model | 66.4 | 72.2 | 51.1 | 45.1 | 42.6 |

68 tiles per pass, 3 warm-up and 15 measured passes, two rounds (the second in reverse order). The rounds differed by
up to 12 ms per image for the zero-copy pipeline and up to 28 ms elsewhere; both rounds are in `results/pipeline/`.

### 3. Control, engine stage alone (ms per tile, one predict per tile, mean of two rounds)

| Outputs | Predict | CPU time in predict |
|---|---|---|
| Core ML's own outputs, with S | 1.36 | 0.11 |
| Core ML's own outputs, S reduced to its row maximum inside the model | 1.35 | 0.11 |
| IOSurface-backed output backings | 1.42 | 0.10 |
| Plain Metal buffers as output backings | 2.11 | 0.77 |

The system's Neural Engine daemon (aned, read with `ps`) used at most 0.07 ms of CPU time per predict in any of these
runs (10 ms resolution).

### 4. With 2 s of idle time before each pass (ms per pass, 3 warm-up and 10 measured passes)

A pass here is one call: either one tile, or 17 tiles (one image).

| | 1 tile | 17 tiles (one image) |
|---|---|---|
| Zero copy | 12.9 | 117.9 |
| App copy, fp16 outputs | 23.2 | 150.1 |
| Engine only, one model | 10.4 | 66.8 |
| Core ML's own split, one model | 16.0 | 58.1 |

## What the numbers say

- **Zero copy works with public calls, through IOSurface only.** Core ML writes the engine's output into a pixel
  buffer wrapped by `MLMultiArray(pixelBuffer:shape:)` and passed in `MLPredictionOptions.outputBackings`, and Metal
  reads the same memory with `makeBuffer(bytesNoCopy:)` on the surface's base address. Conditions - fp16 outputs
  (pixel format `OneComponent16Half`), the tensor laid out as a 2D image whose width is its last dimension (S as 1024
  x 12288; IOSurface reports 16384 as its largest side), rows aligned to 128 bytes, a page-aligned base address.
- **Into ordinary memory, Core ML seems to copy.** With a plain Metal buffer as the backing, predict takes about 0.69
  ms longer per tile, almost all of it extra CPU time in the app's own process, about what the app's own copy of the
  same 25.5 MiB takes (0.63 to 0.74 ms). With the IOSurface backing, predict takes only 0.06 ms longer than with Core
  ML's own outputs, with no extra CPU time. This fits Apple's advice to use IOSurface-backed buffers so Core ML can
  move data between compute units without copies (WWDC22 session 10027). Inferred from timing; Core ML's internals
  were not traced.
- **Zero copy saves 14.6% against the fp16 copy and 35.3% against the fp32 copy** at 17 tiles per call, and is 5%
  faster than the engine alone there. At 1 to 4 tiles per call it loses to the engine alone. In this test one GPU call
  took about 2.1 ms on top of about 1.6 ms per tile (line fit, `A_gpu_call_fit` in `results/summary.json`); in the
  pipeline test's one-stage-after-the-other runs that fixed part was under 1 ms (`results/call_cost_fits.json`).
- **Handing S out costs the engine nothing extra** (1.36 against 1.35 ms per tile). S is about 12 times the 2 MB
  on-chip working set that Bryngelson's guide measured on the M1 (Sec. 9.2), so it likely goes through memory either
  way.
- **With zero copy, the pipeline pays at every chunk size**: 14 to 31% less time per image than one stage after the
  other, and faster than the engine alone even at one tile per GPU call (48.6 against 65.4 ms). It beat its
  one-after-the-other version in every round at every chunk size, and the engine alone in 9 of 10 (not at 17 tiles per
  chunk in round 1).
- **With an app copy, the pipeline hardly pays.** While the GPU runs, the app's copy takes 1.42 to 2.18 ms per tile
  instead of 0.62 to 0.84, and the engine's predict slows too. The units seem to compete for memory bandwidth (not
  measured).
- **Core ML's own split is still the fastest with enough tiles per call**: from 2 tiles per call in the hand-off test,
  and at 8 and 17 tiles per chunk in the pipeline test in both rounds (at 4, level with the zero-copy pipeline: 51.1
  against 51.8 ms). It used 1.43 ms of CPU time per tile at 17 tiles per call, against 0.22 ms for the whole zero-copy
  path, so it may copy or convert between the units. How it schedules them is not visible through public APIs.
  Its fixed cost per call was about 2 ms above the engine alone's in both tests (line fits of time per call against
  tiles per call: 2.3 to 2.6 ms against 0.3 to 0.8 ms, `results/call_cost_fits.json`), while its CPU time per tile
  stayed at 1.2 to 1.6 ms at every batch size. That fixed cost is what a big batch spreads out.
- **Idle time undoes zero copy.** With 2 s of idle time before each pass, zero copy at 17 tiles per call takes 117.9
  ms per image against 66.8 ms on the engine alone (one call at a time; the pipeline was not run with idle time).
  Core ML's own split still beat the engine alone this way (58.1 ms).

## What the public APIs do not allow

- Zero copy into ordinary memory (see above).
- A hand-off inside one model. Output backings are set per output feature, so the cut must be a model boundary, and
  one backing holds one output, so tiles go one predict at a time (stage A 1.36 ms per tile, against 1.16 ms in a
  17-tile batch call that returns new arrays).
- Choosing the unit of a single op. Compute units are set per model.
- A GPU that waits on the engine. Predict returns to the CPU, and none of the Core ML calls used here signals a Metal
  event, so the CPU starts every GPU step.
- Keeping S on chip, or measuring what Core ML moves. Core ML's API gives no byte counts for it; the Core ML template
  in Instruments shows Core ML's data copies and conversions as events in its Data lane (WWDC22 session 10027), but it
  was not used here.

## Layout

- `code/handoff.swift` the test tool (Core ML, IOSurface, Metal, MPSGraph): `probe`, `compile`, `run`
- `code/export_block.py` exports the block in five forms and writes the test tiles and the fp32 reference
- `code/compute_plan.py` where Core ML places each op, from `MLComputePlan`
- `code/run_handoff.sh` one call at a time, `code/run_pipeline.sh` the stream of 4 images, `code/run_gaps.sh` with 2 s
  idle gaps, `code/run_control.sh` the control runs
- `code/summarize.py`, `code/make_figure.py` the summary and the figure; `code/fit_call_cost.py` the fixed cost per
  call in both tests (`results/call_cost_fits.json`)
- `results/` every run (`handoff/`, `pipeline/`, `gaps/`, `control/`), placements (`compute_plan/`), exports
  (`exports/`), buffer layouts (`probe.json`), `summary.json` and `summary.csv`; `data/meta.json` describes the test
  tiles

The runs used builds of `code/handoff.swift`; the control modes (`surfaceA`, `plainA`, `noS`, `--single`) were added
after the other runs, without changing the other modes.

## Run it

Needs an Apple silicon Mac with macOS 15 or newer, Xcode command line tools and Python 3.12.

```bash
# from the repository root: environment, weights and the fixed test input (first part of this repository)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
HF_HOME=hf-cache .venv/bin/python code/fetch_vision_weights.py
.venv/bin/python code/make_ref.py --size 512
cd handoff
export SMOLVLM_WEIGHTS="$PWD/../weights/smolvlm2_500m_vision_connector_fp32.safetensors"
mkdir -p models && cp ../models/ref_512.npz models/
../.venv/bin/python code/export_block.py            # peak memory about 1.8 GB
../.venv/bin/python code/compute_plan.py blk_stageA blk_stageA_fp32io blk_full blk_cmsplit --units CPU_AND_NE ALL
swiftc -O -swift-version 5 code/handoff.swift -o handoff
./handoff probe > results/probe.json && ./handoff compile --pilot "$PWD"
bash code/run_handoff.sh
bash code/run_pipeline.sh
bash code/run_gaps.sh
PY=../.venv/bin/python bash code/run_control.sh
python3 code/summarize.py && python3 code/fit_call_cost.py && ../.venv/bin/python code/make_figure.py
```

The largest process footprint in any run was 1.2 GiB.

## Limits

- One attention block, not the whole encoder; one laptop, shared with other jobs while it ran; two rounds for the
  pipeline test.
- Core ML's internal data movement was inferred from timing and CPU time, not traced (no Instruments).
- Not traced either: why the GPU took longer after zero copy than after the app copy at one tile per call (4.7 against
  2.6 ms), and why the IOSurface seed of S changed on almost every warm-up predict (4434 of 4464, read before and
  after each one), and that of V only in the one-tile runs without the pipeline (`seed_check` in each run file).
- No energy measurement and no iPhone run.

## References

- Apple Developer Documentation: `MLMultiArray` `init(pixelBuffer:shape:)`, `MLPredictionOptions.outputBackings`,
  `MLComputeUnits`, `MTLDevice` `makeBuffer(bytesNoCopy:length:options:deallocator:)`.
- Apple. Optimize your Core ML usage. WWDC22, session 10027.
- S. H. Bryngelson. Apple Neural Engine: Architecture, Programming, and Performance. arXiv 2606.22283.
- H. Yang et al. How Far Are We From On-Device VLM Inference? A Measurement Study on Edge NPUs. arXiv 2610.40039.

Model weights - [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
(Apache 2.0), commit 4cde9d2.

Made by Aarush Kandukoori
