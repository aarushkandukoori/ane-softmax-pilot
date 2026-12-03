"""Export one softmax variant of the SmolVLM2-500M vision encoder to a Core ML ML program (fp16, macOS 15).

  --mode softmax | exp2 | lut | scale     how softmax is written (see smolvlm_vision.py)
  --fp32 softmax                          keep the 12 softmax ops in fp32 (everything else fp16). The Neural Engine
                                          computes in fp16 only, so Core ML has to run these ops on the CPU or GPU.
                                          This uses only the public precision option of coremltools
                                          (ct.transform.FP16ComputePrecision with an op_selector).
  --fp32 attention                        keep the whole attention core in fp32: both attention matmuls, the score
                                          scaling and softmax (QK^T -> scale -> softmax -> PV).

Usage: python export_variant.py --mode softmax --fp32 softmax     
Writes models/<name>.mlpackage and results/exports/<name>.json
"""
import argparse
import json
import os
import resource
import shutil
import sys
import time

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smolvlm_vision as sv  # noqa: E402


def dir_size(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def model_name(size, mode, fp32):
    return f"smolvlm2_vision_{size}_{mode}" + (f"-fp32{fp32}" if fp32 else "")


def feeds_from(op, types):
    """True if this op reads the output of an op of one of these types (directly)."""
    for v in op.inputs.values():
        vs = v if isinstance(v, (list, tuple)) else [v]
        for x in vs:
            if getattr(x, "op", None) is not None and x.op.op_type in types:
                return True
    return False


def selector(fp32):
    """op_selector for FP16ComputePrecision: return True to run the op in fp16, False to keep it fp32."""
    if not fp32:
        return None
    if fp32 == "softmax":
        return lambda op: op.op_type != "softmax"

    def keep_attention_fp32(op):
        if op.op_type in ("matmul", "softmax"):
            return False
        if op.op_type == "mul" and feeds_from(op, ("matmul",)):   # the score scaling right after QK^T
            return False
        return True
    return keep_attention_fp32


def register_lut_gather(index_dtype):
    """Convert torch's embedding (used for the table lookup) to a Core ML gather with unsigned 16-bit indices.

    The converter's default casts the index to int32, and from iOS 17 coremltools then adds a guard for negative
    indices (greater_equal, add, select in int32). Core ML runs that int32 guard, and a gather fed by it, on the
    CPU or GPU. The table index is already clamped to [0, LUT_SIZE - 1], so an unsigned 16-bit index is exact
    (LUT_SIZE = 4096 < 65536) and needs no guard. Overriding a converter is a public coremltools option."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs
    from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op

    @register_torch_op(override=True)
    def embedding(context, node):
        inputs = _get_inputs(context, node)
        idx = mb.cast(x=inputs[1], dtype=index_dtype)
        context.add(mb.gather(x=inputs[0], indices=idx, axis=0, name=node.name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--mode", choices=["softmax", "exp2", "lut", "scale"], default="softmax")
    ap.add_argument("--fp32", choices=["softmax", "attention"], default=None)
    ap.add_argument("--lut-index-dtype", choices=["uint16", "int16", "int32"], default="uint16",
                    help="lut only: dtype of the table index (int32 = the converter's default)")
    a = ap.parse_args()
    name = model_name(a.size, a.mode, a.fp32) + (f"-{a.lut_index_dtype}" if a.mode == "lut" and a.lut_index_dtype != "uint16" else "")
    n_tokens = (a.size // sv.PATCH) ** 2
    out_path = os.path.join(sv.PILOT, "models", name + ".mlpackage")
    t0 = time.time()
    model = sv.build(a.size, a.mode)
    example = torch.zeros(1, 3, a.size, a.size)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    t_trace = time.time() - t0
    sel = selector(a.fp32)
    precision = ct.precision.FLOAT16 if sel is None else ct.transform.FP16ComputePrecision(op_selector=sel)
    if a.mode == "lut" and a.lut_index_dtype != "int32":
        register_lut_gather(a.lut_index_dtype)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="pixel_values", shape=(1, 3, a.size, a.size), dtype=np.float32)],
        outputs=[ct.TensorType(name="image_features", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.ALL,
    )
    desc = {"softmax": "softmax op", "exp2": "softmax written out with exp2",
            "lut": "softmax with a lookup-table exponential (gather)",
            "scale": "ABLATION: softmax replaced by one multiply, outputs meaningless"}[a.mode]
    if a.fp32:
        desc += f", {a.fp32} kept in fp32"
    mlmodel.short_description = f"SmolVLM2-500M vision encoder + connector, {a.size}x{a.size} input | {desc}"
    if os.path.exists(out_path):
        shutil.rmtree(out_path)
    mlmodel.save(out_path)
    spec = mlmodel.get_spec()
    ops, fp32_ops = {}, {}
    for blk in spec.mlProgram.functions["main"].block_specializations.values():
        for op in blk.operations:
            ops[op.type] = ops.get(op.type, 0) + 1
            if op.type not in ("const", "cast") and op.outputs:
                t = op.outputs[0].type.tensorType.dataType if op.outputs[0].type.HasField("tensorType") else None
                if t == ct.proto.MIL_pb2.DataType.Value("FLOAT32"):
                    fp32_ops[op.type] = fp32_ops.get(op.type, 0) + 1
    info = {
        "name": name, "size": a.size, "mode": a.mode, "fp32": a.fp32, "n_tokens": n_tokens,
        "lut_steps_per_unit": sv.LUT_STEPS if a.mode == "lut" else None,
        "lut_size": sv.LUT_SIZE if a.mode == "lut" else None,
        "lut_index_dtype": a.lut_index_dtype if a.mode == "lut" else None,
        "coremltools": ct.__version__, "torch": torch.__version__,
        "precision": "FLOAT16" if sel is None else f"FLOAT16 except {a.fp32} (FP16ComputePrecision op_selector)",
        "deployment_target": "macOS15", "convert_to": "mlprogram",
        "seconds_total": round(time.time() - t0, 1), "seconds_trace": round(t_trace, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        "mlpackage_mb": round(dir_size(out_path) / 1e6, 1),
        "mil_op_counts": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
        "fp32_compute_ops": fp32_ops,
    }
    os.makedirs(os.path.join(sv.PILOT, "results", "exports"), exist_ok=True)
    with open(os.path.join(sv.PILOT, "results", "exports", name + ".json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
