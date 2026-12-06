"""Export one attention block of the SmolVLM2-500M vision encoder (layer 0, real weights) to Core ML in the forms
the hand-off test needs, and write the test inputs and the fp32 reference.

Models (ML program, fp16 compute, macOS 15 target, static shapes, one 512x512 tile = 1024 tokens):
  blk_stageA         x (1,1024,768) fp16 -> s (1,12,1024,1024) fp16 = Q K^T * scale, and v (1,12,1024,64) fp16.
                     Layer norm, the Q/K/V projections and the score matmul: the part meant for the Neural Engine.
  blk_stageA_fp32io  the same graph with fp32 input and outputs (the coremltools default types, the old path).
  blk_full           x -> o (1,12,1024,64) fp16 = softmax(s) v: the whole block in one model (Neural Engine only).
  blk_stageA_noS     control: stage A with S reduced to its row max inside the model (the score tensor never leaves).
  blk_cmsplit        the same as blk_full, but softmax and the P V matmul are kept in fp32, so with compute units
                     ALL Core ML itself places them on the GPU (public option ct.transform.FP16ComputePrecision
                     with an op_selector). This is Core ML's own split at the same cut.

Test inputs: 17 tiles (one SmolVLM2 image). Tile k is the layer-0 input (patch embedding + position embedding) of
the fixed test tile used by the earlier pilots, rolled by 61*k tokens, so every tile is different and a stale buffer
would show up as a wrong answer. Reference: the same block in fp32 PyTorch on the CPU, from the fp16-rounded inputs.

Usage: python export_block.py            (one process, peak memory about 1.8 GB)
       python export_block.py --only-noS (adds blk_stageA_noS, the control without the score output)
Writes models/<name>.mlpackage, results/exports/<name>.json, data/*.bin and data/meta.json
"""
import json
import os
import resource
import shutil
import sys
import time

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smolvlm_vision as sv  # noqa: E402

PILOT = sv.PILOT
N = (sv.IMG // sv.PATCH) ** 2          # 1024 tokens per 512x512 tile
H, D = sv.HEADS, sv.HIDDEN // sv.HEADS  # 12 heads, head_dim 64
TILES = 17                              # one SmolVLM2 image = 17 tiles of 512x512
ROLL = 61                               # token shift between tiles


class StageA(nn.Module):
    """Layer norm, Q/K/V projections and the score matmul of one encoder layer."""

    def __init__(self, layer):
        super().__init__()
        self.ln = layer.layer_norm1
        a = layer.self_attn
        self.q, self.k, self.v = a.q_proj, a.k_proj, a.v_proj
        self.scale = a.head_dim ** -0.5

    def forward(self, x):
        h = self.ln(x)
        q = self.q(h).view(1, N, H, D).transpose(1, 2)
        k = self.k(h).view(1, N, H, D).transpose(1, 2)
        v = self.v(h).view(1, N, H, D).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        return s, v


class StageANoS(nn.Module):
    """Stage A without the score output: the same work, but S is reduced to its row maximum before it leaves the
    model, so the 24 MiB score tensor never has to be handed out. Used only to time what handing S out costs."""

    def __init__(self, layer):
        super().__init__()
        self.a = StageA(layer)

    def forward(self, x):
        s, v = self.a(x)
        return s.amax(dim=-1, keepdim=True), v


class Full(nn.Module):
    """Stage A plus softmax and the P V matmul: the attention block in one model."""

    def __init__(self, layer):
        super().__init__()
        self.a = StageA(layer)

    def forward(self, x):
        s, v = self.a(x)
        return torch.matmul(torch.softmax(s, dim=-1), v)


def feeds_from(op, types):
    for v in op.inputs.values():
        vs = v if isinstance(v, (list, tuple)) else [v]
        for x in vs:
            if getattr(x, "op", None) is not None and x.op.op_type in types:
                return True
    return False


def keep_softmax_pv_fp32(op):
    """op_selector: True = run in fp16. Softmax and the matmul that reads it stay fp32."""
    if op.op_type == "softmax":
        return False
    if op.op_type == "matmul" and feeds_from(op, ("softmax",)):
        return False
    return True


def dir_size(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def export(name, module, in_dtype, out_names, out_dtype, precision, desc):
    t0 = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(module, torch.zeros(1, N, sv.HIDDEN))
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=(1, N, sv.HIDDEN), dtype=in_dtype)],
        outputs=[ct.TensorType(name=n, dtype=out_dtype) for n in out_names],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.ALL,
    )
    ml.short_description = f"SmolVLM2-500M vision encoder, layer 0 attention block, one 512x512 tile | {desc}"
    out_path = os.path.join(PILOT, "models", name + ".mlpackage")
    if os.path.exists(out_path):
        shutil.rmtree(out_path)
    ml.save(out_path)
    spec = ml.get_spec()
    ops = {}
    for blk in spec.mlProgram.functions["main"].block_specializations.values():
        for op in blk.operations:
            ops[op.type] = ops.get(op.type, 0) + 1
    info = {"name": name, "description": desc, "coremltools": ct.__version__, "torch": torch.__version__,
            "input_dtype": np.dtype(in_dtype).name, "output_dtype": np.dtype(out_dtype).name,
            "outputs": out_names, "deployment_target": "macOS15", "convert_to": "mlprogram",
            "seconds": round(time.time() - t0, 1), "mlpackage_mb": round(dir_size(out_path) / 1e6, 1),
            "mil_op_counts": dict(sorted(ops.items(), key=lambda kv: -kv[1]))}
    os.makedirs(os.path.join(PILOT, "results", "exports"), exist_ok=True)
    with open(os.path.join(PILOT, "results", "exports", name + ".json"), "w") as f:
        json.dump(info, f, indent=2)
    print(name, info["mil_op_counts"], flush=True)


def main():
    torch.manual_seed(0)
    enc = sv.build(sv.IMG, "softmax")
    layer = enc.layers[0]
    if "--only-noS" in sys.argv:      # added later: the timing control model only; data files stay as they are
        export("blk_stageA_noS", StageANoS(layer).eval(), np.float16, ["m", "v"], np.float16, ct.precision.FLOAT16,
               "stage A with S reduced to its row max inside the model (fp16 in and out)")
        return
    n_params = sum(p.numel() for m in (layer.layer_norm1, layer.self_attn) for p in m.parameters())

    # test inputs: layer-0 input of the fixed test tile, rolled by 61*k tokens
    px = torch.from_numpy(np.load(os.path.join(PILOT, "models", "ref_512.npz"))["x"]).float()
    with torch.no_grad():
        x0 = enc.patch_embedding(px).flatten(2).transpose(1, 2) + enc.position_embedding(enc.position_ids)
        tiles = torch.cat([torch.roll(x0, shifts=ROLL * k, dims=1) for k in range(TILES)], 0)  # (17,1024,768)
        tiles16 = tiles.half()
        tiles32 = tiles16.float()                       # what the models actually see
        full = Full(layer).eval()
        ref_o = torch.cat([full(tiles32[k:k + 1]) for k in range(TILES)], 0)  # (17,12,1024,64) fp32
        s0, v0 = StageA(layer).eval()(tiles32[0:1])

    os.makedirs(os.path.join(PILOT, "data"), exist_ok=True)
    tiles16.numpy().astype("<f2").tofile(os.path.join(PILOT, "data", "tiles_x_f16.bin"))
    tiles32.numpy().astype("<f4").tofile(os.path.join(PILOT, "data", "tiles_x_f32.bin"))
    ref_o.numpy().astype("<f4").tofile(os.path.join(PILOT, "data", "ref_o_f32.bin"))
    meta = {"tiles": TILES, "tokens": N, "hidden": sv.HIDDEN, "heads": H, "head_dim": D, "roll_tokens": ROLL,
            "layer": 0, "block_params": int(n_params),
            "s_bytes_fp16_per_tile": H * N * N * 2, "v_bytes_fp16_per_tile": H * N * D * 2,
            "o_bytes_fp16_per_tile": H * N * D * 2, "x_bytes_fp16_per_tile": N * sv.HIDDEN * 2,
            "ref_o_abs_max": float(ref_o.abs().max()), "ref_s0_abs_max": float(s0.abs().max()),
            "ref_s0_shape": list(s0.shape), "ref_v0_shape": list(v0.shape),
            "inputs_distinct": bool(all(not torch.equal(tiles16[0], tiles16[k]) for k in range(1, TILES))),
            "torch": torch.__version__}
    with open(os.path.join(PILOT, "data", "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)

    f16, f32 = np.float16, np.float32
    export("blk_stageA", StageA(layer).eval(), f16, ["s", "v"], f16, ct.precision.FLOAT16,
           "stage A: layer norm, Q/K/V, scores (fp16 in and out)")
    export("blk_stageA_fp32io", StageA(layer).eval(), f32, ["s", "v"], f32, ct.precision.FLOAT16,
           "stage A: layer norm, Q/K/V, scores (fp32 in and out, the coremltools default types)")
    export("blk_full", Full(layer).eval(), f16, ["o"], f16, ct.precision.FLOAT16,
           "whole block: scores, softmax, P V (fp16 in and out)")
    export("blk_cmsplit", Full(layer).eval(), f16, ["o"], f16,
           ct.transform.FP16ComputePrecision(op_selector=keep_softmax_pv_fp32),
           "whole block, softmax and P V kept in fp32 (Core ML places them itself)")
    print("peak_rss_mb", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))


if __name__ == "__main__":
    main()
