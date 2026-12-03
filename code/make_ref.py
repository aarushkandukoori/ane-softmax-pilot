"""Fixed test input, the fp32 PyTorch reference output, and an fp32 check of the hand-written softmax variants.

The input is uniform noise in the normalized-pixel range [-1, 1] (seed 0), the same tile the earlier pilots used.
The check runs the "exp2" and "lut" ways of computing softmax in fp32 PyTorch on the CPU and compares them with
the real softmax, so the error of the lookup table itself is known before any fp16 or Core ML effect.

Writes models/ref_<size>.npz (x, y) when it does not exist, and results/reference_check_<size>.json
Usage: python make_ref.py --size 512   (CPU, about 1 GB of memory)
"""
import argparse
import json
import os
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smolvlm_vision as sv  # noqa: E402


def compare(y, y_ref):
    a, b = y.flatten().double(), y_ref.flatten().double()
    return {"cosine": float(torch.dot(a, b) / (a.norm() * b.norm())),
            "max_abs_diff": float((a - b).abs().max()),
            "rel_l2": float((a - b).norm() / b.norm())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    ref_path = os.path.join(sv.PILOT, "models", f"ref_{a.size}.npz")
    if os.path.exists(ref_path):
        x = torch.from_numpy(np.load(ref_path)["x"]).float()
    else:
        torch.manual_seed(0)
        x = (torch.rand(1, 3, a.size, a.size) * 2 - 1).float()     # normalized-pixel range [-1, 1], seed 0
    m = sv.build(a.size, "softmax")
    n_params = sum(p.numel() for p in m.parameters())
    out = {}
    with torch.no_grad():
        y = m(x)
        for mode in ("exp2", "lut"):
            for layer in m.layers:
                layer.self_attn.softmax_mode = mode
                if mode == "lut" and not hasattr(layer.self_attn, "lut"):
                    layer.self_attn.register_buffer("lut", sv.lut_table(), persistent=False)
            out[mode] = compare(m(x), y)
    if not os.path.exists(ref_path):
        os.makedirs(os.path.dirname(ref_path), exist_ok=True)
        np.savez(ref_path, x=x.numpy(), y=y.numpy())
    y_saved = torch.from_numpy(np.load(ref_path)["y"]).float()
    info = {"size": a.size, "params": int(n_params), "out_shape": list(y.shape), "torch": torch.__version__,
            "lut_steps_per_unit": sv.LUT_STEPS, "lut_size": sv.LUT_SIZE,
            "reference_reproduced": compare(y, y_saved),
            "fp32_torch_vs_real_softmax": out,
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)}
    os.makedirs(os.path.join(sv.PILOT, "results"), exist_ok=True)
    with open(os.path.join(sv.PILOT, "results", f"reference_check_{a.size}.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
