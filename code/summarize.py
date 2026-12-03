"""Collect every timing run, output check and compute plan into results/summary.csv and results/summary.json.

Per (variant, compute units, batch): mean, std, median of the measured runs (ms); change vs the baseline
(Core ML softmax, all on the Neural Engine, same batch); output agreement with the fp32 PyTorch reference and with
the baseline output; and from the compute plan, where the ops went and how often the device changes along the
program. The softmax cost on the engine = baseline time - ablation time (softmax replaced by one multiply).

Usage: python summarize.py   (reads saved files only)
"""
import csv
import glob
import json
import os

import numpy as np

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = "smolvlm2_vision_512_"

LABELS = {  # (variant, units) -> plain description
    ("softmax", "CPU_AND_NE"): "Core ML softmax op, all on the Neural Engine (baseline)",
    ("scale", "CPU_AND_NE"): "Ablation: softmax replaced by one multiply (not a model)",
    ("exp2", "CPU_AND_NE"): "Softmax written out with exp2 (engine's own activation table)",
    ("lut", "CPU_AND_NE"): "Explicit table lookup: gather on the engine, index cast on the CPU",
    ("lut-int16", "CPU_AND_NE"): "Explicit table lookup with a signed 16-bit index",
    ("lut-int32", "CPU_AND_NE"): "Explicit table lookup with the converter's default int32 index",
    ("softmax-fp32softmax", "CPU_AND_NE"): "Softmax moved to the CPU (fp32), rest on the engine",
    ("softmax-fp32softmax", "ALL"): "Softmax moved to the GPU (fp32), rest on the engine",
    ("softmax-fp32attention", "ALL"): "Attention core moved to the GPU (fp32), rest on the engine",
    ("softmax-fp32attention", "CPU_AND_NE"): "Attention core moved to the CPU (fp32), rest on the engine",
    ("softmax", "CPU_AND_GPU"): "Whole encoder on the GPU (fp16)",
}


def plan_info(variant, units):
    p = os.path.join(PILOT, "results", "compute_plan", f"{M}{variant}__{units}.json")
    if not os.path.exists(p):
        return {}
    d = json.load(open(p))
    return {"ops_NE": d["ops_by_preferred_device"].get("NE", 0),
            "ops_GPU": d["ops_by_preferred_device"].get("GPU", 0),
            "ops_CPU": d["ops_by_preferred_device"].get("CPU", 0),
            "device_switches": d["device_switches_in_program_order"]}


def main():
    rows = []
    files = sorted(glob.glob(os.path.join(PILOT, "results", "runs", "*.json")))
    files += sorted(glob.glob(os.path.join(PILOT, "results", "runs_*", "*.json")))   # extra checks (tagged)
    for f in files:
        r = json.load(open(f))
        variant = r["model"].replace(M, "")
        row = {"variant": variant, "units": r["units"], "batch": r["batch"], "tag": r.get("tag", ""),
               "label": LABELS.get((variant, r["units"]), ""),
               "mean_ms": 1000 * r["mean_s"], "std_ms": 1000 * r["std_s"], "median_ms": 1000 * r["median_s"],
               "min_ms": 1000 * r["min_s"], "max_ms": 1000 * r["max_s"], "n_runs": len(r["measured_s"]),
               "load_s": r["load_s"], "loadavg_1min_start": r["loadavg_start"][0], "started": r["started"],
               "max_footprint_mb": r["max_footprint_during_runs_mb"]}
        v = r["vs_torch_fp32"]
        if isinstance(v, dict):
            row.update({"cos_vs_fp32": v["cosine"], "rel_l2_vs_fp32": v["rel_l2"], "max_abs_vs_fp32": v["max_abs_diff"]})
        row.update(plan_info(variant, r["units"]))
        rows.append(row)
    # baseline and ablation of the same batch size and the same protocol (tag)
    base = {(r["batch"], r["tag"]): r for r in rows if r["variant"] == "softmax" and r["units"] == "CPU_AND_NE"}
    abl = {(r["batch"], r["tag"]): r for r in rows if r["variant"] == "scale" and r["units"] == "CPU_AND_NE"}
    for r in rows:
        b = base.get((r["batch"], r["tag"]))
        if b:
            r["change_vs_baseline_ms"] = r["mean_ms"] - b["mean_ms"]
            r["change_vs_baseline_pct"] = 100 * (r["mean_ms"] - b["mean_ms"]) / b["mean_ms"]
            if (r["batch"], r["tag"]) in abl:
                sm = b["mean_ms"] - abl[(r["batch"], r["tag"])]["mean_ms"]
                r["softmax_cost_on_engine_ms"] = sm
                r["change_as_pct_of_softmax_cost"] = 100 * (r["mean_ms"] - b["mean_ms"]) / sm
        # output vs the baseline's output (same input, same batch)
        yb = os.path.join(PILOT, "results", "outputs", f"{M}softmax__CPU_AND_NE__b{r['batch']}.npy")
        yv = os.path.join(PILOT, "results", "outputs", f"{M}{r['variant']}__{r['units']}__b{r['batch']}.npy")
        if os.path.exists(yb) and os.path.exists(yv) and r["variant"] != "scale":
            a, c = np.load(yv).astype(np.float64), np.load(yb).astype(np.float64)
            r["bit_identical_to_baseline"] = bool(np.array_equal(a, c))
            r["rel_l2_vs_baseline"] = float(np.linalg.norm(a - c) / np.linalg.norm(c))
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    rows.sort(key=lambda r: (r["tag"], r["batch"], r["mean_ms"]))
    with open(os.path.join(PILOT, "results", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(PILOT, "results", "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)
    for r in rows:
        print(f"{r['tag'] or 'main':<8} b{r['batch']:>2} {r['variant']:<24} {r['units']:<11} {r['mean_ms']:8.1f} +- {r['std_ms']:5.1f} ms"
              f"  {r.get('change_vs_baseline_pct', 0):+6.1f}%  relL2 {r.get('rel_l2_vs_fp32', float('nan')):.5f}"
              f"  NE/GPU/CPU {r.get('ops_NE', '-')}/{r.get('ops_GPU', '-')}/{r.get('ops_CPU', '-')}"
              f"  sw {r.get('device_switches', '-')}")


if __name__ == "__main__":
    main()
