"""Time one Core ML encoder variant under one compute-unit setting, following the Section 3.3 protocol of the
edge-NPU measurement study (Yang et al.): one model per process, load time excluded, 3 warm-up runs, then 10
measured runs, 2 s between runs; every run is saved, the mean is reported.

  --batch 1  : one 512x512 tile per call.
  --batch 17 : one full SmolVLM2 image (the processor turns any square input from 224 to 1008 px into 17 tiles of
               512x512), sent as one Core ML batch prediction of 17 inputs.

Also checks the output against the fp32 PyTorch reference (models/ref_512.npz) and saves it for comparisons.
Writes results/runs[_<tag>]/<model>__<units>__b<batch>.json and results/outputs/<model>__<units>.npy

Usage: python bench_one.py --model smolvlm2_vision_512_exp2 --units CPU_AND_NE --batch 17
"""
import argparse
import json
import os
import sys
import threading
import time

import coremltools as ct
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memutil  # noqa: E402

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FootprintSampler:
    """Samples this process's phys_footprint every 10 ms in a thread (max during the measured runs)."""

    def __init__(self):
        self.max_mb = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.max_mb = max(self.max_mb, memutil.rusage()["phys_footprint_mb"])
            time.sleep(0.01)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def agreement(y, y_ref):
    y, r = y.astype(np.float64).ravel(), y_ref.astype(np.float64).ravel()
    return {"cosine": float(np.dot(y, r) / (np.linalg.norm(y) * np.linalg.norm(r))),
            "max_abs_diff": float(np.abs(y - r).max()),
            "rel_l2": float(np.linalg.norm(y - r) / np.linalg.norm(r)),
            "max_abs_ref": float(np.abs(r).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--units", required=True, choices=["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--gap", type=float, default=2.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    ref = np.load(os.path.join(PILOT, "models", "ref_512.npz"))
    x, y_ref = ref["x"].astype(np.float32), ref["y"].astype(np.float32)
    rec = {"model": a.model, "units": a.units, "batch": a.batch, "warmup": a.warmup, "runs": a.runs,
           "gap_s": a.gap, "coremltools": ct.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "loadavg_start": os.getloadavg(), "mem_before_load": memutil.rusage()}

    t0 = time.perf_counter()
    m = ct.models.MLModel(os.path.join(PILOT, "models", a.model + ".mlpackage"),
                          compute_units=getattr(ct.ComputeUnit, a.units))
    rec["load_s"] = time.perf_counter() - t0          # excluded from latency (the study excludes model loading)

    feed = {"pixel_values": x}
    data = feed if a.batch == 1 else [feed] * a.batch

    def once():
        t = time.perf_counter()
        out = m.predict(data)
        return time.perf_counter() - t, out

    warm = []
    for i in range(a.warmup):
        if i and a.gap > 0:
            time.sleep(a.gap)
        dt, out = once()
        warm.append(dt)
    rec["warmup_s"] = warm

    meas = []
    with FootprintSampler() as fs:
        for i in range(a.runs):
            if a.gap > 0:
                time.sleep(a.gap)                      # 2 s between runs (Section 3.3)
            dt, out = once()
            meas.append(dt)
    rec["measured_s"] = meas
    rec["mean_s"] = float(np.mean(meas))
    rec["std_s"] = float(np.std(meas, ddof=1))
    rec["median_s"] = float(np.median(meas))
    rec["min_s"] = float(np.min(meas))
    rec["max_s"] = float(np.max(meas))
    rec["max_footprint_during_runs_mb"] = fs.max_mb
    rec["peak_footprint_process_mb"] = memutil.rusage()["lifetime_max_phys_footprint_mb"]

    outs = out if isinstance(out, list) else [out]
    ys = [np.asarray(o["image_features"], dtype=np.float32).reshape(y_ref.shape) for o in outs]
    y = ys[0]
    rec["output_finite"] = bool(all(np.isfinite(v).all() for v in ys))
    rec["batch_items_identical"] = bool(all(np.array_equal(v, y) for v in ys))
    if "_scale" in a.model:
        rec["vs_torch_fp32"] = "ablation copy: outputs are meaningless by design"
    else:
        rec["vs_torch_fp32"] = agreement(y, y_ref)
    os.makedirs(os.path.join(PILOT, "results", "outputs"), exist_ok=True)
    np.save(os.path.join(PILOT, "results", "outputs", f"{a.model}__{a.units}__b{a.batch}.npy"), y)
    rec["loadavg_end"] = os.getloadavg()
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["tag"] = a.tag
    run_dir = os.path.join(PILOT, "results", "runs" + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, f"{a.model}__{a.units}__b{a.batch}.json"), "w") as f:
        json.dump(rec, f, indent=2)
    cos = rec["vs_torch_fp32"]["cosine"] if isinstance(rec["vs_torch_fp32"], dict) else "ablation"
    print(f"{a.model} {a.units} b{a.batch}: mean {rec['mean_s']*1000:.1f} ms  std {rec['std_s']*1000:.1f} ms  "
          f"load {rec['load_s']:.1f} s  cos {cos}  footprint max {fs.max_mb:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
