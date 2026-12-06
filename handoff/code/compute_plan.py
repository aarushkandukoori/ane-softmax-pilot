"""Core ML compute plan: for every operation of an exported encoder, the device Core ML picks for it (CPU, GPU or
Neural Engine), the devices that could run it, and Core ML's ESTIMATED cost share. Costs are Core ML's own
estimates, never measurements. Core ML has no public way to pick the device of a single op, so this read-out is
how a developer learns where each op went.

Usage: python compute_plan.py <model name> [<model name> ...] --units CPU_AND_NE ALL
Writes results/compute_plan/<model>__<units>.csv (one row per op) and results/compute_plan/<model>__<units>.json
"""
import argparse
import csv
import json
import os
import resource
import shutil
import tempfile
from collections import defaultdict

import coremltools as ct
from coremltools.models.compute_device import (MLComputeDevice, MLCPUComputeDevice, MLGPUComputeDevice,
                                               MLNeuralEngineComputeDevice)
from coremltools.models.compute_plan import MLComputePlan

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.environ.get("PILOT_SCRATCH", tempfile.gettempdir())


def dev_name(d):
    if d is None:
        return "none"
    if isinstance(d, MLNeuralEngineComputeDevice):
        return "NE"
    if isinstance(d, MLGPUComputeDevice):
        return "GPU"
    if isinstance(d, MLCPUComputeDevice):
        return "CPU"
    return type(d).__name__


def plan_rows(compiled, units):
    plan = MLComputePlan.load_from_path(compiled, compute_units=getattr(ct.ComputeUnit, units))
    ops = plan.model_structure.program.functions["main"].block.operations
    rows = []
    for i, op in enumerate(ops):
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        rows.append({
            "idx": i,
            "op_type": op.operator_name,
            "output": op.outputs[0].name if op.outputs else "",
            "preferred": dev_name(usage.preferred_compute_device) if usage else "none",
            "supported": "|".join(sorted(dev_name(d) for d in usage.supported_compute_devices)) if usage else "",
            "est_cost_weight": (cost.weight if cost is not None else ""),
        })
    return rows


def summarize(rows):
    real = [r for r in rows if r["op_type"] != "const"]
    by_dev = defaultdict(int)
    by_type_dev = defaultdict(lambda: defaultdict(int))
    supported_by_type = defaultdict(set)
    cost_by_dev = defaultdict(float)
    cost_by_type = defaultdict(float)
    for r in real:
        by_dev[r["preferred"]] += 1
        by_type_dev[r["op_type"]][r["preferred"]] += 1
        supported_by_type[r["op_type"]].add(r["supported"])
        if r["est_cost_weight"] != "":
            cost_by_dev[r["preferred"]] += float(r["est_cost_weight"])
            cost_by_type[r["op_type"]] += float(r["est_cost_weight"])
    # device switches along the program order (a rough count of hand-offs between compute units)
    devs = [r["preferred"] for r in real if r["preferred"] != "none"]
    switches = sum(1 for a, b in zip(devs, devs[1:]) if a != b)
    total = sum(cost_by_type.values())
    return {
        "n_ops_non_const": len(real),
        "ops_by_preferred_device": dict(by_dev),
        "ops_by_type_and_device": {k: dict(v) for k, v in sorted(by_type_dev.items())},
        "supported_devices_by_type": {k: sorted(v) for k, v in sorted(supported_by_type.items())},
        "device_switches_in_program_order": switches,
        "est_cost_share_by_device": {k: v / total for k, v in cost_by_dev.items()} if total else {},
        "est_cost_share_by_type": {k: v / total for k, v in sorted(cost_by_type.items(), key=lambda kv: -kv[1])}
        if total else {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--units", nargs="+", default=["CPU_AND_NE", "ALL"])
    a = ap.parse_args()
    out_dir = os.path.join(PILOT, "results", "compute_plan")
    os.makedirs(out_dir, exist_ok=True)
    devices = [{"type": dev_name(d), **({"total_core_count": d.total_core_count}
                                        if isinstance(d, MLNeuralEngineComputeDevice) else {})}
               for d in MLComputeDevice.get_all_compute_devices()]
    tmp = tempfile.mkdtemp(prefix="pilot_cplan_", dir=SCRATCH)
    try:
        for name in a.models:
            pkg = os.path.join(PILOT, "models", name + ".mlpackage")
            compiled = ct.models.utils.compile_model(pkg, os.path.join(tmp, name + ".mlmodelc"))
            for units in a.units:
                rows = plan_rows(compiled, units)
                with open(os.path.join(out_dir, f"{name}__{units}.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
                s = summarize(rows)
                s.update({"model": name, "units": units, "coremltools": ct.__version__, "compute_devices": devices,
                          "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)})
                with open(os.path.join(out_dir, f"{name}__{units}.json"), "w") as f:
                    json.dump(s, f, indent=2)
                interesting = {k: v for k, v in s["ops_by_type_and_device"].items()
                               if k in ("softmax", "linear", "layer_norm", "transpose", "matmul", "cast",
                                        "reduce_max", "reduce_sum", "real_div", "sub", "mul")}
                print(name, units, s["ops_by_preferred_device"], "switches", s["device_switches_in_program_order"],
                      interesting, flush=True)
            shutil.rmtree(compiled)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
