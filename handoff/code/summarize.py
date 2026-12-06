"""Summarize the hand-off and pipeline runs into results/summary.json and results/summary.csv.

For every run file: medians over the measured passes (wall, Neural Engine predict time, CPU time inside predict, app
copy, GPU encode, GPU wait, GPU time reported by Metal), the interquartile range of the wall time, per-tile values,
the output check and the memory footprint. Then the derived numbers the note uses.

Usage: python summarize.py   (reads results/{handoff,pipeline,gaps,control}/*.json only)
"""
import csv
import glob
import json
import os
import statistics as st

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(PILOT, "results")
KEYS = ["wall_ms", "ane_ms", "ane_cpu_ms", "copy_ms", "encode_ms", "gpu_wait_ms", "gpu_exec_ms", "cpu_ms"]
MIB = 1024 * 1024
S_BYTES = 12 * 1024 * 1024 * 2      # scores, fp16, per tile
V_BYTES = 12 * 1024 * 64 * 2        # values, fp16, per tile


def q(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def load(kind):
    rows = []
    for f in sorted(glob.glob(os.path.join(R, kind, "*.json"))):
        d = json.load(open(f))
        it = d["iterations"]
        r = {"file": os.path.relpath(f, PILOT), "kind": kind, "mode": d["mode"], "schedule": d["schedule"],
             "chunk": d["chunk"], "tiles": d["tiles"], "gap_s": d["gap_s"], "iters": d["iters"],
             "round": os.path.basename(f).split("__")[0] if kind in ("pipeline", "control") else "",
             "worst_cosine": d["check"]["worst_cosine"], "worst_rel_l2": d["check"]["worst_rel_l2"],
             "tiles_checked": d["check"]["tiles_checked"], "all_finite": d["check"]["all_finite"],
             "footprint_max_mib": d["footprint_max_mib"], "model": d.get("model"), "units": d.get("compute_units")}
        for k in KEYS:
            vals = [x[k] for x in it]
            r[k] = st.median(vals)
            r[k + "_per_tile"] = r[k] / d["tiles"]
        walls = [x["wall_ms"] for x in it]
        r["wall_q1_ms"], r["wall_q3_ms"] = q(walls, 0.25), q(walls, 0.75)
        r["wall_min_ms"], r["wall_max_ms"] = min(walls), max(walls)
        r["gpu_calls"] = it[0].get("gpu_calls", 0)
        r["per_image_ms"] = r["wall_ms"] / d["tiles"] * 17
        r["backing_check"] = d.get("backing_check")
        r["default_output"] = d.get("default_output")
        r["seed_check"] = d.get("seed_check")
        rows.append(r)
    return rows


def cpu_s(t):
    """ps -o time value ([[h:]m:]s.ss) to seconds."""
    parts = [float(x) for x in t.split(":")]
    sec = 0.0
    for x in parts:
        sec = sec * 60 + x
    return sec


def pick(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return out


def main():
    ha, pl, gp, ct = load("handoff"), load("pipeline"), load("gaps"), load("control")
    derived = {}

    # --- Experiment A: per tile, per batch
    for b in sorted({r["chunk"] for r in ha}):
        d = {}
        for m in ["surface", "plain", "copy16", "copy32", "full", "cmsplit", "stageA"]:
            x = pick(ha, mode=m, chunk=b)
            if x:
                d[m] = {k: round(x[0][k + "_per_tile"], 4) for k in KEYS}
                d[m]["wall_q1_per_tile"] = round(x[0]["wall_q1_ms"] / b, 4)
                d[m]["wall_q3_per_tile"] = round(x[0]["wall_q3_ms"] / b, 4)
        if "surface" in d and "plain" in d:
            d["plain_minus_surface_predict_ms_per_tile"] = round(d["plain"]["ane_ms"] - d["surface"]["ane_ms"], 4)
            d["plain_minus_surface_predict_cpu_ms_per_tile"] = round(d["plain"]["ane_cpu_ms"] - d["surface"]["ane_cpu_ms"], 4)
        if "copy16" in d:
            d["app_copy16_ms_per_tile"] = d["copy16"]["copy_ms"]
            d["app_copy16_gb_per_s"] = round((S_BYTES + V_BYTES) / (d["copy16"]["copy_ms"] / 1000) / 1e9, 2) if d["copy16"]["copy_ms"] > 0 else None
        for m in ["copy32", "copy16", "plain"]:
            if m in d and "surface" in d:
                d[f"surface_saves_vs_{m}_pct"] = round(100 * (1 - d["surface"]["wall_ms"] / d[m]["wall_ms"]), 2)
        derived[f"A_b{b}"] = d

    # fixed cost of one GPU round trip: GPU wait per call vs tiles per call (surface, back to back)
    xs = [r["chunk"] for r in pick(ha, mode="surface")]
    ys = [r["encode_ms"] + r["gpu_wait_ms"] for r in pick(ha, mode="surface")]
    gs = [r["gpu_exec_ms"] for r in pick(ha, mode="surface")]
    if len(xs) >= 2:
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        derived["A_gpu_call_fit"] = {"intercept_ms": round(my - slope * mx, 4), "ms_per_tile": round(slope, 4),
                                     "points": [[x, round(y, 4), round(g, 4)] for x, y, g in zip(xs, ys, gs)],
                                     "what": "encode + wait for one GPU command buffer (wall) vs tiles in it, surface"}

    # --- Experiment B: stream of 68 tiles (4 images)
    for c in sorted({r["chunk"] for r in pl}):
        d = {}
        for m, s in [("surface", "seq"), ("surface", "pipe"), ("copy16", "seq"), ("copy16", "pipe"),
                     ("full", "seq"), ("cmsplit", "seq")]:
            x = pick(pl, mode=m, schedule=s, chunk=c)
            if x:
                per_img = [r["per_image_ms"] for r in x]
                d[f"{m}_{s}"] = {"per_image_ms_rounds": [round(v, 3) for v in per_img],
                                 "per_image_ms": round(st.mean(per_img), 3),
                                 "ane_ms_per_tile": round(st.mean(r["ane_ms_per_tile"] for r in x), 4),
                                 "gpu_exec_ms_per_tile": round(st.mean(r["gpu_exec_ms_per_tile"] for r in x), 4),
                                 "gpu_wait_ms_per_tile": round(st.mean(r["gpu_wait_ms_per_tile"] for r in x), 4)}
        for m in ["surface", "copy16"]:
            if f"{m}_seq" in d and f"{m}_pipe" in d:
                d[f"{m}_pipe_vs_seq_pct"] = round(100 * (1 - d[f"{m}_pipe"]["per_image_ms"] / d[f"{m}_seq"]["per_image_ms"]), 2)
        derived[f"B_c{c}"] = d

    # what changes when the two units overlap: Neural Engine predict time and the app's copy, per tile, over all
    # chunk sizes and both rounds (one value per run file = the median of its passes)
    ov = {}
    for m in ["surface", "copy16"]:
        for s_ in ["seq", "pipe"]:
            x = pick(pl, mode=m, schedule=s_)
            if x:
                pr = [r["ane_ms_per_tile"] for r in x]
                cp = [r["copy_ms_per_tile"] for r in x]
                ov[f"{m}_{s_}"] = {"predict_ms_per_tile_mean": round(st.mean(pr), 4),
                                   "predict_ms_per_tile_range": [round(min(pr), 4), round(max(pr), 4)],
                                   "copy_ms_per_tile_mean": round(st.mean(cp), 4),
                                   "copy_ms_per_tile_range": [round(min(cp), 4), round(max(cp), 4)], "runs": len(x)}
    if ov:
        ov["what"] = "per run file: median over its passes, per tile; then mean and range over the 10 runs (5 chunk sizes x 2 rounds)"
        derived["B_overlap"] = ov
    best = {}
    for m, s_ in [("surface", "pipe"), ("surface", "seq"), ("full", "seq"), ("cmsplit", "seq"), ("copy16", "seq"),
                  ("copy16", "pipe")]:
        vals = [(c, derived[f"B_c{c}"][f"{m}_{s_}"]["per_image_ms"]) for c in sorted({r["chunk"] for r in pl})
                if f"{m}_{s_}" in derived.get(f"B_c{c}", {})]
        if vals:
            best[f"{m}_{s_}"] = {"min_per_image_ms": min(v for _, v in vals), "max_per_image_ms": max(v for _, v in vals),
                                 "by_chunk": dict((str(c), v) for c, v in vals)}
    if best:
        derived["B_range_over_chunks"] = best

    # --- gaps (2 s idle between passes)
    for b in sorted({r["chunk"] for r in gp}):
        derived[f"G_b{b}"] = {r["mode"]: {"wall_ms_per_tile": round(r["wall_ms_per_tile"], 4),
                                          "ane_ms_per_tile": round(r["ane_ms_per_tile"], 4),
                                          "gpu_wait_ms_per_tile": round(r["gpu_wait_ms_per_tile"], 4)}
                              for r in pick(gp, chunk=b)}

    # --- control: Neural Engine stage only, one predict per tile, 17 tiles per pass (two rounds)
    if ct:
        d = {}
        for m in ["stageA", "noS", "surfaceA", "plainA"]:
            x = pick(ct, mode=m)
            if x:
                d[m] = {"predict_ms_per_tile_rounds": [round(r["ane_ms_per_tile"], 4) for r in x],
                        "predict_ms_per_tile": round(st.mean(r["ane_ms_per_tile"] for r in x), 4),
                        "predict_cpu_ms_per_tile_rounds": [round(r["ane_cpu_ms_per_tile"], 4) for r in x],
                        "predict_cpu_ms_per_tile": round(st.mean(r["ane_cpu_ms_per_tile"] for r in x), 4),
                        "wall_ms_per_tile": round(st.mean(r["wall_ms_per_tile"] for r in x), 4),
                        "footprint_max_mib": max(r["footprint_max_mib"] for r in x)}
        def diff(a, b, k):
            return round(d[a][k] - d[b][k], 4) if a in d and b in d else None
        d["default_with_S_minus_without_S_predict_ms"] = diff("stageA", "noS", "predict_ms_per_tile")
        d["default_with_S_minus_without_S_cpu_ms"] = diff("stageA", "noS", "predict_cpu_ms_per_tile")
        d["plain_minus_surface_predict_ms"] = diff("plainA", "surfaceA", "predict_ms_per_tile")
        d["plain_minus_surface_cpu_ms"] = diff("plainA", "surfaceA", "predict_cpu_ms_per_tile")
        d["surface_minus_default_predict_ms"] = diff("surfaceA", "stageA", "predict_ms_per_tile")
        d["surface_minus_noS_predict_ms"] = diff("surfaceA", "noS", "predict_ms_per_tile")
        aned = []
        f = os.path.join(R, "control", "aned_cpu.jsonl")
        if os.path.exists(f):
            for line in open(f):
                if line.strip():
                    a = json.loads(line)
                    try:
                        dt = cpu_s(a["aned_cpu_after"]) - cpu_s(a["aned_cpu_before"])
                    except ValueError:
                        dt = None
                    aned.append({"round": a["round"], "mode": a["mode"], "aned_cpu_s": dt, "predicts": a["predicts"],
                                 "aned_cpu_ms_per_predict": round(1000 * dt / a["predicts"], 4) if dt is not None else None})
        d["aned_cpu"] = aned
        d["what"] = ("Neural Engine stage only (blk_stageA or blk_stageA_noS, CPU_AND_NE), one predict per tile, 17 tiles "
                     "per pass, 5 warm-up and 30 measured passes, back to back, two rounds; medians per round, then the "
                     "mean of the two rounds. aned = CPU time of the system Neural Engine daemon over the whole run "
                     "(ps, 10 ms resolution), divided by all predicts of the run (warm-up included)")
        derived["control"] = d

    all_rows = ha + pl + gp + ct
    with open(os.path.join(R, "summary.json"), "w") as f:
        json.dump({"runs": all_rows, "derived": derived}, f, indent=2)
    cols = ["kind", "round", "mode", "schedule", "chunk", "tiles", "gap_s", "iters"] + \
           [k for k in KEYS] + [k + "_per_tile" for k in KEYS] + \
           ["wall_q1_ms", "wall_q3_ms", "per_image_ms", "gpu_calls", "worst_cosine", "worst_rel_l2", "tiles_checked",
            "footprint_max_mib", "model", "units", "file"]
    with open(os.path.join(R, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(derived, indent=1))


if __name__ == "__main__":
    main()
