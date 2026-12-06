"""Fixed cost per call: line fits of time per call against tiles per call, in both tests.

The intercept of each fit is the fixed part of one call and the slope is the part per tile. Medians of the passes in
each run file, as in summarize.py.
  GPU call (app paths surface and copy16): GPU encode + GPU wait per command buffer
  whole call (Core ML references full and cmsplit): wall time per Core ML call
Tests: one call at a time (results/handoff, one call per pass, x = tiles per call) and the stream of 68 tiles run one
stage after the other (results/pipeline, schedule seq, each round apart, x = 68 / number of calls).

Usage: python3 code/fit_call_cost.py   (writes results/call_cost_fits.json)
"""
import glob
import json
import os
import statistics as st

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(PILOT, "results")


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return {"fixed_ms_per_call": round(my - slope * mx, 4), "ms_per_tile": round(slope, 4),
            "points": [[round(x, 4), round(y, 4)] for x, y in zip(xs, ys)]}


def per_call(d, what):
    it = d["iterations"]
    med = {k: st.median(x[k] for x in it) for k in ("wall_ms", "encode_ms", "gpu_wait_ms")}
    calls = -(-d["tiles"] // d["chunk"])
    y = (med["encode_ms"] + med["gpu_wait_ms"]) if what == "gpu" else med["wall_ms"]
    return d["tiles"] / calls, y / calls


def main():
    out = {"what": __doc__.split("\n\n")[0], "one_call_test": {}, "stream_test_one_stage_after_the_other": {}}
    for mode, what in [("surface", "gpu"), ("copy16", "gpu"), ("full", "call"), ("cmsplit", "call")]:
        pts = sorted(per_call(json.load(open(f)), what) for f in glob.glob(os.path.join(R, "handoff", f"{mode}__b*.json")))
        out["one_call_test"][f"{mode}_{what}"] = fit([p[0] for p in pts], [p[1] for p in pts])
        for rnd in ("r1", "r2"):
            files = glob.glob(os.path.join(R, "pipeline", f"{rnd}__{mode}__seq__c*.json"))
            pts = sorted(per_call(json.load(open(f)), what) for f in files)
            out["stream_test_one_stage_after_the_other"][f"{mode}_{what}_{rnd}"] = fit([p[0] for p in pts],
                                                                                        [p[1] for p in pts])
    path = os.path.join(R, "call_cost_fits.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    for test in ("one_call_test", "stream_test_one_stage_after_the_other"):
        for k, v in out[test].items():
            print(f"{test:40s} {k:22s} fixed {v['fixed_ms_per_call']:7.3f} ms per call, {v['ms_per_tile']:.3f} ms per tile")


if __name__ == "__main__":
    main()
