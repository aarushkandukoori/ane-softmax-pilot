"""The note's figure, from results/summary.json only.

(a) Hand-off test: time per tile for one call of b tiles (Neural Engine stage, hand-off, GPU stage), for each way of
    handing the scores over, with Core ML's own split and the Neural-Engine-only block for reference.
    Points are medians of 30 passes, bars the interquartile range.
(b) Pipeline test: time per image (17 tiles) for a stream of 4 images in chunks of c tiles, one stage after the other
    or double-buffered. Points are the mean of two rounds (each the median of 15 passes), bars span the two rounds.
Colors follow the entity in both panels: four hues that pass the color-vision-deficiency and normal-vision checks on
every pair (validated), the two references in black and gray; markers and line styles carry identity too.

Usage: python make_figure.py   (writes figures/fig_handoff.pdf and .png)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
C = {"surface": "#257de0", "copy16": "#f2a600", "copy32": "#ee7fac", "plain": "#008a17", "full": INK,
     "cmsplit": MUTED}
NAMES = {"surface": "Zero copy (IOSurface backing)", "copy32": "App copy, fp32 outputs",
         "copy16": "App copy, fp16 outputs", "plain": "Core ML writes into a Metal buffer",
         "cmsplit": "Core ML's split, one model", "full": "Engine only, one model"}
MARK = {"surface": "o", "copy32": "s", "copy16": "^", "plain": "D", "cmsplit": "v", "full": "P"}
LS = {"full": (0, (5, 2)), "cmsplit": (0, (5, 1.5, 1, 1.5))}
XS = [1, 2, 4, 8, 17]


def main():
    runs = json.load(open(os.path.join(PILOT, "results", "summary.json")))["runs"]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "font.family": "DejaVu Sans"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 2.75))

    # (a) one call of b tiles, back to back
    for m in ["copy32", "copy16", "plain", "surface", "full", "cmsplit"]:
        pts = sorted((r["chunk"], r["wall_ms_per_tile"], r["wall_q1_ms"] / r["tiles"], r["wall_q3_ms"] / r["tiles"])
                     for r in runs if r["kind"] == "handoff" and r["mode"] == m)
        if not pts:
            continue
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        lo = [p[1] - p[2] for p in pts]
        hi = [p[3] - p[1] for p in pts]
        a.errorbar(x, y, yerr=[lo, hi], color=C[m], marker=MARK[m], ms=4.5, lw=1.4, ls=LS.get(m, "-"), capsize=2,
                   elinewidth=0.8, zorder=4 if m == "surface" else 3)
    a.set_xscale("log", base=2)
    a.set_xticks(XS)
    a.set_xticklabels([str(v) for v in XS])
    a.set_xlabel("Tiles per call (17 tiles = one image)")
    a.set_ylabel("Time per tile (ms)")
    a.set_title("(a) Hand-off test: one call at a time", fontsize=8.5, color=INK, loc="left")
    a.set_ylim(0, 8)

    # (b) stream of 4 images, chunks of c tiles
    series = [("copy16", "seq"), ("copy16", "pipe"), ("surface", "seq"), ("surface", "pipe"), ("full", "seq"),
              ("cmsplit", "seq")]
    for m, s in series:
        by = {}
        for r in runs:
            if r["kind"] == "pipeline" and r["mode"] == m and r["schedule"] == s:
                by.setdefault(r["chunk"], []).append(r["per_image_ms"])
        if not by:
            continue
        x = sorted(by)
        y = [sum(by[v]) / len(by[v]) for v in x]
        lo = [y[i] - min(by[v]) for i, v in enumerate(x)]
        hi = [max(by[v]) - y[i] for i, v in enumerate(x)]
        if m in LS:
            ls, filled = LS[m], True
        else:
            ls, filled = ("-", True) if s == "pipe" else (":", False)
        b.errorbar(x, y, yerr=[lo, hi], color=C[m], marker=MARK[m], ms=4.5, lw=1.5 if s == "pipe" else 1.2, ls=ls,
                   capsize=2, elinewidth=0.8, mfc=C[m] if filled else "white", mew=1.1,
                   zorder=4 if (m, s) == ("surface", "pipe") else 3)
    b.set_xscale("log", base=2)
    b.set_xticks(XS)
    b.set_xticklabels([str(v) for v in XS])
    b.set_xlabel("Tiles per chunk (stream of 4 images)")
    b.set_ylabel("Time per image (ms)")
    b.set_title("(b) Pipeline test: Neural Engine, then GPU", fontsize=8.5, color=INK, loc="left")
    b.set_ylim(0, 120)

    for ax in (a, b):
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    # one legend for both panels: color and marker = how the data reaches the GPU (same in both panels);
    # in (b), a solid line with filled markers = pipelined, a dotted line with hollow markers = one stage after the other
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C[m], marker=MARK[m], ms=4.5, lw=1.4, ls=LS.get(m, "-"), label=NAMES[m])
         for m in ["surface", "copy16", "copy32", "plain", "full", "cmsplit"]]
    h += [Line2D([], [], color=MUTED, marker="o", ms=4.5, lw=1.5, ls="-", label="(b) pipelined"),
          Line2D([], [], color=MUTED, marker="o", ms=4.5, lw=1.2, ls=":", mfc="white", mew=1.1,
                 label="(b) one stage after the other")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=6.6, frameon=False, handlelength=2.6,
               columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.92, bottom=0.30, wspace=0.22)
    out = os.path.join(PILOT, "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_handoff.pdf"))
    fig.savefig(os.path.join(out, "fig_handoff.png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
