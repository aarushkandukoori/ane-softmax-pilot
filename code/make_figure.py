"""The note's figure: encoder time for each way of computing softmax, for one full SmolVLM2 image (17 tiles of
512x512 sent as one batch call) and for one tile. Reads results/summary.json (from summarize.py).

Writes figures/fig_softmax_options.pdf and .png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Okabe-Ito colorblind-safe colors, one per place softmax runs
C = {"NE": "#0072B2", "CPU": "#E69F00", "GPU": "#009E73", "none": "#BBBBBB"}

# (variant, units, label, where softmax runs) in plot order, top to bottom
CONFIGS = [
    ("softmax", "CPU_AND_NE", "Core ML softmax op (baseline)", "NE"),
    ("exp2", "CPU_AND_NE", "Softmax written out with exp2", "NE"),
    ("lut", "CPU_AND_NE", "Explicit lookup table (gather)", "NE"),
    ("softmax-fp32softmax", "CPU_AND_NE", "Softmax moved to the CPU", "CPU"),
    ("softmax-fp32softmax", "ALL", "Softmax moved to the GPU", "GPU"),
    ("softmax-fp32attention", "ALL", "Attention core moved to the GPU", "GPU"),
    ("softmax", "CPU_AND_GPU", "Whole encoder on the GPU", "GPU"),
    ("scale", "CPU_AND_NE", "No softmax (ablation, not a model)", "none"),
]
NOTES = {("lut", "CPU_AND_NE", 17): "Core ML timed out"}


def panel(ax, by, batch, clip, title):
    ys = list(range(len(CONFIGS)))[::-1]
    base = by[("softmax", "CPU_AND_NE", batch)]["mean_ms"]
    for y, (v, u, lab, where) in zip(ys, CONFIGS):
        r = by.get((v, u, batch))
        if r is None:
            ax.text(clip * 0.02, y, NOTES.get((v, u, batch), "not run"), va="center", fontsize=7, style="italic")
            continue
        val, sd = r["mean_ms"], r["std_ms"]
        shown = min(val, clip)
        ax.barh(y, shown, color=C[where], height=0.62, hatch="//" if where == "none" else None,
                edgecolor="black" if where == "none" else C[where], linewidth=0.4)
        if val <= clip:
            ax.errorbar(val, y, xerr=sd, color="black", elinewidth=0.6, capsize=1.5)
            ax.text(min(val + sd, clip) + clip * 0.015, y, f"{val:.0f}", va="center", fontsize=7)
        else:   # clipped bar: break marks and the real value
            ax.text(clip * 0.985, y, "//", va="center", ha="right", fontsize=8, color="white", weight="bold")
            ax.text(clip * 1.015, y, f"{val:.0f}", va="center", fontsize=7, weight="bold")
    ax.axvline(base, color="black", lw=0.7, ls="--")
    ax.set_xlim(0, clip * 1.22)
    ax.set_yticks(ys)
    ax.set_title(title, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return ys


def main():
    rows = json.load(open(os.path.join(PILOT, "results", "summary.json")))
    by = {(r["variant"], r["units"], r["batch"]): r for r in rows if r.get("tag", "") == ""}   # main protocol only
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    ys = panel(a1, by, 17, 1300, "One image: 17 tiles in one batch call")
    panel(a2, by, 1, 250, "One tile")
    a1.set_yticklabels([lab for _, _, lab, _ in CONFIGS])
    a1.set_xlabel("Encoder time (ms)")
    a2.set_xlabel("Encoder time (ms)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in ("NE", "CPU", "GPU")]
    fig.legend(handles, ["softmax on the Neural Engine", "softmax on the CPU", "softmax on the GPU"],
               loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.6, 0.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1))
    os.makedirs(os.path.join(PILOT, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PILOT, "figures", f"fig_softmax_options.{ext}"), dpi=200)
    print("written", len(ys), "rows")


if __name__ == "__main__":
    main()
