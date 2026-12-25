"""Draw docs/noise-wer.svg from the noise_eval reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SNRS = ["clean", "20", "10", "5"]
SERIES = {
    "off": ("No preprocessing", "#257de0"),
    "normalize": ("High-pass + loudness", "#f47230"),
    "denoise": ("+ denoising", "#00b894"),
}


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "path"})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True, facecolor="white")
    for ax, (noise, title) in zip(
        axes, {"babble": "Background voices", "fan": "Fan noise"}.items(), strict=True
    ):
        report = json.loads((ROOT / f"eval/reports/noise-en-{noise}.json").read_text("utf-8"))
        for i, (mode, (label, color)) in enumerate(SERIES.items()):
            rows = {r["snr_db"]: r for r in report["results"] if r["preprocess"] == mode}
            values = [rows[s]["wer"] * 100 for s in SNRS]
            xs = [x + (i - 1) * 0.07 for x in range(4)]  # keep the intervals apart
            low = [v - rows[s]["wer_ci95"][0] * 100 for v, s in zip(values, SNRS, strict=True)]
            high = [rows[s]["wer_ci95"][1] * 100 - v for v, s in zip(values, SNRS, strict=True)]
            ax.errorbar(xs, values, yerr=[low, high], fmt="none", ecolor=color, elinewidth=1)
            ax.plot(
                xs, values, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label
            )
        ax.set_title(title, loc="left", color="#191919", fontsize=11)
        ax.set_xticks(range(4), ["Clean", "20 dB", "10 dB", "5 dB"])
        ax.set_ylim(0, 30)
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, colors="#666666")
    axes[0].set_ylabel("Word error rate", color="#666666")
    fig.supxlabel("Signal-to-noise ratio (noisier to the right)", color="#666666", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False, labelcolor="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs/noise-wer.svg")
    fig.savefig(ROOT / "data/eval/noise-wer.png", dpi=110)


if __name__ == "__main__":
    main()
