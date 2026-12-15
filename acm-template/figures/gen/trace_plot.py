"""Plot the first four bootstrap gathers using the local timeline export."""

import json
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLORS = {
    "GPU kernels": "#2b5590",
    "Staging": "#dce1e6",
    "Startup": "#e15a4f",
    "Transfer": "#2a9d8f",
}
INK = "#192834"
HERE = Path(__file__).resolve().parents[1]
OUT = (
    Path(os.environ.get("PLOT_CHECK_DIR", HERE.parent / "tmpf/plot-checks"))
    / "paper_trace.pdf"
)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    traces = json.loads(
        (
            Path(os.environ.get("PLOT_INPUT_DIR", HERE / "data"))
            / "bootstrap_timeline.json"
        ).read_text()
    )
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.4,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, ax = plt.subplots(figsize=(3.30, 1.36))
    fig.subplots_adjust(left=0.167, right=0.982, top=0.78, bottom=0.295)
    for y, p in ((1, "simple"), (0, "expanded")):
        trace = traces[p]
        segments, labels, end = trace["segments"], trace["labels"], trace["end_us"]
        print(p, f"{end:.3f} us", labels)
        for start, width, key in segments:
            ax.barh(
                y,
                width,
                height=0.4,
                left=start,
                color=COLORS[key],
                edgecolor="black",
                linewidth=0.38,
                zorder=3,
            )
        for x, label in labels:
            ax.text(
                x,
                y + 0.265,
                label,
                ha="center",
                va="bottom",
                fontsize=7.1,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
            )
    ax.set(
        yticks=[1, 0],
        yticklabels=["Simple", "Expanded"],
        ylim=(-0.49, 1.7),
        xlim=(0, 260),
        xticks=range(0, 251, 50),
        xlabel="Time from bootstrap start (µs)",
    )
    ax.xaxis.labelpad = 2.2
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2.3, width=0.55, pad=2.2)
    ax.grid(axis="x", color="#ccd4db", linewidth=0.45, zorder=0)
    for key in ("top", "left", "right"):
        ax.spines[key].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["bottom"].set_color("black")
    fig.legend(
        handles=[
            Patch(facecolor=c, edgecolor="black", linewidth=0.38, label=k)
            for k, c in COLORS.items()
        ],
        loc="upper center",
        ncol=4,
        frameon=False,
        borderaxespad=0.15,
        columnspacing=1.06,
        handlelength=1.20,
        handletextpad=0.35,
    )
    fig.savefig(OUT, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
