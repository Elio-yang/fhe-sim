"""Replot validation, bootstrap phases and the switch service sweep."""

import csv
from pathlib import Path
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PLOT_CHECK_DIR", HERE.parent / "tmpf/plot-checks"))
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(os.environ.get("PLOT_INPUT_DIR", HERE / "data"))


def read(p):
    with (ROOT / (p + ".csv")).open() as f:
        return list(csv.DictReader(f))


blue, green, rust, gold, ink, gray = (
    "#2b5590",
    "#2a9d8f",
    "#e15a4f",
    "#dda63e",
    "#152330",
    "#647485",
)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "ytick.labelsize": 7.6,
        "xtick.labelsize": 7.6,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "axes.labelpad": 2,
        "axes.titlepad": 6,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "text.color": ink,
        "axes.labelcolor": ink,
        "grid.color": "#dce3ea",
        "grid.linewidth": 0.55,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.4,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    }
)


def save(fig, name):
    fig.savefig(
        OUT / ("paper_" + name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


rows = read("critical_path/comparisons")


def value(app, prof, key="saving_pct", variant="base", p=8, mapping="cerium"):
    return float(
        next(
            r[key]
            for r in rows
            if r["app"] == app
            and r["protocols"] == prof
            and r["P"] == str(p)
            and r["variant"] == variant
            and r["mapping"] == mapping
        )
    )


x = np.arange(4)
# Unfitted B200 transformer execution times.
v = read("c_validation/validation")
fig, axes = plt.subplots(1, 2, figsize=(3.58, 1.38), gridspec_kw={"wspace": 0.34})
for ax, k, label, ticks in zip(
    axes,
    ["llama_block", "bert"],
    ["Llama-3-8B", "BERT-Base"],
    [[0, 100, 200], [0, 10, 20, 30]],
):
    a = [r for r in v if r["app"] == k]
    ax.plot(
        x,
        [float(r["published_s"]) for r in a],
        ls="--",
        color="#b24729",
        marker="o",
        ms=3.8,
        mfc="white",
        lw=1,
        label="Cerium",
    )
    ax.plot(
        x,
        [float(r["model_s"]) for r in a],
        ls="-",
        color=blue,
        marker="s",
        ms=3.3,
        lw=1.1,
        label="SimFHE-Net",
    )
    ax.set(
        xticks=x,
        xticklabels=[1, 2, 4, 8],
        yticks=ticks,
        ylim=(0, max(float(r["published_s"]) for r in a) * 1.16),
        xlabel="GPUs",
    )
    ax.text(
        0.98, 0.92, label, transform=ax.transAxes, ha="right", va="top", fontsize=7.7
    )
axes[0].set_ylabel("Latency (s)")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.51, 0.86),
    handletextpad=0.45,
    handlelength=1.8,
)
save(fig, "validation")

# Kernel-level evidence on a common, single-column canvas.
phase = read("e2_bootstrap_traffic/phase_bytes")
fig, axs = plt.subplots(1, 2, figsize=(3.72, 1.48), gridspec_kw={"wspace": 0.43})
for j, ax in enumerate(axs):
    base = np.zeros(4)
    if j == 0:
        keys = ["allgather", "reducescatter", "allreduce", "pad"]
        labels = ["AG", "RS", "AR", "Pad"]
        cols = [blue, rust, green, "#ffffff"]

        def vals(key, keys=keys):
            return [
                sum(
                    float(r["padding_MiB"] if key == "pad" else r["real_MiB"])
                    for r in phase
                    if r["phase"] == ph and (key == "pad" or r["collective"] == key)
                )
                for ph in ("ModRaise", "CTS", "EvalMod", "STC")
            ]
    else:
        keys = ["gpu", "cp_startup_us", "cp_transfer_us", "cp_staging_us"]
        labels = ["GPU", "Start", "Data", "Copy"]
        cols = [blue, rust, green, gold]

        def vals(key, keys=keys):
            if key == "gpu":
                return [
                    (
                        value("bootstrap", "simple", "total_us", p=p)
                        - sum(value("bootstrap", "simple", k, p=p) for k in keys[1:])
                    )
                    / 1000
                    for p in (1, 2, 4, 8)
                ]
            return [value("bootstrap", "simple", key, p=p) / 1000 for p in (1, 2, 4, 8)]

    for k, c, l in zip(keys, cols, labels):
        d = vals(k)
        ax.bar(
            x,
            d,
            bottom=base,
            color=c,
            width=0.54,
            label=l,
            edgecolor="black",
            linewidth=0.43,
            hatch="////" if k == "pad" else None,
        )
        base += d
    ax.set(
        xticks=x,
        xticklabels=["MR", "CS", "EM", "SC"] if not j else [1, 2, 4, 8],
        yticks=[0, 100, 200, 300] if not j else [0, 5, 10, 15],
        ylim=(0, 325 if not j else 16),
        ylabel="Buffer (MiB)" if not j else "Critical path (ms)",
        xlabel="Phase" if not j else "B200 GPUs",
    )
    ax.tick_params(labelsize=7.1, pad=1.5)
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.51, 1),
        borderaxespad=0.15,
        handlelength=1.0,
        handletextpad=0.34,
        columnspacing=0.72,
        labelspacing=0.23,
        fontsize=7.2,
    )
save(fig, "phases")

bs = read("switch_budget/budgets")


def sel(k, pol="fallback", profile="expanded"):
    return [
        r
        for r in bs
        if r["knob"] == k and r["policy"] == pol and r["protocols"] == profile
    ]


fig, ax = plt.subplots(figsize=(3.08, 1.20))
grid = sel("grid")
data = np.array([float(r["saving_pct"]) for r in grid]).reshape(6, 6)
ax.imshow(
    data,
    aspect="auto",
    cmap=LinearSegmentedColormap.from_list("warm", [rust, "#fffaf3", "#d0e2ec", blue]),
    norm=TwoSlopeNorm(0, vmin=min(-1, data.min()), vmax=11),
)
for (j, i), z in np.ndenumerate(data):
    ax.text(
        i,
        j,
        f"{z:.1f}",
        ha="center",
        va="center",
        fontsize=7.7,
        color="white" if z > 8 else ink,
    )
ax.set(
    xticks=range(6),
    xticklabels=[16, 32, 64, 96, 128, 160],
    yticks=range(6),
    yticklabels=[3, 5, 10, 15, 20, 25],
    ylabel="Switch startup (µs)",
    xlabel="",
)
ax.tick_params(length=0, pad=1.65)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color("black")
    spine.set_linewidth(0.4)
for i in range(1, data.shape[0]):
    ax.axhline(i - 0.5, lw=0.32, color="black")
for j in range(1, data.shape[1]):
    ax.axvline(j - 0.5, lw=0.32, color="black")
save(fig, "budget")
