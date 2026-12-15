"""Plot matched Cerium replay and coefficient plans. See experiments.scaling_policies."""

from pathlib import Path
import os
import csv

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PLOT_CHECK_DIR", HERE.parent / "tmpf/plot-checks"))
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("PLOT_INPUT_DIR", HERE / "data"))
BLUE, RED, GREEN, GOLD = "#2b5590", "#e15a4f", "#2a9d8f", "#dda63e"
EDGE = dict(edgecolor="black", linewidth=0.38)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Trebuchet MS", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.axisbelow": True,
        "ytick.major.size": 2,
        "ytick.major.width": 0.5,
        "xtick.major.size": 0,
        "ytick.major.pad": 2,
        "xtick.major.pad": 2.5,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "hatch.linewidth": 0.4,
        "pdf.fonttype": 42,
    }
)


def save(fig, name):
    fig.savefig(OUT / ("paper_" + name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def datafile(name):
    with (SRC / name).open() as f:
        return list(csv.DictReader(f))


# Only the first four benchmarks have external measurements. Keep the
# matrix model on a separate axis with its own tuning alternatives.
exchange = datafile("gemm_placement/exchange.csv")
overlap = datafile("gemm_placement/overlap.csv")
steps = datafile("gemm_placement/phases.csv")
programs = {
    r["app"]: r for r in datafile("gemm_system/program_scaling.csv") if r["gpus"] == "8"
}
matrices = {
    (r["product"], int(r["tokens"]), float(r["bus_GBps"]), r["policy"]): r
    for r in datafile("gemm_system/matrix_scaling.csv")
    if r["gpus"] == "8" and r["fabric"] == "expanded"
}
benchmarks = {
    "bootstrap": "Boot",
    "resnet20": "ResNet",
    "bert": "BERT",
    "llama_block": "Llama",
}
others = {
    "evalmod": "EvalMod",
    "linear_transform": "Linear",
    "llama_matmul": "QKV",
    "llama_softmax": "Softmax",
    "llama_silu": "SiLU",
    "llama_rmsnorm": "RMSNorm",
    "bert_gelu": "GELU",
    "bert_layernorm": "LayerNorm",
    "gemm_ctpt": "GEMM-P",
    "gemm_ctct": "GEMM-C",
    "helr": "HELR",
    "gemv": "GEMV",
    "enc_stats": "Stats",
    "gpt2": "GPT-2",
    "llama_decode": "Decode",
}
assert set(programs) == set(benchmarks) | set(others)
assert {k for k, v in programs.items() if v["measured_ms"]} == set(benchmarks)
fig, axes = plt.subplots(
    1,
    3,
    figsize=(7.05, 1.73),
    sharey=True,
    gridspec_kw={"width_ratios": [5.8, 14.2, 5.8], "wspace": 0.095},
)
fig.subplots_adjust(left=0.06, right=0.995, top=0.726, bottom=0.285)
legend_opts = dict(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.008),
    ncol=3,
    fontsize=6.6,
    columnspacing=0.85,
    handlelength=1.05,
    handletextpad=0.32,
    borderaxespad=0.08,
)
for i, (ax, heading, names) in enumerate(
    zip(
        axes,
        ["(a) Cerium benchmarks", "(b) Other CKKS workloads", "(c) Matrix FHE"],
        (benchmarks, others, {}),
    )
):
    ax.set(ylim=(0, 9.85), yticks=[0, 2, 4, 6, 8])
    ax.grid(axis="y", color="#dfe4ea", lw=0.36)
    ax.axhline(1, ls=(0, (3, 2)), lw=0.58, color="#293645", zorder=1)
    ax.text(
        0.5,
        1.34,
        heading,
        transform=ax.transAxes,
        weight="bold",
        fontsize=7.8,
        ha="center",
    )
    if i < 2:
        x = np.arange(len(names))
        series = [
            ("reference_speedup", "Replay", BLUE),
            ("switch_speedup", "Switch", GREEN),
        ]
        if i == 0:
            series.insert(0, ("measured_speedup", "Measured", "#dce1e6"))
        width = 0.82 / len(series)
        for j, (key, lab, col) in enumerate(series):
            ax.bar(
                x + (j - (len(series) - 1) / 2) * width,
                [float(programs[n][key]) for n in names],
                width=width,
                color=col,
                label=lab,
                hatch="////" if j == 0 and i == 0 else None,
                **EDGE,
            )
        ax.set_xticks(
            x, list(names.values()), rotation=39, ha="right", rotation_mode="anchor"
        )
        ax.set_xlim(-0.61, len(x) - 0.39)
    else:
        cases = [(bw, kind) for bw in [48, 721.8] for kind in ("ptct", "ctct")]
        for offset, policy, lab, col in [
            (-0.193, "fixed", "Fixed", "#99b6dc"),
            (0.193, "selected", "Selected", RED),
        ]:
            ax.bar(
                np.arange(4) + offset,
                [float(matrices[q, 8192, b, policy]["speedup"]) for b, q in cases],
                width=0.386,
                label=lab,
                color=col,
                **EDGE,
            )
        ax.set_xticks(range(4), ["P", "C", "P", "C"])
        ax.set_xlim(-0.65, 3.65)
        ax.axvline(1.5, lw=0.54, color="#7d8898")
        for xc, b in ((0.5, "48 GB/s"), (2.5, "721.8 GB/s")):
            ax.text(xc, -3.0, b, ha="center", va="top", fontsize=6.6)
    for k, item in enumerate(names if i < 2 else cases):
        if i < 2:
            r = programs[item]
            top = max(
                float(r[col] or 0)
                for col in ["measured_speedup", "reference_speedup", "switch_speedup"]
            )
            saved = float(r["saving_pct"])
        else:
            bw, product = item
            r = matrices[product, 8192, bw, "selected"]
            top = float(r["speedup"])
            saved = float(r["placement_saving_pct"])
        ax.annotate(
            (
                f"{saved:.0f}%"
                if i == 1 and saved > 10
                else f"{saved:.1f}%"
                if saved > 0.05
                else "0%"
            ),
            (k, top),
            xytext=(0, 1.5),
            textcoords="offset points",
            va="bottom",
            ha="center",
            fontsize=6.25,
            weight="bold",
            color="#293645",
        )
    ax.legend(**legend_opts)
    if i:
        ax.tick_params(axis="y", length=0)
axes[0].set_ylabel("8-GPU speedup (×)")
save(fig, "suite")

# Phase shares in three programs. Rate and byte counters use all emitted
# calls; the timing counters follow a single dependency path.
fig, (ax, mx) = plt.subplots(
    1, 2, figsize=(7.05, 1.47), sharey=True, gridspec_kw={"wspace": 0.10}
)
fig.subplots_adjust(left=0.073, right=0.998, top=0.721, bottom=0.24)
names = ["Linear", "Softmax", "Norm", "FFN", "Refresh", "Other"]
cols = [BLUE, RED, GREEN, GOLD, "#8975af", "#e1e6ed"]
phase_map = {
    "Attention products": 0,
    "Convolution": 0,
    "Softmax": 1,
    "Normalization": 2,
    "Feed-forward": 3,
    "Explicit bootstrap": 4,
    "Bootstrap": 4,
    "ReLU": 5,
    "Other": 5,
}
xx = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10])
vals = np.zeros((9, len(names)))
for j, app in enumerate(["llama_block", "bert", "resnet20"]):
    for r in steps:
        if r["app"] != app:
            continue
        for k, col in enumerate(("payload_MiB", "cp_startup_us", "total_us")):
            vals[3 * j + k, phase_map[r["phase"]]] += float(r[col])
base = np.zeros(9)
for v, name, c in zip(vals.T, names, cols):
    frac = 100 * v / vals.sum(axis=1)
    nz = frac > 0
    ax.bar(xx[nz], frac[nz], bottom=base[nz], color=c, width=0.78, **EDGE, label=name)
    base += frac
ax.set(
    ylim=(0, 101),
    yticks=[0, 50, 100],
    xticks=xx,
    xticklabels=["B", "S", "T"] * 3,
    ylabel="Share (%)",
)
for j, n in enumerate(("Llama", "BERT", "ResNet")):
    ax.text(j * 4 + 1, -30, n, ha="center", va="top", fontsize=7.2)
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1),
    ncol=6,
    fontsize=6.6,
    handlelength=0.79,
    handletextpad=0.25,
    columnspacing=0.67,
    borderaxespad=0.15,
)
# For each coefficient plan, keep network payload, HBM traffic and
# critical time separate. No network DMA in kernel HBM counts.
cases = [
    ("ptct", 8192, "fixed", "PT 1×8"),
    ("ptct", 8192, "selected", "PT 4×2"),
    ("ctct", 8192, "fixed", "CT local"),
    ("ctct", 8192, "selected", "CT dist."),
]
metrics = []
for j, (kind, t, pol, name) in enumerate(cases):
    r = matrices[kind, t, 721.8, pol]
    hbm = float(r["hbm_GiB"])
    restore = float(r["restore_hbm_GiB"])
    metrics.extend(
        [
            [
                0,
                0,
                float(r["input_MiB"]),
                float(r["partial_MiB"]),
                float(r["transpose_MiB"]),
            ],
            [hbm - restore, restore, 0, 0, 0],
            [
                float(r[k + "_ms"])
                for k in ["producer", "restore", "input", "partial", "transpose"]
            ],
        ]
    )
    assert np.allclose(
        np.sum(metrics[-3:], axis=1), [float(r["sent_MiB"]), hbm, float(r["total_ms"])]
    )
    mx.text(4 * j + 1, -30, name, ha="center", va="top", fontsize=7.2)
raw = np.array(metrics)
x2 = np.array([4 * j + k for j in range(4) for k in range(3)])
bottom = np.zeros(len(x2))
for v, lab, col in zip(
    raw.T,
    ["Product", "Restore", "Gather", "Scatter", "Peers"],
    [BLUE, GOLD, "#c5d6eb", GREEN, RED],
):
    frac = 100 * v / raw.sum(axis=1)
    nz = frac > 0
    mx.bar(
        x2[nz], frac[nz], bottom=bottom[nz], color=col, width=0.78, label=lab, **EDGE
    )
    bottom += frac
mx.set(xticks=x2, xticklabels=["N", "H", "T"] * 4)
mx.tick_params(axis="y", length=0)
mx.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1),
    ncol=5,
    fontsize=6.6,
    handlelength=0.83,
    handletextpad=0.28,
    columnspacing=0.72,
    borderaxespad=0.15,
)
for panel, title in [(ax, "(a) Application phases"), (mx, "(b) Matrix FHE stages")]:
    panel.text(
        0.5,
        1.34,
        title,
        ha="center",
        fontsize=7.8,
        weight="bold",
        transform=panel.transAxes,
    )
    panel.margins(x=0.03)
save(fig, "applications")

# Changing matrix width changes traffic even at fixed row ownership.
fig, ax = plt.subplots(figsize=(3.38, 1.52))
fig.subplots_adjust(left=0.15, right=0.993, top=0.83, bottom=0.28)
ts = [128, 512, 1024, 2048, 4096, 8192]
for j, (kind, color, lab) in enumerate(
    [
        ("slots", BLUE, "BSGS"),
        ("paired", GREEN, "Paired BSGS"),
        ("coefficient", RED, "Coefficient"),
    ]
):
    a = [
        float(r["sent_bytes"]) / 2**20
        for r in exchange
        if r["profile"] == "expanded"
        and r["layout"] == kind
        and int(r["tokens"]) in ts
        and r["max_MiB"] == "64.0"
        and r["product"] == "ptct"
    ]
    ax.bar(
        np.arange(len(ts)) + (j - 1) * 0.251, a, 0.25, color=color, label=lab, **EDGE
    )
ax.set(
    xticks=range(len(ts)),
    xticklabels=[128, 512, "1K", "2K", "4K", "8K"],
    ylabel="Sent (MiB/GPU)",
    xlabel="Token columns",
    yticks=[0, 512, 1024, 1536],
    ylim=(0, 1920),
)
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1),
    ncol=3,
    handlelength=1.05,
    handletextpad=0.35,
    columnspacing=1,
    borderaxespad=0.15,
)
save(fig, "width")

fig, axes = plt.subplots(
    1, 2, figsize=(3.53, 1.08), sharey=True, gridspec_kw={"wspace": 0.12}
)
fig.subplots_adjust(left=0.13, right=0.99, top=0.703, bottom=0.143)
caps = [4, 16, 32, 64, 256, 1024]
for j, typ in enumerate(["ptct", "ctct"]):
    ax = axes[j]
    for d, prof in enumerate(["expanded", "switch"]):
        vals = {
            int(r["cap_MiB"]): float(r["total_us"]) / 1000
            for r in overlap
            if r["layout"] == "coefficient"
            and r["profile"] == prof
            and r["product"] == typ
            and r["buffers"] == "2"
            and r["producer_us"] == "3000"
        }
        ax.bar(
            np.arange(len(caps)) + (d - 0.5) * 0.38,
            [vals[k] for k in caps],
            width=0.38,
            color=[BLUE, GREEN][d],
            label=["Expanded", "3 µs switch"][d],
            **EDGE,
        )
    ax.set(
        xticks=range(len(caps)),
        xticklabels=["4", "16", "32", "64", "256", "1K"],
        yticks=[0, 3, 6, 9, 12],
        ylim=(0, 13),
    )
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_title(["PT × CT", "CT × CT"][j], fontsize=7.0, pad=1.5)
    ax.grid(axis="y", lw=0.35, color="#d8dee3")
axes[0].set_ylabel("Stage time (ms)")

fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.555, 0.826),
    borderaxespad=0,
    borderpad=0.18,
    fontsize=7.05,
    ncol=2,
    handlelength=1.2,
    handletextpad=0.4,
)
save(fig, "overlap")

# A matched comparison that includes replication of encrypted inputs.
grid = datafile("gemm_placement/grid.csv")
fig, axes = plt.subplots(
    1, 2, figsize=(3.47, 1.11), sharey=True, gridspec_kw={"wspace": 0.16}
)
fig.subplots_adjust(left=0.117, right=0.99, top=0.70, bottom=0.145)
for j, (name, m, k) in enumerate(
    [("Up projection", 14336, 4096), ("Down projection", 4096, 14336)]
):
    ax = axes[j]
    for x, (lay, col, lab) in enumerate(
        [("slots", BLUE, "Slots"), ("coefficient", RED, "Coefficients")]
    ):
        a = [
            float(row["total_us"])
            for row in grid
            if row["t"] == "128"
            and row["profile"] == "expanded"
            and row["layout"] == lay
            and int(row["m"]) == m
            and int(row["k"]) == k
        ]
        ax.bar(
            np.arange(4) + (x - 0.5) * 0.36,
            np.array(a) / min(a),
            width=0.355,
            color=col,
            **EDGE,
            label=lab,
        )
    ax.set(
        xticks=range(4),
        xticklabels=["1×8", "2×4", "4×2", "8×1"],
        yticks=[0, 1, 2, 3, 4],
        ylim=(0, 4.05),
    )
    ax.set_title(name, fontsize=7.2, pad=1.4)
    ax.tick_params(axis="x", pad=1.7)
    ax.axhline(1, lw=0.6, ls="--", color="#424952")
axes[0].set_ylabel("Relative time", fontsize=7.6)

fig.legend(
    *axes[0].get_legend_handles_labels(),
    ncol=2,
    loc="lower center",
    bbox_to_anchor=(0.55, 0.826),
    borderaxespad=0,
    borderpad=0.18,
    fontsize=7.1,
    handlelength=1.25,
    handletextpad=0.4,
    columnspacing=0.9,
)
save(fig, "grid")
