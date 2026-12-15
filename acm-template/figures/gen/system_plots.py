"""Full-system comparisons. Counters and times are read from the same plans."""

from pathlib import Path
import os
import csv
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PLOT_CHECK_DIR", HERE.parent / "tmpf/plot-checks"))
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("PLOT_INPUT_DIR", HERE / "data")) / "gemm_system"


def read(name):
    with (SRC / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def pick(records, **keys):
    a = [r for r in records if all(r[k] == str(v) for k, v in keys.items())]
    assert len(a) == 1, (keys, len(a))
    return a[0]


blue, green, red, gold, dark, ink = (
    "#4a72b5",
    "#1e9480",
    "#c4594e",
    "#d99f47",
    "#3b4754",
    "#1f2328",
)
edge = dict(edgecolor="black", linewidth=0.38)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Trebuchet MS", "Arial", "DejaVu Sans"],
        "text.color": ink,
        "font.size": 7.5,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "axes.titlepad": 3,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.55,
        "axes.labelpad": 2,
        "axes.axisbelow": True,
        "ytick.major.pad": 1.8,
        "xtick.major.pad": 2,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 7.1,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.55,
        "pdf.fonttype": 42,
    }
)


def save(fig, k):
    fig.savefig(
        OUT / ("paper_" + k + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.014,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def legend(ax, n, **kw):
    ax.legend(
        ncol=n,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        borderaxespad=0.1,
        handlelength=1.25,
        columnspacing=0.95,
        handletextpad=0.3,
        **kw,
    )


best = read("best")
scaling = read("matrix_scaling")
plans = read("plans")
cluster = read("cluster")
memory = read("memory")
slots = read("slots")

# Direct labels retain the short input timings on a zero-based linear scale.
fig, axes = plt.subplots(1, 4, figsize=(7.5, 1.90), gridspec_kw={"wspace": 0.22})
for j, (ct, t, lab, xt) in enumerate(
    [
        ("ptct", 128, "(a)  PT × CT, 128", [0, 100, 200, 300]),
        ("ptct", 2048, "(b)  PT × CT, 2,048", [0, 200, 400, 600]),
        ("ptct", 8192, "(c)  PT × CT, 8,192", [0, 800, 1600, 2400]),
        ("ctct", 8192, "(d)  CT × CT, 8,192", [0, 2000, 4000, 6000]),
    ]
):
    ax = axes[j]
    y = np.arange(4) * 3.7
    for shift, layout, label, color in [
        (-1, "slots", "Slot BSGS", blue),
        (0, "paired", "Paired BSGS", green),
        (1, "coeff", "Matrix FHE (coefficients)", red),
    ]:
        times = [
            float(pick(best, product=ct, layout=layout, tokens=t, gpus=p)["total_ms"])
            for p in (1, 2, 4, 8)
        ]
        ax.barh(y + shift, times, height=0.84, label=label, color=color, **edge)
        for yc, tm in zip(y + shift, times):
            labelval = (
                f"{tm:.2f}" if tm < 10 else f"{tm:.1f}" if tm < 100 else f"{tm:.0f}"
            )
            ax.annotate(
                labelval,
                (tm, yc),
                xytext=(2.6, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=6.6,
            )
    ax.set(
        yticks=y,
        yticklabels=["1", "2", "4", "8"],
        ylim=(y[-1] + 1.85, -1.85),
        xticks=xt,
        xlim=(0, xt[-1] * 1.28),
        xlabel="Time (ms)",
    )
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_title(lab)
    ax.grid(axis="x", lw=0.36, color="#d8dee3")
    for yc in y[:-1]:
        ax.axhline(yc + 1.85, lw=0.35, color="#bec7d0", zorder=0)
axes[0].set_ylabel("GPUs")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.513, 0.973),
    ncol=3,
    handlelength=1.4,
    handletextpad=0.4,
    columnspacing=1.8,
)
save(fig, "scaling")

# Restore locally or distribute? All alternatives terminate with two components.
fig, axes = plt.subplots(1, 2, figsize=(3.69, 1.42), gridspec_kw={"wspace": 0.42})
alternatives = [("paired", "none"), ("coeff", "local"), ("coeff", "distributed")]
a = [
    pick(
        plans,
        product="ctct",
        layout=l,
        gpus=8,
        rows=1,
        d=128 if l == "paired" else "",
        restore_mode=r,
    )
    for l, r in alternatives
]
for j, (keys, names, ylabel) in enumerate(
    [
        (["hbm_GiB", "restore_hbm_GiB"], ["Product", "Restore"], "HBM (GiB)"),
        (["partial_MiB", "transpose_MiB"], ["Scatter", "Peers"], "Sent (GiB)"),
    ]
):
    ax = axes[j]
    vals = np.array([[float(x[k]) for x in a] for k in keys])
    if j == 0:
        vals[0] -= vals[1]
    else:
        vals /= 1024
    bot = np.zeros(3)
    for v, n, c in zip(vals, names, [blue, gold] if not j else [green, red]):
        ax.bar(range(3), v, bottom=bot, color=c, label=n, width=0.57, **edge)
        bot += v
    for k, v in enumerate(bot):
        ax.text(
            k,
            v + max(bot) * 0.025,
            f"{v:.0f}" if j == 0 else f"{v:.2f}",
            fontsize=7,
            ha="center",
        )
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["Pair", "Local", "Dist."],
        ylim=(0, max(bot) * 1.26),
        ylabel=ylabel,
        yticks=[0, 400, 800] if j == 0 else [0, 1, 2, 3],
    )
    legend(ax, 2, fontsize=6.8)
save(fig, "moves")

# Compare both legal orders, including the cases where extra traffic hurts.
rates = sorted({float(r["bus_GBps"]) for r in scaling})
ranks = (2, 4, 8)
saving = np.empty((len(ranks), len(rates)))
for i, p in enumerate(ranks):
    for j, rate in enumerate(rates):
        r = pick(
            scaling,
            product="ctct",
            policy="fixed",
            fabric="expanded",
            gpus=p,
            bus_GBps=f"{rate:g}",
        )
        assert r["restore_mode"] == "local"
        saving[i, j] = 100 * (1 - float(r["distributed_ms"]) / float(r["total_ms"]))
fig, ax = plt.subplots(figsize=(3.60, 0.79))
colors = LinearSegmentedColormap.from_list("order", ["#c4594e", "#f8f9fb", "#29598e"])
ax.imshow(
    saving,
    cmap=colors,
    norm=TwoSlopeNorm(0, vmin=-8, vmax=17),
    interpolation="none",
    aspect="auto",
)
ax.set(
    xticks=range(len(rates)),
    xticklabels=[f"{b:g}" for b in rates],
    yticks=range(len(ranks)),
    yticklabels=ranks,
    ylabel="GPUs",
)
ax.tick_params(length=0, pad=1.6)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color("black")
    spine.set_linewidth(0.4)
for (i, j), value in np.ndenumerate(saving):
    ax.text(
        j,
        i,
        f"{value:+.1f}".replace("-", "−"),
        ha="center",
        va="center",
        fontsize=7.75,
        color="white" if value < -5 or value > 9 else ink,
    )
for i in range(1, len(ranks)):
    ax.axhline(i - 0.5, lw=0.32, color="black")
for j in range(1, len(rates)):
    ax.axvline(j - 0.5, lw=0.32, color="black")
save(fig, "restore")

# Matched per-rank component stacks, not live-byte measurements.
fig, axes = plt.subplots(
    1,
    3,
    figsize=(7.0, 1.38),
    gridspec_kw={"wspace": 0.32, "width_ratios": [0.9, 1.15, 1.08]},
)
for j, ((n, configs), ax) in enumerate(
    zip(
        [
            (32768, [(8, k) for k in ("pairedwide", "local", "distributed")]),
            (
                65536,
                [
                    (p, k)
                    for p in (8, 16, 32, 64)
                    for k in ("pairedwide", "distributed")
                ],
            ),
        ],
        axes,
    )
):
    a = [pick(memory, n=n, p=p, layout=l, product="ctct", limbs=2) for p, l in configs]
    x = (
        np.arange(len(a))
        if not j
        else np.array([v + i * 2.7 for i in range(4) for v in (0, 1)])
    )
    base = np.zeros(len(x))
    for k, name, c in [
        ("weights", "Weights", blue),
        ("activation", "Activations", "#b4c7e3"),
        ("key", "Keys", gold),
        ("partial", "Partials", green),
        ("workspace", "Scratch", red),
    ]:
        v = np.array([float(m[k + "_GiB"]) for m in a])
        ax.bar(
            x,
            v,
            width=0.62 if not j else 0.82,
            color=c,
            bottom=base,
            **edge,
            label=name,
        )
        base += v
    if not j:
        ax.set(
            xticks=x,
            xticklabels=["Paired", "Local", "Dist."],
            ylim=(0, 162),
            yticks=[0, 40, 80, 120, 160],
            ylabel="GiB / GPU",
        )
        ax.set_title("(a)  N = 32K, 8 GPUs")
        for i, v in enumerate(base):
            ax.text(i, v + 4, f"{v:.1f}", ha="center", fontsize=7)
    else:
        ax.set(
            xticks=x,
            xticklabels=["P", "D"] * 4,
            ylim=(0, 285),
            yticks=[0, 80, 160, 240],
        )
        ax.axhline(160, color=ink, lw=0.85, ls="--")
        ax.set_title("(b)  N = 64K, GiB / GPU")
        for i in range(4):
            ax.text(
                0.5 + i * 2.7,
                -56,
                ["8", "16", "32", "64"][i],
                ha="center",
                va="top",
                fontsize=7,
            )
        ax.text(8.95, 201, "160 GiB", fontsize=7.1, ha="right", color=ink)
        ax.set_xlabel("")
ax = axes[2]
for lay, lab, col, shape in [
    ("paired128", "Paired", blue, "s"),
    ("local", "Local", gold, "D"),
    ("distributed", "Dist.", green, "o"),
]:
    a = [
        pick(cluster, p=g, link_GBps=50, layout=lay, product="ctct")
        for g in [8, 16, 32, 64]
    ]
    ax.plot(
        range(4), [float(r["total_ms"]) for r in a], color=col, label=lab, marker=shape
    )
ax.set(
    xticks=range(4),
    xticklabels=[8, 16, 32, 64],
    yticks=[0, 100, 200, 300, 400],
    ylim=(0, 430),
)
ax.set_title("(c)  N = 8K, time (ms)")
ax.legend(
    loc="upper right",
    fontsize=6.9,
    handlelength=1.3,
    handletextpad=0.3,
    labelspacing=0.25,
)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    ncol=5,
    loc="lower center",
    bbox_to_anchor=(0.372, 0.978),
    borderaxespad=0,
    borderpad=0.12,
    handlelength=1.25,
    columnspacing=1.05,
    handletextpad=0.4,
)
save(fig, "capacity")

fig, axes = plt.subplots(1, 2, figsize=(3.68, 1.32), gridspec_kw={"wspace": 0.5})
for j, (kind, title) in enumerate(
    [("packet_us", "Delivery (µs)"), ("max_sender_stall_us", "Stall (µs)")]
):
    ax = axes[j]
    for shift, skew in enumerate([0, 10]):
        a = [
            float(pick(slots, pool_MiB=cap, skew_us=skew)[kind])
            for cap in (0.5, 1, 2, 4, "unbounded")
        ]
        ax.bar(
            np.arange(5) + (shift - 0.5) * 0.37,
            a,
            width=0.365,
            label=f"{skew} µs lag",
            color=(blue, red)[shift],
            **edge,
        )
    ax.set(
        xticks=range(5),
        xticklabels=["½", "1", "2", "4", "∞"],
        xlabel="State (MiB)",
        ylabel=title,
        ylim=(0, 90 if j == 0 else 35),
    )
    ax.tick_params(axis="x", length=0)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.5, 0.85),
    ncol=2,
    columnspacing=1.1,
    handlelength=1.1,
)
save(fig, "slots")
