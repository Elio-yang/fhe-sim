"""E8 / suite-wide evaluation: every kernel and application of the suite, one figure
per question (single column). Apps are rows, in one order across all figures (T2
kernels, then T3 applications, separated by a thin line); T1 single operations are
the separate table (experiments/t1_ops_table.py).

Figures:
- fig_suite_traffic.pdf: collective payload at P = 8 by type, normalized to 100%,
  absolute GiB of the whole run at the bar end (Llama: all 32 blocks). Padding is hatched in two kinds: inside key switches
  (Cerium's chunk layout, from its code) and in cross-partition moves ("moves": a
  1-GPU source partition pads the other ranks of Cerium's Drm). Both match Cerium's
  compiled output at P = 8 (E4, results/e4_cerium_groundtruth).
- fig_suite_scaling.pdf: speedup at P = 2/4/8 per app; Cerium's published points
  hollow.
- fig_suite_switch.pdf: time at P = 8 relative to ring only for +F1 / +F2 / +F4 under
  the idealized switch (solid) and NCCL as shipped (light).
- fig_suite_cc.pdf: slowdown at P = 8 under CC on / NVLS kept / FHE exempt.
- fig_suite_breakdown.pdf: per-GPU time at P = 8 split into work / fixed per kernel /
  exposed comm / idle, normalized to 100%.
- fig_suite_summary.pdf: the two-column summary (figure*): the five panels side by
  side, sharing one row per app.

Bytes, not collective counts, describe a workload's traffic: for the transformer
apps the number of NCCL calls depends on how the model cuts streams into pipeline
chunks (inventory pipeline_chunks), so traffic.csv keeps it only as
nccl_calls_model.

Whole models made of identical blocks (Llama-3-8B) are simulated as one block; the
full-model time is block time x repeat (CSV only).

    python -m experiments.suite_eval [--out DIR] [--apps a,b,c] [--plot-only]

--extra runs the workloads beyond Cerium's (simfhe/workloads/suite.py EXTRA: GEMV,
GEMM ct x pt and ct x ct, encrypted statistics, Llama decode, GPT-2 small,
SimplePIR) into results/suite_extra, labeled by kind ("ext." = extrapolation,
"what-if", "non-FHE"; Cerium-inventory steps unmarked).
"""

import argparse
import os

from experiments.common import (
    BAR,
    BRICK,
    COLL_COLOR,
    COLL_LABEL,
    NAVY,
    OCHRE,
    RESULTS,
    TALK_FONT,
    TEAL,
    TEXT,
    baseline,
    calibrated,
    fig_col,
    num,
    out_dir,
    read_csv,
    save_fig,
    write_csv,
    write_meta,
)
from simfhe import run
from simfhe.multigpu.events import Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.obs import metrics
from simfhe.workloads import suite

GPUS = (1, 2, 4, 8)
TYPES = ("allgather", "reducescatter", "allreduce")
LADDER = [
    ("ring", {}),
    ("+F1", {"F1": True}),
    ("+F2", {"F1": True, "F2": True}),
    ("+F4", {"F1": True, "F2": True, "F4": True}),
]
CC = [
    ("CC on", {"cc_mode": True}),
    ("NVLS kept", {"cc_mode": True, "nvls_in_cc": True}),
    ("FHE exempt", {"cc_mode": True, "fhe_flows_exempt": True}),
]
P_SHADES = {2: "#9db0dd", 4: "#5b78c4", 8: NAVY}  # light -> dark navy


# figure labels of the extra workloads (suite.App.kind); Cerium's keep their label
KIND_MARK = {
    "cerium": "",
    "extrapolation": " (ext.)",
    "what-if": " (what-if)",
    "non-FHE": " (non-FHE)",
}


def label_of(app):
    return app.label + KIND_MARK[app.kind]


def default_apps():
    return [a.name for a in suite.apps("kernel")] + [a.name for a in suite.apps("app")]


def run_app(name, cfg):
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    suite.build_app(tr, name)
    return schedule(tr, net, gpu, sched), tr


def cfg_for(P, base="cerium_as_implemented", **sets):
    return calibrated(baseline(base, **{"system.gpus": P, **sets}))


def evaluate(names, P=8):
    scaling, traffic, switch, cc, breakdown = [], [], [], [], []
    for name in names:
        app = suite.SUITE[name]
        times = {}
        for p in GPUS:
            res, tr = run_app(name, cfg_for(p))
            times[p] = res.makespan
            if p == P:
                res8, tr8 = res, tr
        for p in GPUS:
            pub = (app.published_ms or {}).get(p)
            scaling.append(
                {
                    "app": name,
                    "label": label_of(app),
                    "tier": app.tier,
                    "P": p,
                    "time_us": times[p],
                    "speedup": times[1] / times[p],
                    "repeat": app.repeat,
                    "full_model_s": times[p] * app.repeat / 1e6,
                    "published_ms": pub if pub is not None else "",
                    "published_speedup": (
                        app.published_ms[1] / pub
                        if pub is not None and 1 in app.published_ms
                        else ""
                    ),
                }
            )
        # payload S by collective type, real vs padding (key switch / cross-partition)
        row = {"app": name, "label": label_of(app), "tier": app.tier}
        total = pad_ks = pad_xp = 0.0
        for ty in TYPES:
            evs = [e for e in tr8.comm_events if e.collective.value == ty]
            S = sum(e.buffer_bytes * e.count for e in evs)
            real = sum(e.buffer_bytes * (1 - e.padding_fraction) * e.count for e in evs)
            for e in evs:
                pad = e.buffer_bytes * e.padding_fraction * e.count
                if e.origin == Origin.CROSS_PARTITION:
                    pad_xp += pad
                else:
                    pad_ks += pad
            row[f"{ty}_real_GiB"] = real * app.repeat / 2**30
            total += S
        # whole workload: a model simulated as one block counts all its blocks
        row["pad_keyswitch_GiB"] = pad_ks * app.repeat / 2**30
        row["pad_cross_partition_GiB"] = pad_xp * app.repeat / 2**30
        row["total_GiB"] = total * app.repeat / 2**30
        row["nccl_calls_model"] = sum(e.count for e in tr8.comm_events)
        traffic.append(row)
        # time breakdown at P
        gpu = res8.gpu
        n = len(res8.gpus)
        bd = metrics.gpu_breakdown(res8)
        fixed = sum(gpu.fixed_us(e) for e in tr8.compute_events) / n
        work = sum(gpu.work_us(e) for e in tr8.compute_events) / n
        exposed = sum(b["exposed_comm"] for b in bd.values()) / n
        idle = sum(b["wait"] + b["imbalance"] for b in bd.values()) / n
        breakdown.append(
            {
                "app": name,
                "label": label_of(app),
                "tier": app.tier,
                "makespan_us": res8.makespan,
                "work_us": work,
                "fixed_us": fixed,
                "exposed_comm_us": exposed,
                "idle_us": idle,
                "comm_hidden_fraction": metrics.summary(res8)["comm_hidden_fraction"],
            }
        )
        # switch ladder at P: idealized (alpha_beta) and NCCL as shipped, from ring only
        for model in ("alpha_beta", "nccl"):
            base = None
            for step, feats in LADDER:
                sw = {
                    "F1": False,
                    "F2": False,
                    "F3": False,
                    "F4": False,
                    "policy": "available",
                    **feats,
                }
                res, _ = run_app(
                    name,
                    cfg_for(
                        P,
                        "ring_only",
                        **{"system.net.latency_model": model, "system.switch": sw},
                    ),
                )
                base = base or res.makespan
                switch.append(
                    {
                        "app": name,
                        "label": label_of(app),
                        "tier": app.tier,
                        "model": model,
                        "step": step,
                        "time_us": res.makespan,
                        "relative": res.makespan / base,
                    }
                )
        # confidential computing at P
        for label, sec in CC:
            res, _ = run_app(name, cfg_for(P, **{"system.security": sec}))
            cc.append(
                {
                    "app": name,
                    "label": label_of(app),
                    "tier": app.tier,
                    "variant": label,
                    "time_us": res.makespan,
                    "slowdown": res.makespan / times[P],
                }
            )
        print(f"{name}: done", flush=True)
    return scaling, traffic, switch, cc, breakdown


# -- figures ---------------------------------------------------------------------------


def _rows(ax, labels, tiers):
    """Apps as rows (top to bottom), a thin line between the tiers."""
    n = len(labels)
    ax.set_yticks(range(n), labels)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    for i in range(1, n):
        if tiers[i] != tiers[i - 1]:
            ax.axhline(i - 0.5, color=TEXT, linewidth=0.5)
    ax.grid(axis="y", visible=False)


def _height(n):
    return 0.75 + 0.15 * n


def _legend(fig, handles, labels, ncol, h, rows=1):
    """Legend rows on top of the figure; returns the layout rect below them."""
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=ncol,
        borderaxespad=0.0,
        handlelength=1.4,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    return (0, 0, 1, 1 - (0.06 + 0.14 * rows) / h)


def _pick(rows, **match):
    return next(r for r in rows if all(str(r[k]) == str(v) for k, v in match.items()))


# Panels: each draws one question onto an axes whose rows are the apps; returns the
# legend handles and labels. The single-column figures and the two-column summary
# (fig_suite_summary.pdf) share them.


def _gib_text(g):
    if g == 0:
        return "0"
    if g >= 10:
        return f"{g:.0f}"
    if g >= 1:
        return f"{g:.1f}"
    return f"{g:.2f}" if g >= 0.01 else "<0.01"


def panel_traffic(ax, traffic, gib=True):
    n = len(traffic)
    left = [0.0] * n
    tot = [num(r, "total_GiB") or 1e-12 for r in traffic]
    handles, hl = [], []
    segs = [(f"{ty}_real_GiB", COLL_COLOR[ty], None, COLL_LABEL[ty]) for ty in TYPES]
    segs += [
        ("pad_keyswitch_GiB", "white", "/////", "padding"),
        ("pad_cross_partition_GiB", "white", "....", "padding (moves)"),
    ]
    for key, color, hatch, label in segs:
        vals = [num(r, key) / t * 100 for r, t in zip(traffic, tot)]
        b = ax.barh(
            range(n), vals, left=left, height=0.62, color=color, hatch=hatch, **BAR
        )
        handles.append(b)
        hl.append(label)
        left = [x + v for x, v in zip(left, vals)]
    if gib:
        for i, r in enumerate(traffic):
            ax.text(
                102,
                i,
                _gib_text(num(r, "total_GiB")),
                ha="left",
                va="center",
                fontsize=6.5,
            )
    ax.set_xlim(0, 100)
    order = [0, 3, 1, 4, 2]  # legend fills by column: rows read AG RS AR / pads
    return [handles[i] for i in order], [hl[i] for i in order]


def panel_scaling(ax, scaling, names):
    n = len(names)
    handles, hl = [], []
    hp = None
    for p in (2, 4, 8):
        xs = [num(_pick(scaling, app=a, P=p), "speedup") for a in names]
        hd = ax.plot(xs, range(n), "o", color=P_SHADES[p], markersize=3.4, zorder=3)[0]
        handles.append(hd)
        hl.append(f"{p} GPUs")
        for i, a in enumerate(names):
            r = _pick(scaling, app=a, P=p)
            if r.get("published_speedup") not in ("", None):
                hp = ax.plot(
                    num(r, "published_speedup"),
                    i,
                    "o",
                    markersize=6.5,
                    mfc="none",
                    mec=P_SHADES[p],
                    mew=0.8,
                    zorder=2,
                )[0]
    if hp is not None:
        handles.append(hp)
        hl.append("Cerium")
    ax.axvline(1.0, color=TEXT, linewidth=0.6)
    ax.set_xlim(0, 8.5)
    ax.set_xticks([0, 1, 2, 4, 6, 8])
    return handles, hl


def panel_switch(ax, switch, names):
    n = len(names)
    styles = {"+F1": (NAVY, "o"), "+F2": (BRICK, "s"), "+F4": (TEAL, "^")}
    handles, hl = [], []
    for step, (color, marker) in styles.items():
        for model, alpha, size in (("nccl", 0.35, 3.5), ("alpha_beta", 1.0, 4.0)):
            xs = [
                num(_pick(switch, app=a, model=model, step=step), "relative")
                for a in names
            ]
            hd = ax.plot(
                xs, range(n), marker, color=color, alpha=alpha, markersize=size
            )[0]
            if model == "alpha_beta":
                handles.append(hd)
                hl.append(step)
    handles.append(ax.plot([], [], "o", color=TEXT, alpha=0.35, markersize=3.5)[0])
    hl.append("light = NVLS")
    ax.axvline(1.0, color=TEXT, linewidth=0.6)
    lo = min(num(r, "relative") for r in switch)
    ax.set_xlim(min(0.8, lo - 0.02), 1.02)
    return handles, hl


def panel_cc(ax, cc, names):
    n = len(names)
    handles, hl = [], []
    for (label, _), color, marker in zip(CC, (BRICK, OCHRE, TEAL), ("o", "s", "^")):
        xs = [num(_pick(cc, app=a, variant=label), "slowdown") for a in names]
        hd = ax.plot(xs, range(n), marker, color=color, markersize=4)[0]
        handles.append(hd)
        hl.append(label)
    ax.axvline(1.0, color=TEXT, linewidth=0.6)
    hi = max(num(r, "slowdown") for r in cc)
    ax.set_xlim(0.995, max(1.01, hi + max(0.005, 0.08 * (hi - 0.995))))
    return handles, hl


def panel_breakdown(ax, breakdown):
    n = len(breakdown)
    parts = [
        ("work_us", "work", NAVY),
        ("fixed_us", "fixed per kernel", TEAL),
        ("exposed_comm_us", "exposed comm", BRICK),
        ("idle_us", "idle", OCHRE),
    ]
    left = [0.0] * n
    handles, hl = [], []
    for key, label, color in parts:
        vals = [num(r, key) / num(r, "makespan_us") * 100 for r in breakdown]
        b = ax.barh(range(n), vals, left=left, height=0.62, color=color, **BAR)
        handles.append(b)
        hl.append(label)
        left = [x + v for x, v in zip(left, vals)]
    ax.set_xlim(0, 100)
    return handles, hl


XLABELS = {
    "traffic": "Collective payload at P = 8 (%; GiB per run at right)",
    "scaling": "Speedup vs 1 GPU",
    "switch": "Time vs ring only, P = 8 (solid: ideal; light: NVLS)",
    "cc": "Time vs CC off, P = 8",
    "breakdown": "Share of time at P = 8 (%)",
}


def plot_all(scaling, traffic, switch, cc, breakdown, out):
    names = [r["app"] for r in traffic]
    labels = [r["label"] for r in traffic]
    tiers = [r.get("tier", "") for r in traffic]
    h = _height(len(names))
    panels = {
        "traffic": lambda ax: panel_traffic(ax, traffic),
        "scaling": lambda ax: panel_scaling(ax, scaling, names),
        "switch": lambda ax: panel_switch(ax, switch, names),
        "cc": lambda ax: panel_cc(ax, cc, names),
        "breakdown": lambda ax: panel_breakdown(ax, breakdown),
    }
    ncols = {"traffic": 3, "scaling": 4, "switch": 4, "cc": 3, "breakdown": 4}
    for key, draw in panels.items():
        rows = 2 if key == "traffic" else 1
        hh = h + 0.14 * (rows - 1)
        plt, fig, ax = fig_col(hh)
        _rows(ax, labels, tiers)
        handles, hl = draw(ax)
        ax.set_xlabel(XLABELS[key])
        rect = _legend(fig, handles, hl, ncols[key], hh, rows=rows)
        save_fig(fig, out / f"fig_suite_{key}.pdf", rect=rect)
        plt.close(fig)
    plot_summary(scaling, traffic, switch, cc, breakdown, out)


SUMMARY_XLABELS = {
    "scaling": "Speedup vs 1 GPU",
    "traffic": "Payload, P = 8 (%)",
    "breakdown": "Time, P = 8 (%)",
    "switch": "Time vs ring, P = 8",
    "cc": "Time vs CC off, P = 8",
}


SHORT = {  # legend labels in the narrow summary panels
    "AllGather": "AG",
    "ReduceScatter": "RS",
    "AllReduce": "AR",
    "padding": "pad",
    "padding (moves)": "pad (moves)",
    "fixed per kernel": "fixed",
    "exposed comm": "exp. comm",
}


def plot_summary(scaling, traffic, switch, cc, breakdown, out):
    """Two-column summary (figure*): one row per app, five panels sharing the rows;
    each panel has its own legend above it."""
    names = [r["app"] for r in traffic]
    labels = [r["label"] for r in traffic]
    tiers = [r.get("tier", "") for r in traffic]
    order = ["scaling", "traffic", "breakdown", "switch", "cc"]
    draw = {
        "traffic": lambda ax: panel_traffic(ax, traffic, gib=False),
        "scaling": lambda ax: panel_scaling(ax, scaling, names),
        "switch": lambda ax: panel_switch(ax, switch, names),
        "cc": lambda ax: panel_cc(ax, cc, names),
        "breakdown": lambda ax: panel_breakdown(ax, breakdown),
    }
    talk = os.environ.get("SIMFHE_TALK") == "1"  # slide mode (experiments/talk.py)
    kt = TALK_FONT if talk else 1.0
    legend_top_in = 0.42 * kt  # three legend rows at 6.5 pt
    height = 7.0 * kt * 9 / 16 if talk else _height(len(names)) + legend_top_in
    plt, fig, _ = fig_col(height)
    fig.clf()
    fig.set_size_inches(7.0 * kt, height)
    axes = fig.subplots(1, len(order), sharey=True)
    fig.subplots_adjust(
        left=0.105 + (0.03 if len(names) > 13 else 0.0),
        right=0.99,
        bottom=0.42 * kt / height,
        top=1 - legend_top_in / height,
        wspace=0.2,
    )
    for k, (ax, key) in enumerate(zip(axes, order)):
        if k == 0:
            _rows(ax, labels, tiers)
        else:
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="y", visible=False)
            for i in range(1, len(names)):
                if tiers[i] != tiers[i - 1]:
                    ax.axhline(i - 0.5, color=TEXT, linewidth=0.5)
        handles, hl = draw[key](ax)
        if key in ("traffic", "breakdown"):
            ax.set_xticks([0, 50, 100])
        elif talk and key in ("switch", "cc"):  # slide fonts: fewer ticks
            from matplotlib.ticker import MaxNLocator

            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.set_xlabel(SUMMARY_XLABELS[key])
        if key == "traffic":  # two columns, rows read AG RS / AR pad / pad (inf.)
            handles = [handles[i] for i in (0, 2, 4, 1, 3)]
            hl = [hl[i] for i in (0, 2, 4, 1, 3)]
        ax.legend(
            handles,
            [SHORT.get(x, x) for x in hl],
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.01),
            ncol=2,
            borderaxespad=0.0,
            handlelength=1.1,
            columnspacing=0.6,
            handletextpad=0.3,
            labelspacing=0.2,
            fontsize=6.5,
        )
    fig.savefig(str(out / "fig_suite_summary.pdf"))  # vector PDF only
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--apps", default=None, help="comma-separated suite names")
    ap.add_argument(
        "--combined",
        action="store_true",
        help="results/suite_eval + results/suite_extra into results/suite_all "
        "(the paper's 21-workload figure; plots only)",
    )
    ap.add_argument(
        "--extra",
        action="store_true",
        help="the workloads beyond Cerium's (suite.EXTRA) into results/suite_extra",
    )
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    files = ("scaling", "traffic", "switch", "cc", "breakdown")
    if args.combined:
        out = out_dir("suite_all", args.out)
        if not args.plot_only:  # Cerium's rows first, then the extra ones
            for f in files:
                rows = read_csv(RESULTS / "suite_eval" / f"{f}.csv")
                rows += read_csv(RESULTS / "suite_extra" / f"{f}.csv")
                write_csv(out / f"{f}.csv", rows)
            write_meta(
                out,
                "suite_all",
                {"sources": ["results/suite_eval", "results/suite_extra"]},
                {"apps": [r["app"] for r in read_csv(out / "traffic.csv")]},
                argv,
            )
        plot_all(*(read_csv(out / f"{f}.csv") for f in files), out)
        print(f"wrote {out}")
        return
    out = out_dir("suite_extra" if args.extra else "suite_eval", args.out)
    if args.plot_only:
        plot_all(*(read_csv(out / f"{f}.csv") for f in files), out)
        return
    names = args.apps.split(",") if args.apps else default_apps()
    if args.extra and not args.apps:
        names = list(suite.EXTRA)
    data = evaluate(names)
    for f, rows in zip(files, data):
        write_csv(out / f"{f}.csv", rows)
    plot_all(*data, out)
    scaling = data[0]
    summary = {
        "apps": names,
        "speedup_p8": {r["app"]: r["speedup"] for r in scaling if r["P"] == 8},
        "full_model_s_p8": {
            r["app"]: r["full_model_s"]
            for r in scaling
            if r["P"] == 8 and r["repeat"] > 1
        },
    }
    write_meta(
        out,
        "suite_eval",
        {"apps": names, "gpus": GPUS, "ladder": LADDER, "cc": CC},
        summary,
        argv,
    )
    print(summary)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
