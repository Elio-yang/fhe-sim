"""E8 / suite-wide evaluation: every kernel and application of the suite, one figure
per question (single column).

Figures:
- fig_suite_traffic.pdf: payload by collective type per app at P = 8, normalized to
  100%, padding hatched, absolute GiB printed above each bar.
- fig_suite_scaling.pdf: speedup vs P per app; Cerium's published points hollow.
- fig_suite_switch.pdf: dot plot, apps on y, time relative to ring only at P = 8 for
  ring / +F1 / +F2 / +F4 under the idealized switch, plus NCCL as shipped (light).
- fig_suite_cc.pdf: slowdown at P = 8 under CC on / NVLS kept / FHE exempt.
- fig_suite_breakdown.pdf: per-GPU time at P = 8 split into work / fixed per kernel /
  exposed comm / idle, normalized to 100%.

Apps marked with a repeat factor (whole models made of identical blocks) are
simulated as one block; the full-model time is block time x repeat (CSV only).

    python -m experiments.suite_eval [--out DIR] [--apps a,b,c] [--plot-only]
"""

import argparse

from experiments.common import (
    BAR,
    BRICK,
    COLL_COLOR,
    COLL_LABEL,
    NAVY,
    OCHRE,
    PLUM,
    TEAL,
    TEXT,
    TEXT2,
    baseline,
    calibrated,
    fig_col,
    legend_top,
    num,
    out_dir,
    read_csv,
    save_fig,
    write_csv,
    write_meta,
)
from simfhe import run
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


def default_apps():
    return [a.name for a in suite.apps() if a.tier in ("kernel", "app")]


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
                    "label": app.label,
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
        # traffic by collective type (payload S, real vs padding)
        row = {"app": name, "label": app.label}
        total = 0.0
        for ty in TYPES:
            evs = [e for e in tr8.comm_events if e.collective.value == ty]
            S = sum(e.buffer_bytes * e.count for e in evs)
            real = sum(e.buffer_bytes * (1 - e.padding_fraction) * e.count for e in evs)
            row[f"{ty}_real_GiB"] = real / 2**30
            row[f"{ty}_pad_GiB"] = (S - real) / 2**30
            total += S
        row["total_GiB"] = total / 2**30
        row["collectives"] = sum(e.count for e in tr8.comm_events)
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
                "label": app.label,
                "makespan_us": res8.makespan,
                "work_us": work,
                "fixed_us": fixed,
                "exposed_comm_us": exposed,
                "idle_us": idle,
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
                        "label": app.label,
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
                    "label": app.label,
                    "variant": label,
                    "time_us": res.makespan,
                    "slowdown": res.makespan / times[P],
                }
            )
    return scaling, traffic, switch, cc, breakdown


# -- figures ---------------------------------------------------------------------------

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]
COLORS = [NAVY, BRICK, TEAL, OCHRE, PLUM, TEXT2]


def plot_all(scaling, traffic, switch, cc, breakdown, out):
    labels = [r["label"] for r in traffic]
    names = [r["app"] for r in traffic]
    n = len(names)
    h = max(1.7, 0.9 + 0.22 * n)

    # traffic mix, normalized per app
    plt, fig, ax = fig_col(1.9)
    x = list(range(n))
    bottom = [0.0] * n
    tot = [num(r, "total_GiB") or 1e-12 for r in traffic]
    for ty in TYPES:
        real = [num(r, f"{ty}_real_GiB") / t * 100 for r, t in zip(traffic, tot)]
        pad = [num(r, f"{ty}_pad_GiB") / t * 100 for r, t in zip(traffic, tot)]
        ax.bar(
            x,
            real,
            bottom=bottom,
            color=COLL_COLOR[ty],
            width=0.62,
            **BAR,
            label=COLL_LABEL[ty],
        )
        bottom = [b + v for b, v in zip(bottom, real)]
        ax.bar(
            x,
            pad,
            bottom=bottom,
            color="white",
            width=0.62,
            edgecolor=COLL_COLOR[ty],
            hatch="////",
            linewidth=0.0,
        )
        ax.bar(x, pad, bottom=bottom, width=0.62, fill=False, **BAR)
        bottom = [b + v for b, v in zip(bottom, pad)]
    ax.bar(
        [0],
        [0],
        color="white",
        edgecolor=TEXT,
        hatch="////",
        linewidth=BAR["linewidth"],
        label="padding",
    )
    for i, r in enumerate(traffic):
        ax.text(
            i, 101, f"{num(r, 'total_GiB'):.2g}", ha="center", va="bottom", fontsize=7
        )
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("payload share (%)")
    ax.set_ylim(0, 112)
    legend_top(ax, 4)
    save_fig(fig, out / "fig_suite_traffic.pdf")
    plt.close(fig)

    # scaling
    plt, fig, ax = fig_col(1.9)
    for k, name in enumerate(names):
        rows = [r for r in scaling if r["app"] == name]
        ps = [int(num(r, "P")) for r in rows]
        color, marker = COLORS[k % len(COLORS)], MARKERS[k % len(MARKERS)]
        ax.plot(
            ps,
            [num(r, "speedup") for r in rows],
            color=color,
            marker=marker,
            markersize=3.5,
            linewidth=1.2,
            label=rows[0]["label"],
        )
        pub = [
            (int(num(r, "P")), num(r, "published_speedup"))
            for r in rows
            if r.get("published_speedup") not in ("", None)
        ]
        if pub:
            ax.plot(
                [p for p, _ in pub],
                [v for _, v in pub],
                linestyle="none",
                marker=marker,
                markersize=5,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.0,
            )
    ax.plot(GPUS, GPUS, color=TEXT2, linestyle=":", linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(GPUS, [str(p) for p in GPUS])
    ax.set_xlabel("GPUs (hollow: Cerium published)")
    ax.set_ylabel("speedup vs 1 GPU")
    ax.set_ylim(0.8, 8.5)
    legend_top(ax, min(4, n))
    save_fig(fig, out / "fig_suite_scaling.pdf")
    plt.close(fig)

    # switch dot plot (idealized model), NCCL as shipped light
    plt, fig, ax = fig_col(h)
    steps = [s for s, _ in LADDER]
    styles = {
        "ring": (TEXT, "|"),
        "+F1": (NAVY, "o"),
        "+F2": (BRICK, "s"),
        "+F4": (TEAL, "^"),
    }
    for i, name in enumerate(names):
        for step in steps[1:]:
            for model, alpha, size in (("nccl", 0.35, 3.5), ("alpha_beta", 1.0, 4.5)):
                r = next(
                    r
                    for r in switch
                    if r["app"] == name and r["model"] == model and r["step"] == step
                )
                color, marker = styles[step]
                ax.plot(
                    num(r, "relative"),
                    i,
                    marker=marker,
                    color=color,
                    alpha=alpha,
                    markersize=size,
                    linestyle="none",
                    label=(f"{step}" if model == "alpha_beta" and i == 0 else None),
                )
    ax.axvline(1.0, color=TEXT, linewidth=0.8)
    ax.set_yticks(range(n), labels)
    ax.invert_yaxis()
    ax.set_xlabel("time vs ring only, P = 8 (solid: ideal switch, light: NVLS)")
    legend_top(ax, 3)
    save_fig(fig, out / "fig_suite_switch.pdf")
    plt.close(fig)

    # CC slowdown
    plt, fig, ax = fig_col(1.8)
    w = 0.26
    for j, ((label, _), color) in enumerate(zip(CC, (BRICK, OCHRE, TEAL))):
        vals = [
            num(
                next(r for r in cc if r["app"] == name and r["variant"] == label),
                "slowdown",
            )
            for name in names
        ]
        ax.bar(
            [i + (j - 1) * w for i in range(n)],
            vals,
            width=w,
            color=color,
            label=label,
            **BAR,
        )
    ax.axhline(1.0, color=TEXT, linewidth=0.8)
    lo = min(num(r, "slowdown") for r in cc)
    hi = max(num(r, "slowdown") for r in cc)
    ax.set_ylim(min(0.98, lo - 0.01), hi + 0.02)
    ax.set_xticks(range(n), labels, rotation=30, ha="right")
    ax.set_ylabel("time vs CC off, P = 8")
    legend_top(ax, 3)
    save_fig(fig, out / "fig_suite_cc.pdf")
    plt.close(fig)

    # breakdown, normalized
    plt, fig, ax = fig_col(1.9)
    parts = [
        ("work_us", "work", NAVY),
        ("fixed_us", "fixed per kernel", TEAL),
        ("exposed_comm_us", "exposed comm", BRICK),
        ("idle_us", "idle", OCHRE),
    ]
    bottom = [0.0] * n
    for key, label, color in parts:
        vals = [num(r, key) / num(r, "makespan_us") * 100 for r in breakdown]
        ax.bar(
            range(n), vals, bottom=bottom, color=color, width=0.62, label=label, **BAR
        )
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(n), labels, rotation=30, ha="right")
    ax.set_ylabel("share of time at P = 8 (%)")
    ax.set_ylim(0, 100)
    legend_top(ax, 4)
    save_fig(fig, out / "fig_suite_breakdown.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--apps", default=None, help="comma-separated suite names")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    out = out_dir("suite_eval", args.out)
    files = ("scaling", "traffic", "switch", "cc", "breakdown")
    if args.plot_only:
        plot_all(*(read_csv(out / f"{f}.csv") for f in files), out)
        return
    names = args.apps.split(",") if args.apps else default_apps()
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
