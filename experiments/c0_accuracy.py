"""C0: accuracy of the bootstrap-time model across GPU counts, and its calibration.

Each candidate mechanism adds one parameter theta to the model. For every mechanism,
the scale s is calibrated on the 1-GPU B200 bootstrap (14.5 ms) and theta is fitted on
one more GPU count; the other counts are held out (Cerium Table 1: 14.5 / 9.9 / 8.2 /
7.5 ms at P = 1/2/4/8).

Mechanisms:
- baseline: kernel_fixed_us = 0.5 us per event, no extra parameter;
- M1  fixed per-kernel cost, per fused event (kernel_fixed_us; launch_per = event);
- M1k the same, charged per sub-kernel (launch_per = kernel);
- M2  small-kernel efficiency limbs / (limbs + k) (small_kernel_k);
- M3  NCCL latency multiplier (net.latency_scale);
- M4  fixed overhead per collective (net.collective_overhead_us).

Protocol (a): fit theta on P = 8, predict P = 2 and 4. Protocol (b): leave one out
over {2, 4, 8}. Also: fixed-value rows (the probe's grid), the held-out multi-GPU
ladder against Cerium Fig. 13a, and the per-GPU split into fixed per-kernel time vs
work time.

    python -m experiments.c0_accuracy [--out DIR]
"""

import argparse

from experiments.common import (
    BRICK,
    CERIUM_B200_MS,
    NAVY,
    OCHRE,
    TEAL,
    TEXT,
    baseline,
    bootstrap_run,
    fit_param,
    out_dir,
    fig_col,
    legend_top,
    num,
    read_csv,
    predict,
    save_fig,
    scale_for,
    with_gpu,
    with_scale,
    write_csv,
    write_meta,
)

GPUS = (1, 2, 4, 8)
BASE_FIXED = 0.5  # the pre-C0 default


def cfg_for(mech, P, theta):
    # Fits start from the raw (uncalibrated) preset.
    cfg = baseline(**{"system.gpus": P, "system.gpu": "b200"})
    if mech == "baseline":
        return with_gpu(cfg, kernel_fixed_us=BASE_FIXED, launch_per="event")
    if mech == "M1":
        return with_gpu(cfg, kernel_fixed_us=theta, launch_per="event")
    if mech == "M1k":
        return with_gpu(cfg, kernel_fixed_us=theta, launch_per="kernel")
    cfg = with_gpu(cfg, kernel_fixed_us=BASE_FIXED, launch_per="event")
    if mech == "M2":
        return with_gpu(cfg, small_kernel_k=theta)
    if mech == "M3":
        cfg["system"]["net"] = {**cfg["system"].get("net", {}), "latency_scale": theta}
        return cfg
    if mech == "M4":
        cfg["system"]["net"] = {
            **cfg["system"].get("net", {}),
            "collective_overhead_us": theta,
        }
        return cfg
    raise KeyError(mech)


MECHS = {
    # name: (label, theta name, unit, search range)
    "baseline": ("baseline (0.5 us/event)", None, "", None),
    "M1": ("M1 fixed cost per kernel group", "kernel_fixed_us", "us", (0.0, 20.0)),
    "M1k": ("M1k fixed cost per sub-kernel", "kernel_fixed_us", "us", (0.0, 12.0)),
    "M2": ("M2 small-kernel efficiency", "small_kernel_k", "limbs", (0.0, 64.0)),
    "M3": ("M3 NCCL latency multiplier", "latency_scale", "x", (1.0, 12.0)),
    "M4": ("M4 overhead per collective", "collective_overhead_us", "us", (0.0, 400.0)),
}
GRID = [  # fixed-value rows (the reviewer's probe)
    ("M1", 3.0),
    ("M1", 4.0),
    ("M1", 5.0),
    ("M2", 10.0),
    ("M2", 15.0),
    ("M3", 2.0),
    ("M3", 3.0),
    ("M4", 20.0),
]


def row(mech, theta, s, pred, fit_on, kind):
    label, tname, unit, _ = MECHS[mech]
    r = {
        "mechanism": mech,
        "label": label,
        "kind": kind,
        "fit_on": fit_on,
        "param": tname or "",
        "theta": theta,
        "unit": unit,
        "scale": s,
    }
    for P in GPUS:
        r[f"pred_ms_P{P}"] = pred[P]
        r[f"err_pct_P{P}"] = 100 * (pred[P] / CERIUM_B200_MS[P] - 1)
    held = [P for P in (2, 4, 8) if P != fit_on]
    r["max_abs_err_heldout_pct"] = max(abs(r[f"err_pct_P{P}"]) for P in held)
    return r


def accuracy_rows():
    rows = []
    pred, s = predict(lambda P: cfg_for("baseline", P, None))
    rows.append(row("baseline", None, s, pred, 1, "baseline"))
    fits = {}
    for mech, (_, _, _, rng) in MECHS.items():
        if rng is None:
            continue
        for fit_on in (8, 2, 4):
            try:
                theta, s = fit_param(
                    lambda P, t, m=mech: cfg_for(m, P, t), *rng, fit_on
                )
            except ValueError as e:
                rows.append(
                    {
                        "mechanism": mech,
                        "label": MECHS[mech][0],
                        "kind": "fit" if fit_on == 8 else "leave-one-out",
                        "fit_on": fit_on,
                        "note": f"no fit: {e}",
                    }
                )
                continue
            pred, s = predict(lambda P, t=theta, m=mech: cfg_for(m, P, t))
            kind = "fit P1+P8" if fit_on == 8 else f"leave-one-out P1+P{fit_on}"
            rows.append(row(mech, theta, s, pred, fit_on, kind))
            if fit_on == 8:
                fits[mech] = theta
    for mech, theta in GRID:
        pred, s = predict(lambda P, t=theta, m=mech: cfg_for(m, P, t))
        rows.append(row(mech, theta, s, pred, 1, "fixed value"))
    return rows, fits


def ladder_rows(fits):
    """Held-out: Cerium Fig. 13a ratios vs each fitted mechanism at P = 8."""
    rows = []
    for mech, theta in fits.items():
        s = scale_for(cfg_for(mech, 1, theta))
        for label, wl, cerium in (
            (
                "single stream",
                {"evalmod_streams": 1, "allreduce_merge": "off"},
                1 / 1.2,
            ),
            (
                "+2 EvalMod streams",
                {"evalmod_streams": 2, "allreduce_merge": "off"},
                1.45,
            ),
        ):
            res, _ = bootstrap_run(with_scale(cfg_for(mech, 8, theta), s), **wl)
            ms = res.makespan / 1000
            rows.append(
                {
                    "mechanism": mech,
                    "theta": theta,
                    "step": label,
                    "ms": ms,
                    "speedup_vs_1gpu": 14.5 / ms,
                    "cerium_speedup_vs_1gpu": cerium,
                }
            )
    return rows


def split_rows(c):
    """Per-GPU time split into fixed per-kernel time, work time, exposed comm, idle."""
    s = scale_for(cfg_for("M1", 1, c))
    rows = []
    from simfhe.obs import metrics

    for P in GPUS:
        res, tr = bootstrap_run(with_scale(cfg_for("M1", P, c), s))
        gpu = res.gpu
        bd = metrics.gpu_breakdown(res)
        n = len(bd)
        fixed = sum(gpu.fixed_us(e) for e in tr.compute_events) / n
        work = sum(gpu.work_us(e) for e in tr.compute_events) / n
        exposed = sum(b["exposed_comm"] for b in bd.values()) / n
        idle = sum(b["wait"] + b["imbalance"] for b in bd.values()) / n
        events = max(sum(1 for e in tr.compute_events if e.gpu == g) for g in res.gpus)
        rows.append(
            {
                "P": P,
                "makespan_ms": res.makespan / 1000,
                "fixed_ms": fixed / 1000,
                "work_ms": work / 1000,
                "exposed_comm_ms": exposed / 1000,
                "idle_ms": idle / 1000,
                "fixed_share": fixed / res.makespan,
                "events_per_gpu": events,
            }
        )
    return rows


def plot_figs(rows, out):
    """fig_accuracy.pdf (single column): error vs P, fitted on P = 1 and 8."""
    plt, fig, ax = fig_col(1.9)
    ax.axhspan(-10, 10, color="#efeeea", zorder=0)
    ax.text(1.05, 8.5, "within 10%", fontsize=7, color=TEXT, va="top")
    ax.axhline(0, color=TEXT, linewidth=0.8)
    styles = {
        "baseline": ("roofline", TEXT, "x", "--"),
        "M1": ("M1", NAVY, "o", "-"),
        "M2": ("M2", BRICK, "s", "-"),
        "M3": ("M3", TEAL, "^", "-"),
        "M4": ("M4", OCHRE, "D", "-"),
    }
    for mech, (name, color, marker, ls) in styles.items():
        kind = "baseline" if mech == "baseline" else "fit P1+P8"
        r = next(x for x in rows if x["mechanism"] == mech and x.get("kind") == kind)
        ys = [num(r, f"err_pct_P{P}") for P in GPUS]
        ax.plot(
            GPUS,
            ys,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.2,
            markersize=3.8,
            label=name,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(GPUS, [str(p) for p in GPUS])
    ax.set_xlabel("GPUs (fit on 1 and 8)")
    ax.set_ylabel("error vs Cerium (%)")
    ax.set_ylim(-26, 12)
    legend_top(ax, 5)
    save_fig(fig, out / "fig_accuracy.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the CSV")
    args = ap.parse_args(argv)
    out = out_dir("c0_accuracy", args.out)
    if args.plot_only:
        plot_figs(read_csv(out / "accuracy.csv"), out)
        return
    rows, fits = accuracy_rows()
    c = fits["M1"]
    ladder = ladder_rows(fits)
    split = split_rows(c)
    write_csv(out / "accuracy.csv", rows)
    write_csv(out / "ladder_heldout.csv", ladder)
    write_csv(out / "fixed_vs_work.csv", split)
    plot_figs(rows, out)
    m1 = next(r for r in rows if r["mechanism"] == "M1" and r["kind"] == "fit P1+P8")
    p1 = split[0]
    summary = {
        "calibration": {
            "kernel_fixed_us": c,
            "launch_per": "event",
            "scale": m1["scale"],
            "fit_on": [1, 8],
            "held_out": [2, 4],
        },
        "M1_errors_pct": {P: m1[f"err_pct_P{P}"] for P in GPUS},
        "fitted": {k: v for k, v in fits.items()},
        "max_abs_heldout_err_pct": {
            r["mechanism"]: r["max_abs_err_heldout_pct"]
            for r in rows
            if r.get("kind") in ("baseline", "fit P1+P8")
        },
        "plausibility": {
            "fixed_share_P1": p1["fixed_share"],
            "events_per_gpu_P1": p1["events_per_gpu"],
            "fixed_share_P8": split[-1]["fixed_share"],
            "cerium_graph_gain_us_per_kernel": 14.5e3 * 0.07 / 472,
            "note": "kernel_fixed_us is per fused event (Cerium-like kernel group); "
            "graphs already removed about 2.1 us per kernel in Cerium, so this "
            "is the cost that remains (graph node gap, small-grid ramp/tail).",
        },
        "ladder_heldout": ladder,
    }
    write_meta(out, "c0_accuracy", {"mechanisms": MECHS, "grid": GRID}, summary, argv)
    for r in rows:
        if "err_pct_P2" in r:
            print(
                f"{r['mechanism']:8s} {r['kind']:22s} theta={r['theta']} "
                + " ".join(f"P{P}:{r[f'err_pct_P{P}']:+.1f}%" for P in GPUS)
            )
        else:
            print(r)
    print(ladder)
    print(split)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
