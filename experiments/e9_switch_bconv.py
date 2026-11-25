"""E9: F5, basis conversion in the switch (Milestone G1).

The switch's MAC rate is swept in GPU-equivalents (1 = the calibrated B200's modular
op rate / 2 MACs/s, simfhe/netsim/switch_compute.py), from 0.1x to 100x, under both
latency models and with streaming on and off; flat references are Cerium as
implemented and F1-F4 (policy available). Everything at the calibrated B200.

(a) one broadcast key switch and one hoisted group of 4 at P = 2/4/8: time vs MAC
    rate, the break-even rate and the infinite-rate floor (MACs free), plus a
    sensitivity sweep with the switch step latency halved (fig_e9_ks.pdf at P = 8;
    break_even.csv);
(b) a full bootstrap at P = 8: the same sweep (fig_e9_bootstrap.pdf) and the per-GPU
    split into compute / exposed comm and the switch's busy time
    (fig_e9_breakdown.pdf);
(c) the suite at P = 8 (bootstrap-level kernels, HELR, ResNet-20, transformers):
    time with F5 at 1x / 10x / 100x relative to as implemented (fig_e9_suite.pdf);
(d) total work (GPU ops + 2 x switch MACs) vs P for one key switch, as implemented
    vs F5, relative to one GPU (fig_e9_total_work.pdf);
plus bytes up / down per GPU for one key switch at P = 8: F5 vs AllGather ring vs F1
multicast (bytes_table.csv, bytes_table.tex).

    python -m experiments.e9_switch_bconv [--out DIR] [--plot-only]
"""

import argparse
import math

from matplotlib.ticker import NullFormatter

from experiments.common import (
    BRICK,
    NAVY,
    OCHRE,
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
from simfhe.multigpu.lowering import Trace, bcast_ks
from simfhe.netsim.analytic import time_collective
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.switch_compute import gpu_equivalent_rate
from simfhe.obs import metrics
from simfhe.workloads import bootstrap_cerium, suite

RATES = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)  # GPU-equivalents
MODELS = ("nccl", "alpha_beta")
F14 = {"F1": True, "F2": True, "F3": False, "F4": True, "policy": "available"}
SUITE_APPS = (
    "linear_transform",
    "evalmod",
    "bootstrap",
    "llama_matmul",
    "helr",
    "resnet20",
    "llama_block",
    "bert",
)


FREE = 1e18  # MACs/s: the infinite-rate floor (switch MACs free)


def cfg(P, model, f5=False, rate=None, streaming=True, f14=False, lat_scale=1.0):
    sets = {"system.gpus": P, "system.net.latency_model": model}
    sw = dict(F14) if f14 else {}
    if f5:
        sw["F5"] = True
    if sw:
        sets["system.switch"] = sw
    if rate is not None:
        sets["system.switch_compute"] = {
            "mac_rate_per_s": rate,
            "streaming": streaming,
            "step_latency_scale": lat_scale,
        }
    return calibrated(baseline(**sets))


def gpu_eq():
    _, _, gpu, _ = run.build(calibrated(baseline()))
    return gpu_equivalent_rate(gpu)


def _run(c, build):
    cp, net, gpu, sched = run.build(c)
    tr = Trace(cp)
    build(tr)
    return schedule(tr, net, gpu, sched), tr


def ks_build(rotations):
    return lambda tr: bcast_ks(tr, tr.ciphertext(51), rotations=rotations)


def _ops(tr):
    return sum((e.mults + e.adds) * e.count for e in tr.compute_events)


def sweep(build, Ps, label, unit=1.0):
    """Rows: references (as implemented, F1-F4) and F5 over the rate sweep."""
    eq = gpu_eq()
    rows = []
    for P in Ps:
        for model in MODELS:
            ref = {}
            for name, kw in (("as implemented", {}), ("F1-F4", {"f14": True})):
                res, _ = _run(cfg(P, model, **kw), build)
                ref[name] = res.makespan
                rows.append(
                    {
                        "workload": label,
                        "P": P,
                        "model": model,
                        "variant": name,
                        "rate_gpu_eq": "",
                        "time_us": res.makespan * unit,
                        "relative": res.makespan / ref["as implemented"],
                    }
                )
            for var, streaming, lat_scale in SWEEPS:
                for x in RATES + ("free",):
                    rate = FREE if x == "free" else x * eq
                    c = cfg(P, model, True, rate, streaming, lat_scale=lat_scale)
                    res, _ = _run(c, build)
                    rows.append(
                        {
                            "workload": label,
                            "P": P,
                            "model": model,
                            "variant": var,
                            "rate_gpu_eq": x,
                            "time_us": res.makespan * unit,
                            "relative": res.makespan / ref["as implemented"],
                        }
                    )
    return rows


SWEEPS = (  # (variant, streaming, step latency scale)
    ("F5 streaming", True, 1.0),
    ("F5 store-forward", False, 1.0),
    ("F5 streaming, half step latency", True, 0.5),
)


BUILDS = {
    "bcast_ks": ks_build(1),
    "hoisted4": ks_build(4),
    "bootstrap": lambda tr: bootstrap_cerium.bootstrap(tr),
}


def bisect_rate(wl, P, model, var, x0, x1, ref_us, rel=1e-4):
    """The rate (B200-eq) where F5's time equals as implemented, by bisection in
    log(rate) inside the grid bracket [x0, x1] (time falls with the rate)."""
    streaming, lat_scale = next((s, l) for v, s, l in SWEEPS if v == var)
    eq = gpu_eq()
    lo, hi = math.log(x0), math.log(x1)
    while hi - lo > rel:
        mid = 0.5 * (lo + hi)
        c = cfg(P, model, True, math.exp(mid) * eq, streaming, lat_scale=lat_scale)
        t = _run(c, BUILDS[wl])[0].makespan
        lo, hi = (mid, hi) if t > ref_us else (lo, mid)
    return math.exp(0.5 * (lo + hi))


def break_even(rows, exact=True):
    """Smallest rate where F5 matches as implemented (bisection on the rate inside
    the grid bracket; the grid only brackets it, and its log interpolation is kept
    as break_even_grid_interp), and the infinite-rate floor (switch MACs free)
    that latency and data alone leave."""
    out = []
    keys = {(r["workload"], r["P"], r["model"], r["variant"]) for r in rows}
    for wl, P, model, var in sorted(keys, key=str):
        if not var.startswith("F5"):
            continue
        sel = [
            r
            for r in rows
            if (r["workload"], r["P"], r["model"], r["variant"]) == (wl, P, model, var)
        ]
        floor = next(float(r["relative"]) for r in sel if r["rate_gpu_eq"] == "free")
        pts = sorted(
            (float(r["rate_gpu_eq"]), float(r["relative"]))
            for r in sel
            if r["rate_gpu_eq"] != "free"
        )
        be, grid = "", ""
        ref = next(
            float(r["time_us"])
            for r in rows
            if (r["workload"], r["P"], r["model"], r["variant"])
            == (wl, P, model, "as implemented")
        )
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if y0 > 1.0 >= y1:
                f = (y0 - 1.0) / (y0 - y1)
                grid = math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0)))
                be = bisect_rate(wl, int(P), model, var, x0, x1, ref) if exact else grid
                break
        if be == "" and pts and pts[0][1] <= 1.0:
            be = f"<={pts[0][0]}"
        best = min(y for _, y in pts) if pts else ""
        out.append(
            {
                "workload": wl,
                "P": P,
                "model": model,
                "variant": var,
                "break_even_gpu_eq": be if be != "" else "never (in 0.1-100x)",
                "break_even_grid_interp": grid,
                "best_relative": best,
                "floor_relative_macs_free": floor,
            }
        )
    return out


def bootstrap_breakdown():
    """Bootstrap at P = 8: per-GPU compute, exposed comm and switch busy time."""
    eq = gpu_eq()
    rows = []
    for model in MODELS:
        variants = [("as implemented", cfg(8, model))]
        variants += [(f"F5 {x}x", cfg(8, model, True, x * eq)) for x in (1, 10, 100)]
        for name, c in variants:
            res, tr = _run(c, lambda tr: bootstrap_cerium.bootstrap(tr))
            s = metrics.summary(res)
            bd = s["breakdown_mean_us"]
            rows.append(
                {
                    "model": model,
                    "variant": name,
                    "makespan_us": res.makespan,
                    "compute_us": bd["compute"],
                    "exposed_comm_us": bd["exposed_comm"],
                    "idle_us": bd["wait"] + bd["imbalance"],
                    "switch_busy_us": s["switch_compute"]["busy_us"],
                    "gpu_ops_G": _ops(tr) / 1e9,
                    "switch_macs_G": s["switch_compute"]["macs"] / 1e9,
                }
            )
    return rows


def suite_rows():
    eq = gpu_eq()
    rows = []
    for name in SUITE_APPS:
        app = suite.SUITE[name]
        for model in MODELS:
            ref, _ = _run(cfg(8, model), lambda tr, n=name: suite.build_app(tr, n))
            f14, _ = _run(
                cfg(8, model, f14=True), lambda tr, n=name: suite.build_app(tr, n)
            )
            rows.append(
                {
                    "app": name,
                    "label": app.label,
                    "model": model,
                    "variant": "F1-F4",
                    "relative": f14.makespan / ref.makespan,
                    "switch_macs": 0,
                }
            )
            for x in (1, 10, 100):
                res, _ = _run(
                    cfg(8, model, True, x * eq),
                    lambda tr, n=name: suite.build_app(tr, n),
                )
                rows.append(
                    {
                        "app": name,
                        "label": app.label,
                        "model": model,
                        "variant": f"F5 {x}x",
                        "relative": res.makespan / ref.makespan,
                        "switch_macs": metrics.summary(res)["switch_compute"]["macs"],
                    }
                )
        print(f"{name}: done", flush=True)
    return rows


def total_work_rows():
    rows = []
    one = None
    for P in (1, 2, 4, 8, 16):
        for f5 in (False, True):
            c = cfg(P, "nccl", f5)
            cp, net, gpu, sched = run.build(c)
            tr = Trace(cp)
            bcast_ks(tr, tr.ciphertext(51))
            gpu_ops = _ops(tr)
            sw = 2 * sum(e.macs for e in tr.switch_events)
            if one is None:
                one = gpu_ops
            rows.append(
                {
                    "P": P,
                    "variant": "F5" if f5 else "as implemented",
                    "gpu_ops_rel": gpu_ops / one,
                    "switch_ops_rel": sw / one,
                    "total_rel": (gpu_ops + sw) / one,
                }
            )
    return rows


def bytes_rows():
    """One broadcast key switch at P = 8: bytes up (GPU -> fabric) and down (fabric ->
    GPU), the busiest GPU and all GPUs, for the AllGather as a ring, as an F1
    multicast, and for F5's two switch BConvs."""
    rows = []
    for label, sets in (
        ("AllGather, ring", {"system.collective_algorithm": {"allgather": "ring"}}),
        ("AllGather, F1 multicast", {"system.switch": {"F1": True}}),
    ):
        c = calibrated(baseline(**{"system.gpus": 8, **sets}))
        cp, net, gpu, sched = run.build(c)
        tr = Trace(cp)
        bcast_ks(tr, tr.ciphertext(51))
        t = time_collective(tr.comm_events[0], net, cp)
        rows.append(
            {
                "scheme": label,
                "algorithm": t.algorithm,
                "up_MiB_max_gpu": max(t.volume.send) / 2**20,
                "down_MiB_max_gpu": max(t.volume.recv) / 2**20,
                "up_MiB_all": sum(t.volume.send) / 2**20,
                "down_MiB_all": sum(t.volume.recv) / 2**20,
            }
        )
    c = cfg(8, "nccl", True, 1e13)
    cp, net, gpu, sched = run.build(c)
    tr = Trace(cp)
    bcast_ks(tr, tr.ciphertext(51))
    lb = cp.limb_bytes
    up = [sum(x) for x in zip(*(e.up_limbs for e in tr.switch_events))]
    down = [sum(x) for x in zip(*(e.down_limbs for e in tr.switch_events))]
    rows.append(
        {
            "scheme": "F5, ModUp + ModDown in the switch",
            "algorithm": "switch_bconv",
            "up_MiB_max_gpu": max(up) * lb / 2**20,
            "down_MiB_max_gpu": max(down) * lb / 2**20,
            "up_MiB_all": sum(up) * lb / 2**20,
            "down_MiB_all": sum(down) * lb / 2**20,
        }
    )
    return rows


# -- figures ---------------------------------------------------------------------------

STYLE = {
    "F5 streaming": (NAVY, "-", "o"),
    "F5 store-forward": (NAVY, "--", "s"),
}
REF = {"as implemented": (TEXT, "-"), "F1-F4": (BRICK, (0, (2, 1.2)))}


def _sweep_panels(rows, wl, P, path, ylabel):
    plt, fig, _ = fig_col(1.75)
    fig.clf()
    axes = fig.subplots(1, 2, sharey=True)
    shown = ("F5 streaming", "F5 store-forward", "as implemented", "F1-F4")
    sel = [
        num(r, "relative")
        for r in rows
        if r["workload"] == wl
        and int(num(r, "P")) == P
        and r["rate_gpu_eq"] != "free"
        and r["variant"] in shown
    ]
    lo, hi = min(sel) * 0.92, max(sel) * 1.08
    for ax, model in zip(axes, MODELS):
        rs = [
            r
            for r in rows
            if r["workload"] == wl and int(num(r, "P")) == P and r["model"] == model
        ]
        for var, (color, ls, mk) in STYLE.items():
            pts = sorted(
                (num(r, "rate_gpu_eq"), num(r, "relative"))
                for r in rs
                if r["variant"] == var and r["rate_gpu_eq"] != "free"
            )
            ax.plot(
                [x for x, _ in pts],
                [y for _, y in pts],
                ls,
                color=color,
                marker=mk,
                markersize=2.8,
                lw=1.0,
                label=var,
            )
        for var, (color, ls) in REF.items():
            y = next(num(r, "relative") for r in rs if r["variant"] == var)
            # F1-F4 sits within 2% of as implemented: draw it on top, heavier
            heavy = var == "F1-F4"
            ax.axhline(
                y,
                color=color,
                ls=ls,
                lw=1.4 if heavy else 0.9,
                zorder=3 if heavy else 2,
                label=var,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        yt = [y for y in (0.5, 0.6, 0.8, 1, 1.5, 2, 3, 4) if lo <= y <= hi]
        ax.set_yticks(yt, [f"{y:g}" for y in yt])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(lo, hi)
        ax.set_xlabel("MAC rate (B200 equiv.)")
        ax.text(
            0.97,
            0.95,
            model.replace("_", "-"),
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
    axes[0].set_ylabel(ylabel)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        borderaxespad=0.0,
        handlelength=1.8,
        columnspacing=0.8,
        fontsize=6.5,
    )
    save_fig(fig, path, rect=(0, 0, 1, 1 - 0.26 / 1.75))
    plt.close(fig)


def plot(out, ks, boot, bd, st, tw):
    _sweep_panels(ks, "bcast_ks", 8, out / "fig_e9_ks.pdf", "Time vs as implemented")
    _sweep_panels(
        boot, "bootstrap", 8, out / "fig_e9_bootstrap.pdf", "Time vs as implemented"
    )

    # bootstrap breakdown (alpha-beta and nccl side by side)
    plt, fig, _ = fig_col(1.75)
    fig.clf()
    axes = fig.subplots(1, 2, sharey=True)
    parts = [
        ("compute_us", "GPU compute", NAVY),
        ("exposed_comm_us", "exposed comm", BRICK),
        ("idle_us", "idle", OCHRE),
    ]
    for ax, model in zip(axes, MODELS):
        rs = [r for r in bd if r["model"] == model]
        x = range(len(rs))
        bottom = [0.0] * len(rs)
        for key, label, color in parts:
            vals = [num(r, key) / 1e3 for r in rs]
            ax.bar(
                x,
                vals,
                bottom=bottom,
                color=color,
                width=0.6,
                label=label,
                edgecolor="black",
                linewidth=0.6,
            )
            bottom = [b + v for b, v in zip(bottom, vals)]
        sw = [num(r, "switch_busy_us") / 1e3 for r in rs]
        ax.plot(x, sw, "D", color=TEAL, markersize=3.5, label="switch busy")
        ax.set_xticks(
            list(x),
            [r["variant"].replace("as implemented", "as impl.") for r in rs],
            rotation=30,
            ha="right",
        )
        ax.text(
            0.97,
            0.95,
            model.replace("_", "-"),
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
    axes[0].set_ylabel("Bootstrap, P = 8 (ms)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        borderaxespad=0.0,
        handlelength=1.4,
        columnspacing=0.8,
        fontsize=6.5,
    )
    save_fig(fig, out / "fig_e9_breakdown.pdf", rect=(0, 0, 1, 1 - 0.22 / 1.75))
    plt.close(fig)

    # suite dot plot
    names = list(dict.fromkeys(r["app"] for r in st))
    labels = [next(r["label"] for r in st if r["app"] == a) for a in names]
    n = len(names)
    h_in = 0.75 + 0.15 * n
    plt, fig, ax = fig_col(h_in)
    ax.set_yticks(range(n), labels)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    marks = {
        "F1-F4": (BRICK, "s"),
        "F5 1x": (OCHRE, "o"),
        "F5 10x": (TEAL, "^"),
        "F5 100x": (NAVY, "x"),
    }
    handles, hl = [], []
    XMAX = 1.6  # points beyond are drawn at the edge with their value (fhe-sim)
    for var, (color, mk) in marks.items():
        for model, alpha in (("nccl", 0.35), ("alpha_beta", 1.0)):
            xs = [
                num(
                    next(
                        r
                        for r in st
                        if r["app"] == a and r["model"] == model and r["variant"] == var
                    ),
                    "relative",
                )
                for a in names
            ]
            xc = [min(x, XMAX) for x in xs]
            hd = ax.plot(xc, range(n), mk, color=color, alpha=alpha, markersize=4)[0]
            for i, x in enumerate(xs):
                if x > XMAX:
                    ax.annotate(
                        f"{x:.2f}",
                        (XMAX, i),
                        xytext=(-4, 3.5),
                        textcoords="offset points",
                        ha="right",
                        fontsize=5.5,
                        color=color,
                        alpha=max(alpha, 0.6),
                    )
            if model == "alpha_beta":
                handles.append(hd)
                hl.append(var)
    handles.append(ax.plot([], [], "o", color=TEXT, alpha=0.35, markersize=4)[0])
    hl.append("light = nccl")
    ax.axvline(1.0, color=TEXT, linewidth=0.6)
    xs_all = [num(r, "relative") for r in st]
    ax.set_xlim(min(xs_all) - 0.03, min(max(xs_all), XMAX) + 0.04)
    ax.set_xlabel("Time vs as implemented, P = 8 (solid: alpha-beta)")
    fig.legend(
        handles,
        hl,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=5,
        borderaxespad=0.0,
        handlelength=1.0,
        columnspacing=0.6,
        fontsize=6.5,
    )
    save_fig(fig, out / "fig_e9_suite.pdf", rect=(0, 0, 1, 1 - 0.24 / h_in))
    plt.close(fig)

    # total work vs P
    plt, fig, ax = fig_col(1.6)
    for var, color, mk in (("as implemented", BRICK, "s"), ("F5", NAVY, "o")):
        rs = [r for r in tw if r["variant"] == var]
        ax.plot(
            [int(num(r, "P")) for r in rs],
            [num(r, "total_rel") for r in rs],
            "-",
            marker=mk,
            color=color,
            lw=1.1,
            markersize=3.5,
            label=f"{var}: GPUs + switch",
        )
        if var == "F5":
            ax.plot(
                [int(num(r, "P")) for r in rs],
                [num(r, "gpu_ops_rel") for r in rs],
                "--",
                marker=mk,
                color=color,
                mfc="white",
                lw=1.0,
                markersize=3.5,
                label="F5: GPUs only",
            )
    ax.axhline(1.0, color=TEXT, lw=0.6)
    ax.set_xscale("log", base=2)
    ps = sorted({int(num(r, "P")) for r in tw})
    ax.set_xticks(ps, [str(p) for p in ps])
    ax.minorticks_off()
    ax.set_xlabel("GPUs")
    ax.set_ylabel("Key-switch ops vs 1 GPU")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.8)
    save_fig(fig, out / "fig_e9_total_work.pdf")
    plt.close(fig)


def latex_bytes(rows):
    lines = [
        "% Generated by python -m experiments.e9_switch_bconv",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "One key switch, P = 8 & \\multicolumn{2}{c}{Busiest GPU (MiB)} & "
        "\\multicolumn{2}{c}{All GPUs (MiB)} \\\\",
        " & up & down & up & down \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['scheme']} & {r['up_MiB_max_gpu']:.2f} & {r['down_MiB_max_gpu']:.2f} & "
            f"{r['up_MiB_all']:.1f} & {r['down_MiB_all']:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


FILES = ("ks_sweep", "bootstrap_sweep", "bootstrap_breakdown", "suite", "total_work")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    out = out_dir("e9_switch_bconv", args.out)
    if args.plot_only:
        plot(out, *(read_csv(out / f"{f}.csv") for f in FILES))
        return
    ks = sweep(ks_build(1), (2, 4, 8), "bcast_ks") + sweep(
        ks_build(4), (2, 4, 8), "hoisted4"
    )
    boot = sweep(lambda tr: bootstrap_cerium.bootstrap(tr), (8,), "bootstrap")
    bd = bootstrap_breakdown()
    st = suite_rows()
    tw = total_work_rows()
    by = bytes_rows()
    be = break_even(ks + boot)
    data = dict(zip(FILES, (ks, boot, bd, st, tw)))
    for f, rows in data.items():
        write_csv(out / f"{f}.csv", rows)
    write_csv(out / "break_even.csv", be)
    write_csv(out / "bytes_table.csv", by)
    (out / "bytes_table.tex").write_text(latex_bytes(by))
    write_meta(
        out,
        "e9_switch_bconv",
        {"rates_gpu_eq": RATES, "models": MODELS, "gpu_eq_macs_per_s": gpu_eq()},
        {"break_even": be, "bytes": by},
        argv,
    )
    plot(out, ks, boot, bd, st, tw)
    for r in be:
        print(r)
    for r in by:
        print(r)
    for r in tw:
        print(r)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
