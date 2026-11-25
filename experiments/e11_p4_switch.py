"""E11 (branch p4-switch): what if the switch were P4-programmable?

A research prototype, first order (simfhe/netsim/p4.py lists assumptions A1-A6; all
are knobs under system.p4). Outputs in results/e11_p4/:

(a) profiles.csv: six workloads at P = 8 (bootstrap, EvalMod, HELR, Stats (ext.),
    Llama decode (what-if), Llama-3-8B prefill) under ring only, NCCL as implemented
    (NVLS), E5's ideal alpha-beta switch (rings, F1 + F2 + F4, policy available) with
    Cerium's host stack (serialized collectives, staging copies), and the P4
    variants, all with that host stack:
    - P4-RMT F1 + F2 + F4;
    - P4-RMT F1-F4 (F3 in two passes; not needed: P q < 2^32 for P <= 16);
    - P4-RMT F1 + F2 + F4 + F7 (the main P4 configuration);
    - P4 + extern F1 + F2 + F4 + F7 + F5 at 1 and 10 B200-eq;
    - the main configuration at agg_rate_fraction 0.1;
    and a matched pair with the zero-copy, unserialized host stack: the idealized
    switch baseline vs the main P4 configuration.
    Columns: time, relative to ring and to NVLS, exposed comm, and the critical
    path's compute / latency / data / staging / switch split. fig_e11_profiles.pdf.
(b) sweep.csv: bootstrap time relative to NVLS for call_latency_us x
    agg_rate_fraction (main configuration), and bound.csv: the closed-form check
    T_NVLS - sum over the NVLS critical path's collectives of max(0, alpha_j - c)
    against P4-RMT F1 + F2 + F4 (no F7) at full aggregation rate.
    fig_e11_sweep.pdf.
(c) f5.csv: F5 with P4 + extern: one broadcast key switch at P = 8, the MAC rate at
    which it matches NCCL as implemented (bisection), per call latency; and the
    bootstrap relative to NVLS at 10 B200-eq. fig_e11_f5.pdf.
(d) suite.csv: all 21 workloads (Cerium's 13 + the 8 extra) at P = 8 under the
    main P4 configuration (3 us calls), the ideal switch (same host stack) and NVLS.
    fig_e11_suite.pdf.
(e) scaleout.csv: 16 B200s as 2 servers of 8 (b200x16), 4 of 4 and 8 of 2
    (what-ifs; one 50 GB/s NIC per GPU), bootstrap, and the QKV projection on
    b200x16: flat rings, best (hierarchical / HD), best + a P4 ToR (scale-out), best
    + P4 at both levels with the main P4 features (F1 + F2 + F4 + F7).
    fig_e11_scaleout.pdf.
(f) sizing.csv: register memory and arrival skew: the aggregation bandwidth cap
    reg_bytes / (slot loop + skew), the bootstrap time vs skew, and multicast groups
    per app (E7). fig_e11_sizing.pdf.
l2.csv: the L2 packet model (simfhe/netsim/packet.py) on the bootstrap's P4 calls
    (multicast at the 4 KiB MTU, reductions in 256 B packets) vs the L1 P4 time
    without the call latency.

    python -m experiments.e11_p4_switch [--out DIR] [--plot-only] [--talk]

--talk also writes 16:9 slide versions into <out>/talk/ (experiments/common.py
slide mode).
"""

import argparse
import math
import os
import warnings

from experiments.common import (
    BRICK,
    NAVY,
    OCHRE,
    PLUM,
    TEAL,
    TEXT,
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
from simfhe.multigpu.lowering import Trace, bcast_ks
from simfhe.netsim.analytic import time_collective
from simfhe.netsim.p4 import P4Switch
from simfhe.netsim.packet import SwitchHW, run_collective
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.switch_compute import gpu_equivalent_rate
from simfhe.obs import metrics
from experiments.suite_eval import label_of
from simfhe.workloads import suite

RING = {"allgather": "ring", "reducescatter": "ring", "allreduce": "ring"}
BEST = {"allgather": "best", "reducescatter": "best", "allreduce": "best"}
F124 = {"F1": True, "F2": True, "F3": False, "F4": True, "policy": "available"}
F1234 = dict(F124, F3=True)
PROFILE_APPS = (
    "bootstrap",
    "evalmod",
    "helr",
    "enc_stats",
    "llama_decode",
    "llama_block",
)
LATENCIES = (1.0, 2.0, 3.0, 5.0, 10.0, 25.0)
AGG = (1.0, 0.5, 0.25, 0.1, 0.03)
F5_LATENCIES = (1.0, 3.0, 10.0, 25.0)
SKEWS = (0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0)
SERVERS = ((2, "b200x16"), (4, "b200x16_4srv"), (8, "b200x16_8srv"))  # all P = 16


def gpu_eq():
    _, _, gpu, _ = run.build(calibrated(baseline()))
    return gpu_equivalent_rate(gpu)


ZERO_COPY = {
    "system.schedule.serialize_collectives": False,
    "system.schedule.staging_copies": False,
}
MAIN = "P4-RMT F1+F2+F4 + F7"  # the main P4 configuration (F3 off: P q < 2^32)
IDEAL = "ideal switch F1+F2+F4"


def ideal_cfg(**extra):
    """E5's idealized switch with Cerium's host stack: alpha-beta latency, rings,
    F1 + F2 + F4 (policy available), collectives serialized, staging copies."""
    sets = {
        "system.net.latency_model": "alpha_beta",
        "system.switch": dict(F124),
        **extra,
    }
    return calibrated(baseline("ring_only", **sets))


def variants():
    """(label, config) of profile (a)."""
    eq = gpu_eq()

    def p4(sw, base="p4_rmt", extra=None, **p4set):
        sets = {"system.switch": dict(sw), **(extra or {})}
        sets.update({f"system.p4.{k}": v for k, v in p4set.items()})
        return calibrated(baseline(base, **sets))

    main = dict(F124, F7=True)
    return [
        ("ring only", calibrated(baseline(**{"system.collective_algorithm": RING}))),
        ("NVLS (as implemented)", calibrated(baseline())),
        (IDEAL, ideal_cfg()),
        ("P4-RMT F1+F2+F4", p4(F124)),
        ("P4-RMT F1-F4 (F3 2-pass)", p4(F1234)),
        (MAIN, p4(main)),
        ("P4+extern +F5 1x", p4(dict(main, F5=True), "p4_extern", mac_rate_per_s=eq)),
        (
            "P4+extern +F5 10x",
            p4(dict(main, F5=True), "p4_extern", mac_rate_per_s=10 * eq),
        ),
        (MAIN + ", agg 0.1", p4(main, agg_rate_fraction=0.1)),
        # the same comparison with the zero-copy, unserialized host stack
        ("ideal, zero-copy unserialized", calibrated(baseline("idealized_switch"))),
        (MAIN + ", zero-copy unserialized", p4(main, extra=ZERO_COPY)),
    ]


def main_cfg(**p4set):
    """The main P4 configuration: P4-RMT, F1 + F2 + F4 + F7 (F3 off), 3 us calls."""
    sets = {"system.switch": dict(F124, F7=True)}
    sets.update({f"system.p4.{k}": v for k, v in p4set.items()})
    return calibrated(baseline("p4_rmt", **sets))


def run_app(cfg, app):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    suite.build_app(tr, app)
    return schedule(tr, net, gpu, sched), tr


def profile_rows():
    rows = []
    vs = variants()
    for app in PROFILE_APPS:
        times = {}
        for label, cfg in vs:
            res, tr = run_app(cfg, app)
            s = metrics.summary(res)
            cpc = s["critical_path_us"]
            times[label] = res.makespan
            rows.append(
                {
                    "app": app,
                    "label": suite.SUITE[app].label,
                    "variant": label,
                    "time_us": res.makespan,
                    "exposed_comm_us": s["breakdown_mean_us"]["exposed_comm"],
                    "cp_compute_us": cpc.get("compute", 0.0),
                    "cp_latency_us": cpc.get("comm_latency", 0.0),
                    "cp_data_us": cpc.get("comm_bandwidth", 0.0),
                    "cp_staging_us": cpc.get("comm_staging", 0.0),
                    "cp_switch_us": cpc.get("switch_bconv", 0.0),
                }
            )
        for r in rows[-len(vs) :]:
            r["rel_ring"] = r["time_us"] / times["ring only"]
            r["rel_nvls"] = r["time_us"] / times["NVLS (as implemented)"]
    return rows


def sweep_rows():
    t_nvls = run_app(calibrated(baseline()), "bootstrap")[0].makespan
    rows = []
    for c in LATENCIES:
        for a in AGG:
            t = run_app(main_cfg(call_latency_us=c, agg_rate_fraction=a), "bootstrap")
            rows.append(
                {
                    "call_latency_us": c,
                    "agg_rate_fraction": a,
                    "time_us": t[0].makespan,
                    "rel_nvls": t[0].makespan / t_nvls,
                }
            )
    return rows


def bound_rows():
    """The closed-form latency bound vs the simulated P4 (F1 + F2 + F4)."""
    res, tr = run_app(calibrated(baseline()), "bootstrap")
    cp_colls = [
        (res.timings[e].latency_us, res.event(e).count)
        for e in metrics.critical_path(res)
        if e in res.timings
    ]
    rows = []
    for c in LATENCIES:
        bound = sum(max(0.0, a - c) * n for a, n in cp_colls)
        sets = {"system.switch": dict(F124), "system.p4.call_latency_us": c}
        t = run_app(calibrated(baseline("p4_rmt", **sets)), "bootstrap")[0].makespan
        rows.append(
            {
                "call_latency_us": c,
                "nvls_us": res.makespan,
                "cp_collectives": sum(n for _, n in cp_colls),
                "bound_us": bound,
                "predicted_us": res.makespan - bound,
                "p4_f124_us": t,
                "p4_gain_us": res.makespan - t,
            }
        )
    return rows


def _ks(tr):
    bcast_ks(tr, tr.ciphertext(51))


def _ks_time(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    _ks(tr)
    return schedule(tr, net, gpu, sched).makespan


def f5_rows():
    eq = gpu_eq()
    ref = _ks_time(calibrated(baseline()))
    t_boot = run_app(calibrated(baseline()), "bootstrap")[0].makespan
    rows = []
    for c in F5_LATENCIES:

        def cfg(x, c=c):
            sets = {
                "system.switch": dict(F124, F5=True, F7=True),
                "system.p4.call_latency_us": c,
                "system.p4.mac_rate_per_s": x * eq,
            }
            return calibrated(baseline("p4_extern", **sets))

        lo, hi = math.log(0.01), math.log(1000.0)
        t_hi = _ks_time(cfg(1000.0))
        if t_hi > ref:
            be = ""
        else:
            while hi - lo > 1e-4:
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _ks_time(cfg(math.exp(mid))) > ref else (lo, mid)
            be = math.exp(0.5 * (lo + hi))
        boot = run_app(cfg(10.0), "bootstrap")[0].makespan
        rows.append(
            {
                "call_latency_us": c,
                "ks_nvls_us": ref,
                "ks_floor_us": t_hi,
                "ks_floor_rel": t_hi / ref,
                "break_even_gpu_eq": be if be != "" else "never",
                "bootstrap_10x_rel_nvls": boot / t_boot,
            }
        )
    return rows


def suite_rows():
    names = [a.name for a in suite.apps("kernel")] + [a.name for a in suite.apps("app")]
    names += list(suite.EXTRA)
    cfgs = (
        ("NVLS", calibrated(baseline())),
        (IDEAL, ideal_cfg()),
        (MAIN, main_cfg()),
    )
    rows = []
    for app in names:
        t = {k: run_app(c, app)[0].makespan for k, c in cfgs}
        a = suite.SUITE[app]
        rows.append(
            {
                "app": app,
                "label": label_of(a),
                "kind": a.kind,
                "tier": a.tier,
                "nvls_us": t["NVLS"],
                "ideal_us": t[IDEAL],
                "p4_us": t[MAIN],
                "ideal_rel_nvls": t[IDEAL] / t["NVLS"],
                "p4_rel_nvls": t[MAIN] / t["NVLS"],
                "p4_rel_ideal": t[MAIN] / t[IDEAL],
            }
        )
    return rows


SCALEOUT = (
    ("flat ring", RING, None),
    ("best (hierarchical / HD)", BEST, None),
    ("best + P4 ToR", BEST, "scaleout"),
    ("best + P4 both levels", BEST, "both"),
)


def scaleout_rows():
    rows = []
    cases = [(n, fab, 16, "bootstrap") for n, fab in SERVERS]
    cases.append((2, "b200x16", 16, "llama_matmul"))
    for servers, fab, P, app in cases:
        ref = None
        for label, algs, where in SCALEOUT:
            sets = {
                "system.gpus": P,
                "system.topology": fab,
                "system.collective_algorithm": dict(algs),
            }
            if where:
                sets["system.p4"] = {"enabled": True, "where": where}
            if where == "both":  # the main P4 features at both levels
                sets["system.switch"] = dict(F124, F7=True)
            res, tr = run_app(calibrated(baseline(**sets)), app)
            ref = ref or res.makespan
            algs_used = {}
            for e in tr.comm_events:
                a = res.timings[e.id].algorithm
                algs_used[a] = algs_used.get(a, 0) + e.count
            rows.append(
                {
                    "app": app,
                    "servers": servers,
                    "fabric": fab,
                    "P": P,
                    "variant": label,
                    "time_us": res.makespan,
                    "rel_flat_ring": res.makespan / ref,
                    "algorithms": " ".join(
                        f"{k}:{v}" for k, v in sorted(algs_used.items())
                    ),
                }
            )
    return rows


def sizing_rows():
    line = 18 * 40.1
    t0 = None
    rows = []
    for skew in SKEWS:
        p4 = P4Switch(enabled=True, skew_us=skew)
        t = run_app(main_cfg(skew_us=skew), "bootstrap")[0].makespan
        t0 = t0 or t
        rows.append(
            {
                "skew_us": skew,
                "agg_GBps": p4.agg_GBps(line),
                "window_cap_GBps": p4.window_GBps(),
                "reg_needed_MiB": p4.agg_GBps(line)
                * 1e3
                * (p4.slot_loop_us + skew)
                / 2**20,
                "bootstrap_us": t,
                "rel_no_skew": t / t0,
            }
        )
    return rows


def group_rows():
    from experiments.e7_switch_sizing import group_rows as e7_groups

    return e7_groups()


def l2_rows():
    """L2 packet model vs L1 P4 time (without the call latency) on the bootstrap's
    distinct P4 calls (main configuration)."""
    cfg = main_cfg()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    suite.build_app(tr, "bootstrap")
    p4 = net.p4
    seen, rows = set(), []
    for e in tr.comm_events:
        t = time_collective(e, net, cp)
        if t.algorithm not in ("switch_multicast", "switch_reduce"):
            continue
        if e.collective.value == "allreduce":
            continue  # the packet model has no AllReduce
        key = (t.algorithm, e.P, e.buffer_bytes)
        if key in seen:
            continue
        seen.add(key)
        reduce = t.algorithm == "switch_reduce"
        hw = SwitchHW(
            mtu_bytes=p4.payload_bytes if reduce else p4.mtu_bytes,
            header_bytes=p4.header_bytes,
            # the pipeline's payload rate (headers and the F3 second pass included)
            adder_GBps=p4.agg_GBps(18 * 40.1, mod=net.switch.F3),
            port_buffer_bytes=int(p4.reg_bytes) if reduce else 1 << 20,
        )
        # both send (P - 1) of the P chunks (real limbs, F4) on the busiest link
        S = int(t.max_link_bytes * e.P / (e.P - 1))
        l2 = run_collective(t.algorithm, e.P, S, hw)
        loop = 2 * hw.link_latency_us + hw.switch_latency_us
        l1 = t.bandwidth_us + loop
        rows.append(
            {
                "algorithm": t.algorithm,
                "P": e.P,
                "buffer_bytes": e.buffer_bytes,
                "l1_us": l1,
                "l2_us": l2.time_us,
                "l2_over_l1": l2.time_us / l1,
            }
        )
    return rows


# -- figures ---------------------------------------------------------------------------

MARK = {
    "ring only": (TEXT, "|"),
    "NVLS (as implemented)": (TEXT, "o"),
    IDEAL: (TEAL, "D"),
    "P4-RMT F1+F2+F4": (NAVY, "s"),
    "P4-RMT F1-F4 (F3 2-pass)": (NAVY, "v"),
    MAIN: (BRICK, "^"),
    "P4+extern +F5 1x": (OCHRE, "<"),
    "P4+extern +F5 10x": (OCHRE, ">"),
    MAIN + ", agg 0.1": (PLUM, "x"),
    "ideal, zero-copy unserialized": (TEAL, "d"),
    MAIN + ", zero-copy unserialized": (BRICK, "2"),
}


def _dots(out, rows, key, marks, name, xlabel, legend_rows=2, ncol=3):
    """Rows = apps, one marker per (variant, label, color, marker) of ``marks``."""
    names = list(dict.fromkeys(r["app"] for r in rows))
    lab = {r["app"]: r["label"] for r in rows}
    n = len(names)
    h = 0.75 + 0.16 * n + 0.14 * legend_rows
    plt, fig, ax = fig_col(h)
    ax.set_yticks(range(n), [lab[a] for a in names])
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    for v, label, color, mk in marks:
        xs = [
            num(next(r for r in rows if r["app"] == a and r["variant"] == v), key)
            for a in names
        ]
        ax.plot(xs, range(n), mk, color=color, markersize=4, label=label)
    ax.axvline(1.0, color=TEXT, linewidth=0.6)
    ax.set_xlabel(xlabel)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(
        h_,
        l_,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=ncol,
        borderaxespad=0.0,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.8,
        fontsize=5.5,
    )
    save_fig(fig, out / name, rect=(0, 0, 1, 1 - (0.06 + 0.13 * legend_rows) / h))
    plt.close(fig)


# the figure's six variants (the CSV keeps all eleven); short labels
PROFILE_FIG = (
    ("ring only", "ring only", TEXT, "|"),
    (IDEAL, "ideal switch (same host)", TEAL, "D"),
    (MAIN, "P4 main (F1+F2+F4+F7, 3 us)", BRICK, "^"),
    ("P4-RMT F1-F4 (F3 2-pass)", "P4 F1-F4 (F3 2-pass)", NAVY, "v"),
    ("P4+extern +F5 10x", "P4+extern +F5 10x", OCHRE, "s"),
    (MAIN + ", agg 0.1", "P4 main, agg 0.1", PLUM, "x"),
)


def plot_profiles(out, rows):
    _dots(
        out,
        rows,
        "rel_nvls",
        PROFILE_FIG,
        "fig_e11_profiles.pdf",
        "Time vs NCCL as implemented (NVLS), P = 8",
        legend_rows=3,
        ncol=2,
    )


def plot_sweep(out, rows, bound):
    plt, fig, _ = fig_col(1.8)
    fig.clf()
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    grid = [
        [
            num(
                next(
                    r
                    for r in rows
                    if num(r, "call_latency_us") == c
                    and num(r, "agg_rate_fraction") == a
                ),
                "rel_nvls",
            )
            for c in LATENCIES
        ]
        for a in AGG
    ]
    ax.imshow(grid, cmap="RdBu_r", vmin=0.6, vmax=1.4, aspect="auto")
    ax.set_xticks(range(len(LATENCIES)), [f"{c:g}" for c in LATENCIES])
    ax.set_yticks(range(len(AGG)), [f"{a:g}" for a in AGG])
    ax.grid(False)
    for i in range(len(AGG)):
        for j in range(len(LATENCIES)):
            v = grid[i][j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color="white" if abs(v - 1) > 0.25 else TEXT,
            )
    ax.set_xlabel("P4 call latency (us)")
    ax.set_ylabel("Aggregation rate (x line)")
    ax = axes[1]
    cs = [num(r, "call_latency_us") for r in bound]
    ax.plot(
        cs,
        [num(r, "predicted_us") / 1e3 for r in bound],
        "--",
        color=TEXT,
        lw=1.0,
        label="T_NVLS - bound",
    )
    ax.plot(
        cs,
        [num(r, "p4_f124_us") / 1e3 for r in bound],
        "o-",
        color=NAVY,
        ms=3,
        lw=1.0,
        label="P4 F1+F2+F4",
    )
    ax.axhline(num(bound[0], "nvls_us") / 1e3, color=BRICK, lw=0.8, label="NVLS")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 25], ["1", "3", "10", "25"])
    ax.minorticks_off()
    ax.set_xlabel("P4 call latency (us)")
    ax.set_ylabel("Bootstrap (ms)")
    legend_top(ax, 1, fontsize=5.5)
    save_fig(fig, out / "fig_e11_sweep.pdf")
    plt.close(fig)


def plot_f5(out, rows):
    plt, fig, _ = fig_col(1.6)
    fig.clf()
    axes = fig.subplots(1, 2)
    cs = [num(r, "call_latency_us") for r in rows]
    be = [
        num(r, "break_even_gpu_eq", float("nan"))
        if r["break_even_gpu_eq"] not in ("never", "")
        else float("nan")
        for r in rows
    ]
    axes[0].plot(cs, be, "o-", color=OCHRE, ms=3.5, lw=1.2)
    axes[0].set_ylabel("KS break-even (B200-eq)")
    boot = [num(r, "bootstrap_10x_rel_nvls") for r in rows]
    axes[1].plot(cs, boot, "s-", color=BRICK, ms=3.5, lw=1.2)
    axes[1].axhline(1.0, color=TEXT, lw=0.6)
    axes[1].set_ylabel("Bootstrap at 10x vs NVLS")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(cs, [f"{c:g}" for c in cs])
        ax.minorticks_off()
        ax.set_xlabel("P4 call latency (us)")
    save_fig(fig, out / "fig_e11_f5.pdf")
    plt.close(fig)


def plot_suite(out, rows):
    n = len(rows)
    h = 0.85 + 0.13 * n
    plt, fig, ax = fig_col(h)
    ax.set_yticks(range(n), [r["label"] for r in rows])
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.plot(
        [num(r, "ideal_rel_nvls") for r in rows],
        range(n),
        "D",
        color=TEAL,
        ms=3.5,
        label="ideal switch (same host)",
    )
    ax.plot(
        [num(r, "p4_rel_nvls") for r in rows],
        range(n),
        "^",
        color=BRICK,
        ms=4,
        label="P4 main (3 us)",
    )
    for i in range(1, n):  # bands as in suite_all: Cerium kernels / apps, extra
        if rows[i]["tier"] != rows[i - 1]["tier"]:
            ax.axhline(i - 0.5, color=TEXT, lw=0.5)
    ax.axvline(1.0, color=TEXT, lw=0.6)
    ax.set_xlabel("Time vs NCCL as implemented (NVLS), P = 8", loc="right")
    legend_top(ax, 2, fontsize=6)
    save_fig(fig, out / "fig_e11_suite.pdf")
    plt.close(fig)


def plot_scaleout(out, rows):
    import numpy as np

    plt, fig, ax = fig_col(1.8)
    cases = list(dict.fromkeys((r["app"], r["servers"]) for r in rows))
    labels = [f"{'Boot' if a == 'bootstrap' else 'QKV'} {s} srv" for a, s in cases]
    w = 0.2
    colors = (TEXT, NAVY, TEAL, BRICK)
    for k, (v, _, _) in enumerate(SCALEOUT):
        ys = [
            num(
                next(
                    r
                    for r in rows
                    if (r["app"], r["servers"]) == cs and r["variant"] == v
                ),
                "rel_flat_ring",
            )
            for cs in cases
        ]
        ax.bar(
            np.arange(len(cases)) + (k - 1.5) * w,
            ys,
            w,
            color=colors[k],
            edgecolor=TEXT,
            linewidth=0.4,
            label=v,
        )
    ax.set_xticks(range(len(cases)), labels)
    ax.set_ylabel("Time vs flat ring")
    ax.axhline(1.0, color=TEXT, lw=0.6)
    legend_top(ax, 2, fontsize=6)
    save_fig(fig, out / "fig_e11_scaleout.pdf")
    plt.close(fig)


def plot_sizing(out, rows):
    plt, fig, _ = fig_col(1.6)
    fig.clf()
    axes = fig.subplots(1, 2)
    sk = [num(r, "skew_us") for r in rows]
    axes[0].plot(
        sk,
        [num(r, "agg_GBps") for r in rows],
        "o-",
        color=NAVY,
        ms=3,
        lw=1.0,
        label="aggregation bw",
    )
    axes[0].plot(
        sk,
        [min(num(r, "window_cap_GBps"), 2000) for r in rows],
        "--",
        color=BRICK,
        lw=1.0,
        label="16 MiB window",
    )
    axes[0].set_xlabel("Arrival skew (us)")
    axes[0].set_ylabel("GB/s per port")
    axes[0].set_ylim(0, 1000)
    legend_top(axes[0], 1, fontsize=5.5)
    axes[1].plot(
        sk, [num(r, "rel_no_skew") for r in rows], "s-", color=BRICK, ms=3, lw=1.0
    )
    axes[1].set_xlabel("Arrival skew (us)")
    axes[1].set_ylabel("Bootstrap vs no skew")
    save_fig(fig, out / "fig_e11_sizing.pdf")
    plt.close(fig)


def plot_all(out, data):
    plot_profiles(out, data["profiles"])
    plot_sweep(out, data["sweep"], data["bound"])
    plot_f5(out, data["f5"])
    plot_suite(out, data["suite"])
    plot_scaleout(out, data["scaleout"])
    plot_sizing(out, data["sizing"])


FILES = (
    "profiles",
    "sweep",
    "bound",
    "f5",
    "suite",
    "scaleout",
    "sizing",
    "groups",
    "l2",
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--talk", action="store_true", help="also 16:9 slides in talk/")
    args = ap.parse_args(argv)
    out = out_dir("e11_p4", args.out)
    if args.plot_only:
        data = {f: read_csv(out / f"{f}.csv") for f in FILES}
    else:
        fns = {
            "profiles": profile_rows,
            "sweep": sweep_rows,
            "bound": bound_rows,
            "f5": f5_rows,
            "suite": suite_rows,
            "scaleout": scaleout_rows,
            "sizing": sizing_rows,
            "groups": group_rows,
            "l2": l2_rows,
        }
        for f in FILES:  # each CSV as soon as it is done
            write_csv(out / f"{f}.csv", fns[f]())
            print(f"{f}.csv", flush=True)
        data = {f: read_csv(out / f"{f}.csv") for f in FILES}
        write_meta(
            out, "e11_p4", {"p4_defaults": P4Switch().__dict__}, summary(data), argv
        )
    plot_all(out, data)
    if args.talk:
        os.environ["SIMFHE_TALK"] = "1"
        talk = out / "talk"
        talk.mkdir(exist_ok=True)
        plot_all(talk, data)
    for k, v in summary(data).items():
        print(k, v)
    print(f"wrote {out}")


def summary(data):
    def pick(rows, **m):
        return next(r for r in rows if all(str(r[k]) == str(v) for k, v in m.items()))

    prof = data["profiles"]
    s = {
        "bootstrap_rel_nvls": {
            r["variant"]: round(num(r, "rel_nvls"), 4)
            for r in prof
            if r["app"] == "bootstrap"
        },
        "f5": {r["call_latency_us"]: r["break_even_gpu_eq"] for r in data["f5"]},
        "suite_p4_rel_nvls": {
            r["app"]: round(num(r, "p4_rel_nvls"), 4) for r in data["suite"]
        },
        "scaleout": {
            f"{r['app']} {r['servers']} srv {r['variant']}": round(
                num(r, "rel_flat_ring"), 4
            )
            for r in data["scaleout"]
        },
        "l2_over_l1_max": max((num(r, "l2_over_l1") for r in data["l2"]), default=None),
        "l2_over_l1_min": min((num(r, "l2_over_l1") for r in data["l2"]), default=None),
    }
    s["bound_3us"] = {
        k: pick(data["bound"], call_latency_us=3.0)[k]
        for k in ("bound_us", "p4_gain_us")
    }
    return s


if __name__ == "__main__":
    main()
