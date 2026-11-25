"""E3 (Fig Q2): predicted vs published bootstrap time at P = 1/2/4/8, breakdown, ladder.

- Calibration: one scale factor on the GPU model so the 1-GPU B200 bootstrap is
  14.5 ms (experiments/common.py). P = 2/4/8 are predictions.
- (a) predicted vs Cerium Table 1 on B200; H100 and A100 rows use the same scale.
- (b) per-GPU time breakdown (compute / exposed comm / wait / imbalance), P = 1..8.
- (c) multi-GPU step ladder at P = 8, as far as our knobs reach Cerium's Fig. 13a:
  single EvalMod stream, + 2 EvalMod streams, + AllReduce merge at the EvalMod exit
  only (what-if), + AllReduce merge at all six stage boundaries (as compiled, E4).
- analysis.csv / analysis_cp.csv: the inputs of the paper's closed-form models, per
  P (B200, nccl and alpha_beta): T = W + c_fix n + X with W the mean kernel work
  time per GPU, c_fix n the mean fixed per-kernel time (n kernels per GPU) and X
  the rest; the cap T(1) / (c_fix n); and the critical path's collectives by class
  (algorithm, group size, count, latency per call) with the switch latency bound
  sum over CP collectives of (alpha_j - alpha_sw), alpha_sw being the same call's
  latency as a one-step switch collective (multicast AG, in-switch reduce RS / AR;
  F1-F4 on).
- Sensitivity at P = 8: staging off, ring only, alpha_beta, and the pre-C0
  calibration (0.5 us fixed per kernel, rescaled). Alternative mechanisms and the
  calibration protocol are in experiments/c0_accuracy.py.
- Calibration (C0): scale s plus kernel_fixed_us, fitted on P = 1 and P = 8; P = 2
  and 4 are held out. Panel (b) splits compute into fixed per-kernel and work time.

    python -m experiments.e3_bootstrap_scaling [--out DIR]
"""

import argparse

from experiments.common import (
    TEAL,
    BAR,
    NAVY,
    CERIUM_A100_MS,
    CERIUM_B200_MS,
    CERIUM_H100_MS,
    BRICK,
    TEXT2,
    OCHRE,
    baseline,
    bootstrap_run,
    calibrated,
    calibration_scale,
    out_dir,
    fig_col,
    legend_top,
    num,
    predict,
    read_csv,
    save_fig,
    scale_for,
    with_gpu,
    with_scale,
    write_csv,
    write_meta,
)
from simfhe.obs import metrics

GPUS = (1, 2, 4, 8)
PRESETS = {
    "b200": ("b200x8", CERIUM_B200_MS),
    "h100": ("h100x8", CERIUM_H100_MS),
    "a100": ("a100x8", CERIUM_A100_MS),
}
LADDER = [
    ("1 stream", {"evalmod_streams": 1, "allreduce_merge": "off"}),
    ("+2 EvalMod streams", {"evalmod_streams": 2, "allreduce_merge": "off"}),
    (
        "+AR merge (exit only)",
        {"evalmod_streams": 2, "allreduce_merge": "cross_partition"},
    ),
    ("+AR merge (as compiled)", {"evalmod_streams": 2, "allreduce_merge": "all"}),
]


def row_for(res, tr, **extra):
    s = metrics.summary(res)
    b = s["breakdown_mean_us"]
    cp = s["critical_path_us"]
    per_gpu = {}
    for e in tr.compute_events:
        per_gpu[e.gpu] = per_gpu.get(e.gpu, 0) + 1
    subk = {}
    for e in tr.compute_events:
        subk[e.gpu] = subk.get(e.gpu, 0) + e.kernels
    gpu = res.gpu
    n = len(res.gpus)
    fixed = sum(gpu.fixed_us(e) for e in tr.compute_events) / n
    work = sum(gpu.work_us(e) for e in tr.compute_events) / n
    return {
        **extra,
        "makespan_ms": s["makespan_us"] / 1000,
        "compute_ms": b["compute"] / 1000,
        "kernel_fixed_ms": fixed / 1000,
        "kernel_work_ms": work / 1000,
        "fixed_share": fixed / s["makespan_us"],
        "exposed_comm_ms": b["exposed_comm"] / 1000,
        "wait_ms": b["wait"] / 1000,
        "imbalance_ms": b["imbalance"] / 1000,
        "cp_compute_ms": cp.get("compute", 0) / 1000,
        "cp_comm_latency_ms": cp.get("comm_latency", 0) / 1000,
        "cp_comm_bandwidth_ms": cp.get("comm_bandwidth", 0) / 1000,
        "cp_comm_staging_ms": cp.get("comm_staging", 0) / 1000,
        "collectives": s["events"]["comm"],
        "wire_MiB": s["bytes"]["wire"] / 2**20,
        "padding_MiB": s["bytes"]["padding"] / 2**20,
        "algorithms": " ".join(
            f"{k}:{v}" for k, v in sorted(s["collectives"]["by_algorithm"].items())
        ),
        "events_per_gpu_max": max(per_gpu.values()),
        "subkernels_per_gpu_max": max(subk.values()),
        "warnings": len(s["warnings"]),
    }


def scaling_rows():
    rows = []
    for preset, (fab, published) in PRESETS.items():
        for P in GPUS:
            cfg = calibrated(
                baseline(
                    **{
                        "system.gpus": P,
                        "system.topology": fab,
                        "system.gpu": preset,
                    }
                )
            )
            res, tr = bootstrap_run(cfg)
            r = row_for(res, tr, gpu=preset, P=P)
            r["published_ms"] = published[P]
            r["ratio_pred_over_pub"] = r["makespan_ms"] / published[P]
            rows.append(r)
    for preset in PRESETS:
        sub = [r for r in rows if r["gpu"] == preset]
        t1 = sub[0]["makespan_ms"]
        for r in sub:
            r["speedup"] = t1 / r["makespan_ms"]
            r["published_speedup"] = sub[0]["published_ms"] / r["published_ms"]
    # The pre-C0 model (roofline only: 0.5 us per kernel, scale refitted on P = 1).
    pre, _ = predict(
        lambda P: with_gpu(
            baseline(**{"system.gpus": P, "system.gpu": "b200"}), kernel_fixed_us=0.5
        )
    )
    for r in rows:
        if r["gpu"] == "b200":
            r["pred_pre_c0_ms"] = pre[r["P"]]
    return rows


def ladder_rows(P=8):
    rows = []
    t1 = bootstrap_run(calibrated(baseline(**{"system.gpus": 1})))[0].makespan / 1000
    for label, wl in LADDER:
        res, tr = bootstrap_run(calibrated(baseline(**{"system.gpus": P})), **wl)
        r = row_for(res, tr, step=label, P=P, **wl)
        r["speedup_vs_1gpu"] = t1 / r["makespan_ms"]
        rows.append(r)
    base = rows[0]
    for r in rows:
        r["wire_vs_single_stream"] = r["wire_MiB"] / base["wire_MiB"]
    return rows


def sensitivity_rows(P=8):
    variants = [
        ("as implemented", {}),
        ("staging off", {"system.schedule.staging_copies": False}),
        (
            "ring only",
            {
                "system.collective_algorithm.allgather": "ring",
                "system.collective_algorithm.reducescatter": "ring",
                "system.collective_algorithm.allreduce": "ring",
            },
        ),
        ("alpha_beta latency", {"system.net.latency_model": "alpha_beta"}),
    ]
    rows = []
    for label, sets in variants:
        cfg = calibrated(baseline(**{"system.gpus": P, **sets}))
        res, tr = bootstrap_run(cfg)
        rows.append(row_for(res, tr, variant=label, P=P))
    # What-if: half the fixed per-kernel cost at the same throughput.
    cfg = with_gpu(
        calibrated(baseline(**{"system.gpus": P})), force=True, kernel_fixed_us=2.0
    )
    res, tr = bootstrap_run(cfg)
    rows.append(row_for(res, tr, variant="kernel_fixed_us 2.0 (same throughput)", P=P))
    # The pre-C0 calibration (0.5 us per kernel, scale refitted on P = 1).
    raw = {"system.gpu": "b200"}
    pre = with_gpu(baseline(**{"system.gpus": 1, **raw}), kernel_fixed_us=0.5)
    s_pre = scale_for(pre)
    cfg = with_scale(
        with_gpu(baseline(**{"system.gpus": P, **raw}), kernel_fixed_us=0.5), s_pre
    )
    res, tr = bootstrap_run(cfg)
    rows.append(row_for(res, tr, variant="pre-C0 calibration (0.5 us/kernel)", P=P))
    return rows, None


F14 = {"F1": True, "F2": True, "F4": True, "policy": "available"}


def analysis_rows():
    """Closed-form model inputs per P and latency model (see the docstring)."""
    from simfhe import run
    from simfhe.multigpu.events import Collective
    from simfhe.netsim.analytic import _time_with
    from simfhe.netsim.collectives import Algorithm

    rows, cp_rows = [], []
    for model in ("nccl", "alpha_beta"):
        t1 = None
        for P in GPUS:
            sets = {"system.gpus": P, "system.net.latency_model": model}
            res, tr = bootstrap_run(calibrated(baseline(**sets)))
            gpu, T = res.gpu, res.makespan
            per = {}
            for e in tr.compute_events:
                f, w, n = per.get(e.gpu, (0.0, 0.0, 0))
                per[e.gpu] = (
                    f + gpu.fixed_us(e) * e.count,
                    w + gpu.work_us(e) * e.count,
                    n + gpu.launches(e) * e.count,
                )
            k = len(per)
            fixed = sum(v[0] for v in per.values()) / k
            work = sum(v[1] for v in per.values()) / k
            n = sum(v[2] for v in per.values()) / k
            t1 = T if P == 1 else t1
            _, net_sw, _, _ = run.build(
                calibrated(baseline(**sets, **{"system.switch": F14}))
            )
            classes, bound, lat_total = {}, 0.0, 0.0
            for eid in metrics.critical_path(res):
                if eid not in res.timings:
                    continue
                ev, t = res.event(eid), res.timings[eid]
                alg = (
                    Algorithm.SWITCH_MULTICAST
                    if ev.collective == Collective.ALLGATHER
                    else Algorithm.SWITCH_REDUCE
                )
                a_sw = _time_with(ev, alg, net_sw, []).latency_us
                key = (ev.collective.value, t.algorithm, ev.P)
                c = classes.setdefault(key, [0, 0.0, 0.0])
                c[0] += ev.count
                c[1] += t.latency_us * ev.count
                c[2] += a_sw * ev.count
                bound += max(0.0, t.latency_us - a_sw) * ev.count
                lat_total += t.latency_us * ev.count
            for (coll, alg, g), (cnt, lat, lsw) in sorted(classes.items()):
                cp_rows.append(
                    {
                        "model": model,
                        "P": P,
                        "collective": coll,
                        "algorithm": alg,
                        "group_size": g,
                        "count": cnt,
                        "latency_per_call_us": lat / cnt,
                        "switch_latency_per_call_us": lsw / cnt,
                    }
                )
            rows.append(
                {
                    "model": model,
                    "P": P,
                    "T_us": T,
                    "W_us": work,
                    "cfix_n_us": fixed,
                    "n_kernels_per_gpu": n,
                    "cfix_us": gpu.kernel_fixed_us,
                    "X_us": T - work - fixed,
                    "cap_T1_over_cfix_n": t1 / fixed if fixed else "",
                    "cp_collectives": sum(c[0] for c in classes.values()),
                    "cp_latency_us": lat_total,
                    "switch_latency_bound_us": bound,
                }
            )
    return rows, cp_rows


def plot_figs(rows, out):
    """fig_scaling.pdf and fig_breakdown.pdf (single column, B200)."""
    b200 = [r for r in rows if r["gpu"] == "b200"]
    ps = [int(num(r, "P")) for r in b200]

    plt, fig, ax = fig_col(1.8)
    ax.plot(
        ps,
        [num(r, "published_ms") for r in b200],
        color=BRICK,
        marker="s",
        markersize=4,
        linewidth=1.3,
        label="Cerium (published)",
    )
    ax.plot(
        ps,
        [num(r, "makespan_ms") for r in b200],
        color=NAVY,
        marker="o",
        markersize=3.5,
        linewidth=1.3,
        label="model (C0)",
    )
    if all(r.get("pred_pre_c0_ms") not in (None, "") for r in b200):
        ax.plot(
            ps,
            [num(r, "pred_pre_c0_ms") for r in b200],
            color=TEXT2,
            linestyle="--",
            linewidth=0.9,
            marker=None,
            label="roofline only",
        )
    for r in b200:
        P = int(num(r, "P"))
        if P == 1:
            continue
        ax.annotate(
            f"{num(r, 'published_ms'):.1f}",
            (P, num(r, "published_ms")),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=7,
            color=TEXT2,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps, [str(p) for p in ps])
    ax.set_ylim(0, 16.5)
    ax.set_xlabel("GPUs (B200)")
    ax.set_ylabel("bootstrap time (ms)")
    legend_top(ax, 3)
    save_fig(fig, out / "fig_scaling.pdf")
    plt.close(fig)

    plt, fig, ax = fig_col(1.8)
    parts = [
        ("kernel_work_ms", "work", NAVY),
        ("kernel_fixed_ms", "fixed per kernel", TEAL),
        ("exposed_comm_ms", "exposed comm", BRICK),
        ("idle_ms", "wait + imbalance", OCHRE),
    ]
    for r in b200:
        r["idle_ms"] = num(r, "wait_ms") + num(r, "imbalance_ms")
    x = list(range(len(b200)))
    bottom = [0.0] * len(b200)
    for key, label, color in parts:
        vals = [num(r, key) for r in b200]
        ax.bar(x, vals, bottom=bottom, color=color, width=0.6, label=label, **BAR)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(x, [str(p) for p in ps])
    ax.set_xlabel("GPUs (B200)")
    ax.set_ylabel("per-GPU time (ms)")
    ax.set_ylim(0, max(bottom) * 1.05)
    legend_top(ax, 2)
    save_fig(fig, out / "fig_breakdown.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the CSV")
    args = ap.parse_args(argv)
    out = out_dir("e3_bootstrap_scaling", args.out)
    if args.plot_only:
        plot_figs(read_csv(out / "scaling.csv"), out)
        return
    rows = scaling_rows()
    ladder = ladder_rows()
    sens, k = sensitivity_rows()
    write_csv(out / "scaling.csv", rows)
    write_csv(out / "ladder.csv", ladder)
    an, an_cp = analysis_rows()
    write_csv(out / "analysis.csv", an)
    write_csv(out / "analysis_cp.csv", an_cp)
    if sens:
        write_csv(out / "sensitivity.csv", sens)
    plot_figs(rows, out)
    b200 = {r["P"]: r for r in rows if r["gpu"] == "b200"}
    summary = {
        "calibration_scale": calibration_scale(),
        "b200_predicted_ms": {P: b200[P]["makespan_ms"] for P in GPUS},
        "b200_published_ms": CERIUM_B200_MS,
        "b200_speedup_p8": b200[8]["speedup"],
        "published_speedup_p8": CERIUM_B200_MS[1] / CERIUM_B200_MS[8],
        "ladder_ms": {r["step"]: r["makespan_ms"] for r in ladder},
        "ladder_wire_MiB": {r["step"]: r["wire_MiB"] for r in ladder},
        "events_per_gpu_p8": b200[8]["events_per_gpu_max"],
        "cerium_kernels_per_bootstrap": 472,
        "fixed_share_by_P": {
            r["P"]: r["fixed_share"] for r in rows if r["gpu"] == "b200"
        },
        "notes": [
            "Calibrated on the 1-GPU B200 bootstrap only; P > 1 are predictions.",
            "Cerium's 58% hidden comm is for Llama blocks; a bootstrap is a chain "
            "per GPU, so hidden comm is ~0 here.",
            "H100/A100 rows reuse the B200 scale (preset op rates are rough guesses).",
        ],
    }
    write_meta(
        out,
        "e3_bootstrap_scaling",
        {"baseline": "cerium_as_implemented", "gpus": GPUS, "ladder": LADDER},
        summary,
        argv,
    )
    print(f"wrote {out}")
    for r in rows:
        print(
            f"{r['gpu']} P={r['P']}: {r['makespan_ms']:.2f} ms (published {r['published_ms']})"
        )
    for r in ladder:
        print(f"{r['step']}: {r['makespan_ms']:.2f} ms, {r['wire_MiB']:.0f} MiB")
    for r in sens:
        print(r)


if __name__ == "__main__":
    main()
