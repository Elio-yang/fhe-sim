"""E3 (Fig Q2): predicted vs published bootstrap time at P = 1/2/4/8, breakdown, ladder.

- Calibration: one scale factor on the GPU model so the 1-GPU B200 bootstrap is
  14.5 ms (experiments/common.py). P = 2/4/8 are predictions.
- (a) predicted vs Cerium Table 1 on B200; H100 and A100 rows use the same scale.
- (b) per-GPU time breakdown (compute / exposed comm / wait / imbalance), P = 1..8.
- (c) multi-GPU step ladder at P = 8, as far as our knobs reach Cerium's Fig. 13a:
  single EvalMod stream, + 2 EvalMod streams, + AllReduce merge as implemented,
  + AllReduce merge everywhere (what-if).
- Sensitivity at P = 8: staging off, ring only, alpha_beta, launch per sub-kernel,
  and the small-kernel efficiency k that would close the gap to Cerium's 1.93x.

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
    GRID,
    BRICK,
    TEXT2,
    OCHRE,
    baseline,
    bootstrap_run,
    calibrated,
    calibration_scale,
    out_dir,
    plt_style,
    save_fig,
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
        "+AR merge (impl.)",
        {"evalmod_streams": 2, "allreduce_merge": "cross_partition"},
    ),
    ("+AR merge (all)", {"evalmod_streams": 2, "allreduce_merge": "all"}),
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
    return {
        **extra,
        "makespan_ms": s["makespan_us"] / 1000,
        "compute_ms": b["compute"] / 1000,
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


def _speedup_with_k(k, P=8):
    """Recalibrate with small_kernel_k = k, then the P-GPU speedup."""
    from experiments import common

    cfg1 = baseline(
        **{"system.gpus": 1, "system.gpu": {"preset": "b200", "small_kernel_k": k}}
    )

    def ms(s, cfg):
        return bootstrap_run(with_scale(cfg, s))[0].makespan / 1000

    lo, hi = 0.05, 50.0
    for _ in range(40):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if ms(mid, cfg1) > common.CERIUM_B200_MS[1] else (lo, mid)
    s = (lo * hi) ** 0.5
    cfgP = baseline(
        **{"system.gpus": P, "system.gpu": {"preset": "b200", "small_kernel_k": k}}
    )
    return common.CERIUM_B200_MS[1] / ms(s, cfgP), s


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
        (
            "launch per sub-kernel",
            {"system.gpu": {"preset": "b200", "launch_per": "kernel"}},
        ),
    ]
    rows = []
    for label, sets in variants:
        cfg = calibrated(baseline(**{"system.gpus": P, **sets}))
        res, tr = bootstrap_run(cfg)
        rows.append(row_for(res, tr, variant=label, P=P))
    # Diagnostic: the k that brings the P = 8 speedup down to Cerium's 14.5 / 7.5.
    target = CERIUM_B200_MS[1] / CERIUM_B200_MS[8]
    lo, hi = 0.0, 64.0
    for _ in range(14):
        mid = (lo + hi) / 2
        sp, _ = _speedup_with_k(mid, P)
        lo, hi = (mid, hi) if sp > target else (lo, mid)
    k = (lo + hi) / 2
    sp, s = _speedup_with_k(k, P)
    rows.append(
        {
            "variant": f"small-kernel k={k:.1f} (diagnostic)",
            "P": P,
            "speedup": sp,
            "target_speedup": target,
            "k": k,
            "scale": s,
        }
    )
    return rows, k


def plot(rows, ladder, out):
    plt = plt_style()
    fig, axes = plt.subplots(
        1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 0.9, 1.15]}
    )
    b200 = [r for r in rows if r["gpu"] == "b200"]
    ps = [r["P"] for r in b200]

    ax = axes[0]
    ax.plot(
        ps,
        [r["published_ms"] for r in b200],
        color=BRICK,
        marker="s",
        label="Cerium (published)",
    )
    ax.plot(
        ps, [r["makespan_ms"] for r in b200], color=NAVY, marker="o", label="simulator"
    )
    for r in b200:
        if r["P"] == 1:
            ax.annotate(
                "14.5 (calibrated)",
                (1, r["makespan_ms"]),
                textcoords="offset points",
                xytext=(4, 6),
                ha="left",
                fontsize=6.5,
                color=TEXT2,
            )
            continue
        ax.annotate(
            f"{r['makespan_ms']:.1f}",
            (r["P"], r["makespan_ms"]),
            textcoords="offset points",
            xytext=(0, -10),
            ha="center",
            fontsize=6.5,
            color=TEXT2,
        )
        ax.annotate(
            f"{r['published_ms']:.1f}",
            (r["P"], r["published_ms"]),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=6.5,
            color=TEXT2,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps, [str(p) for p in ps])
    ax.set_ylim(0, max(r["published_ms"] for r in b200) * 1.2)
    ax.set_xlabel("GPUs (B200)")
    ax.set_ylabel("bootstrap time (ms)")
    ax.set_title("(a) predicted vs published")
    ax.legend(loc="lower left")

    ax = axes[1]
    parts = [
        ("compute_ms", "compute", NAVY, None),
        ("exposed_comm_ms", "exposed comm", BRICK, None),
        ("wait_ms", "wait", TEAL, None),
        ("imbalance_ms", "imbalance", OCHRE, None),
    ]
    x = range(len(b200))
    bottom = [0.0] * len(b200)
    for key, label, color, _hatch in parts:
        vals = [r[key] for r in b200]
        ax.bar(
            x,
            vals,
            bottom=bottom,
            color=color,
            width=0.6,
            label=label,
            **BAR,
        )
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(list(x), [str(p) for p in ps])
    ax.set_xlabel("GPUs (B200)")
    ax.set_ylabel("per-GPU time (ms)")
    ax.set_title("(b) per-GPU breakdown")
    from matplotlib.ticker import MaxNLocator

    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.set_ylim(0, max(bottom) * 1.55)
    ax.legend(loc="upper right", ncol=1, handlelength=1.0, fontsize=6.5)

    ax = axes[2]
    labels = [r["step"] for r in ladder]
    vals = [r["makespan_ms"] for r in ladder]
    y = range(len(ladder))
    ax.barh(list(y), vals, color=NAVY, height=0.55, **BAR)
    for i, r in enumerate(ladder):
        ax.text(
            r["makespan_ms"],
            i,
            f" {r['makespan_ms']:.2f} ms ({r['speedup_vs_1gpu']:.2f}x)",
            va="center",
            fontsize=6.5,
            color=TEXT2,
        )
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.55)
    ax.set_xlabel("bootstrap time (ms)")
    ax.set_title("(c) multi-GPU steps, P = 8 (speedup vs 1 GPU)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    save_fig(fig, out / "e3_bootstrap_scaling.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--no-diagnostic",
        action="store_true",
        help="skip the small-kernel k search (slow)",
    )
    args = ap.parse_args(argv)
    out = out_dir("e3_bootstrap_scaling", args.out)
    rows = scaling_rows()
    ladder = ladder_rows()
    sens, k = ([], None) if args.no_diagnostic else sensitivity_rows()
    write_csv(out / "scaling.csv", rows)
    write_csv(out / "ladder.csv", ladder)
    if sens:
        write_csv(out / "sensitivity.csv", sens)
    plot(rows, ladder, out)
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
        "small_kernel_k_to_match_p8": k,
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
