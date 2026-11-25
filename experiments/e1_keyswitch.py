"""E1: one key switch at P = 1/2/4/8 - compute replication and traffic (paper Q1/Q2).

For broadcast key switching (one rotation) and aggregation key switching (8 giant
steps): per-GPU and total modular ops (from SimFHE), per-GPU speedup vs ideal, the
collective's chunk size, bytes, padding, and the time under the calibrated "Cerium as
implemented" baseline.

    python -m experiments.e1_keyswitch [--out DIR]
"""

import argparse

from experiments.common import (
    NAVY,
    BRICK,
    TEXT2,
    baseline,
    calibrated,
    out_dir,
    fig_col,
    legend_top,
    num,
    read_csv,
    save_fig,
    write_csv,
    write_meta,
)
from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.collectives import volume
from simfhe.netsim.scheduler import schedule
from simfhe.obs import metrics
from simfhe.workloads.keyswitch_mg import keyswitch

GPUS = (1, 2, 4, 8)
SCHEMES = {
    "bcast": {"scheme": "bcast"},
    "agg_g8": {"scheme": "agg", "giant_steps": 8},
}


def rows():
    out = []
    for name, wl in SCHEMES.items():
        base = None
        for P in GPUS:
            cfg = calibrated(baseline(**{"system.gpus": P}))
            cp, net, gpu, sched = run.build(cfg)
            tr = Trace(cp)
            keyswitch(tr, **wl)
            res = schedule(tr, net, gpu, sched)
            per = {}
            for e in tr.compute_events:
                per[e.gpu] = per.get(e.gpu, 0) + e.mults + e.adds
            r = {
                "ks": name,
                "P": P,
                "max_gpu_Gops": max(per.values()) / 1e9,
                "total_Gops": sum(per.values()) / 1e9,
                "makespan_us": res.makespan,
            }
            if tr.comm_events:
                (ev,) = tr.comm_events
                ring = volume(ev, "ring")
                t = res.timings[ev.id]
                r.update(
                    collective=ev.collective.value,
                    chunk_limbs=ev.chunk_limbs,
                    buffer_MiB=ev.buffer_bytes / 2**20,
                    ring_send_MiB_per_gpu=max(ring.send) / 2**20,
                    padding_fraction=ev.padding_fraction,
                    algorithm=t.algorithm,
                    comm_us=t.time_us,
                    comm_latency_us=t.latency_us,
                    comm_bandwidth_us=t.bandwidth_us,
                )
            s = metrics.summary(res)
            r["exposed_comm_us"] = s["breakdown_mean_us"]["exposed_comm"]
            base = base or r
            r["per_gpu_speedup"] = base["max_gpu_Gops"] / r["max_gpu_Gops"]
            r["total_ops_growth"] = r["total_Gops"] / base["total_Gops"]
            r["time_speedup"] = base["makespan_us"] / r["makespan_us"]
            out.append(r)
    return out


NAMES = {"bcast": ("bcast KS", NAVY), "agg_g8": ("agg KS (g = 8)", BRICK)}


def plot_figs(rs, out):
    """fig_ks_speedup.pdf and fig_ks_total_work.pdf (single column)."""
    for key, ylabel, fname, ideal in (
        ("per_gpu_speedup", "per-GPU speedup", "fig_ks_speedup.pdf", True),
        ("total_ops_growth", "total ops vs 1 GPU", "fig_ks_total_work.pdf", False),
    ):
        plt, fig, ax = fig_col(1.7)
        if ideal:
            ax.plot(
                GPUS, GPUS, color=TEXT2, linestyle="--", linewidth=0.9, label="ideal"
            )
        for ks, (label, color) in NAMES.items():
            sub = [r for r in rs if r["ks"] == ks]
            xs = [int(num(r, "P")) for r in sub]
            ys = [num(r, key) for r in sub]
            ax.plot(
                xs,
                ys,
                color=color,
                marker="o",
                markersize=3.5,
                linewidth=1.3,
                label=label,
            )
            ax.annotate(
                f"{ys[-1]:.2f}x",
                (xs[-1], ys[-1]),
                textcoords="offset points",
                xytext=(4, -2),
                fontsize=7,
                color=TEXT2,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(GPUS, [str(p) for p in GPUS])
        ax.set_xlim(0.85, 12)
        ax.set_xlabel("GPUs")
        ax.set_ylabel(ylabel)
        if not ideal:
            ax.set_ylim(bottom=0.9)
        legend_top(ax, 3 if ideal else 2)
        save_fig(fig, out / fname)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the CSV")
    args = ap.parse_args(argv)
    out = out_dir("e1_keyswitch", args.out)
    if args.plot_only:
        plot_figs(read_csv(out / "keyswitch.csv"), out)
        return
    rs = rows()
    write_csv(out / "keyswitch.csv", rs)
    plot_figs(rs, out)
    summary = {
        f"{r['ks']}_P{r['P']}": {
            k: r[k]
            for k in (
                "per_gpu_speedup",
                "total_ops_growth",
                "time_speedup",
                "makespan_us",
            )
        }
        for r in rs
    }
    summary["notes"] = [
        "Ops from SimFHE primitives at each GPU's limb counts (simfhe/multigpu/lowering.py).",
        "The K special limbs (broadcast) and the full-basis ModDown (aggregation) are "
        "computed on every GPU, so per-GPU work falls slower than 1/P.",
    ]
    write_meta(
        out,
        "e1_keyswitch",
        {"baseline": "cerium_as_implemented", "schemes": SCHEMES, "gpus": GPUS},
        summary,
        argv,
    )
    for r in rs:
        print(
            f"{r['ks']} P={r['P']}: per-GPU {r['per_gpu_speedup']:.2f}x, total "
            f"{r['total_ops_growth']:.2f}x, time {r['makespan_us']:.1f} us"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
