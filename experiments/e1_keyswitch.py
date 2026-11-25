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
    add_law(out)
    return out


def add_law(rs, L=None):
    """The replication law (paper): a share r of the 1-GPU work is redone on every
    GPU, so total work grows as rho(P) = 1 + r (P - 1) and the busiest GPU's share is
    (1 - r) ceil(L / P) / L + r. r is fitted on P = 2 (r = rho(2) - 1) per scheme;
    the other P are predictions."""
    from math import ceil

    from simfhe.multigpu.cerium_params import CeriumParams

    L = L or CeriumParams().L
    for ks in {r["ks"] for r in rs}:
        sub = {int(r["P"]): r for r in rs if r["ks"] == ks}
        rr = sub[2]["total_ops_growth"] - 1.0
        for P, r in sub.items():
            r["r_fit_p2"] = rr
            r["total_ops_model"] = 1 + rr * (P - 1)
            r["per_gpu_speedup_model"] = 1.0 / ((1 - rr) * ceil(L / P) / L + rr)
            r["speedup_limit_1_over_r"] = 1.0 / rr if rr > 0 else ""


NAMES = {"bcast": ("bcast KS", NAVY), "agg_g8": ("agg KS (g = 8)", BRICK)}
# The law fits the broadcast KS; the aggregation KS adds P-dependent work (its
# columns are in the CSV, its curve is not drawn).
LAW_OVERLAY = ("bcast",)
LAW_P = (1, 2, 4, 8, 16)


def law(r, P, L=51):
    """(per-GPU speedup, total work growth) of the replication law."""
    from math import ceil

    return 1.0 / ((1 - r) * ceil(L / P) / L + r), 1 + r * (P - 1)


def plot_figs(rs, out):
    """fig_ks_speedup.pdf and fig_ks_total_work.pdf (single column)."""
    for key, _model, ylabel, fname, ideal in (
        (
            "per_gpu_speedup",
            "per_gpu_speedup_model",
            "per-GPU speedup",
            "fig_ks_speedup.pdf",
            True,
        ),
        (
            "total_ops_growth",
            "total_ops_model",
            "total ops vs 1 GPU",
            "fig_ks_total_work.pdf",
            False,
        ),
    ):
        plt, fig, ax = fig_col(1.7)
        if ideal:
            ax.plot(
                LAW_P, LAW_P, color=TEXT2, linestyle="--", linewidth=0.9, label="ideal"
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
            if ks in LAW_OVERLAY and sub and sub[0].get("r_fit_p2", "") != "":
                rr = num(sub[0], "r_fit_p2")
                ax.plot(
                    LAW_P,
                    [law(rr, P)[0 if ideal else 1] for P in LAW_P],
                    color=color,
                    linestyle=":",
                    linewidth=0.9,
                )
                if ideal:
                    ax.axhline(1 / rr, color=TEXT2, linestyle=":", linewidth=0.6)
                    ax.annotate(
                        f"1/r = {1 / rr:.1f}x",
                        (1.0, 1 / rr),
                        textcoords="offset points",
                        xytext=(0, 2),
                        fontsize=7,
                        color=TEXT2,
                    )
            ax.annotate(
                f"{ys[-1]:.2f}x",
                (xs[-1], ys[-1]),
                textcoords="offset points",
                xytext=((3, -10) if ideal else (-26, 4))
                if ks in LAW_OVERLAY
                else (4, -2),
                fontsize=7,
                color=TEXT2,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(LAW_P, [str(p) for p in LAW_P])
        ax.set_xlim(0.85, 24)
        ax.set_xlabel("GPUs")
        ax.set_ylabel(ylabel)
        if ideal:
            ax.set_ylim(0.5, 8.6)
        else:
            ax.set_ylim(bottom=0.9)
        ax.plot(
            [],
            [],
            color=TEXT2,
            linestyle=":",
            linewidth=0.8,
            label="law",
        )
        legend_top(ax, 4 if ideal else 3)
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
