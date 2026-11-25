"""E7: switch sizing with the L2 packet model (Milestone D3, PLAN 4.7).

Inputs are the bootstrap's own collectives at P = 8 (E2): ReduceScatters of 24 MiB
(the aggregation key switches), AllGathers of 14 MiB over 8 GPUs and 2 MiB over the
4-GPU EvalMod streams. One NVSwitch-like switch (simfhe/netsim/packet.py): 721.8
GB/s per GPU and direction, 0.5 us per link, 0.3 us switch traversal, 4 KiB MTU, 64 B
headers, 1 MiB per output queue, one 1000 GB/s adder per output port.

(a) reduction buffer vs arrival skew: switch_reduce (F2/F3) of 24 MiB at P = 8 when
    the GPUs start at different times. "Spread": rank r starts r x skew / (P - 1)
    late; "one late": one rank starts skew late. fig_e7_reduction.pdf: peak
    reduction-buffer occupancy and time relative to no skew.
(b) output-queue buffer vs the credit loop: time of the 14 MiB AllGather (direct,
    multicast, ring) vs port buffer, against the bandwidth-delay product (2 x 0.5 +
    0.3 us at 721.8 GB/s, about 0.94 MB); (c) MTU: time relative to the alpha-beta
    time vs MTU (headers vs packet count). fig_e7_ports.pdf.
(d) multicast group table: distinct GPU groups of the AllGathers per suite app at
    P = 8 (groups.csv).

    python -m experiments.e7_switch_sizing [--out DIR] [--plot-only]
"""

import argparse
from dataclasses import replace

from experiments.common import (
    BRICK,
    NAVY,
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
from simfhe.multigpu.events import Collective
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.packet import SwitchHW, ideal_time_us, run_collective
from simfhe.workloads import suite

MiB = 1 << 20
HW = SwitchHW()
SKEWS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
BUFFERS_KIB = (128, 256, 512, 768, 1024, 2048, 4096)
MTUS = (1024, 2048, 4096, 8192, 16384, 65536)


def bdp_bytes(hw=HW):
    return (2 * hw.link_latency_us + hw.switch_latency_us) * 1e3 * hw.link_GBps


def reduction_rows(P=8, S=24 * MiB):
    base = run_collective("switch_reduce", P, S)
    rows = []
    for model in ("spread", "one late"):
        for skew in SKEWS:
            if model == "spread":
                start = [r * skew / (P - 1) for r in range(P)]
            else:
                start = [0.0] * (P - 1) + [skew]
            r = run_collective("switch_reduce", P, S, start_us=start)
            rows.append(
                {
                    "skew_model": model,
                    "skew_us": skew,
                    "peak_reduction_MiB": r.max_reduction_bytes / MiB,
                    "time_us": r.time_us,
                    "relative": r.time_us / base.time_us,
                    "max_queue_KiB": r.max_queue_bytes / 1024,
                }
            )
    return rows


def buffer_rows(P=8, S=14 * MiB):
    rows = []
    for alg in ("direct_ag", "switch_multicast", "ring_ag"):
        ref = run_collective(alg, P, S).time_us
        for kib in BUFFERS_KIB:
            r = run_collective(alg, P, S, replace(HW, port_buffer_bytes=kib * 1024))
            rows.append(
                {
                    "alg": alg,
                    "port_buffer_KiB": kib,
                    "time_us": r.time_us,
                    "relative": r.time_us / ref,
                    "max_queue_KiB": r.max_queue_bytes / 1024,
                    "hol_wait_us": r.hol_wait_us,
                }
            )
    return rows


def mtu_rows():
    rows = []
    for alg, P, S in (
        ("switch_multicast", 4, 2 * MiB),
        ("switch_multicast", 8, 14 * MiB),
        ("switch_reduce", 8, 24 * MiB),
    ):
        for mtu in MTUS:
            hw = replace(HW, mtu_bytes=mtu)
            r = run_collective(alg, P, S, hw)
            rows.append(
                {
                    "alg": alg,
                    "P": P,
                    "MiB": S / MiB,
                    "mtu_bytes": mtu,
                    "time_us": r.time_us,
                    "vs_alpha_beta": r.time_us / ideal_time_us(alg, P, S, hw),
                    "packets": r.packets,
                }
            )
    return rows


def group_rows():
    rows = []
    for name in (
        "bootstrap",
        "evalmod",
        "linear_transform",
        "helr",
        "resnet20",
        "llama_block",
        "bert",
    ):
        c = calibrated(baseline(**{"system.gpus": 8}))
        cp, net, gpu, sched = run.build(c)
        tr = Trace(cp)
        suite.build_app(tr, name)
        groups = {
            e.group for e in tr.comm_events if e.collective == Collective.ALLGATHER
        }
        rows.append(
            {
                "app": name,
                "allgather_groups": len(groups),
                "groups": " ".join("-".join(map(str, g)) for g in sorted(groups)),
            }
        )
    return rows


def plot_reduction(out, rows):
    plt, fig, _ = fig_col(1.6)
    fig.clf()
    axes = fig.subplots(1, 2)
    for model, color, mk in (("spread", NAVY, "o"), ("one late", BRICK, "s")):
        rs = [r for r in rows if r["skew_model"] == model]
        x = [num(r, "skew_us") for r in rs]
        axes[0].plot(
            x,
            [num(r, "peak_reduction_MiB") for r in rs],
            "-",
            marker=mk,
            color=color,
            ms=3,
            lw=1.0,
            label=model,
        )
        axes[1].plot(
            x,
            [num(r, "relative") for r in rs],
            "-",
            marker=mk,
            color=color,
            ms=3,
            lw=1.0,
        )
    axes[0].set_xlabel("Arrival skew (us)")
    axes[0].set_ylabel("Peak reduction buffer (MiB)")
    axes[1].set_xlabel("Arrival skew (us)")
    axes[1].set_ylabel("Time vs no skew")
    axes[1].axhline(1.0, color=TEXT, lw=0.6)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        borderaxespad=0.0,
        handlelength=1.5,
        fontsize=6.5,
    )
    save_fig(fig, out / "fig_e7_reduction.pdf", rect=(0, 0, 1, 1 - 0.2 / 1.6))
    plt.close(fig)


def plot_ports(out, brows, mrows):
    plt, fig, _ = fig_col(1.6)
    fig.clf()
    axes = fig.subplots(1, 2)
    styles = {
        "direct_ag": (NAVY, "o", "direct AG"),
        "switch_multicast": (BRICK, "s", "multicast AG"),
        "ring_ag": (TEAL, "^", "ring AG (all overlap)"),
    }
    for alg, (color, mk, label) in styles.items():
        rs = [r for r in brows if r["alg"] == alg]
        axes[0].plot(
            [num(r, "port_buffer_KiB") / 1024 for r in rs],
            [num(r, "relative") for r in rs],
            "-",
            marker=mk,
            color=color,
            ms=3,
            lw=1.0,
            label=label,
        )
    axes[0].axvline(bdp_bytes() / MiB, color=TEXT, lw=0.6, ls=":")
    axes[0].set_xscale("log", base=2)
    qt = [0.125, 0.25, 0.5, 1, 2, 4]
    axes[0].set_xticks(qt, [f"{t:g}" for t in qt])
    axes[0].minorticks_off()
    axes[0].set_xlabel("Output queue (MiB; dotted: BDP)")
    axes[0].set_ylabel("Time vs 1 MiB queues")
    for (alg, P, mib), color, mk in (
        (("switch_multicast", 4, 2.0), NAVY, "o"),
        (("switch_multicast", 8, 14.0), BRICK, "s"),
        (("switch_reduce", 8, 24.0), TEAL, "^"),
    ):
        rs = [
            r
            for r in mrows
            if r["alg"] == alg and int(num(r, "P")) == P and num(r, "MiB") == mib
        ]
        lab = f"{'mcast' if alg == 'switch_multicast' else 'reduce'} {mib:g} MiB P={P}"
        axes[1].plot(
            [num(r, "mtu_bytes") / 1024 for r in rs],
            [num(r, "vs_alpha_beta") for r in rs],
            "-",
            marker=mk,
            color=color,
            ms=3,
            lw=1.0,
            label=lab,
        )
    axes[1].set_xscale("log", base=2)
    mt = [1, 2, 4, 8, 16, 64]
    axes[1].set_xticks(mt, [str(t) for t in mt])
    axes[1].minorticks_off()
    axes[1].set_xlabel("MTU (KiB)")
    axes[1].set_ylabel("Time vs alpha-beta")
    axes[1].legend(fontsize=6, loc="upper center", handlelength=1.2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        borderaxespad=0.0,
        handlelength=1.5,
        fontsize=6.5,
    )
    save_fig(fig, out / "fig_e7_ports.pdf", rect=(0, 0, 1, 1 - 0.2 / 1.6))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    out = out_dir("e7_switch_sizing", args.out)
    if args.plot_only:
        plot_reduction(out, read_csv(out / "reduction.csv"))
        plot_ports(out, read_csv(out / "buffers.csv"), read_csv(out / "mtu.csv"))
        return
    red, buf, mtu, grp = reduction_rows(), buffer_rows(), mtu_rows(), group_rows()
    write_csv(out / "reduction.csv", red)
    write_csv(out / "buffers.csv", buf)
    write_csv(out / "mtu.csv", mtu)
    write_csv(out / "groups.csv", grp)
    write_meta(
        out,
        "e7_switch_sizing",
        {"switch": HW.__dict__, "bdp_bytes": bdp_bytes()},
        {"groups": {r["app"]: r["allgather_groups"] for r in grp}},
        argv,
    )
    plot_reduction(out, red)
    plot_ports(out, buf, mtu)
    for rows in (red, buf, mtu, grp):
        for r in rows:
            print(r)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
