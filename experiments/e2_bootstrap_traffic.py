"""E2 (Fig Q1): what one bootstrap puts on the fabric, at P = 8 on B200.

(a) Collective payload per phase (ModRaise / CTS / EvalMod / STC), stacked by
    collective type, padding hatched. Payload is the nccl-tests buffer size S of each
    call (independent of the algorithm); the CSV also has the bytes the GPUs actually
    send under the as-implemented baseline and under ring only.
(b) CDF of collective sizes S per collective type, with the ring latency-bandwidth
    crossover marked: the S where NCCL's ring latency equals its data time.

Also writes the full run directory (collectives.csv, links.csv, timeline.json for
Perfetto) under run/.

    python -m experiments.e2_bootstrap_traffic [--out DIR]
"""

import argparse

from experiments.common import (
    BAR,
    COLL_COLOR,
    COLL_LABEL,
    TEXT2,
    baseline,
    bootstrap_run,
    calibrated,
    out_dir,
    plt_style,
    save_fig,
    write_csv,
    write_meta,
)
from simfhe.multigpu.events import Collective
from simfhe.netsim.analytic import NetConfig, _ring_plateau
from simfhe.obs import export, metrics

PHASES = ("ModRaise", "CTS", "EvalMod", "STC")
TYPES = ("allgather", "reducescatter", "allreduce")


def crossover_bytes(P, coll: Collective, net: NetConfig = None):
    """S where NCCL ring latency = data time (B200 Simple), by bisection on S."""
    net = net or NetConfig()
    steps = 2 * (P - 1) if coll == Collective.ALLREDUCE else P - 1
    bus = net.fabric.bus_bw_GBps

    def gap(S):
        lat = (8.4 + steps * 3.4) * _ring_plateau(net, coll, P, S, steps)
        return lat - S * steps / (P * bus * 1e3)

    lo, hi = 1.0, 1e12
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return (lo * hi) ** 0.5


def collect(P=8):
    cfg = calibrated(baseline(**{"system.gpus": P}))
    res, tr = bootstrap_run(cfg)
    ring_cfg = calibrated(baseline("ring_only", **{"system.gpus": P}))
    ring_res, _ = bootstrap_run(ring_cfg)
    msgs = []
    for e in tr.comm_events:
        t = res.timings[e.id]
        tr_ring = ring_res.timings[e.id]
        msgs.append(
            {
                "id": e.id,
                "phase": e.scope.split("/")[0],
                "scope": e.scope,
                "collective": e.collective.value,
                "origin": e.origin.value,
                "group_size": e.P,
                "chunk_limbs": e.chunk_limbs,
                "buffer_bytes": e.buffer_bytes,
                "real_buffer_bytes": e.buffer_bytes * (1 - e.padding_fraction),
                "padding_fraction": e.padding_fraction,
                "algorithm": t.algorithm,
                "wire_bytes": t.wire_bytes,
                "wire_bytes_ring": tr_ring.wire_bytes,
                "time_us": t.time_us,
                "latency_us": t.latency_us,
                "bandwidth_us": t.bandwidth_us,
                "bound": t.bound,
            }
        )
    return res, tr, msgs, cfg


def phase_rows(msgs):
    rows = []
    for ph in PHASES:
        for ty in TYPES:
            sub = [m for m in msgs if m["phase"] == ph and m["collective"] == ty]
            if not sub:
                continue
            S = sum(m["buffer_bytes"] for m in sub)
            real = sum(m["real_buffer_bytes"] for m in sub)
            rows.append(
                {
                    "phase": ph,
                    "collective": ty,
                    "calls": len(sub),
                    "payload_MiB": S / 2**20,
                    "real_MiB": real / 2**20,
                    "padding_MiB": (S - real) / 2**20,
                    "wire_MiB_as_implemented": sum(m["wire_bytes"] for m in sub)
                    / 2**20,
                    "wire_MiB_ring": sum(m["wire_bytes_ring"] for m in sub) / 2**20,
                }
            )
    return rows


def plot(prows, msgs, P, out):
    plt = plt_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1, 1.15]}
    )

    ax = axes[0]
    x = list(range(len(PHASES)))
    bottom = [0.0] * len(PHASES)
    for ty in TYPES:
        real = [
            next(
                (
                    r["real_MiB"]
                    for r in prows
                    if r["phase"] == ph and r["collective"] == ty
                ),
                0.0,
            )
            for ph in PHASES
        ]
        pad = [
            next(
                (
                    r["padding_MiB"]
                    for r in prows
                    if r["phase"] == ph and r["collective"] == ty
                ),
                0.0,
            )
            for ph in PHASES
        ]
        if not any(real) and not any(pad):
            continue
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
        # Colored hatch (edge color draws the hatch, border hidden), then a thin
        # black outline on top.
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
        edgecolor=TEXT2,
        hatch="////",
        linewidth=BAR["linewidth"],
        label="zero padding (hatched)",
    )
    for i, b in enumerate(bottom):
        ax.text(i, b, f"{b:.0f}", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
    ax.set_xticks(x, PHASES)
    ax.set_ylabel("collective payload S (MiB)")
    ax.set_title(f"(a) payload per phase, one bootstrap, P = {P}")
    ax.set_ylim(0, max(bottom) * 1.25)
    ax.legend(loc="upper left", fontsize=6.5)

    ax = axes[1]
    for ty in TYPES:
        sizes = sorted(m["buffer_bytes"] / 2**20 for m in msgs if m["collective"] == ty)
        if not sizes:
            continue
        xs = [sizes[0]] + sizes
        ys = [0.0] + [(i + 1) / len(sizes) for i in range(len(sizes))]
        ax.step(
            xs,
            ys,
            where="post",
            color=COLL_COLOR[ty],
            label=f"{COLL_LABEL[ty]} ({len(sizes)} call{'s' if len(sizes) != 1 else ''})",
        )
    for coll, style, name, side in (
        (Collective.ALLGATHER, "--", "AG/RS", "right"),
        (Collective.ALLREDUCE, ":", "AR", "left"),
    ):
        S = crossover_bytes(P, coll) / 2**20
        ax.axvline(S, color=TEXT2, linestyle=style, linewidth=1.0)
        ax.text(
            S * (1.04 if side == "right" else 0.96),
            0.03,
            f"ring crossover {name}: {S:.0f} MiB",
            rotation=90,
            ha="left" if side == "right" else "right",
            va="bottom",
            fontsize=6,
            color=TEXT2,
        )
    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 50]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(1, 80)
    ax.set_xlabel("collective size S (MiB, log scale)")
    ax.set_ylabel("fraction of calls")
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) collective sizes vs ring latency/bandwidth crossover")
    ax.legend(loc="upper left", fontsize=6.5)
    save_fig(fig, out / "e2_bootstrap_traffic.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--gpus", type=int, default=8)
    args = ap.parse_args(argv)
    P = args.gpus
    out = out_dir("e2_bootstrap_traffic", args.out)
    res, tr, msgs, cfg = collect(P)
    prows = phase_rows(msgs)
    write_csv(out / "phase_bytes.csv", prows)
    write_csv(out / "messages.csv", msgs)
    plot(prows, msgs, P, out)
    export.write_run(res, out / "run", {"input": cfg})
    cross = {
        c.value: crossover_bytes(P, c)
        for c in (Collective.ALLGATHER, Collective.ALLREDUCE)
    }
    s = metrics.summary(res)
    total = sum(m["buffer_bytes"] for m in msgs)
    pad = sum(m["buffer_bytes"] - m["real_buffer_bytes"] for m in msgs)
    summary = {
        "P": P,
        "collectives": len(msgs),
        "by_type": {ty: sum(1 for m in msgs if m["collective"] == ty) for ty in TYPES},
        "payload_MiB": total / 2**20,
        "padding_fraction_of_payload": pad / total,
        "wire_MiB_as_implemented": s["bytes"]["wire"] / 2**20,
        "wire_MiB_ring": sum(m["wire_bytes_ring"] for m in msgs) / 2**20,
        "ring_crossover_MiB": {k: v / 2**20 for k, v in cross.items()},
        "calls_below_crossover": sum(
            1
            for m in msgs
            if m["buffer_bytes"]
            < cross["allreduce" if m["collective"] == "allreduce" else "allgather"]
        ),
        "latency_bound_calls_as_implemented": s["collectives"]["latency_bound"],
        "makespan_ms": res.makespan / 1000,
    }
    write_meta(
        out,
        "e2_bootstrap_traffic",
        {"baseline": "cerium_as_implemented", "P": P},
        summary,
        argv,
    )
    print(summary)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
