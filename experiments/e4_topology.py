"""E4: the topology study (Milestone B3, PLAN 5.5).

Fabrics (per-GPU bandwidth equal to the B200 NVSwitch's 18 x 40.1 GB/s unless noted):
- switch8 (the B200 NVSwitch, Milestone A model), mesh8 (8 GPUs fully connected),
  ring8 (an NVLink ring), pcie8 (PCIe latencies and no NVLS, at the same bandwidth),
  and "pcie8 48 GB/s" (PCIe Gen5 at its real bandwidth; the bootstrap at P = 8 only);
- at P = 16: b200x16 (two B200 servers, 50 GB/s NIC per GPU) and nvl16 (one 16-GPU
  NVLink domain, what-if).
Algorithm choice: ring only, NCCL's pick (nccl_like: ring or NVLS) and best (every
B1 algorithm the fabric allows; under the nccl latency model direct is left out, it
is not an NCCL algorithm). Both latency models.

Outputs (results/e4_topology/):
- workloads.csv, fig_e4_fabrics.pdf: the bootstrap at P = 8 on switch8 / mesh8 /
  ring8 / pcie8 (and pcie8 at 48 GB/s), and the bootstrap and the Llama QKV
  projection (llama_matmul; Cerium has no 16-GPU transformer programs, but this
  step's stream count follows Cerium's rule) at P = 16 on b200x16 and nvl16; time
  relative to ring only on the reference fabric (switch8, nvl16);
- crossover.csv, fig_e4_crossover.pdf: the fastest AllGather algorithm vs message
  size and P per fabric (nccl model), with the bootstrap's AllGather sizes at P = 8
  (E2) marked; halving-doubling is labeled "not in NCCL";
- busbw.csv (E4a): nccl-tests-style busBW vs message size per fabric and algorithm;
- switch_vs_bw.csv (E4d): bootstrap at P = 8, F1-F4 vs 1.5x and 2x link bandwidth;
- scaling.csv (E4e): bootstrap time vs P = 1 ... 16 on one NVLink switch (Cerium's
  key-switch digit tables, compiler_keyswitch.cc, stop at 16 GPUs, so P = 32 / 64
  would need invented digit splits).

Halving-doubling is topology-unaware recursive doubling (on b200x16 its largest
exchange crosses the NIC); a topology-aware order is a known variant, not modeled.
All runs are L1; L1.5 queues only GPU ports (links through other GPUs on a ring are
not separate queues), and with Cerium's serialized collectives it equals L1.

    python -m experiments.e4_topology [--out DIR] [--plot-only]
"""

import argparse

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
    num,
    out_dir,
    read_csv,
    save_fig,
    write_csv,
    write_meta,
)
from simfhe import run
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig, time_collective
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.topology import FULLY_CONNECTED, PCIE, Dim, fabric
from simfhe.obs import metrics
from simfhe.workloads import suite

NV = 18 * 40.1
# fabric name -> (system.topology preset, system.fabric overrides)
FABRICS = {
    "switch8": ("b200x8", {}),
    "mesh8": ("mesh4", {"max_gpus": 8, "dims": (Dim(FULLY_CONNECTED, 8, NV, 1.0),)}),
    "ring8": ("ring8", {}),
    # PCIe latencies and no NVLS at the switch's bandwidth (equal-bandwidth row) ...
    "pcie8": ("pcie8", {"dims": (Dim(PCIE, 8, NV, 2.0),)}),
    # ... and at its real 48 GB/s (the bootstrap at P = 8 only)
    "pcie8 48 GB/s": ("pcie8", {}),
    "b200x16": ("b200x16", {}),
    "nvl16": ("nvl16", {}),
}
CHOICES = {
    "ring only": {"allgather": "ring", "reducescatter": "ring", "allreduce": "ring"},
    "NCCL pick": {
        "allgather": "nccl_like",
        "reducescatter": "nccl_like",
        "allreduce": "nccl_like",
    },
    "best": {"allgather": "best", "reducescatter": "best", "allreduce": "best"},
}
MODELS = ("nccl", "alpha_beta")
CASES = [  # (label, workload, P, fabrics, reference fabric)
    (
        "Bootstrap, P = 8",
        "bootstrap",
        8,
        ("switch8", "mesh8", "ring8", "pcie8", "pcie8 48 GB/s"),
        "switch8",
    ),
    ("Bootstrap, P = 16", "bootstrap", 16, ("nvl16", "b200x16"), "nvl16"),
    ("Matmul (QKV), P = 16", "llama_matmul", 16, ("nvl16", "b200x16"), "nvl16"),
]
ALG_COLOR = {
    "ring": NAVY,
    "switch_multicast": BRICK,
    "switch_reduce": BRICK,
    "halving_doubling": TEAL,
    "tree": OCHRE,
    "hierarchical": PLUM,
    "direct": "#8a8a8a",
}
ALG_LABEL = {
    "ring": "ring",
    "switch_multicast": "NVLS",
    "halving_doubling": "HD (not in NCCL)",
    "hierarchical": "hierarchical",
    "direct": "direct (what-if)",
}


def cfg_for(fab, P, choice, model, **extra):
    preset, over = FABRICS[fab]
    sets = {
        "system.gpus": P,
        "system.topology": preset,
        "system.net.latency_model": model,
        "system.collective_algorithm": dict(CHOICES[choice]),
        **extra,
    }
    c = calibrated(baseline(**sets))
    if over:
        c["system"]["fabric"] = dict(over)
    return c


def run_case(workload, c):
    cp, net, gpu, sched = run.build(c)
    tr = Trace(cp)
    suite.build_app(tr, workload)
    return schedule(tr, net, gpu, sched)


def workload_rows():
    rows = []
    for label, wl, P, fabs, ref in CASES:
        for model in MODELS:
            base = run_case(wl, cfg_for(ref, P, "ring only", model)).makespan
            for fab in fabs:
                for choice in CHOICES:
                    res = run_case(wl, cfg_for(fab, P, choice, model))
                    s = metrics.summary(res)
                    rows.append(
                        {
                            "case": label,
                            "workload": wl,
                            "P": P,
                            "fabric": fab,
                            "choice": choice,
                            "model": model,
                            "time_us": res.makespan,
                            "relative": res.makespan / base,
                            "exposed_comm_share": s["breakdown_mean_us"]["exposed_comm"]
                            / res.makespan,
                            "algorithms": " ".join(
                                f"{k}:{v}"
                                for k, v in sorted(
                                    s["collectives"]["by_algorithm"].items()
                                )
                            ),
                        }
                    )
        print(f"{label}: done", flush=True)
    return rows


def _event(coll, P, S):
    if coll == Collective.ALLREDUCE:
        rl, lb = [[0]] * P, S
    else:
        rl, lb = [[r] for r in range(P)], max(1, S // P)
    (e,) = CommEvent.from_rank_limbs(
        0, tuple(range(P)), coll, [rl], int(lb), Origin.BCAST_KS, fusion=True
    )
    return e


SIZES = [2**k for k in range(12, 31)]  # 4 KiB .. 1 GiB


def _net(fab, model, **algs):
    preset, over = FABRICS[fab]
    f = fabric(preset, **over)
    return NetConfig(fabric=f, latency_model=model, **algs)


def crossover_rows():
    rows = []
    grid = {
        "switch8": (2, 4, 8),
        "ring8": (2, 4, 8),
        "mesh8": (2, 4, 8),
        "b200x16": (2, 4, 8, 16),
        "pcie8": (2, 4, 8),
    }
    for fab, Ps in grid.items():
        for model in MODELS:
            for P in Ps:
                for S in SIZES:
                    t = time_collective(
                        _event(Collective.ALLGATHER, P, S),
                        _net(fab, model, allgather="best"),
                    )
                    rows.append(
                        {
                            "fabric": fab,
                            "model": model,
                            "P": P,
                            "bytes": S,
                            "best": t.algorithm,
                            "time_us": t.time_us,
                        }
                    )
    return rows


def busbw_rows():
    rows = []
    for fab, P in (
        ("switch8", 8),
        ("mesh8", 8),
        ("ring8", 8),
        ("pcie8", 8),
        ("b200x16", 16),
    ):
        for coll in (Collective.ALLGATHER, Collective.ALLREDUCE):
            algs = ["ring", "halving_doubling", "hierarchical", "nccl_like"]
            algs += ["tree"] if coll == Collective.ALLREDUCE else []
            for alg in algs:
                for S in SIZES[::2]:
                    t = time_collective(
                        _event(coll, P, S), _net(fab, "nccl", **{coll.value: alg})
                    )
                    rows.append(
                        {
                            "fabric": fab,
                            "P": P,
                            "collective": coll.value,
                            "algorithm": alg,
                            "chosen": t.algorithm,
                            "bytes": S,
                            "time_us": t.time_us,
                            "busbw_GBps": t.busbw_GBps,
                        }
                    )
    return rows


def switch_vs_bw_rows():
    rows = []
    variants = [
        ("as implemented", {}),
        (
            "F1-F4",
            {
                "system.switch": {
                    "F1": True,
                    "F2": True,
                    "F4": True,
                    "policy": "available",
                }
            },
        ),
        ("1.5x link bandwidth", {"system.fabric": {"link_bw_GBps": 1.5 * NV}}),
        ("2x link bandwidth", {"system.fabric": {"link_bw_GBps": 2 * NV}}),
    ]
    for model in MODELS:
        ref = None
        for label, sets in variants:
            c = calibrated(
                baseline(
                    **{"system.gpus": 8, "system.net.latency_model": model, **sets}
                )
            )
            res = run_case("bootstrap", c)
            ref = ref or res.makespan
            rows.append(
                {
                    "model": model,
                    "variant": label,
                    "time_us": res.makespan,
                    "relative": res.makespan / ref,
                }
            )
    return rows


def scaling_rows():
    rows = []
    for P in (1, 2, 4, 8, 16):  # Cerium's digit tables stop at 16 GPUs
        c = calibrated(baseline(**{"system.gpus": P, "system.topology": "nvl16"}))
        res = run_case("bootstrap", c)
        s = metrics.summary(res)
        rows.append(
            {
                "P": P,
                "time_us": res.makespan,
                "exposed_comm_share": s["breakdown_mean_us"]["exposed_comm"]
                / res.makespan,
                "wire_MiB": s["bytes"]["wire"] / 2**20,
                "warnings": "; ".join(s["warnings"])[:200],
            }
        )
    t1 = rows[0]["time_us"]
    for r in rows:
        r["speedup"] = t1 / r["time_us"]
    return rows


# -- figures ---------------------------------------------------------------------------

CHOICE_STYLE = {
    "ring only": ("o", NAVY),
    "NCCL pick": ("s", BRICK),
    "best": ("^", TEAL),
}


def plot_fabrics(out, rows):
    # one header row per case, then one row per fabric
    layout = []  # (label, case or None, fabric or None)
    for r in rows:
        if not any(c == r["case"] for _, c, _f in layout):
            layout.append((r["case"], None, None))
        if not any(c == r["case"] and f == r["fabric"] for _, c, f in layout):
            label = (
                "pcie8, 48 GB/s (real)"
                if r["fabric"] == "pcie8 48 GB/s"
                else r["fabric"]
            )
            layout.append(("  " + label, r["case"], r["fabric"]))
    n = len(layout)
    h = 0.75 + 0.14 * n
    plt, fig, ax = fig_col(h)
    ax.set_yticks(range(n), [lab for lab, _, _ in layout])
    for tick, (_, case, _f) in zip(ax.get_yticklabels(), layout):
        if case is None:
            tick.set_fontweight("bold")
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    for i, (_, case, _f) in enumerate(layout):
        if case is None and i:
            ax.axhline(i - 0.5, color=TEXT, lw=0.5)
    handles, hl = [], []
    for choice, (mk, color) in CHOICE_STYLE.items():
        for model, alpha in (("alpha_beta", 0.35), ("nccl", 1.0)):
            xs, ys = [], []
            for i, (_, case, fab) in enumerate(layout):
                if case is None:
                    continue
                r = next(
                    (
                        r
                        for r in rows
                        if r["case"] == case
                        and r["fabric"] == fab
                        and r["choice"] == choice
                        and r["model"] == model
                    ),
                    None,
                )
                if r:
                    xs.append(num(r, "relative"))
                    ys.append(i)
            hd = ax.plot(xs, ys, mk, color=color, alpha=alpha, markersize=4)[0]
            if model == "nccl":
                handles.append(hd)
                hl.append(choice)
    handles.append(ax.plot([], [], "o", color=TEXT, alpha=0.35, markersize=4)[0])
    hl.append("light = alpha-beta")
    ax.axvline(1.0, color=TEXT, lw=0.6)
    ax.set_xscale("log")
    xs_all = [num(r, "relative") for r in rows]
    lo, hi = min(xs_all) * 0.92, max(xs_all) * 1.1
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.8, 1, 1.5, 2, 3, 5, 10) if lo <= t <= hi]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Time vs ring only on one NVLink switch")
    fig.legend(
        handles,
        hl,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        borderaxespad=0.0,
        handlelength=1.0,
        columnspacing=0.8,
        fontsize=6.5,
    )
    save_fig(fig, out / "fig_e4_fabrics.pdf", rect=(0, 0, 1, 1 - 0.22 / h))
    plt.close(fig)


def plot_crossover(out, rows, e2_sizes):
    fabs = ["switch8", "ring8", "mesh8", "b200x16"]
    plt, fig, _ = fig_col(2.3)
    fig.clf()
    axes = fig.subplots(len(fabs), 1, sharex=True)
    seen = {}
    for ax, fab in zip(axes, fabs):
        rs = [r for r in rows if r["fabric"] == fab and r["model"] == "nccl"]
        Ps = sorted({int(num(r, "P")) for r in rs})
        for yi, P in enumerate(Ps):
            for r in (r for r in rs if int(num(r, "P")) == P):
                S = num(r, "bytes")
                alg = r["best"]
                b = ax.barh(
                    yi,
                    S * (2**0.5 - 2**-0.5),
                    left=S * 2**-0.5,
                    height=0.8,
                    color=ALG_COLOR.get(alg, "#cccccc"),
                    linewidth=0,
                )
                seen.setdefault(ALG_LABEL.get(alg, alg), b)
        ax.set_yticks(range(len(Ps)), [str(p) for p in Ps])
        ax.set_ylim(-0.6, len(Ps) - 0.4)
        ax.set_xscale("log")
        ax.text(
            1.01, 0.5, fab, transform=ax.transAxes, ha="left", va="center", fontsize=6.5
        )
        for s in e2_sizes:
            ax.axvline(s, color=TEXT, lw=0.4, alpha=0.5)
        ax.grid(False)
    axes[-1].set_xlabel(
        "AllGather buffer (bytes; lines: bootstrap AllGathers at P = 8)"
    )
    axes[len(axes) // 2].set_ylabel("GPUs")
    fig.legend(
        list(seen.values()),
        list(seen.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        borderaxespad=0.0,
        handlelength=1.0,
        columnspacing=0.8,
        fontsize=6.5,
    )
    save_fig(fig, out / "fig_e4_crossover.pdf", rect=(0, 0, 0.9, 1 - 0.22 / 2.3))
    plt.close(fig)


def e2_sizes():
    c = calibrated(baseline(**{"system.gpus": 8}))
    cp, net, gpu, sched = run.build(c)
    tr = Trace(cp)
    suite.build_app(tr, "bootstrap")
    return sorted(
        {e.buffer_bytes for e in tr.comm_events if e.collective == Collective.ALLGATHER}
    )


FILES = ("workloads", "crossover", "busbw", "switch_vs_bw", "scaling")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    out = out_dir("e4_topology", args.out)
    sizes = e2_sizes()
    if args.plot_only:
        plot_fabrics(out, read_csv(out / "workloads.csv"))
        plot_crossover(out, read_csv(out / "crossover.csv"), sizes)
        return
    data = {
        "workloads": workload_rows(),
        "crossover": crossover_rows(),
        "busbw": busbw_rows(),
        "switch_vs_bw": switch_vs_bw_rows(),
        "scaling": scaling_rows(),
    }
    for f in FILES:
        write_csv(out / f"{f}.csv", data[f])
    write_meta(
        out,
        "e4_topology",
        {"fabrics": list(FABRICS), "choices": list(CHOICES), "models": MODELS},
        {"e2_allgather_sizes": sizes},
        argv,
    )
    plot_fabrics(out, data["workloads"])
    plot_crossover(out, data["crossover"], sizes)
    for r in data["workloads"]:
        print(
            f"{r['case']:22s} {r['fabric']:8s} {r['choice']:10s} {r['model']:10s} "
            f"{r['relative']:6.3f} exposed {r['exposed_comm_share']:.0%}  {r['algorithms']}"
        )
    for r in data["switch_vs_bw"]:
        print(r)
    for r in data["scaling"]:
        print({k: r[k] for k in ("P", "time_us", "speedup", "exposed_comm_share")})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
