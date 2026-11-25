"""C2 / E8d: GPU mappings compared on the inventory applications (PLAN 6.3, 6.6).

- cerium: Cerium's per-function stream tables (as implemented);
- limb_only: every step limb-split over all P GPUs (no streams, no ciphertext moves);
- task_only: whole ciphertexts per GPU (single-GPU streams, point-to-point moves).
See simfhe/workloads/inventory.py:remap for the exact rules (our assumptions; Cerium
implements only its own tables). P = 16 is not compared: Cerium's transformer
programs exist for 1/2/4/8 GPUs only (llama_cerium.py asserts gpus in [2, 4, 8]).

Cerium's bytes include the cross-partition padding we infer from its Drm (a 1-GPU
source partition pads the other ranks; E4 pending), so the byte contrast with
task_only carries that caveat; the times barely depend on it.

Outputs (results/c2_mappings/): mappings.csv (app, mapping, P: time, speedup vs the
1-GPU run, GiB sent by GPUs (wire) and of it real limbs, exposed comm and idle
shares) and fig_mappings.pdf (single
column: speedup and wire GiB at P = 8, apps as rows).

    python -m experiments.c2_mappings [--out DIR] [--plot-only]
"""

import argparse

from experiments.common import (
    BAR,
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
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.obs import metrics
from simfhe.workloads import inventory, suite

GPUS = (1, 2, 4, 8)
APPS = ("llama_block", "bert", "resnet20")
COLORS = {"cerium": NAVY, "limb_only": TEAL, "task_only": OCHRE}
LABELS = {"cerium": "Cerium", "limb_only": "limb only", "task_only": "task only"}


def rows():
    out = []
    for name in APPS:
        app = suite.SUITE[name]
        t1 = None
        for mapping in inventory.MAPPINGS:
            for P in GPUS:
                cp, net, gpu, sched = run.build(
                    calibrated(baseline(**{"system.gpus": P}))
                )
                tr = Trace(cp)
                stats = suite.build_app(tr, name, mapping=mapping)
                res = schedule(tr, net, gpu, sched)
                s = metrics.summary(res)
                bd = s["breakdown_mean_us"]
                if t1 is None:
                    t1 = res.makespan  # cerium at P = 1 (all mappings agree there)
                out.append(
                    {
                        "app": name,
                        "label": app.label,
                        "mapping": mapping,
                        "P": P,
                        "time_s": res.makespan * app.repeat / 1e6,
                        "speedup": t1 / res.makespan,
                        "wire_GiB": s["bytes"]["wire"] * app.repeat / 2**30,
                        "real_GiB": s["bytes"]["real"] * app.repeat / 2**30,
                        "exposed_comm_share": bd["exposed_comm"] / res.makespan,
                        "idle_share": (bd["wait"] + bd["imbalance"]) / res.makespan,
                        "bootstraps": stats.get("bootstraps", 0) * app.repeat,
                    }
                )
            print(f"{name} {mapping}: done", flush=True)
    return out


def plot(out, rs, P=8):
    names = list(dict.fromkeys(r["app"] for r in rs))
    labels = [next(r["label"] for r in rs if r["app"] == a) for a in names]
    maps = list(inventory.MAPPINGS)
    plt, fig, _ = fig_col(1.55)
    fig.clf()
    axes = fig.subplots(1, 2, sharey=True)
    w = 0.26
    for j, m in enumerate(maps):
        ys = [i + (j - 1) * w for i in range(len(names))]
        sp = [
            num(
                next(
                    r
                    for r in rs
                    if r["app"] == a and r["mapping"] == m and int(num(r, "P")) == P
                ),
                "speedup",
            )
            for a in names
        ]
        gib = [
            num(
                next(
                    r
                    for r in rs
                    if r["app"] == a and r["mapping"] == m and int(num(r, "P")) == P
                ),
                "wire_GiB",
            )
            for a in names
        ]
        axes[0].barh(ys, sp, height=w, color=COLORS[m], label=LABELS[m], **BAR)
        real = [
            num(
                next(
                    r
                    for r in rs
                    if r["app"] == a and r["mapping"] == m and int(num(r, "P")) == P
                ),
                "real_GiB",
            )
            for a in names
        ]
        axes[1].barh(ys, [max(g, 1e-3) for g in real], height=w, color=COLORS[m], **BAR)
        pad = [max(g, 1e-3) - max(x, 1e-3) for g, x in zip(gib, real)]
        axes[1].barh(
            ys,
            pad,
            left=[max(x, 1e-3) for x in real],
            height=w,
            color="white",
            hatch="....",
            **BAR,
        )
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0)
    axes[0].axvline(1.0, color=TEXT, linewidth=0.6)
    axes[0].set_xlabel("Speedup")
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.1, 4e4)
    axes[1].set_xlabel("GiB sent (dotted: padding)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        borderaxespad=0.0,
        handlelength=1.4,
        columnspacing=1.0,
    )
    save_fig(fig, out / "fig_mappings.pdf", rect=(0, 0, 1, 1 - 0.3 / 1.55))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    out = out_dir("c2_mappings", args.out)
    if args.plot_only:
        plot(out, read_csv(out / "mappings.csv"))
        return
    rs = rows()
    write_csv(out / "mappings.csv", rs)
    write_meta(
        out,
        "c2_mappings",
        {
            "baseline": "cerium_as_implemented",
            "apps": APPS,
            "mappings": inventory.MAPPINGS,
        },
        {
            f"{r['app']}_{r['mapping']}_P{r['P']}": {
                k: r[k] for k in ("time_s", "speedup", "wire_GiB")
            }
            for r in rs
        },
        argv,
    )
    plot(out, read_csv(out / "mappings.csv"))
    for r in rs:
        print(
            f"{r['app']:12s} {r['mapping']:9s} P={r['P']} {r['time_s']:8.2f} s "
            f"x{r['speedup']:4.2f} {r['wire_GiB']:8.1f} GiB exposed "
            f"{r['exposed_comm_share']:.0%} idle {r['idle_share']:.0%}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
