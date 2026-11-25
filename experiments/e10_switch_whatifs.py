"""E10: in-switch compute what-ifs (Milestone G2): F6, F7, F8 next to F5.

- F5: basis conversion in the switch (E9);
- F6: rescale assist: the switch reduces the dropped limb(s) per destination (the
  BConv of a DoubleRescale) and sends each GPU its own converted limbs;
- F7: stateful in-switch accumulators for the aggregation key switch: the switch
  sums the (L + K)-limb partials before ModDown, so each GPU ModDowns only its own
  limbs (no replicated ModDown, no ReduceScatter); F7 stream sends every giant
  step's partial as soon as it is produced;
- F7's attribution baseline, GPU only: the aggregation key switch ReduceScatters
  its (L + K)-limb partials, AllGathers the K extension limbs and ModDowns only its
  own limbs (no replicated ModDown, no switch, two collectives);
- F8 bound: chosen GPU kernels run elsewhere for free (GpuModel.offload_kinds),
  with no data movement: an upper bound on what any in-switch placement of them
  could buy. "BConv kernels": ModUp and ModDown; "+ key mult": also the
  evaluation-key inner products (keys are public; a switch would need to store
  them, about 128 MB per rotation key at L = 51).
Switch MAC rates in B200-equivalents (switch_compute.gpu_equivalent_rate): 1x,
10x and free (1e18 MACs/s). Both latency models; one switch step per switch op.
All what-ifs: every in-switch operand is a ciphertext residue or a public constant;
like F1-F5 they are off under confidential computing unless NVLS stays on or FHE
flows are exempt.

Outputs (results/e10_switch_whatifs/): bootstrap.csv and fig_e10_bootstrap.pdf
(bootstrap at P = 8, time vs as implemented), suite.csv (EvalMod, LinTrans, HELR,
ResNet-20 at P = 8, rate 10x).

    python -m experiments.e10_switch_whatifs [--out DIR] [--plot-only]
"""

import argparse

from experiments.common import (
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
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.switch_compute import gpu_equivalent_rate
from simfhe.obs import metrics
from simfhe.workloads import suite

MODELS = ("alpha_beta", "nccl")
RATES = (("1x", 1.0), ("10x", 10.0), ("free", None))
F14 = {"F1": True, "F2": True, "F4": True, "policy": "available"}
SWITCH_VARIANTS = [  # (label, switch features) run at every MAC rate
    ("F5", {"F5": True}),
    ("F6", {"F6": True}),
    ("F7", {"F7": True}),
    ("F7 stream", {"F7_stream": True}),
    ("F5 + F6 + F7", {"F5": True, "F6": True, "F7": True}),
]
FIXED_VARIANTS = [  # (label, config sets) with no switch MAC rate
    ("F1-F4", {"system.switch": F14}),
    ("agg KS: RS(L+K) + AG(K), no switch", {"cerium": {"agg_restructured": True}}),
    ("F8 bound: BConv kernels", {"offload": ("mod_up", "mod_down")}),
    ("F8 bound: + key mult", {"offload": ("mod_up", "mod_down", "key_mult")}),
]
SUITE_APPS = ("evalmod", "linear_transform", "helr", "resnet20")


def gpu_eq():
    _, _, gpu, _ = run.build(calibrated(baseline()))
    return gpu_equivalent_rate(gpu)


def cfg(model, P=8, switch=None, rate=None, offload=None, cerium=None):
    sets = {"system.gpus": P, "system.net.latency_model": model}
    if cerium:
        sets["system.cerium"] = cerium
    if switch:
        sets["system.switch"] = switch
    if rate is not None:
        sets["system.switch_compute"] = {"mac_rate_per_s": rate}
    c = calibrated(baseline(**sets))
    if offload:
        g = c["system"]["gpu"]
        g = dict(g) if isinstance(g, dict) else {"preset": g}
        g["offload_kinds"] = list(offload)
        c["system"]["gpu"] = g
    return c


def run_app(name, c):
    cp, net, gpu, sched = run.build(c)
    tr = Trace(cp)
    suite.build_app(tr, name)
    return schedule(tr, net, gpu, sched)


def rows_for(app, rates=RATES):
    eq = gpu_eq()
    out = []
    for model in MODELS:
        ref = run_app(app, cfg(model)).makespan
        for label, sets in FIXED_VARIANTS:
            res = run_app(
                app,
                cfg(
                    model,
                    switch=sets.get("system.switch"),
                    offload=sets.get("offload"),
                    cerium=sets.get("cerium"),
                ),
            )
            out.append(
                {
                    "app": app,
                    "model": model,
                    "variant": label,
                    "rate": "",
                    "time_us": res.makespan,
                    "relative": res.makespan / ref,
                    "switch_macs": 0,
                }
            )
        for label, sw in SWITCH_VARIANTS:
            for rname, x in rates:
                rate = 1e18 if x is None else x * eq
                res = run_app(app, cfg(model, switch=sw, rate=rate))
                s = metrics.summary(res)["switch_compute"]
                out.append(
                    {
                        "app": app,
                        "model": model,
                        "variant": label,
                        "rate": rname,
                        "time_us": res.makespan,
                        "relative": res.makespan / ref,
                        "switch_macs": s["macs"],
                    }
                )
    return out


RATE_STYLE = {
    "1x": (OCHRE, "o"),
    "10x": (TEAL, "^"),
    "free": (NAVY, "x"),
    "": (PLUM, "D"),
}


def plot(out, rows):
    labels = (
        [v for v, _ in FIXED_VARIANTS[:1]]
        + [v for v, _ in SWITCH_VARIANTS]
        + [v for v, _ in FIXED_VARIANTS[1:]]
    )
    n = len(labels)
    h = 0.75 + 0.15 * n
    plt, fig, ax = fig_col(h)
    ax.set_yticks(range(n), labels)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    handles, hl = [], []
    for rate, (color, mk) in RATE_STYLE.items():
        for model, alpha in (("nccl", 0.35), ("alpha_beta", 1.0)):
            xs, ys = [], []
            for i, lab in enumerate(labels):
                r = next(
                    (
                        r
                        for r in rows
                        if r["variant"] == lab
                        and r["model"] == model
                        and r["rate"] == rate
                    ),
                    None,
                )
                if r:
                    xs.append(num(r, "relative"))
                    ys.append(i)
            hd = ax.plot(xs, ys, mk, color=color, alpha=alpha, markersize=4)[0]
            if model == "alpha_beta":
                handles.append(hd)
                hl.append({"": "no switch MACs"}.get(rate, f"MACs {rate}"))
    handles.append(ax.plot([], [], "o", color=TEXT, alpha=0.35, markersize=4)[0])
    hl.append("light = nccl")
    ax.axvline(1.0, color=TEXT, lw=0.6)
    ax.set_xlabel("Bootstrap, P = 8: time vs as implemented", loc="right")
    fig.legend(
        handles,
        hl,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        borderaxespad=0.0,
        handlelength=1.0,
        columnspacing=0.8,
        fontsize=6.5,
    )
    save_fig(fig, out / "fig_e10_bootstrap.pdf", rect=(0, 0, 1, 1 - 0.36 / h))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    out = out_dir("e10_switch_whatifs", args.out)
    if args.plot_only:
        plot(out, read_csv(out / "bootstrap.csv"))
        return
    boot = rows_for("bootstrap")
    st = []
    for app in SUITE_APPS:
        st += rows_for(app, rates=(("10x", 10.0),))
        print(f"{app}: done", flush=True)
    write_csv(out / "bootstrap.csv", boot)
    write_csv(out / "suite.csv", st)
    write_meta(
        out,
        "e10_switch_whatifs",
        {
            "models": MODELS,
            "rates": [r for r, _ in RATES],
            "gpu_eq_macs_per_s": gpu_eq(),
        },
        {f"{r['model']} {r['variant']} {r['rate']}": r["relative"] for r in boot},
        argv,
    )
    plot(out, boot)
    for r in boot + st:
        print(
            f"{r['app']:16s} {r['model']:10s} {r['variant']:26s} {r['rate']:5s} "
            f"{r['relative']:.3f}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
