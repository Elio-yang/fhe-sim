"""C: unfitted validation of the applications against Cerium Table 1 (B200), plus
sensitivity rows for the application-level modeling assumptions.

Nothing here is fitted: the only calibrated quantities are the C0 kernel parameters
(bootstrap at P = 1 and 8). Llama-3-8B is 32 x one block; BERT-base is 12 layers +
the pooler.

Outputs (results/c_validation/):
- validation.csv: app, P, model / published time, error, bootstraps, bytes (wire,
  real, padding share), the bootstrap share of the busy time, host weight bytes and
  the share of host copies hidden (Cerium: 99% on 4 GPUs for Llama), and of
  GPU-to-GPU communication hidden (Cerium: 58% on 4 GPUs for Llama);
- sensitivity.csv: one assumption changed at a time (inventory OPTIONS);
- variants.csv: each bootstrap variant's 1-GPU time next to bootstrap_32K;
- fig_validation.pdf: model vs published time per app (published hollow).

    python -m experiments.c_validation [--out DIR] [--plot-only]
"""

import argparse

from experiments.common import (
    BRICK,
    NAVY,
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
from simfhe.workloads import bootstrap_cerium, inventory, suite

GPUS = (1, 2, 4, 8)
APPS = ("llama_block", "bert")
SENSITIVITY = [  # (knob, value, meaning, apps)
    ("pt_limb_fraction", 1.0, "uncompressed plaintext reads", APPS),
    ("b35_pruned", True, "single-output bootstraps skip the 2nd StC output", APPS),
    ("mac_fusion", "entry", "one MAC kernel per op entry (not per chain)", APPS),
    (
        "host_weights",
        "exposed",
        "weight copies not prefetched (wait for inputs)",
        ("llama_block",),
    ),
    ("host_weights", "off", "no host weight streaming", ("llama_block",)),
    ("pipeline_chunks", 1, "whole streams (receives do not overlap compute)", APPS),
    ("pipeline_chunks", 32, "finer pipelining of stream receives", APPS),
]
PHASES = ("ModRaise", "CTS", "EvalMod", "STC")


def build_cfg(P):
    return run.build(calibrated(baseline(**{"system.gpus": P})))


def run_app(name, P, **options):
    cp, net, gpu, sched = build_cfg(P)
    tr = Trace(cp)
    stats = suite.build_app(tr, name, **options)
    res = schedule(tr, net, gpu, sched)
    return tr, res, stats


def bootstrap_share(tr, res):
    """Share of the summed GPU busy time spent inside bootstraps."""
    tot = boot = 0.0
    for e in tr.compute_events:
        d = (res.end[e.id] - res.start[e.id]) * 1.0
        tot += d
        if any(f"/{p}" in f"/{e.scope}" for p in PHASES):
            boot += d
    return boot / tot if tot else 0.0


def validation_rows():
    rows = []
    for name in APPS:
        app = suite.SUITE[name]
        for P in GPUS:
            tr, res, stats = run_app(name, P)
            s = metrics.summary(res)
            t = res.makespan * app.repeat / 1e6
            pub = app.published_ms[P] / 1e3
            b = s["bytes"]
            rows.append(
                {
                    "app": name,
                    "label": app.label,
                    "P": P,
                    "model_s": t,
                    "published_s": pub,
                    "error": t / pub - 1,
                    "bootstraps": stats["bootstraps"] * app.repeat,
                    "wire_GB": b["wire"] * app.repeat / 1e9,
                    "real_GB": b["real"] * app.repeat / 1e9,
                    "padding_share": b["padding"] / b["wire"] if b["wire"] else 0.0,
                    "bootstrap_share": bootstrap_share(tr, res),
                    "comm_hidden_fraction": s["comm_hidden_fraction"],
                    "exposed_comm_share": s["breakdown_mean_us"]["exposed_comm"]
                    / res.makespan,
                    "host_GB": s["host"]["bytes"] * app.repeat / 1e9,
                    "host_hidden_fraction": s["host"]["hidden_fraction"],
                    "host_compute_overlap": s["host"]["compute_overlap_fraction"],
                }
            )
    return rows


def sensitivity_rows(base):
    ref = {(r["app"], r["P"]): r["model_s"] for r in base}
    rows = []
    for name in APPS:
        app = suite.SUITE[name]
        for knob, value, what, only in SENSITIVITY:
            if name not in only:
                continue
            for P in GPUS:
                _, res, _ = run_app(name, P, **{knob: value})
                t = res.makespan * app.repeat / 1e6
                rows.append(
                    {
                        "app": name,
                        "P": P,
                        "knob": knob,
                        "value": value,
                        "meaning": what,
                        "model_s": t,
                        "default_s": ref[(name, P)],
                        "change": t / ref[(name, P)] - 1,
                        "error_vs_published": t / (app.published_ms[P] / 1e3) - 1,
                    }
                )
    return rows


def variant_rows():
    cp, net, gpu, sched = build_cfg(1)

    def t(**kw):
        tr = Trace(cp)
        bootstrap_cerium.bootstrap(tr, **kw)
        return schedule(tr, net, gpu, sched).makespan / 1e3

    rows = [
        {
            "inventory": "bootstrap_32K",
            "variant": "default",
            "ms_P1": t(),
            "pruned_ms_P1": "",
        }
    ]
    for name in ("llama3_8b_block", "bert_base_layer", "resnet20"):
        for k, st in inventory.bootstrap_variants(inventory.load(name)).items():
            rows.append(
                {
                    "inventory": name,
                    "variant": k,
                    "ms_P1": t(group=(0,), structure=st),
                    "pruned_ms_P1": t(group=(0,), structure=dict(st, twice_last=False)),
                }
            )
    return rows


def plot(out, rows):
    plt, fig, _ = fig_col(1.75)
    fig.clf()
    axes = fig.subplots(1, 2)
    for ax, name in zip(axes, APPS):
        rs = [r for r in rows if r["app"] == name]
        Ps = [int(num(r, "P")) for r in rs]
        ax.plot(
            Ps,
            [num(r, "published_s") for r in rs],
            "o--",
            color=BRICK,
            mfc="white",
            lw=1.0,
            ms=4,
            label="Cerium (measured)",
        )
        ax.plot(
            Ps,
            [num(r, "model_s") for r in rs],
            "s-",
            color=NAVY,
            lw=1.0,
            ms=3.5,
            label="Model (unfitted)",
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ps)
        ax.set_xticklabels([str(p) for p in Ps])
        ax.minorticks_off()
        ax.set_xlabel("GPUs")
        ax.set_ylim(bottom=0)
        ax.text(
            0.97, 0.95, rs[0]["label"], transform=ax.transAxes, ha="right", va="top"
        )
    axes[0].set_ylabel("Time (s)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        borderaxespad=0.0,
        handlelength=2.0,
        columnspacing=1.5,
    )
    save_fig(fig, out / "fig_validation.pdf", rect=(0, 0, 1, 0.9))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    out = out_dir("c_validation", args.out)
    if args.plot_only:
        plot(out, read_csv(out / "validation.csv"))
        return
    base = validation_rows()
    sens = sensitivity_rows(base)
    var = variant_rows()
    write_csv(out / "validation.csv", base)
    write_csv(out / "sensitivity.csv", sens)
    write_csv(out / "variants.csv", var)
    write_meta(
        out,
        "c_validation",
        {"baseline": "cerium_as_implemented", "inventory_options": inventory.OPTIONS},
        {
            f"{r['app']}_P{r['P']}": {
                k: r[k] for k in ("model_s", "published_s", "error")
            }
            for r in base
        },
        argv,
    )
    plot(out, read_csv(out / "validation.csv"))
    for r in base:
        print(
            f"{r['app']:12s} P={r['P']} model {r['model_s']:7.2f} s  published "
            f"{r['published_s']:6.1f} s  {r['error']:+.1%}  boots {r['bootstraps']}  "
            f"padding {r['padding_share']:.0%}  bootstrap share {r['bootstrap_share']:.0%}"
        )
    for r in sens:
        print(
            f"{r['app']:12s} P={r['P']} {r['knob']}={r['value']}: {r['change']:+.1%} "
            f"(vs published {r['error_vs_published']:+.1%})"
        )
    for r in var:
        print(r)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
