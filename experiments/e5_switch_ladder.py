"""E5 (Fig Q3): the computable-switch ladder on one bootstrap at P = 8.

Cumulative steps: baseline, +F1 (multicast), +F2 (integer-add reduction), +F3
(mod-aware reduction), +F4 (padding elimination). The baseline is the calibrated
"ring only" configuration (Cerium as implemented, with no in-switch compute: every
collective on ring); NCCL's own choice with NVLS (nccl_like, "as shipped") is drawn
as a reference line. Both latency models (NCCL as shipped, with NVLS's 25 us;
our idealized alpha_beta switch) and both switch policies (force: an enabled feature
is always used; available: it is a candidate and the faster algorithm wins).

F3 only matters when the mod fix-up is a separate pass (schedule.zero_copy); with
Cerium's staging copies it rides on the copy-out, so the CSV also has zero_copy rows.

    python -m experiments.e5_switch_ladder [--out DIR]
"""

import argparse

from experiments.common import (
    BLUE,
    ORANGE,
    TEXT2,
    baseline,
    bootstrap_run,
    calibrated,
    out_dir,
    plt_style,
    write_csv,
    write_meta,
)
from simfhe.obs import metrics

STEPS = ["baseline", "+F1", "+F2", "+F3", "+F4"]
MODELS = {
    "nccl": "NCCL / NVLS as shipped",
    "alpha_beta": "idealized switch (alpha-beta)",
}
POLICIES = ("force", "available")


def run_ladder(P=8):
    rows = []
    for model in MODELS:
        for policy in POLICIES:
            for zero_copy in (False, True):
                prev = None
                for k, step in enumerate(STEPS):
                    feats = {f"F{i}": i <= k for i in (1, 2, 3, 4)}
                    sets = {
                        "system.gpus": P,
                        "system.net.latency_model": model,
                        "system.switch": {**feats, "policy": policy},
                        "system.schedule.zero_copy": zero_copy,
                    }
                    res, tr = bootstrap_run(calibrated(baseline("ring_only", **sets)))
                    s = metrics.summary(res)
                    links = metrics.link_rows(res)
                    send = sum(r["bytes"] for r in links if r["link"].endswith("->sw"))
                    recv = sum(
                        r["bytes"] for r in links if r["link"].startswith("sw->")
                    )
                    cp = s["critical_path_us"]
                    r = {
                        "model": model,
                        "policy": policy,
                        "zero_copy": zero_copy,
                        "step": step,
                        "makespan_ms": res.makespan / 1000,
                        "exposed_comm_ms": s["breakdown_mean_us"]["exposed_comm"]
                        / 1000,
                        "cp_comm_latency_ms": cp.get("comm_latency", 0) / 1000,
                        "cp_comm_bandwidth_ms": cp.get("comm_bandwidth", 0) / 1000,
                        "cp_comm_staging_ms": cp.get("comm_staging", 0) / 1000,
                        "send_MiB_per_gpu": send / P / 2**20,
                        "recv_MiB_per_gpu": recv / P / 2**20,
                        "switch_replicated_MiB": s["switch"]["replicated"] / 2**20,
                        "switch_absorbed_MiB": s["switch"]["absorbed"] / 2**20,
                        "algorithms": " ".join(
                            f"{a}:{n}"
                            for a, n in sorted(s["collectives"]["by_algorithm"].items())
                        ),
                    }
                    r["delta_ms_vs_prev"] = (
                        r["makespan_ms"] - prev["makespan_ms"] if prev else 0.0
                    )
                    rows.append(r)
                    prev = r
    return rows


def reference_rows(P=8):
    """NCCL's own choice (nccl_like, NVLS available), no forced features."""
    rows = []
    for model in MODELS:
        sets = {"system.gpus": P, "system.net.latency_model": model}
        res, _ = bootstrap_run(calibrated(baseline("cerium_as_implemented", **sets)))
        rows.append(
            {
                "model": model,
                "config": "nccl_like (as shipped)",
                "makespan_ms": res.makespan / 1000,
            }
        )
    return rows


def plot(rows, out, refs=()):
    plt = plt_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    x = list(range(len(STEPS)))
    for ax, model in zip(axes[:2], MODELS):
        allv = []
        for policy, color, marker in zip(POLICIES, (BLUE, ORANGE), ("o", "s")):
            sub = [
                r
                for r in rows
                if r["model"] == model and r["policy"] == policy and not r["zero_copy"]
            ]
            vals = [r["makespan_ms"] for r in sub]
            allv += vals
            ax.plot(x, vals, color=color, marker=marker, label=f"policy {policy}")
            other = [
                r["makespan_ms"]
                for r in rows
                if r["model"] == model
                and r["policy"] != policy
                and not r["zero_copy"]
                and r["step"] == STEPS[-1]
            ][0]
            if policy == "available" or abs(other - vals[-1]) > 1e-6:
                ax.annotate(
                    f"{vals[-1]:.2f}",
                    (x[-1], vals[-1]),
                    textcoords="offset points",
                    xytext=(5, -3 if policy == "available" else 3),
                    fontsize=6.5,
                    color=TEXT2,
                )
        for ref in refs:
            if ref["model"] == model:
                ax.axhline(
                    ref["makespan_ms"],
                    color=TEXT2,
                    linewidth=0.8,
                    linestyle="--",
                    label="NCCL's choice (ring/NVLS)",
                )
                allv.append(ref["makespan_ms"])
        lo, hi = min(allv), max(allv)
        pad = (hi - lo) * 0.35 + 0.05
        ax.set_ylim(lo - pad, hi + pad * 1.6)
        ax.set_xlim(-0.3, len(STEPS) - 0.4)
        ax.set_xticks(x, STEPS)
        ax.set_ylabel("bootstrap time, P = 8 (ms)")
        ax.set_title(f"({'a' if model == 'nccl' else 'b'}) {MODELS[model]}")
        ax.legend(loc="upper right", fontsize=6.5)
    ax = axes[2]
    w = 0.38
    sub = [
        r
        for r in rows
        if r["model"] == "nccl" and r["policy"] == "force" and not r["zero_copy"]
    ]
    top = 0.0
    for j, (key, label, color) in enumerate(
        (
            ("send_MiB_per_gpu", "sent (GPU to switch)", BLUE),
            ("recv_MiB_per_gpu", "received (switch to GPU)", ORANGE),
        )
    ):
        pos = [i + (j - 0.5) * w for i in x]
        vals = [r[key] for r in sub]
        top = max(top, max(vals))
        ax.bar(
            pos,
            vals,
            width=w,
            color=color,
            label=label,
            edgecolor="white",
            linewidth=1.0,
        )
    ax.set_ylim(0, top * 1.35)
    ax.set_xticks(x, STEPS)
    ax.set_ylabel("MiB per GPU per bootstrap")
    ax.set_title("(c) per-GPU link bytes (features forced)")
    ax.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "e5_switch_ladder.pdf")
    fig.savefig(out / "e5_switch_ladder.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = out_dir("e5_switch_ladder", args.out)
    rows = run_ladder()
    refs = reference_rows()
    write_csv(out / "ladder.csv", rows)
    write_csv(out / "reference.csv", refs)
    plot(rows, out, refs)
    summary = {
        "deltas_ms": {},
        "makespan_ms": {},
        "nccl_like_reference_ms": {r["model"]: r["makespan_ms"] for r in refs},
    }
    for model in MODELS:
        for policy in POLICIES:
            for zc in (False, True):
                key = f"{model}/{policy}" + ("/zero_copy" if zc else "")
                sub = [
                    r
                    for r in rows
                    if r["model"] == model
                    and r["policy"] == policy
                    and r["zero_copy"] == zc
                ]
                summary["makespan_ms"][key] = {r["step"]: r["makespan_ms"] for r in sub}
                summary["deltas_ms"][key] = {
                    r["step"]: r["delta_ms_vs_prev"] for r in sub
                }
    summary["notes"] = [
        "F3 = 0 with staging copies (the mod fix-up rides on the copy-out); see the "
        "zero_copy rows.",
        "Under force, F1/F2 switch every AG/RS to NVLS-like algorithms even where the "
        "model rates ring faster (e.g. the P/2 EvalMod groups).",
    ]
    write_meta(
        out,
        "e5_switch_ladder",
        {
            "baseline": "cerium_as_implemented",
            "P": 8,
            "steps": STEPS,
            "models": list(MODELS),
            "policies": list(POLICIES),
        },
        summary,
        argv,
    )
    for key, d in summary["makespan_ms"].items():
        print(key, {k: round(v, 3) for k, v in d.items()})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
