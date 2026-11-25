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
import os

from experiments.common import (
    BAR,
    NAVY,
    TEAL,
    BRICK,
    TEXT2,
    baseline,
    bootstrap_run,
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


def _series(rows, model, policy):
    return [
        num(r, "makespan_ms")
        for r in rows
        if r["model"] == model
        and r["policy"] == policy
        and str(r["zero_copy"]) in ("False", "0", "")
    ]


def plot_figs(rows, refs, out):
    """fig_switch_ladder.pdf and fig_switch_bytes.pdf (single column)."""
    x = list(range(len(STEPS)))
    plt, fig, ax = fig_col(1.9)
    lines = [
        ("nccl", "force", "NCCL, force", NAVY, "o", "-"),
        ("nccl", "available", "NCCL, available", BRICK, "s", "-"),
        ("alpha_beta", "available", "ideal switch", TEAL, "^", "-"),
    ]
    lows = []
    talk = os.environ.get("SIMFHE_TALK") == "1"  # slides: end values in the legend
    for model, policy, label, color, marker, ls in lines:
        vals = _series(rows, model, policy)
        rel = [v / vals[0] for v in vals]
        lows += rel
        if talk:
            label = f"{label} ({rel[-1]:.3f})"
        ax.plot(
            x,
            rel,
            color=color,
            marker=marker,
            markersize=3.8,
            linewidth=1.3,
            linestyle=ls,
            label=label,
        )
        if not talk:
            ax.annotate(
                f"{rel[-1]:.3f}",
                (x[-1], rel[-1]),
                textcoords="offset points",
                xytext=(4, -2),
                fontsize=7,
                color=TEXT2,
            )
    for k, ref in enumerate(refs):
        model = ref["model"]
        base = _series(rows, model, "available")[0]
        y = num(ref, "makespan_ms") / base
        color = BRICK if model == "nccl" else TEAL
        ax.plot(
            [x[-1] + 0.4, x[-1] + 0.8],
            [y, y],
            color=color,
            linestyle="--",
            linewidth=1.3,
            label="NCCL's choice" if k == 0 else None,
        )
        lows.append(y)
    ax.axhline(1.0, color=TEXT2, linewidth=0.6)
    ax.set_xticks(x, ["ring", "+F1", "+F2", "+F3", "+F4"])
    ax.set_xlim(-0.3, len(STEPS) - 1 + 0.95)
    ax.set_ylim(min(lows) - 0.015, max(1.03, max(lows) + 0.01))
    ax.set_xlabel("switch features (cumulative)")
    ax.set_ylabel("time vs ring-only")
    legend_top(ax, 2)
    save_fig(fig, out / "fig_switch_ladder.pdf")
    plt.close(fig)

    plt, fig, ax = fig_col(1.7)
    w = 0.38
    sub = [
        r
        for r in rows
        if r["model"] == "nccl"
        and r["policy"] == "force"
        and str(r["zero_copy"]) in ("False", "0", "")
    ]
    top = 0.0
    for j, (key, label, color) in enumerate(
        (
            ("send_MiB_per_gpu", "sent (GPU to switch)", NAVY),
            ("recv_MiB_per_gpu", "received (switch to GPU)", BRICK),
        )
    ):
        vals = [num(r, key) for r in sub]
        top = max(top, max(vals))
        ax.bar(
            [i + (j - 0.5) * w for i in x],
            vals,
            width=w,
            color=color,
            label=label,
            **BAR,
        )
    ax.set_xticks(x, ["ring", "+F1", "+F2", "+F3", "+F4"])
    ax.set_ylim(0, top * 1.08)
    ax.set_ylabel("MiB per GPU")
    legend_top(ax, 2)
    save_fig(fig, out / "fig_switch_bytes.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the CSVs")
    args = ap.parse_args(argv)
    out = out_dir("e5_switch_ladder", args.out)
    if args.plot_only:
        plot_figs(read_csv(out / "ladder.csv"), read_csv(out / "reference.csv"), out)
        return
    rows = run_ladder()
    refs = reference_rows()
    write_csv(out / "ladder.csv", rows)
    write_csv(out / "reference.csv", refs)
    plot_figs(rows, refs, out)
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
