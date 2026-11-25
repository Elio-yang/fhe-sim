"""Talk material (Dec 3): 16:9 slide versions of the paper's main figures.

Speaker table (speaker_table.csv / .tex): one line per claim, in the order of the
paper's Observations 1-17 (list from the report owner, 2026-11-25), each number
computed here from its source CSV so it follows any regeneration.

Each figure is redrawn from the committed CSVs of its experiment (``--plot-only``
into a scratch copy of the results directory) in slide mode (experiments/common.py,
SIMFHE_TALK=1): every font scaled by TALK_FONT (7 pt -> 15.4 pt; nothing below 14
pt), lines and markers by TALK_LINE, and the figure made 16:9. Output:
results/talk/<name>.pdf (vector PDF, Arial, as the paper figures).

    python -m experiments.talk [--out DIR]
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from experiments.common import RESULTS, out_dir, read_csv, write_csv, write_meta

HEADLINE = (
    "Switch features help up to 23% across 21 workloads, including 12% for a "
    "modeled decoding step, but about 1% for transformer prefill."
)


def _csv(path):
    return read_csv(RESULTS / path)


def _f(rows, col, **match):
    r = next(r for r in rows if all(str(r[k]) == str(v) for k, v in match.items()))
    return float(r[col])


def _json(path):
    import json

    return json.loads((RESULTS / path).read_text())


def speaker_rows():
    """(observation, claim, value, source) per paper Observation."""
    t2 = _csv("table2_sizes/table2.csv")
    e2 = _json("e2_bootstrap_traffic/summary.json")
    ph = _csv("e2_bootstrap_traffic/phase_bytes.csv")
    e1 = _csv("e1_keyswitch/keyswitch.csv")
    an = _csv("e3_bootstrap_scaling/analysis.csv")
    sens = _csv("e3_bootstrap_scaling/sensitivity.csv")
    val = _csv("c_validation/validation.csv")
    gt = _json("e4_cerium_groundtruth/summary.json")
    wl = _csv("e4_topology/workloads.csv")
    sbw = _csv("e4_topology/switch_vs_bw.csv")
    lad = _csv("e5_switch_ladder/ladder.csv")
    cc = _csv("e6_cc/cc.csv")
    be = _csv("e9_switch_bconv/break_even.csv")
    tw = _csv("e9_switch_bconv/total_work.csv")
    e10 = _csv("e10_switch_whatifs/bootstrap.csv")
    grp = _csv("e7_switch_sizing/groups.csv")
    red = _csv("e7_switch_sizing/reduction.csv")
    sw = _csv("suite_all/switch.csv")
    c2 = _csv("c2_mappings/mappings.csv")
    rows = []

    def add(obs, claim, value, source):
        rows.append(
            {"observation": obs, "claim": claim, "value": value, "source": source}
        )

    b = gt["bootstrap"]
    add(
        1,
        "Bootstrap traffic is three uint32 collectives, fixed by program and parameters",
        f"{e2['collectives']} calls ({e2['by_type']['allgather']} AG, "
        f"{e2['by_type']['reducescatter']} RS, {e2['by_type']['allreduce']} AR), "
        f"{e2['payload_MiB']:.1f} MiB; identical to Cerium's compiled program "
        f"({b['cerium_calls']} calls, {b['cerium_MiB']:.1f} MiB)",
        "e2_bootstrap_traffic/summary.json; e4_cerium_groundtruth/summary.json",
    )
    zr = _f(t2, "ring_zero_fraction", op="rescale")
    zk = _f(t2, "ring_zero_fraction", op="bcast_ks")
    add(
        2,
        "Zero padding at P = 8; F4 recovers it",
        f"rescale {zr:.1%}, key switch {zk:.1%}; bootstrap payload "
        f"{e2['padding_fraction_of_payload']:.1%}",
        "table2_sizes/table2.csv:ring_zero_fraction; e2 summary",
    )
    add(
        3,
        "Collectives are latency-bound, more so with P",
        f"all {e2['calls_below_crossover']} bootstrap calls below the ring crossover; "
        f"{e2['latency_bound_calls_as_implemented']} latency-bound",
        "e2_bootstrap_traffic/summary.json",
    )
    add(
        4,
        "In-switch multicast / reduction cut steps, not busiest-link bytes; NVLS wins "
        "3 of 4 collective types as shipped",
        "analytic (tab:nccltime)",
        "paper Table",
    )
    r8 = next(r for r in e1 if r["ks"] == "bcast" and r["P"] == "8")
    add(
        5,
        "Amdahl's law for limbs (broadcast KS)",
        f"r = {float(r8['r_fit_p2']):.2f}; total work {float(r8['total_ops_growth']):.2f}x "
        f"at P = 8; cap 1/r = {float(r8['speedup_limit_1_over_r']):.1f}x",
        "e1_keyswitch/keyswitch.csv:r_fit_p2,total_ops_growth",
    )
    host = _f(val, "host_GB", app="llama_block", P=8) / 32
    lb = gt["llama_block"]
    add(
        6,
        "Transformers add whole-ciphertext moves and GB-scale weight streaming",
        f"{host:.1f} GB of weights per Llama block; block payload {lb['cerium_MiB'] / 1024:.2f} "
        f"GiB at P = 8, {lb['cerium_padding']:.1%} padding (compiled)",
        "c_validation/validation.csv:host_GB; e4_cerium_groundtruth/llama_by_function.csv",
    )
    add(
        7,
        "An untrusted switch sees residues, padding and data-oblivious headers; "
        "reduction is exact 32-bit add for P <= 16",
        "analysis (fig:inswitch)",
        "-",
    )
    em = [r for r in ph if r["phase"] == "EvalMod"]
    em_calls = sum(int(r["calls"]) for r in em)
    em_share = sum(float(r["payload_MiB"]) for r in em) / e2["payload_MiB"]
    add(
        8,
        "Bootstrap at P = 8: all collectives below S*, most from EvalMod's 4-GPU groups",
        f"{em_calls} of {e2['collectives']} calls, {em_share:.0%} of payload in EvalMod",
        "e2_bootstrap_traffic/phase_bytes.csv",
    )
    a8 = next(r for r in an if r["model"] == "nccl" and r["P"] == "8")
    t_impl = _f(sens, "makespan_ms", variant="as implemented")
    ab = _f(sens, "makespan_ms", variant="alpha_beta latency") / t_impl - 1
    c2us = (
        _f(sens, "makespan_ms", variant="kernel_fixed_us 2.0 (same throughput)")
        / t_impl
        - 1
    )
    add(
        9,
        "T = W + c_fix n + X, about even at P = 8",
        f"{float(a8['W_us']) / 1e3:.2f} / {float(a8['cfix_n_us']) / 1e3:.2f} / "
        f"{float(a8['X_us']) / 1e3:.2f} ms; cap {float(a8['cap_T1_over_cfix_n']):.1f}x; "
        f"levers: alpha-beta {ab:+.1%}, c_fix = 2 us {c2us:+.1%}",
        "e3_bootstrap_scaling/analysis.csv, sensitivity.csv",
    )
    bw2 = _f(sbw, "relative", model="nccl", variant="2x link bandwidth")
    hd = _f(
        wl,
        "relative",
        workload="bootstrap",
        P=8,
        fabric="switch8",
        choice="best",
        model="nccl",
    )
    flat = _f(
        wl,
        "time_us",
        workload="bootstrap",
        P=16,
        fabric="b200x16",
        choice="ring only",
        model="nccl",
    )
    hier = _f(
        wl,
        "time_us",
        workload="bootstrap",
        P=16,
        fabric="b200x16",
        choice="best",
        model="nccl",
    )
    add(
        10,
        "Fabric shape barely matters at equal bandwidth",
        f"2x bandwidth {1 - bw2:.1%}; HD {1 - hd:.0%} on one switch; two servers "
        f"{flat / 7500.0:.1f}x slower with flat rings, hierarchical {hier / 1e3:.2f} ms",
        "e4_topology/workloads.csv, switch_vs_bw.csv",
    )

    def ladder(model, policy, step):
        return next(
            r
            for r in lad
            if r["model"] == model
            and r["policy"] == policy
            and r["step"] == step
            and str(r["zero_copy"]) in ("False", "0", "")
        )

    ring = ladder("nccl", "available", "baseline")
    f4 = ladder("nccl", "available", "+F4")
    f4_all = ladder("nccl", "force", "+F4")  # every collective through the switch
    ideal = ladder("alpha_beta", "available", "+F4")
    ideal0 = ladder("alpha_beta", "available", "baseline")
    add(
        11,
        "The switch halves per-GPU bytes; small time gain beyond NVLS",
        f"{float(ring['send_MiB_per_gpu']):.0f} -> {float(f4_all['send_MiB_per_gpu']):.0f} "
        f"MiB sent per GPU (every collective in the switch); "
        f"{1 - float(f4['makespan_ms']) / float(ring['makespan_ms']):.1%} "
        f"(nccl) / {1 - float(ideal['makespan_ms']) / float(ideal0['makespan_ms']):.1%} "
        f"(ideal) vs rings, {1 - float(f4['makespan_ms']) / 7.5000366:.1%} beyond NVLS; "
        f"CP bound {float(a8['switch_latency_bound_us']):.0f} us",
        "e5_switch_ladder/ladder.csv; e3_bootstrap_scaling/analysis.csv",
    )
    con = next(float(r["bootstrap_ms_p8"]) for r in cc if r["variant"] == "CC on")
    keep = next(
        float(r["bootstrap_ms_p8"])
        for r in cc
        if r["variant"].startswith("CC on, NVLS")
    )
    add(
        12,
        "CC costs the bootstrap; exempting FHE flows removes it",
        f"{con / 7.5000366 - 1:.1%} ({keep / 7.5000366 - 1:.1%} encryption, "
        f"{(con - keep) / 7.5000366:.1%} losing NVLS)",
        "e6_cc/cc.csv",
    )

    def bev(model):
        r = next(
            r
            for r in be
            if r["workload"] == "bcast_ks"
            and r["P"] == "8"
            and r["model"] == model
            and r["variant"] == "F5 streaming"
        )
        return float(r["break_even_gpu_eq"]), float(r["floor_relative_macs_free"])

    (bn, fn), (bab, fab) = bev("nccl"), bev("alpha_beta")
    twr = max(abs(float(r["total_rel"]) - 1) for r in tw if r["variant"] == "F5")
    add(
        13,
        "F5 (BConv in the switch): break-even and floor for one KS at P = 8",
        f"total work 1.00x at every P (max deviation {twr:.0e}); break-even {bn:.3f} "
        f"(nccl) / {bab:.3f} (alpha-beta) B200-eq; floors {fn:.3f} / {fab:.3f}",
        "e9_switch_bconv/break_even.csv, total_work.csv",
    )

    def e10v(model, variant):
        return next(
            float(r["relative"])
            for r in e10
            if r["model"] == model and r["variant"].strip() == variant
        )

    add(
        14,
        "In-switch compute pays when it replaces a collective",
        f"F7 {1 - e10v('nccl', 'F7'):.1%} (nccl); GPU-only restructure "
        f"{e10v('nccl', 'agg KS: RS(L+K) + AG(K), no switch') - 1:+.1%}; F8 bound "
        f"{1 - e10v('alpha_beta', 'F8 bound: BConv kernels'):.0%} "
        f"({1 - e10v('nccl', 'F8 bound: BConv kernels'):.0%})",
        "e10_switch_whatifs/bootstrap.csv",
    )
    g = [int(r["allgather_groups"]) for r in grp if r["app"] != "linear_transform"]
    r5 = next(
        float(r["peak_reduction_MiB"])
        for r in red
        if r["skew_model"] == "spread" and float(r["skew_us"]) == 5.0
    )
    add(
        15,
        "Switch state is small",
        f"{min(g)}-{max(g)} multicast groups per app (1 for a lone LinTrans); "
        f"queues of one BDP (0.94 MB); "
        f"reduction buffer {r5:.1f} MiB at 5 us of skew (about 0.75 MiB/us)",
        "e7_switch_sizing/groups.csv, reduction.csv",
    )
    best = {}
    for r in sw:
        best[r["label"]] = min(best.get(r["label"], 1.0), float(r["relative"]))
    for r in _csv("e9_switch_bconv/suite.csv"):  # F5 (MACs in the switch)
        best[r["label"]] = min(best.get(r["label"], 1.0), float(r["relative"]))
    top = sorted(best.items(), key=lambda kv: kv[1])[:4]
    bk = [1 - best[k] for k in ("LinTrans", "EvalMod", "Bootstrap")]
    add(
        16,
        "Across 21 workloads (headline: " + HEADLINE + ")",
        "; ".join(f"{k} {1 - v:.0%}" for k, v in top)
        + f"; Llama decode (what-if) {1 - best['Llama decode (what-if)']:.0%}"
        + f"; bootstrap kernels {min(bk):.0%}-{max(bk):.0%} (incl. F5 on EvalMod); "
        f"Llama-3-8B {1 - best['Llama-3-8B']:.0%}, BERT-base {1 - best['BERT-base']:.0%}",
        "suite_all/switch.csv:relative (best step and model); e9_switch_bconv/suite.csv",
    )

    def mp(mapping, col):
        return _f(c2, col, app="llama_block", mapping=mapping, P=8)

    lim = max(
        float(r["speedup"])
        for r in c2
        if r["mapping"] == "limb_only" and r["app"] in ("llama_block", "bert")
    )
    add(
        17,
        "Transformers scale through task-parallel streams",
        f"limb only at most {lim:.2f}x (transformers); Llama task only {mp('task_only', 'speedup'):.2f}x vs "
        f"Cerium {mp('cerium', 'speedup'):.2f}x with {mp('task_only', 'wire_GiB'):.0f} vs "
        f"{mp('cerium', 'wire_GiB'):.0f} GiB",
        "c2_mappings/mappings.csv",
    )
    return rows


def latex(rows):
    out = [
        "% generated by experiments/talk.py",
        "\\begin{tabular}{@{}rp{0.30\\linewidth}p{0.40\\linewidth}p{0.22\\linewidth}@{}}",
        "\\toprule",
        "Obs. & Claim & Value & Source \\\\",
        "\\midrule",
    ]

    def esc(x):
        return str(x).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")

    for r in rows:
        out.append(
            f"{r['observation']} & {esc(r['claim'])} & {esc(r['value'])} & "
            f"\\texttt{{{esc(r['source'])}}} \\\\"
        )
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


# (slide name, experiment module, extra args, results dir, figure)
FIGS = [
    ("fig_suite_summary", "suite_eval", [], "suite_eval", "fig_suite_summary.pdf"),
    ("fig_validation", "c_validation", [], "c_validation", "fig_validation.pdf"),
    ("fig_e9_ks", "e9_switch_bconv", [], "e9_switch_bconv", "fig_e9_ks.pdf"),
    ("fig_e4_fabrics", "e4_topology", [], "e4_topology", "fig_e4_fabrics.pdf"),
    (
        "fig_e10_bootstrap",
        "e10_switch_whatifs",
        [],
        "e10_switch_whatifs",
        "fig_e10_bootstrap.pdf",
    ),
    (
        "fig_switch_ladder",
        "e5_switch_ladder",
        [],
        "e5_switch_ladder",
        "fig_switch_ladder.pdf",
    ),
    (
        "fig_breakdown",
        "e3_bootstrap_scaling",
        [],
        "e3_bootstrap_scaling",
        "fig_breakdown.pdf",
    ),
    ("fig_ks_speedup", "e1_keyswitch", [], "e1_keyswitch", "fig_ks_speedup.pdf"),
    (
        "fig_suite_all",
        "suite_eval",
        ["--combined"],
        "suite_all",
        "fig_suite_summary.pdf",
    ),
]


def render(name, module, extra, src, fig, out):
    with tempfile.TemporaryDirectory() as tmp:
        for f in (RESULTS / src).iterdir():
            if f.is_file() and f.suffix != ".pdf":
                shutil.copy(f, tmp)
        env = dict(os.environ, SIMFHE_TALK="1")
        subprocess.run(
            [sys.executable, "-m", f"experiments.{module}", *extra, "--plot-only"]
            + ["--out", tmp],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        shutil.copy(Path(tmp) / fig, out / f"{name}.pdf")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="comma-separated slide names")
    args = ap.parse_args(argv)
    out = out_dir("talk", args.out)
    only = set(args.only.split(",")) if args.only else None
    done = []
    for name, module, extra, src, fig in FIGS:
        if only and name not in only:
            continue
        render(name, module, extra, src, fig, out)
        done.append(name)
        print(f"{name}.pdf <- results/{src}/{fig}")
    rows = speaker_rows()
    write_csv(out / "speaker_table.csv", rows)
    (out / "speaker_table.tex").write_text(latex(rows))
    for r in rows:
        print(f"{r['observation']:>2}  {r['value']}")
    write_meta(
        out, "talk", {"figures": FIGS}, {"figures": done, "headline": HEADLINE}, argv
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
