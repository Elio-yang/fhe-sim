"""E4 ground truth: Cerium's compiled collectives vs the simulator (compile only).

Cerium's compiler (commit 6b48704, built without its CUDA runtime) compiled
bootstrap_32K and one Llama-3-8B block at P = 8; nothing ran on a GPU. Each compiled
function writes <out>/<function>/partition_<j>/ll.functions, whose collective blocks
(Drm = AllGather, Ags = ReduceScatter, Ard = AllReduce) give the group size, the
chunk m and, in .comm_dests, a "Z" for every zero (padding) slot. ``--extract``
reads those files into cerium_collectives.json (committed here), so the comparison
regenerates without the compiler output:

    python -m experiments.e4_cerium_groundtruth --extract <out> [--out DIR]
    python -m experiments.e4_cerium_groundtruth [--out DIR]

Outputs:
- bootstrap_by_type.csv: per (collective, group size): calls, MiB and padding,
  Cerium vs ours as compiled (the default) vs ours before E4 (merge at the EvalMod
  exit only, none of the four compiled details; the pre-E4 E2 trace);
- bootstrap_sequence.csv: partition 0's 41 calls in program order, side by side;
- llama_by_function.csv: per Cerium function of the Llama block and (collective,
  group size): Cerium vs ours (simulated steps mapped to Cerium's functions);
- summary.json (and meta.json): the totals.

Padding: a slot is padding if every member's .comm_dests shows "Z" there
(traces.measure_cerium), the same definition as CommEvent.padding_fraction.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from experiments.common import baseline, calibrated, out_dir, write_csv, write_meta
from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.workloads import bootstrap_cerium, inventory, traces

MiB = 1 << 20
COMPILER = {
    "cerium_commit": "6b48704",
    "build": "compiler only (cerium/compiler + its pybind11 module), out of tree, "
    "CMake + Ninja, g++ 10.5, Python 3.10, pybind11 at Cerium's pinned 6079989",
    "commands": [
        "python benchmarks/bootstrap_32K/bootstrap.py --gpus 8 --prefix <out>/bootstrap_32K/",
        "LLAMA_SKIP_GPU_LOCAL_FUNCTIONS=0 python benchmarks/llama/llama_cerium.py "
        "--gpus 8 --num_blocks 1 --prefix <out>/llama_local/",
    ],
    "ran_on_gpu": False,
}
BOOTSTRAP_FN = "bootstrap_32Kslots_33levels_8gpus"
LLAMA_FNS = (
    "rmsnorm_att_8gpu",
    "attention_matmul_qkv_8gpu",
    "attention_score_softmax_8gpu",
    "llama_8gpu_1blocks",
    "attention_matmul_o_8gpu",
    "rmsnorm_ffn_8gpu",
    "ffn_matmul_vw_8gpu",
    "ffn_silu_8gpu",
    "ffn_matmul_o_8gpu",
)
# our inventory steps -> the Cerium function that holds their collectives
STEP_TO_FN = {
    "rmsnorm_att": "rmsnorm_att_8gpu",
    "attention_qkv": "attention_matmul_qkv_8gpu",
    "attention_qk": "attention_score_softmax_8gpu",
    "attention_softmax": "attention_score_softmax_8gpu",
    "attention_sv": "llama_8gpu_1blocks",
    "attention_o": "attention_matmul_o_8gpu",
    "residual_att": "llama_8gpu_1blocks",
    "rmsnorm_ffn": "rmsnorm_ffn_8gpu",
    "ffn_vw": "ffn_matmul_vw_8gpu",
    "ffn_silu": "ffn_silu_8gpu",
    "ffn_o": "ffn_matmul_o_8gpu",
    "residual_ffn": "llama_8gpu_1blocks",
}
PRE_E4 = {
    "bootstrap_to_ephemeral": False,
    "modraise_ext_gather": False,
    "evalmod_receive_per_poly": False,
    "bootstrap_horizontal_fusion": False,
}


def extract(src: Path) -> dict:
    """{function: extract_cerium(...)} from a compiler output tree."""
    out = {}
    for d in sorted(src.rglob("partition_0")):
        fn = d.parent
        if fn.name in out or not (d / "ll.functions").exists():
            continue
        out[fn.name] = traces.extract_cerium(fn)
    return out


def _build(P=8, cp_overrides=None):
    cp, net, gpu, sched = run.build(calibrated(baseline(**{"system.gpus": P})))
    if cp_overrides:
        from dataclasses import replace

        cp = replace(cp, **cp_overrides)
    return Trace(cp)


def _agg_cerium(rows, lb):
    g = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        a = g[(r["collective"], r["comm_size"])]
        a[0] += 1
        a[1] += r["slots"] * lb
        a[2] += (r["slots"] - r["real_slots"]) * lb
    return g


def _agg_ours(evs):
    g = defaultdict(lambda: [0, 0, 0.0])
    for e in evs:
        a = g[(e.collective.value, e.P)]
        a[0] += e.count
        a[1] += e.buffer_bytes * e.count
        a[2] += e.buffer_bytes * e.padding_fraction * e.count
    return g


def _cells(prefix, a):
    calls, b, pad = a
    return {
        f"{prefix}_calls": calls,
        f"{prefix}_MiB": round(b / MiB, 3),
        f"{prefix}_padding": round(pad / b, 4) if b else 0.0,
    }


def bootstrap_rows(ext):
    rows_c = traces.measure_cerium(ext[BOOTSTRAP_FN])
    after = _build()
    bootstrap_cerium.bootstrap(after)
    before = _build(cp_overrides=PRE_E4)
    bootstrap_cerium.bootstrap(before, allreduce_merge="cross_partition")
    lb = after.cp.limb_bytes
    c, a, b = (
        _agg_cerium(rows_c, lb),
        _agg_ours(after.comm_events),
        _agg_ours(before.comm_events),
    )
    out = []
    for k in sorted(set(c) | set(a) | set(b)):
        row = {"collective": k[0], "group_size": k[1]}
        for name, g in (("cerium", c), ("ours", a), ("ours_pre_e4", b)):
            row.update(_cells(name, g.get(k, [0, 0, 0])))
        out.append(row)
    tot = {"collective": "total", "group_size": ""}
    for name, g in (("cerium", c), ("ours", a), ("ours_pre_e4", b)):
        s = [sum(v[i] for v in g.values()) for i in range(3)]
        tot.update(_cells(name, s))
    out.append(tot)
    return out, after


def sequence_rows(ext, tr):
    cer = ext[BOOTSTRAP_FN]["0"]
    ours = [e for e in tr.comm_events if 0 in e.group]
    rows = []
    for i in range(max(len(cer), len(ours))):
        r = {"index": i}
        if i < len(cer):
            c = cer[i]
            r.update(
                cerium=f"{c['collective']}/{c['comm_size']} m{c['comm_num_limbs']}",
                cerium_zero_slots_at_p0=c["mask"].count("Z"),
                cerium_slots=len(c["mask"]),
            )
        if i < len(ours):
            e = ours[i]
            r.update(
                ours=f"{e.collective.value}/{e.P} m{e.chunk_limbs}",
                ours_origin=e.origin.value,
                ours_scope=e.scope,
            )
        r["same"] = r.get("cerium") == r.get("ours")
        rows.append(r)
    return rows


def llama_rows(ext):
    tr = _build()
    inventory.build(tr, inventory.load("llama3_8b_block"))
    lb = tr.cp.limb_bytes
    ours = defaultdict(list)
    for e in tr.comm_events:
        ours[STEP_TO_FN[e.scope.split("/")[0]]].append(e)
    out = []
    tot = {"cerium": [0, 0, 0], "ours": [0, 0, 0]}
    for fn in LLAMA_FNS:
        c = _agg_cerium(traces.measure_cerium(ext[fn]), lb)
        o = _agg_ours(ours[fn])
        for k in sorted(set(c) | set(o)):
            row = {"function": fn, "collective": k[0], "group_size": k[1]}
            for name, g in (("cerium", c), ("ours", o)):
                v = g.get(k, [0, 0, 0])
                row.update(_cells(name, v))
                tot[name] = [x + y for x, y in zip(tot[name], v)]
            out.append(row)
    row = {"function": "block", "collective": "total", "group_size": ""}
    for name in ("cerium", "ours"):
        row.update(_cells(name, tot[name]))
    out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--extract", default=None, help="Cerium compiler output tree")
    args = ap.parse_args(argv)
    out = out_dir("e4_cerium_groundtruth", args.out)
    data = out / "cerium_collectives.json"
    if args.extract:
        data.write_text(json.dumps(extract(Path(args.extract)), separators=(",", ":")))
    ext = json.loads(data.read_text())
    boot, tr = bootstrap_rows(ext)
    seq = sequence_rows(ext, tr)
    llama = llama_rows(ext)
    write_csv(out / "bootstrap_by_type.csv", boot)
    write_csv(out / "bootstrap_sequence.csv", seq)
    write_csv(out / "llama_by_function.csv", llama)
    summary = {
        "bootstrap": boot[-1],
        "bootstrap_sequence_same": sum(r["same"] for r in seq),
        "bootstrap_sequence_len": len(seq),
        "llama_block": llama[-1],
        "compiler": COMPILER,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    write_meta(out, "e4_cerium_groundtruth", COMPILER, summary, argv)
    for rows in (boot, llama):
        for r in rows:
            print(r)
    print(f"sequence: {summary['bootstrap_sequence_same']} / {len(seq)} identical")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
