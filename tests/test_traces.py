"""Milestone E: op-trace replay, collective-trace replay, Chakra-schema round trip,
and the Cerium ll.functions parser."""

import json

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import time_collective
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import bootstrap_cerium, suite, traces


def _build(P=8):
    return run.build(calibrated(baseline(**{"system.gpus": P})))


def test_optrace_replays_like_the_builder(tmp_path):
    # one hoisted group of 8 rotations at L = 51, limb-split over all GPUs, is the
    # suite's hoisted_rot8 operation
    f = tmp_path / "ops.jsonl"
    f.write_text(
        "\n".join(
            json.dumps(x)
            for x in (
                {"step": "rot", "mapping": {"kind": "partition", "stream_size": "P"}},
                {
                    "op": "rotate",
                    "count": 8,
                    "level": 51,
                    "hoisting": "input_hoisted",
                    "hoisted_group": 8,
                },
            )
        )
    )
    cp, net, gpu, sched = _build()
    a, b = Trace(cp), Trace(cp)
    traces.optrace(a, f)
    suite.build_app(b, "hoisted_rot8")
    ta = schedule(a, net, gpu, sched).makespan
    tb = schedule(b, net, gpu, sched).makespan
    assert ta == pytest.approx(tb, rel=0.05)


def test_colltrace_times_and_deps(tmp_path):
    f = tmp_path / "coll.jsonl"
    f.write_text(
        "\n".join(
            json.dumps(x)
            for x in (
                {"collective": "allgather", "group": list(range(8)), "bytes": 12 << 20},
                {"compute_us": 50.0, "gpu": 0},
                {"collective": "reducescatter", "group": list(range(8)), "limbs": 7},
            )
        )
    )
    cp, net, gpu, sched = _build()
    tr = Trace(cp)
    out = traces.colltrace(tr, f)
    assert out["lines"] == 3 and len(tr.comm_events) == 2
    res = schedule(tr, net, gpu, sched)
    ag, rs = tr.comm_events
    t_ag = time_collective(ag, net, cp).time_us
    t_rs = time_collective(rs, net, cp).time_us
    # the gap runs on GPU 0 after the AllGather; the ReduceScatter waits for it
    # (each collective also pays Cerium's staging copies in this baseline)
    st = res.staging_us
    want = t_ag + st[ag.id] + 50.0 + t_rs + st[rs.id]
    assert res.makespan == pytest.approx(want, rel=1e-9)


def test_chakra_round_trip(tmp_path):
    cp, net, gpu, sched = _build()
    tr = Trace(cp)
    bootstrap_cerium.bootstrap(tr)
    res = schedule(tr, net, gpu, sched)
    paths = traces.chakra_export(res, tmp_path)
    assert len(paths) == 8
    doc = json.loads(paths[0].read_text())
    kinds = {n["type"] for n in doc["nodes"]}
    assert kinds == {"COMP_NODE", "COMM_COLL_NODE"}
    tr2 = Trace(cp)
    traces.chakra(tr2, tmp_path)
    res2 = schedule(tr2, net, gpu, sched)
    assert res2.makespan == pytest.approx(res.makespan, rel=1e-9)


# Cerium's layout (FusedKernel::write_instruction, cuda_kernel.cc:1707-1900, and
# write_instructions, :2110-2122): every field on its own line in this order, empty
# fields as ".name: " (trailing space, nothing else), blocks separated by "\n\n".
FIELDS = (
    ".id .type .outputs .inputs .scalars .reamapables .base_conv .rots .sud .pmu .rsv"
    " .comm_size .comm_num_limbs .comm_srcs .comm_dests .function_name .function_args"
    " .bases"
).split()


def _block(i, kind, **vals):
    vals = {"id": str(i), "type": kind, **vals}
    lines = [f"function{i} {{"]
    for f in FIELDS:
        lines.append(f"  {f}: {vals.get(f[1:], '')}")
    lines.append("}")
    return "\n".join(lines)


LL = (
    "\n\n".join(
        [
            _block(0, "ntt", outputs="x(1), x(9), ", rots=""),
            _block(
                1,
                "drm",
                outputs="x(1), x(9), ",
                comm_size="8",
                comm_num_limbs="7",
                comm_srcs="x(1), ",
                comm_dests="y(1), ",
            ),
            _block(2, "ags", comm_size="8", comm_num_limbs="14"),
            _block(3, "ard", comm_size="4", comm_num_limbs="22", bases="1, 2, "),
        ]
    )
    + "\n\n"
)


def test_parse_cerium_ll_functions(tmp_path):
    got = traces.parse_ll_functions(LL)
    assert [(c["collective"], c["comm_size"], c["comm_num_limbs"]) for c in got] == [
        ("allgather", 8, 7),
        ("reducescatter", 8, 14),
        ("allreduce", 4, 22),
    ]
    d = tmp_path / "bootstrap" / "partition_0"
    d.mkdir(parents=True)
    (d / "ll.functions").write_text(LL)
    imported = traces.import_cerium(tmp_path / "bootstrap")
    assert list(imported) == [0] and len(imported[0]) == 3
    cp, net, gpu, sched = _build()
    tr = Trace(cp)
    bootstrap_cerium.bootstrap(tr)
    rows = traces.compare_with_trace(imported, tr, partition=0)
    key = {(r["collective"], r["comm_size"], r["chunk_limbs"]): r for r in rows}
    assert key[("allgather", 8, 7)]["cerium"] == 1
    assert sum(r["simulated"] for r in rows) == sum(
        e.count for e in tr.comm_events if 0 in e.group
    )


def test_empty_fields_do_not_swallow_the_next_line():
    # ".rsv: " (empty) right before ".comm_size: 8" (fhe-sim's repro)
    text = _block(3, "drm", outputs="x(1), x(9), ", comm_size="8", comm_num_limbs="12")
    assert "  .rsv: \n  .comm_size: 8" in text
    (c,) = traces.parse_ll_functions(text)
    assert (c["comm_size"], c["comm_num_limbs"]) == (8, 12)


def test_import_rejects_collectives_without_sizes(tmp_path):
    d = tmp_path / "f" / "partition_0"
    d.mkdir(parents=True)
    (d / "ll.functions").write_text(_block(1, "drm") + "\n\n")
    with pytest.raises(ValueError, match="format drift"):
        traces.import_cerium(tmp_path / "f")
