"""A6: Cerium's bootstrap on the multi-GPU lowering.

Expected structure comes from Cerium benchmarks/bootstrap_32K/bootstrap.py at 6b48704
(see simfhe/workloads/bootstrap_cerium.py for line references).
"""

from collections import Counter

import pytest

from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.obs import metrics
from simfhe.workloads.bootstrap_cerium import CTS_MULTI, STC, bootstrap


def build(P, **kw):
    tr = Trace(CeriumParams(P=P))
    out = bootstrap(tr, **kw)
    return tr, out


def counts(tr):
    return Counter((e.collective.value, e.origin.value) for e in tr.comm_events)


@pytest.mark.parametrize("P", [1, 2, 4, 8])
def test_levels(P):
    # ModRaise to 18 + 33 = 51; CTS 4 x 2 + 1, EvalMod 20, STC 3 x 1 + 1 levels,
    # back to refreshLevel 18 (bootstrap.py:373-423).
    _, z = build(P)
    assert z.level == 18 and z.group == tuple(range(P))


def test_single_gpu_has_no_collectives():
    tr, _ = build(1)
    assert tr.comm_events == []


def test_collective_counts_p8_without_merge():
    # Per EvalMod stream: conjugation 1 + Chebyshev 8 relinearizations + 3 double
    # angles = 12 broadcast key switches and 1 + 9 + 3 = 13 double rescales, of which
    # horizontal fusion merges T6 + T8 and val0 + val1 + T16 (3 fewer of each).
    # CTS 4 and STC 3 BSGS stages: 1 hoisted AllGather + 1 ReduceScatter each. Plus
    # toEphemeral's key switch, ModRaise's gather and extension gather, the CTS and
    # STC rescales, and the sub-group entry (one Drm per polynomial) and exit.
    tr, _ = build(8, allreduce_merge="off")
    assert counts(tr) == {
        ("allgather", "modraise"): 2,
        ("allgather", "bcast_ks"): 1 + len(CTS_MULTI) + len(STC) + 2 * (12 - 3),
        ("reducescatter", "agg_ks"): len(CTS_MULTI) + len(STC),
        ("allgather", "rescale"): 2 + 2 * (13 - 3),
        ("allgather", "cross_partition"): 2,
        ("reducescatter", "cross_partition"): 1,
    }
    # The two EvalMod streams run on GPUs 0-3 and 4-7.
    groups = {e.group for e in tr.comm_events if e.scope.startswith("EvalMod/stream")}
    assert groups == {(0, 1, 2, 3), (4, 5, 6, 7)}


def test_pre_e4_structure_without_the_compiled_details():
    # With E4's four details off and the merge at the EvalMod exit only, the trace
    # is the one we used before E4 (69 calls at P = 8: 60 AG, 8 RS, 1 AR).
    cp = CeriumParams(
        P=8,
        bootstrap_to_ephemeral=False,
        modraise_ext_gather=False,
        evalmod_receive_per_poly=False,
        bootstrap_horizontal_fusion=False,
    )
    tr = Trace(cp)
    bootstrap(tr, allreduce_merge="cross_partition")
    c = Counter(e.collective.value for e in tr.comm_events)
    assert c == {"allgather": 60, "reducescatter": 8, "allreduce": 1}


# Cerium's compiled bootstrap_32K at P = 8 (E4, compile only; partition 0's
# ll.functions in program order): (collective, group size, chunk m), with the
# AllReduce before the ReduceScatter at each stage boundary.
COMPILED_P8_PARTITION0 = (
    [("allgather", 8, 1), ("allgather", 8, 2), ("allgather", 8, 2), ("allgather", 8, 7)]
    + [("allreduce", 8, 49), ("reducescatter", 8, 7)]
    + [("allreduce", 8, 47), ("reducescatter", 8, 6)]
    + [("allreduce", 8, 45), ("reducescatter", 8, 6)]
    + [("reducescatter", 8, 12), ("allgather", 8, 2), ("allgather", 8, 6)]
    + [("allgather", 8, 6)]
    + [("allgather", 4, m) for m in (11, 2, 10, 2, 10, 2, 18, 4, 27, 6, 8, 2, 2)]
    + [("allgather", 4, m) for m in (7, 2, 7, 2, 6, 2)]
    + [("reducescatter", 8, 3), ("allreduce", 8, 22)]
    + [("allreduce", 8, 21), ("reducescatter", 8, 3)]
    + [("allreduce", 8, 20), ("reducescatter", 8, 3)]
    + [("reducescatter", 8, 6), ("allgather", 8, 2)]
)


def test_matches_the_compiled_bootstrap_p8():
    # E4: as compiled (the default), partition 0 takes part in the same 41 calls,
    # with the same chunks and in the same program order.
    tr, _ = build(8)
    ours = [
        (e.collective.value, e.P, e.chunk_limbs) for e in tr.comm_events if 0 in e.group
    ]
    assert Counter(ours) == Counter(COMPILED_P8_PARTITION0)
    assert ours == COMPILED_P8_PARTITION0
    assert Counter(e.collective.value for e in tr.comm_events) == {
        "allgather": 46,
        "reducescatter": 8,
        "allreduce": 6,
    }


def test_allreduce_merge_cross_partition_whatif_p8():
    # What-if (our pre-E4 reading of compiler_fusion.cc:508, :568): only the
    # per-polynomial cross-partition reduce is rewritten, so 1 AllReduce, at the
    # EvalMod exit, replacing STC.1's AllGather.
    tr, _ = build(8, allreduce_merge="cross_partition")
    c = counts(tr)
    assert c[("allreduce", "cross_partition")] == 1
    assert ("allreduce", "agg_ks") not in c
    assert c[("allgather", "bcast_ks")] == 1 + len(CTS_MULTI) + len(STC) - 1 + 2 * 9


def test_allreduce_merge_all_p8():
    # As compiled (default): CTS 1->2->3->4 (3), STC 1->2->3 (2) and the EvalMod
    # exit: 6 AllReduces, each removing that stage's AllGather.
    tr, _ = build(8)
    c = counts(tr)
    assert c[("allreduce", "agg_ks")] == 5 and c[("allreduce", "cross_partition")] == 1
    assert c[("allgather", "bcast_ks")] == 1 + 1 + 2 * 9
    ars = [e for e in tr.comm_events if e.collective.value == "allreduce"]
    assert {e.chunk_limbs for e in ars} == {49, 47, 45, 22, 21, 20}  # ct1 levels


def test_two_gpus_streams_are_single_gpu():
    # P = 2: CeriumStream(max(1, P // 2), 2) gives one GPU per stream, so EvalMod has
    # no collectives inside the streams.
    tr, _ = build(2, allreduce_merge="off")
    inside = [e for e in tr.comm_events if e.scope.startswith("EvalMod/stream")]
    assert inside == []


def test_single_stream_option():
    # evalmod_streams = 1: both stream computations on all GPUs, no sub-group moves.
    tr, _ = build(8, evalmod_streams=1, allreduce_merge="off")
    c = counts(tr)
    assert ("allgather", "cross_partition") not in c
    assert {e.group for e in tr.comm_events} == {tuple(range(8))}


@pytest.mark.parametrize("P", [1, 2, 4, 8])
def test_schedules_and_invariants(P):
    cfg = run.deep_merge(
        run.load_config(None, []), run.load_baseline("cerium_as_implemented")
    )
    cfg["system"]["gpus"] = P
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    bootstrap(tr)
    res = schedule(tr, net, gpu, sched)
    for b in metrics.gpu_breakdown(res).values():
        total = b["compute"] + b["exposed_comm"] + b["wait"] + b["imbalance"]
        assert total == pytest.approx(res.makespan)
    assert sum(metrics.critical_path_composition(res).values()) == pytest.approx(
        res.makespan
    )


def test_more_gpus_is_faster_but_sublinear():
    cfg = run.deep_merge(
        run.load_config(None, []), run.load_baseline("cerium_as_implemented")
    )
    times = []
    for P in (1, 2, 4, 8):
        cfg["system"]["gpus"] = P
        cp, net, gpu, sched = run.build(cfg)
        tr = Trace(cp)
        bootstrap(tr)
        times.append(schedule(tr, net, gpu, sched).makespan)
    assert times == sorted(times, reverse=True)
    assert times[0] / times[3] < 8


def test_bootstrap_config_runs(tmp_path):
    cfg = run.load_config(
        run.CONFIG_DIR / "bootstrap_p8.yaml", [f"run.out={tmp_path / 'b'}"]
    )
    res, out = run.run_config(cfg)
    assert (out / "summary.json").exists() and res.makespan > 0
