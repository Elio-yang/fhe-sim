"""Branch simai-scale S3: SimAI/AICB import, big encrypted LLMs, pipelines, one-way flows."""

from pathlib import Path

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.cluster import Cluster, build_links
from simfhe.netsim.cosim import schedule_on_cluster
from simfhe.netsim.nccl_flows import flows_for
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import big_llm, inventory, simai_import

SIMAI = Path(simai_import.__file__).resolve().parent / "simai"
GPT13 = SIMAI / "G13B-M1-C01_GPT13B_megatron_tp8_pp1_mbs1_A100.txt"


@pytest.fixture(scope="module")
def p8():
    return run.build(calibrated(baseline()))


def test_aicb_parse():
    meta, rows = simai_import.parse(GPT13)
    assert meta["kind"] == "HYBRID_TRANSFORMER_FWD_IN_BCKWD"
    assert meta["model_parallel_NPU_group"] == 8
    assert len(rows) == 92  # the file's second line
    r = next(r for r in rows if r["name"] == "attention_layer")
    assert r["fwd_us"] > 0 and r["fwd_comm"] in ("ALLREDUCE", "ALLGATHER", "NONE")


def test_aicb_semantics(tmp_path):
    # two rows: a TP AllReduce forward (below 4096 bytes: rounded up), an input-gradient
    # AllReduce and a weight-gradient (DP) AllReduce; dp = 2
    f = tmp_path / "w.txt"
    f.write_text(
        "HYBRID_TRANSFORMER_FWD_IN_BCKWD\tmodel_parallel_NPU_group: 2 ep: 1 pp: 1 "
        "vpp: 2 ga: 1 all_gpus: 4 checkpoints: 0 checkpoint_initiates: 0 pp_comm: 0\n2\n"
        "a\t-1\t1000\tALLREDUCE\t100\t2000\tALLREDUCE\t4096\t3000\tALLREDUCE\t8192\t100\n"
        "b\t-1\t1000\tNONE\t0\t2000\tNONE\t0\t3000\tNONE\t0\t100\n"
    )
    cp = run.build(calibrated(baseline()))[0]
    tr = Trace(cp)
    st = simai_import.build(tr, f, dp=2)
    comm = tr.comm_events
    assert st["collectives"] == 4  # fwd, input gradient, and one DP call per TP rank
    fwd = next(e for e in comm if "/fwd/" in e.scope)
    assert fwd.group == (0, 1) and fwd.buffer_bytes == 4096
    dp = next(e for e in comm if "/dp/" in e.scope)
    assert dp.group == (0, 2) and dp.buffer_bytes == 8192  # TP rank 0 of each replica
    # the weight-gradient collective is not a dependency of the next compute
    users = {d for e in tr.events if isinstance(e, ComputeEvent) for d in e.deps}
    ends = [e for e in tr.events if getattr(e, "scope", "") == "iteration_end"]
    assert dp.id not in users - {d for e in ends for d in e.deps}
    with pytest.raises(NotImplementedError):
        g = tmp_path / "x.txt"
        g.write_text(f.read_text().replace("NONE\t0\t100\n", "ALLTOALL\t64\t100\n", 1))
        simai_import.build(Trace(cp), g, dp=2)


def test_aicb_iteration_bounds(p8):
    cp, net, gpu, sched = p8
    tr = Trace(cp)
    simai_import.build(tr, GPT13, dp=1, skip_unsupported=True)
    comp = sum(
        e.meta["duration_us"]
        for e in tr.events
        if isinstance(e, ComputeEvent) and e.gpu == 0
    )
    t = schedule(tr, net, gpu, sched).makespan
    assert comp <= t <= 2.0 * comp


def test_step_scale_counts():
    m = big_llm.MODELS["llama3_70b"]
    sc = big_llm.step_scale(m)
    q_mac = {"op": "pt_mult", "count": 131072, "phase": "Q"}
    kv_mac = {"op": "pt_mult", "count": 65536, "phase": "KV"}
    kv_out = {"op": "rotate", "count": 240, "phase": "KV"}
    inv_sqrt = {"op": "ct_mult", "count": 37, "phase": "C"}
    final = {"op": "ct_mult", "count": 16, "phase": "C"}
    qkv, rms = sc["attention_qkv"], sc["rmsnorm_att"]
    assert inventory.count_of(inventory._scaled(q_mac, qkv), 8) == 4 * 131072
    assert inventory.count_of(inventory._scaled(kv_mac, qkv), 8) == 2 * 65536
    assert inventory.count_of(inventory._scaled(kv_out, qkv), 8) == 240
    assert inventory.count_of(inventory._scaled(inv_sqrt, rms), 8) == 37
    assert inventory.count_of(inventory._scaled(final, rms), 8) == 32
    assert (
        inventory.count_of(inventory._scaled({"op": "add", "count": "P-1"}, 2.0), 8)
        == 14
    )


def test_big_llm_identity_and_growth(p8):
    cp, net, gpu, sched = p8
    steps = ["rmsnorm_att", "attention_softmax"]
    a = Trace(cp)
    inventory.build(a, inventory.load("llama3_8b_block"), steps)
    b = Trace(cp)
    big_llm.block(b, "llama3_8b", 1, steps=steps)
    assert len(a.events) == len(b.events)
    c = Trace(cp)
    st = big_llm.block(c, "llama3_70b", 1, steps=steps)
    st8 = big_llm.block(Trace(cp), "llama3_8b", 1, steps=steps)
    # softmax bootstraps double (h = 2); RMSNorm: 8 paired -> 16, 6 inverse-sqrt stay
    assert st["bootstraps"] == 2 * 128 + 16 + 6 and st8["bootstraps"] == 128 + 14
    ta, tc = (
        schedule(a, net, gpu, sched).makespan,
        schedule(c, net, gpu, sched).makespan,
    )
    assert 1.5 * ta < tc < 2.5 * ta


def test_pipeline_matches_stage_algebra(p8):
    cp, net, gpu, sched = p8
    steps = ["rmsnorm_att"]
    t = Trace(cp)
    big_llm.block(t, "llama3_8b", 1, steps=steps)
    T = schedule(t, net, gpu, sched).makespan
    tr, info = big_llm.pipeline(
        cp, "llama3_8b", servers=2, requests=3, layers=2, steps=steps
    )
    res, ci = schedule_on_cluster(tr, net, gpu, sched, Cluster(servers=2))
    hand = max(ci["final_us"].values())
    assert info["layers_per_stage"] == [1, 1]
    # (requests + servers - 1) stages plus one hand-off on the critical path
    assert res.makespan == pytest.approx(4 * T + hand, rel=1e-3)


def test_one_way_flows_go_one_way():
    c = Cluster(servers=2)
    lg = build_links(c)
    (ev,) = CommEvent.from_rank_limbs(
        0, (0, 8), Collective.ALLGATHER, [[[0, 1], []]], 1024, Origin.CROSS_PARTITION
    )
    fl = flows_for(
        c, lg, ev.collective, list(ev.group), ev.buffer_bytes, "ring", 4, one_way=True
    )
    assert len(fl) == 4 and sum(f.nbytes for f in fl) == pytest.approx(2048)
    assert all(lg.name[f.path[0]] == "g0>net" for f in fl)


def test_isolated_times_key_on_one_way(monkeypatch):
    from simfhe.netsim import cosim
    from simfhe.netsim.nccl_flows import NcclFlowConfig

    cp = run.build(calibrated(baseline()))[0]
    tr = Trace(cp)
    for one_way in (False, True):
        rl = [[0, 1], []] if one_way else [[0, 1], [2, 3]]
        (ev,) = CommEvent.from_rank_limbs(
            tr.new_id(),
            (0, 8),
            Collective.ALLGATHER,
            [rl],
            1 << 20,
            Origin.CROSS_PARTITION,
        )
        ev.one_way = one_way
        tr.events.append(ev)
    a, b = tr.comm_events
    assert (a.collective, a.group, a.buffer_bytes) == (
        b.collective,
        b.group,
        b.buffer_bytes,
    )
    monkeypatch.setattr(
        cosim, "collective_time", lambda e, c, cfg: (1.0 + e.one_way, "ring")
    )
    t = cosim.isolated_times(tr, Cluster(servers=2), NcclFlowConfig())
    assert t[a.id][0] == 1.0 and t[b.id][0] == 2.0  # not one cached entry


def test_exact_min_servers():
    from experiments.e12_scale_out import exact_min_servers

    row = {
        "model": "m",
        "layers": "80",
        "capacity_GiB": "163.6",
        "keys_GiB": "20",
        "plaintexts_GiB": "4",
        "live_peak_GiB": "1",
        "weights_per_layer_GiB": "15.6",
    }
    # 25 + 15.6 x ceil(80 / S) <= 163.6 needs ceil(80 / S) <= 8: S = 10, not 16
    assert exact_min_servers([row]) == {"m": 10}
    assert exact_min_servers([row], cerium_packing=True) == {"m": 5}
