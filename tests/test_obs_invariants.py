"""A4: scheduler and observability invariants (PLAN Section 7.6).

- Per GPU, the time breakdown sums to the makespan.
- Bytes are conserved: sent = received + absorbed by in-switch reduction - replicated
  by multicast; per-link bytes add up to the collectives' bytes.
- Link busy time never exceeds wall time; streams never run two events at once.
- Dependencies are respected, and the critical path spans the makespan.
"""

import json

import pytest

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.gpu_model import GpuModel
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig, SwitchFeatures
from simfhe.netsim.scheduler import ScheduleConfig, schedule
from simfhe.obs import export, metrics
from simfhe.obs.log import union
from simfhe.workloads.keyswitch_mg import mixed


def mixed_trace(P=8):
    """The demo mixed workload (simfhe/workloads/keyswitch_mg.py:mixed): ModRaise,
    hoisted baby steps, a giant-step aggregation, rescales, and two independent
    half-group streams (like EvalMod's 2 x P/2)."""
    tr = Trace(CeriumParams(P=P))
    mixed(tr)
    return tr


NETS = {
    "ring": NetConfig(),
    "nccl_like": NetConfig(
        allgather="nccl_like", reducescatter="nccl_like", allreduce="nccl_like"
    ),
    "F1-F4": NetConfig(switch=SwitchFeatures(True, True, False, True)),
    "alpha_beta": NetConfig(latency_model="alpha_beta"),
}


@pytest.fixture(params=sorted(NETS))
def result(request):
    return schedule(mixed_trace(8), NETS[request.param])


def test_breakdown_sums_to_makespan(result):
    T = result.makespan
    for g, b in metrics.gpu_breakdown(result).items():
        total = b["compute"] + b["exposed_comm"] + b["wait"] + b["imbalance"]
        assert total == pytest.approx(T, rel=1e-9), g
        assert min(b.values()) >= -1e-9


def test_dependencies_and_streams(result):
    for e in result.trace.events:
        for d in e.deps:
            assert result.start[e.id] >= result.end[d] - 1e-9
    for res in result.log.resources():
        if res.startswith("link:"):
            continue
        spans = sorted((i.start, i.end) for i in result.log.on(res))
        for (_s0, e0), (s1, _) in zip(spans, spans[1:]):
            assert s1 >= e0 - 1e-9, res  # compute and (serialized) comm streams


def test_critical_path_spans_makespan(result):
    path = metrics.critical_path(result)
    assert result.start[path[0]] == 0.0
    assert result.end[path[-1]] == pytest.approx(result.makespan)
    for a, b in zip(path, path[1:]):
        assert result.start[b] == pytest.approx(result.end[a])
    comp = metrics.critical_path_composition(result)
    assert sum(comp.values()) == pytest.approx(result.makespan)


def test_bytes_conserved(result):
    sw = metrics.switch_stats(result)
    assert sw["bytes_in"] + sw["replicated"] - sw["absorbed"] == pytest.approx(
        sw["bytes_out"]
    )
    links = metrics.link_rows(result)
    up = sum(r["bytes"] for r in links if r["link"].endswith("->sw"))
    down = sum(r["bytes"] for r in links if r["link"].startswith("sw->"))
    assert up == pytest.approx(sw["bytes_in"]) and down == pytest.approx(
        sw["bytes_out"]
    )
    summ = metrics.summary(result)
    assert summ["bytes"]["wire"] == pytest.approx(sw["bytes_in"])
    tm = metrics.traffic_matrix(result)
    assert sum(b for (s, _), b in tm.items() if s != "sw") == pytest.approx(up)


def test_link_busy_within_wall_time(result):
    T = result.makespan
    for r in metrics.link_rows(result):
        assert 0 < r["busy_us"] <= T + 1e-9
        assert 0 <= r["utilization"] <= 1 + 1e-12


def test_hidden_fraction_and_summary(result):
    s = metrics.summary(result)
    assert 0 <= s["comm_hidden_fraction"] <= 1
    assert s["events"]["comm"] == len(result.trace.comm_events)
    assert s["makespan_us"] == result.makespan


def test_serialized_collectives_never_overlap_on_a_gpu():
    # Cerium as implemented: one collective at a time per GPU.
    res = schedule(mixed_trace(8))
    for g in res.gpus:
        spans = sorted((i.start, i.end) for i in res.log.on(f"gpu{g}.comm"))
        assert len(union(spans)) == len(spans)


def test_unserialized_is_never_slower():
    tr = mixed_trace(8)
    on = schedule(tr, config=ScheduleConfig(serialize_collectives=True)).makespan
    off = schedule(tr, config=ScheduleConfig(serialize_collectives=False)).makespan
    assert off <= on + 1e-9


def test_staging_copies_add_time():
    tr = mixed_trace(8)
    base = schedule(tr)
    staged = schedule(tr, config=ScheduleConfig(staging_copies=True))
    assert staged.makespan > base.makespan
    assert all(v > 0 for v in staged.staging_us.values())


def test_half_groups_run_in_parallel():
    # Two independent streams on disjoint GPU halves overlap in time.
    res = schedule(mixed_trace(8))
    evm = [e for e in res.trace.events if e.scope.startswith("EvalMod")]
    g0 = [e for e in evm if (e.gpu if hasattr(e, "gpu") else e.group[0]) < 4]
    g1 = [e for e in evm if e not in g0]
    span0 = (min(res.start[e.id] for e in g0), max(res.end[e.id] for e in g0))
    span1 = (min(res.start[e.id] for e in g1), max(res.end[e.id] for e in g1))
    assert span0[0] < span1[1] and span1[0] < span0[1]


def test_compute_time_is_the_roofline():
    # PLAN 4.4: kernels * launch + max(HBM bytes / bw, ops / rate).
    kw = dict(hbm_bw_GBps=1000.0, hbm_bw_eff=1.0, mod_ops_per_s=1e12)
    tr = mixed_trace(2)
    e = next(e for e in tr.compute_events if e.kind == "mod_up")
    work = max(e.dram_bytes / 1e6, (e.mults + e.adds) / 1e6)
    per_kernel = GpuModel(kernel_launch_us=2.0, launch_per="kernel", **kw)
    assert e.kernels == 2
    assert per_kernel.kernel_time_us(e) == pytest.approx(2 * 2.0 + work)
    # Default: one 0.5 us launch per event, i.e. per fused kernel group.
    assert GpuModel(**kw).kernel_time_us(e) == pytest.approx(0.5 + work)


def test_single_gpu_has_no_comm():
    res = schedule(mixed_trace(1))
    b = metrics.gpu_breakdown(res)[0]
    assert b["comm"] == 0 and b["compute"] == pytest.approx(res.makespan)


def test_write_run(tmp_path):
    res = schedule(mixed_trace(4), NETS["nccl_like"])
    out = export.write_run(res, tmp_path / "run", {"workload": "mixed"})
    names = {p.name for p in out.iterdir()}
    assert {
        "config.json",
        "summary.json",
        "intervals.csv",
        "kernels.csv",
        "collectives.csv",
        "links.csv",
        "scopes.csv",
        "traffic_matrix.csv",
        "timeline.json",
    } <= names
    tl = json.loads((out / "timeline.json").read_text())
    xs = [e for e in tl["traceEvents"] if e["ph"] == "X"]
    assert len(xs) == len(res.log.intervals)
    header = (out / "collectives.csv").read_text().splitlines()[0].split(",")
    assert {"algorithm", "notes", "exposed_us", "bound"} <= set(header)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["workload"] == "mixed" and cfg["net"]["allgather"] == "nccl_like"


def _one_comm(op, P=8):
    tr = Trace(CeriumParams(P=P))
    op(tr, tr.ciphertext(51))
    return tr.comm_events[0]


def test_staging_copy_sizes():
    # Cerium copies only real limbs, per rank (evaluator.cpp: drm :1187/1194, ags
    # :1294 then copy-out with mod, ard :1409): AG in = own, out = all real;
    # RS in = all real (full partial sums), out = own; moved = 2 (in + out) limbs.
    # B200: 8000 GB/s * 0.8 = 6.4e6 B/us, plus 2 launches of 0.5 us.
    from simfhe.multigpu.lowering import agg_ks, bcast_ks, rescale
    from simfhe.netsim.scheduler import _staging_us

    gpu, L = GpuModel(), 262144
    cases = {
        "agg_rs": (lambda t, c: agg_ks(t, c), 102, 14, 10.50),
        "bcast_ag": (lambda t, c: bcast_ks(t, c), 7, 51, 5.75),
        "rescale_ag": (lambda t, c: rescale(t, c), 2, 2, 1.33),
        "double_rescale_ag": (lambda t, c: rescale(t, c, drop=2), 2, 4, 1.49),
    }
    for name, (op, lin, lout, us) in cases.items():
        t = _staging_us(_one_comm(op), gpu)
        assert t == pytest.approx(2 * (lin + lout) * L / 6.4e6 + 1.0), name
        assert round(t, 2) == us, name


def test_zero_copy_gives_f3_an_effect():
    # zero_copy: reductions pay a separate mod fix-up pass unless the switch reduces
    # mod q (F3 with switch_reduce).
    from simfhe.workloads.keyswitch_mg import keyswitch

    tr = Trace(CeriumParams(P=8))
    keyswitch(tr, scheme="agg", giant_steps=2)
    zc = ScheduleConfig(zero_copy=True)
    f2 = schedule(tr, NetConfig(switch=SwitchFeatures(F2=True)), config=zc)
    f3 = schedule(tr, NetConfig(switch=SwitchFeatures(F3=True)), config=zc)
    assert f3.makespan < f2.makespan
    (rs,) = tr.comm_events
    assert f2.staging_us[rs.id] > 0 and f3.staging_us[rs.id] == 0


def test_hypothetical_gpu_count_is_flagged():
    res = schedule(mixed_trace(16))
    assert any("hypothetical: 16 GPUs" in w for w in metrics.summary(res)["warnings"])
    assert not metrics.summary(schedule(mixed_trace(8)))["warnings"]


def test_small_kernel_efficiency_knob():
    # Sensitivity knob: efficiency = limbs / (limbs + k); off by default.
    tr = mixed_trace(8)
    e = next(e for e in tr.compute_events if e.kind == "mod_up")
    base = GpuModel(kernel_launch_us=0.0)
    slow = GpuModel(kernel_launch_us=0.0, small_kernel_k=e.limbs)
    assert slow.kernel_time_us(e) == pytest.approx(2 * base.kernel_time_us(e))
