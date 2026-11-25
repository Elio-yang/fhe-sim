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
from simfhe.multigpu.lowering import Trace, agg_ks, bcast_ks, modraise, rescale
from simfhe.netsim.analytic import NetConfig, SwitchFeatures
from simfhe.netsim.scheduler import ScheduleConfig, schedule
from simfhe.obs import export, metrics
from simfhe.obs.log import union


def mixed_trace(P=8):
    """ModRaise, hoisted baby steps, a giant-step aggregation, rescales, and two
    independent half-group streams (like EvalMod's 2 x P/2)."""
    tr = Trace(CeriumParams(P=P))
    with tr.scope("ModRaise"):
        ct = modraise(tr, tr.ciphertext(2), 51)
    with tr.scope("CTS.1"):
        babies = bcast_ks(tr, ct, rotations=4)
        ct = agg_ks(tr, babies[-1], giant_steps=4)
        ct = rescale(tr, ct, drop=2)
    if P >= 2:
        half = P // 2
        with tr.scope("EvalMod"):
            for g in (tuple(range(half)), tuple(range(half, P))):
                sub = tr.ciphertext(49, g)
                (sub,) = bcast_ks(tr, sub, kind="relin")
                rescale(tr, sub)
    with tr.scope("STC.1"):
        (ct,) = bcast_ks(tr, ct)
        rescale(tr, ct)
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
    gpu = GpuModel(
        hbm_bw_GBps=1000.0, hbm_bw_eff=1.0, mod_ops_per_s=1e12, kernel_launch_us=2.0
    )
    tr = mixed_trace(2)
    e = next(e for e in tr.compute_events if e.kind == "mod_up")
    expect = e.kernels * 2.0 + max(e.dram_bytes / 1e6, (e.mults + e.adds) / 1e6)
    assert gpu.kernel_time_us(e) == pytest.approx(expect)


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
