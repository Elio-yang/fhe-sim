"""The application suite: every app builds and schedules; T1 operations have the
expected collectives (PLAN 4.3)."""

from collections import Counter

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import suite


def build(name, P):
    tr = Trace(CeriumParams(P=P))
    out = suite.build_app(tr, name)
    return tr, out


@pytest.mark.parametrize("name", sorted(suite.SUITE))
@pytest.mark.parametrize("P", [1, 2, 8])
def test_every_app_builds_and_schedules(name, P):
    cfg = calibrated(baseline(**{"system.gpus": P}))
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    suite.build_app(tr, name)
    ids = [e.id for e in tr.events]
    assert len(ids) == len(set(ids)) and tr.compute_events
    res = schedule(tr, net, gpu, sched)
    assert res.makespan > 0
    if P == 1:
        assert tr.comm_events == []


@pytest.mark.parametrize(
    "name, expect",
    [
        ("pt_mult", {}),
        ("ct_add", {}),
        ("hmult", {"allgather": 2}),  # relinearization + double rescale
        ("hrot", {"allgather": 1}),
        ("hoisted_rot8", {"allgather": 1}),  # one AllGather for the whole group
        ("giant_steps8", {"reducescatter": 1}),
        ("rescale", {"allgather": 1}),
        ("double_rescale", {"allgather": 1}),
        ("modraise", {"allgather": 2}),  # the gather + its key switch's extension
        ("linear_transform", {"allgather": 1, "reducescatter": 1}),
    ],
)
def test_t1_collectives(name, expect):
    tr, _ = build(name, 8)
    assert Counter(e.collective.value for e in tr.comm_events) == expect


def test_helr_levels_and_bootstraps():
    # One bootstrap (refresh to 18), then 3 iterations of 5 levels each.
    tr, w = build("helr", 8)
    assert w.level == 3
    # ModRaise: the input gather and its key switch's extension gather
    assert sum(1 for e in tr.comm_events if e.origin.value == "modraise") == 2


def test_suite_tiers():
    assert {a.tier for a in suite.SUITE.values()} <= {"op", "kernel", "app"}
    assert suite.SUITE["bootstrap"].published_ms[8] == 7.5


def test_suite_eval_smoke(tmp_path):
    # E8 end to end on two small workloads: CSVs, the five figures, and the payload
    # split (key-switch vs cross-partition padding, whole-run bytes).
    from experiments import suite_eval

    suite_eval.main(
        ["--out", str(tmp_path), "--apps", "linear_transform,bert_layernorm"]
    )
    for f in ("traffic", "scaling", "switch", "cc", "breakdown"):
        assert (tmp_path / f"fig_suite_{f}.pdf").exists()
        assert (tmp_path / f"{f}.csv").exists()
    rows = {r["app"]: r for r in suite_eval.read_csv(tmp_path / "traffic.csv")}
    lt = rows["linear_transform"]
    parts = [f"{t}_real_GiB" for t in suite_eval.TYPES] + [
        "pad_keyswitch_GiB",
        "pad_cross_partition_GiB",
    ]
    assert sum(float(lt[k]) for k in parts) == pytest.approx(float(lt["total_GiB"]))
    assert float(lt["pad_cross_partition_GiB"]) == 0.0
