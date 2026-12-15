from dataclasses import replace

import pytest

from experiments.critical_path import analyze, compare_rank_sequences
from experiments.common import baseline, bootstrap_run
from experiments.switch_budget import matrix_shape
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective
from simfhe.netsim.analytic import NetConfig, time_collective
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.packet import SwitchHW, run_collective


def test_compiler_signatures_and_protocol_minimum():
    res, tr = bootstrap_run(baseline())
    sig = list(compare_rank_sequences(tr))
    assert len(sig) == 8 and all(r["matches"] == 41 and r["exact"] for r in sig)
    for e in tr.comm_events:
        options = [
            time_collective(e, replace(res.net, protocol=p), tr.cp).time_us
            for p in ("simple", "ll", "ll128")
        ]
        actual = time_collective(
            e, replace(res.net, compare_ring_protocols=True), tr.cp
        )
        assert actual.time_us == pytest.approx(min(options))
    with pytest.raises(ValueError):
        NetConfig(protocol="ll", compare_ring_protocols=True)


def test_protocol_cap_and_critical_path():
    _, tr = bootstrap_run(baseline())
    t = time_collective(
        tr.comm_events[0], NetConfig(protocol="ll128", nccl_channels=16)
    )
    assert t.max_link_bytes / t.bandwidth_us == pytest.approx(640e3)
    rows = list(analyze("bootstrap", 8, False, 4.631, 1.59824693597))
    assert rows[0]["cp_calls"] == 41
    assert all(r["saving_pct"] <= r["bound_pct"] + 1e-8 for r in rows)
    assert rows[1]["saving_pct"] == pytest.approx(7.41, abs=0.01)


def test_port_budget_limits():
    hw = SwitchBudget()
    rs = Collective.REDUCESCATTER
    assert min(hw.rates(rs, 8, 721.8).values()) == pytest.approx(577.44)
    assert replace(hw, lanes=144).service(rs, 8, 721.8, 700, 100)[1] == "add"
    assert replace(hw, lanes=145).service(rs, 8, 721.8, 700, 100)[1] == "link"
    assert replace(hw, banks=256).service(rs, 8, 721.8, 700, 100)[1] == "banks"
    assert replace(hw, skew_us=10).service(rs, 8, 721.8, 700, 100)[1] == "slots"
    assert replace(hw, input_KiB=128).service(rs, 8, 721.8, 700, 100)[1] == "input"
    assert (
        replace(hw, output_KiB=128).service(Collective.ALLGATHER, 8, 721.8, 100, 700)[1]
        == "output"
    )
    assert hw.area()["lane_mm2"] == pytest.approx(0.527744)
    with pytest.raises(ValueError):
        replace(hw, lanes=0)


def test_finite_ingress():
    hw = SwitchHW(input_buffer_bytes=32 * 1024)
    r = run_collective("switch_reduce", 4, 2**20, hw)
    assert r.time_us > run_collective("switch_reduce", 4, 2**20).time_us
    assert 0 < r.max_input_reserved <= hw.input_buffer_bytes
    with pytest.raises(ValueError):
        run_collective("switch_reduce", 4, 2**20, replace(hw, input_buffer_bytes=64))


def test_matrix_communication_and_sum_width():
    a, b = matrix_shape(128, False), matrix_shape(128, True)
    assert a["weights"] == b["weights"] == 272 * 2**20
    assert a["rs_send"] == 2 * (b["rs_send"] + b["exchange"]) == 59.5 * 2**20
    cp = CeriumParams(prime_bits=30)
    assert not cp.int_add_fits(8) and cp.int_add_fits(4)
    with pytest.raises(ValueError):
        matrix_shape(7, True)


def test_prime_split_output_layout():
    # Two components, two primes, eight ranks. Reduce disjoint input slices,
    # then exchange half of the tokens with the corresponding opposite rank.
    import numpy as np

    rng = np.random.default_rng(12)
    x = rng.integers(0, 100, size=(16, 24))
    for q in [1073741789, 1073741783]:
        for rows in [8, 4]:
            a = rng.integers(0, q, size=(rows, 16))
            expected = (a @ x) % q
            parts = [
                (u @ v) % q for u, v in zip(np.split(a, 4, axis=1), np.split(x, 4))
            ]
            reduced = np.sum(parts, axis=0, dtype=np.uint32) % q
            blocks = np.split(reduced, 8, axis=1)
            for r in range(4):
                tile = np.concatenate((blocks[r], blocks[r + 4]), axis=1)
                for h, block in enumerate(np.split(tile, 2, axis=1)):
                    assert np.array_equal(
                        block, np.split(expected, 8, axis=1)[r + 4 * h]
                    )


def test_compaction_destination_load():
    hw = SwitchBudget()
    rs = Collective.REDUCESCATTER
    t, limit = hw.service(rs, 8, 721.8, 8.5 * 2**20, 1.5 * 2**20)
    assert limit == "add" and t == pytest.approx(10.5 * 2**20 / 640000)
    assert hw.area()["store_queues_mm2"] > hw.area()["queues_mm2"]


def test_fast_work_leaves_staging_unchanged():
    from experiments.server_capacity import WorkOnly
    from simfhe.netsim.scheduler import schedule

    res, tr = bootstrap_run(baseline())
    faster = schedule(tr, res.net, WorkOnly(**vars(res.gpu), speed=2), res.config)
    assert faster.staging_us == res.staging_us
    assert faster.makespan < res.makespan


def test_ranked_probes_explain_gap():
    from experiments.protocol_probes import probes

    rows = probes()
    assert len(rows) == 23 and sum(r["path_calls"] for r in rows) == 41
    gap = sum(r["gap_us"] for r in rows)
    assert gap == pytest.approx(391.866, abs=0.001)
    assert sum(r["gap_us"] for r in rows[:8]) / gap == pytest.approx(0.848, abs=0.001)
