"""Model invariants. Timing checks are accounting tests, not device benchmarks."""

from dataclasses import replace
from math import log2
import numpy as np
import pytest
from experiments.gemm_system import plans, winners, DEFAULT, model
from experiments.matrix_capacity import timing, allocation
from experiments.switch_service import Service
from simfhe.multigpu.events import Collective
from simfhe.workloads.gemm_system import evaluate, N, producer


@pytest.mark.parametrize("p", [1, 2, 4, 8])
@pytest.mark.parametrize("ct", [True, False])
def test_equivalent_native_boundaries(p, ct):
    a = evaluate("coeff", ct, N, p, distributed=True)
    b = evaluate("coeff", ct, N, p, distributed=False)
    c = evaluate("paired", ct, N, p)
    assert a["producer_ms"] == b["producer_ms"]
    assert a["fp_ops"] == 8 * N**3 * 2 * (1 + ct) // p
    assert a["partial_MiB"] == 1024 * (1 + ct) * (p - 1) // p
    assert a["transpose_MiB"] == (6 * 512 * log2(p) / p if ct else 0)
    assert b["sent_MiB"] == c["sent_MiB"] == 1024 * (p - 1) // p
    assert b["transpose_MiB"] == 0
    for r in [a, b, c]:
        assert r["total_ms"] == pytest.approx(
            sum(
                r[k + "_ms"]
                for k in ["producer", "restore", "input", "partial", "transpose"]
            )
        )
        assert (r["calls"] == 0) == (p == 1)
    if ct:
        assert a["restore_rounds"] == 2 * log2(p)
        assert a["calls"] == int(p > 1) + p * log2(p)
    if p == 1:
        assert a["total_ms"] == b["total_ms"]


def test_centered_digit_gemm():
    # The low residue and carry fit signed 14-bit magnitudes. Reduction of
    # each dot product is integral before shifting and recombination.
    q = 268369921
    rng = np.random.default_rng(122)
    k = N
    a = rng.integers(-q // 2 + 1, q // 2, size=(5, k), dtype=np.int64)
    b = rng.integers(-q // 2 + 1, q // 2, size=(k, 4), dtype=np.int64)
    lo = (a + 8192) % 16384 - 8192
    hi = (a - lo) // 16384
    assert np.max(np.abs(lo)) <= 8192 and np.max(np.abs(hi)) <= 8192

    def dot(x):
        y = (x.astype(float) @ b.astype(float)).astype(np.int64)
        np.testing.assert_array_equal(y, x @ b)
        return y % q

    combined = (dot(lo) + 16384 * dot(hi)) % q
    np.testing.assert_array_equal(combined, (a.astype(object) @ b.astype(object)) % q)


def test_grid_conserves_dense_work_and_peer_cost_reverses():
    for t in (128, N):
        a = [evaluate("coeff", False, t, 8, rows=r) for r in [1, 2, 4, 8]]
        assert len({r["fp_ops"] for r in a}) == 1
        assert a[0]["input_MiB"] == a[-1]["partial_MiB"] == 0
    for bw in [48, 721.8]:
        local, distributed = [
            evaluate("coeff", True, N, 8, distributed=d, net=model(bw=bw))
            for d in [False, True]
        ]
        assert (distributed["total_ms"] < local["total_ms"]) == (bw > 64)
        assert distributed["hbm_GiB"] < local["hbm_GiB"]


def test_full_search_and_winners():
    for t in [128, N]:
        a = list(plans(False, t, 8))
        assert len(a) == 36
        x, y, z = winners(a)
        assert y["layout"] == "paired" and z["layout"] == "coeff"
        assert (y["total_ms"] < z["total_ms"]) == (t == 128)
        assert x["d"] == y["d"] == 128
        assert z["rows"] == 4
    with pytest.raises(ValueError):
        evaluate("coeff", True, 128, 8)
    with pytest.raises(ValueError):
        replace(DEFAULT, fp64=0)
    with pytest.raises(ValueError):
        producer("paired", N, N, 7, False, DEFAULT)


@pytest.mark.parametrize("name", ["paired128", "distributed", "local"])
def test_eight_rank_cluster_matches_single_server(name):
    a = timing(8, True, name)
    b = evaluate(
        "paired" if name == "paired128" else "coeff",
        True,
        N,
        8,
        rates=DEFAULT,
        d=128,
        distributed=name != "local",
    )
    assert a["total_ms"] == pytest.approx(b["total_ms"])
    assert a["remote_MiB_max"] == 0
    large = timing(64, True, name)
    assert large["correction_ms"] > 0 and large["rail_ms"] > 0
    assert large["remote_MiB_max"] > 0
    assert timing(64, True, name, 100)["total_ms"] < large["total_ms"]
    m = allocation(65536, 64, True, name)
    assert m["peak_GiB"] == pytest.approx(
        sum(
            m[x + "_GiB"]
            for x in ("weights", "activation", "key", "partial", "workspace")
        )
    )
    assert not m["flat_uint32_safe"]


def test_service_passes_and_tag_limits():
    ref = Service()
    assert min(ref.rates(Collective.ALLREDUCE, 8, 721.8).values()) == pytest.approx(
        577.44
    )
    assert (
        min(replace(ref, passes=2).rates(Collective.ALLREDUCE, 8, 721.8).values())
        == 320
    )
    assert (
        min(replace(ref, tag_ports=1).rates(Collective.ALLREDUCE, 8, 721.8).values())
        == 256
    )
    assert replace(ref, passes=2).rates(Collective.ALLGATHER, 8, 721.8) == ref.rates(
        Collective.ALLGATHER, 8, 721.8
    )
