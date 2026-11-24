"""Message sizes of the multi-GPU model: the PLAN Section 2.4 worked-sizes table.

Every expected value names its source: "PLAN 2.4" is the worked-sizes table in
docs/PLAN.md, and Cerium paths refer to https://github.com/CMU-CAOS/Cerium at 6b48704.
"""

import json

import pytest

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, Origin, read_comm_jsonl
from simfhe.multigpu.events import write_csv, write_jsonl
from simfhe.multigpu.limbs import LimbLayout, apply_cap, cerium_limit_warnings
from simfhe.netsim.collectives import volume
from simfhe.params import PolyContext

CP = CeriumParams()
LIMB = CP.limb_bytes  # 2^16 words * 4 B = 256 KiB (PLAN 2.1)
MiB = 1 << 20


def bcast_ks_gather(P, L=51):
    """AllGather of one polynomial's Q limbs (broadcast key switch, PLAN 2.3)."""
    layout = LimbLayout(L, P)
    return CommEvent.from_rank_limbs(
        0, range(P), Collective.ALLGATHER, [layout.rank_limbs()], LIMB, Origin.BCAST_KS
    )[0]


def agg_ks_scatter(P, L=51, fusion=True):
    """ReduceScatter of ct0 + ct1; chunk r is the limbs rank r owns (PLAN 2.3)."""
    layout = LimbLayout(L, P)
    polys = [layout.rank_limbs()] * 2
    return CommEvent.from_rank_limbs(
        0, range(P), Collective.REDUCESCATTER, polys, LIMB, Origin.AGG_KS, fusion=fusion
    )


def rescale_gather(P, L=51, drop=1):
    """AllGather of the dropped limb(s) of ct0 + ct1; only owners have data."""
    layout = LimbLayout(L, P)
    polys = [layout.dropped_limbs(drop)] * 2
    return CommEvent.from_rank_limbs(
        0, range(P), Collective.ALLGATHER, polys, LIMB, Origin.RESCALE
    )[0]


# -- PolyContext word size -------------------------------------------------------


def test_poly_context_default_keeps_logq_over_8():
    # Old model (simfhe/params.py before A1): N * limbs * logq / 8.
    ctxt = PolyContext(logq=50, logN=17, dnum=2, limbs=40)
    assert ctxt.word_bytes is None
    assert ctxt.size_in_bytes == 2**17 * 40 * 50 / 8
    for derived in (ctxt.drop(3), ctxt.key_switch_context(), ctxt.basis_convert(7)):
        assert derived.word_bytes is None
        assert derived.size_in_bytes == derived.N * derived.limbs * 50 / 8


def test_poly_context_word_bytes():
    # Cerium: 28-bit residues stored in uint32 words (PLAN 2.1): one limb = 256 KiB.
    ctxt = CP.poly_ctxt(51)
    assert (ctxt.logq, ctxt.logN, ctxt.word_bytes) == (28, 16, 4)
    assert LIMB == 256 * 1024
    assert ctxt.size_in_bytes == 51 * 256 * 1024
    assert ctxt.drop(1).size_in_bytes == 50 * 256 * 1024
    assert ctxt.key_switch_context(13).word_bytes == 4


def test_int_add_headroom():
    # PLAN 2.3: with 28-bit primes, P * q < 2^32 holds up to P = 16.
    assert CP.int_add_fits(16)
    assert not CP.int_add_fits(17)


# -- ownership ---------------------------------------------------------------------


def test_round_robin_ownership():
    # Cerium compiler_partition.cc:449-452: limb i on GPU i % P.
    layout = LimbLayout(51, 8)
    assert [layout.owner(i) for i in range(10)] == [0, 1, 2, 3, 4, 5, 6, 7, 0, 1]
    assert layout.counts() == (7, 7, 7, 6, 6, 6, 6, 6)
    assert layout.limbs_of(2) == (2, 10, 18, 26, 34, 42, 50)
    # The last limb (50) lives on GPU 50 % 8 = 2.
    assert layout.dropped_limbs(1) == ((), (), (50,), (), (), (), (), ())
    assert layout.dropped_limbs(2) == ((), (49,), (50,), (), (), (), (), ())


def test_blocked_ownership():
    # Our what-if: contiguous blocks of ceil(51 / 8) = 7 limbs.
    layout = LimbLayout(51, 8, placement="blocked")
    assert layout.counts() == (7, 7, 7, 7, 7, 7, 7, 2)
    assert layout.max_local == 7
    # After a rescale the limbs stay where they were placed.
    lower = LimbLayout(50, 8, placement="blocked", block=7)
    assert lower.counts() == (7, 7, 7, 7, 7, 7, 7, 1)


# -- PLAN 2.4 worked sizes -----------------------------------------------------------


@pytest.mark.parametrize("P, m", [(2, 26), (4, 13), (8, 7)])
def test_bcast_ks_chunk(P, m):
    # PLAN 2.4: chunk m = ceil(51 / P) = 26 / 13 / 7; Cerium cuda_kernel.cc:719-722
    # takes the largest per-rank limb count.
    ev = bcast_ks_gather(P)
    assert ev.chunk_limbs == m
    assert ev.chunk_bytes == m * LIMB
    assert ev.buffer_bytes == P * m * LIMB
    assert sum(ev.real_limbs) == 51
    assert ev.prime_ids[0][:2] == (0, P)


@pytest.mark.parametrize("P, m", [(2, 52), (4, 26), (8, 14)])
def test_agg_ks_chunk(P, m):
    # PLAN 2.4: ct0 + ct1 gives m = 52 / 26 / 14 (horizontal fusion adds the two
    # polynomials' chunks, Cerium cuda_kernel.cc:1484).
    (ev,) = agg_ks_scatter(P)
    assert ev.chunk_limbs == m and ev.polys == 2
    assert sum(ev.real_limbs) == 2 * 51


def test_agg_ks_without_fusion():
    # collective_fusion off: one call per polynomial, m = 7 each at P = 8.
    evs = agg_ks_scatter(8, fusion=False)
    assert [e.chunk_limbs for e in evs] == [7, 7]
    assert [e.id for e in evs] == [0, 1]


@pytest.mark.parametrize("P", [2, 4, 8])
def test_rescale_chunk(P):
    # PLAN 2.4: the last limb of ct0 + ct1, m = 2 limbs, one owner.
    ev = rescale_gather(P)
    assert ev.chunk_limbs == 2
    owner = 50 % P
    assert ev.real_limbs == tuple(2 if r == owner else 0 for r in range(P))
    assert ev.prime_ids[owner] == (50, 50)
    # PLAN 2.4: (P - 1) / P of the gathered buffer is zeros.
    assert ev.padding_fraction == pytest.approx((P - 1) / P)


def test_bcast_ks_traffic_p8():
    # PLAN 2.4 row 1 at P = 8: ring sends 49 limbs = 12.25 MiB per GPU;
    # multicast sends 7 limbs = 1.75 MiB.
    ev = bcast_ks_gather(8)
    ring = volume(ev, "ring")
    assert ring.send == (49 * LIMB,) * 8 and ring.recv == (49 * LIMB,) * 8
    assert ring.send[0] == 12.25 * MiB
    assert ring.steps == 7
    mc = volume(ev, "switch_multicast")
    assert mc.send == (7 * LIMB,) * 8 and mc.send[0] == 1.75 * MiB
    assert mc.recv == (49 * LIMB,) * 8
    assert mc.steps == 1


def test_agg_ks_traffic_p8():
    # PLAN 2.4 row 2 at P = 8: ring sends and receives 98 limbs = 24.5 MiB each way
    # in 7 steps; in-switch reduce: same send, receives 14 limbs = 3.5 MiB, 1 step.
    (ev,) = agg_ks_scatter(8)
    ring = volume(ev, "ring")
    assert ring.send == ring.recv == (98 * LIMB,) * 8
    assert ring.send[0] == 24.5 * MiB
    assert ring.steps == 7
    red = volume(ev, "switch_reduce")
    assert red.send == ring.send
    assert red.recv == (14 * LIMB,) * 8 and red.recv[0] == 3.5 * MiB
    assert red.steps == 1


def test_rescale_traffic_p8():
    # PLAN 2.4 row 3 at P = 8: ring sends 14 limbs = 3.5 MiB per GPU, 87.5% zeros;
    # multicast from the owner (F1 + F4): only the owner sends, 2 limbs.
    ev = rescale_gather(8)
    ring = volume(ev, "ring")
    assert ring.send == (14 * LIMB,) * 8 and ring.send[0] == 3.5 * MiB
    assert ring.zero_fraction == pytest.approx(0.875)
    f4 = volume(ev, "switch_multicast", eliminate_padding=True)
    assert f4.send == tuple(2 * LIMB if r == 2 else 0 for r in range(8))
    assert f4.recv == tuple(0 if r == 2 else 2 * LIMB for r in range(8))
    assert f4.zero_fraction == 0


def test_volume_conservation():
    # Ring and direct: every byte sent is received. Switch multicast: the switch
    # sends P - 1 copies. Switch reduce: it receives P - 1 partials per output.
    for P in (2, 4, 8):
        ag = bcast_ks_gather(P)
        (rs,) = agg_ks_scatter(P)
        for alg in ("ring", "direct"):
            for ev in (ag, rs):
                v = volume(ev, alg)
                assert sum(v.send) == sum(v.recv)
                assert sum(v.send_real) == sum(v.recv_real)
        mc = volume(ag, "switch_multicast")
        assert sum(mc.recv) == (P - 1) * sum(mc.send)
        red = volume(rs, "switch_reduce")
        assert sum(red.send) == (P - 1) * sum(red.recv)


def test_algorithm_must_support_collective():
    with pytest.raises(ValueError):
        volume(bcast_ks_gather(8), "switch_reduce")


# -- AllReduce, the 64-limb cap and Cerium's limits ----------------------------------


def allreduce_ct(P, L=51):
    """AllReduce of ct0 + ct1 at full level; every rank has partials for all limbs."""
    full = tuple(range(L))
    return CommEvent.from_rank_limbs(
        0, range(P), Collective.ALLREDUCE, [[full] * P] * 2, LIMB, Origin.AGG_KS
    )[0]


def test_allreduce_chunk_and_volume():
    # PLAN 2.4: for AllReduce, m is the destination's full limb count (Cerium
    # cuda_kernel.cc:819): 2 * 51 = 102 for ct0 + ct1. PLAN 5.2: ring moves
    # 2 (P - 1) S / P in 2 (P - 1) steps; switch reduce sends and receives S, 2 steps.
    ev = allreduce_ct(8)
    assert ev.chunk_limbs == 102 and ev.buffer_bytes == 102 * LIMB
    assert ev.padding_fraction == 0
    ring = volume(ev, "ring")
    assert ring.send[0] == 2 * 7 * 102 * LIMB // 8 and ring.steps == 14
    sw = volume(ev, "switch_reduce")
    assert sw.send[0] == sw.recv[0] == 102 * LIMB and sw.steps == 2


def test_cap_split_and_error():
    # Knob max_limbs_per_collective = 63 (Cerium asserts size < 64,
    # evaluator.cpp:1408). Policy "split" (our assumption) cuts m = 102 into 63 + 39.
    ev = allreduce_ct(8)
    pieces = apply_cap(ev, CP.max_limbs_per_collective, CP.cap_policy)
    assert [p.chunk_limbs for p in pieces] == [63, 39]
    assert sum(p.buffer_bytes for p in pieces) == ev.buffer_bytes
    assert tuple(sum((p.slots[0] for p in pieces), ())) == ev.slots[0]
    assert apply_cap(bcast_ks_gather(8), 63) == [bcast_ks_gather(8)]
    with pytest.raises(ValueError):
        apply_cap(ev, 63, "error")


def test_cap_pieces_get_ids_and_run_back_to_back():
    # Review note on A1: pieces need distinct ids, and piece k depends on piece k-1.
    ev = allreduce_ct(8)
    ev.id, ev.deps = 10, (3,)
    pieces = apply_cap(ev, 40)  # m = 102 -> 40 + 40 + 22
    assert [p.chunk_limbs for p in pieces] == [40, 40, 22]
    assert [p.id for p in pieces] == [10, 11, 12]
    assert [p.part for p in pieces] == [0, 1, 2]
    assert [p.deps for p in pieces] == [(3,), (10,), (11,)]
    fresh = iter([100, 101])
    assert [p.id for p in apply_cap(ev, 40, new_id=lambda: next(fresh))] == [
        10,
        100,
        101,
    ]


def test_cerium_limit_warnings():
    # Cerium evaluator.cpp: AllGather asserts P * m < 64 (:1186), ReduceScatter and
    # AllReduce assert m < 64 (:1293, :1408); the staging buffer is N * 64 * P words
    # (:49-53).
    assert cerium_limit_warnings(bcast_ks_gather(8)) == []  # 8 * 7 = 56
    assert cerium_limit_warnings(agg_ks_scatter(8)[0]) == []  # m = 14
    w = cerium_limit_warnings(bcast_ks_gather(16))  # 16 * 4 = 64
    assert len(w) == 1 and "debug assert" in w[0]
    w = cerium_limit_warnings(allreduce_ct(8))  # m = 102 >= 64, but <= 64 * 8
    assert len(w) == 1 and "debug assert" in w[0]


# -- records -------------------------------------------------------------------------


def test_comm_event_round_trip(tmp_path):
    evs = [bcast_ks_gather(8), rescale_gather(4), allreduce_ct(2)]
    path = tmp_path / "comm.jsonl"
    write_jsonl(evs, path)
    assert read_comm_jsonl(path) == evs
    row = json.loads(path.read_text().splitlines()[1])
    assert row["chunk_limbs"] == 2 and row["real_limbs"] == [0, 0, 2, 0]
    write_csv(evs, tmp_path / "comm.csv")
    assert len((tmp_path / "comm.csv").read_text().splitlines()) == 4
