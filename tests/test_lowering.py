"""A2: lowering one CKKS operation into per-GPU compute and collectives.

Expected collectives come from PLAN 2.4 (worked sizes) and PLAN 4.3 (what each
operation communicates); kernel sequences from Cerium's compiler at 6b48704
(compiler_keyswitch.cc:253-432 for broadcast, compiler.cc:2458-2820 for aggregation).
"""

import pytest

from simfhe import evaluator, params
from simfhe.multigpu.cerium_params import CeriumParams, special_prime_ids
from simfhe.multigpu.events import Collective, Origin, write_jsonl
from simfhe.multigpu.lowering import (
    RELIN,
    Trace,
    agg_ks,
    bcast_ks,
    measure,
    modraise,
    rescale,
)
from simfhe.netsim.collectives import volume

MiB = 1 << 20


def trace(P, **kw):
    return Trace(CeriumParams(P=P, **kw))


def per_gpu_ops(tr):
    ops = {}
    for e in tr.compute_events:
        ops[e.gpu] = ops.get(e.gpu, 0) + e.mults + e.adds
    return ops


@pytest.mark.parametrize("P, m", [(2, 26), (4, 13), (8, 7)])
def test_bcast_ks_one_allgather(P, m):
    # PLAN 4.3: one AllGather of one polynomial, m = ceil(51 / P) (PLAN 2.4).
    tr = trace(P)
    (out,) = bcast_ks(tr, tr.ciphertext(51))
    (ev,) = tr.comm_events
    assert ev.collective == Collective.ALLGATHER and ev.origin == Origin.BCAST_KS
    assert ev.chunk_limbs == m and ev.polys == 1 and sum(ev.real_limbs) == 51
    assert out.level == 51 and set(out.ready) == set(range(P))
    # Cerium's kernel order (compiler_keyswitch.cc:253-432), for a rotation.
    kinds = [e.kind for e in tr.compute_events if e.gpu == 0]
    assert kinds == ["automorph", "intt", "mod_up", "key_mult", "pmul", "mod_down"]
    # The AllGather waits for every GPU's INTT; every ModUp waits for it.
    intts = {e.id for e in tr.compute_events if e.kind == "intt"}
    assert set(ev.deps) == intts
    assert all(e.deps == (ev.id,) for e in tr.compute_events if e.kind == "mod_up")
    assert tr.warnings == []


@pytest.mark.parametrize("P, m", [(2, 52), (4, 26), (8, 14)])
def test_agg_ks_one_reducescatter(P, m):
    # PLAN 4.3: one ReduceScatter of ct0 + ct1 after the giant-step loop.
    tr = trace(P)
    out = agg_ks(tr, tr.ciphertext(51), giant_steps=4)
    (ev,) = tr.comm_events
    assert ev.collective == Collective.REDUCESCATTER and ev.origin == Origin.AGG_KS
    assert ev.chunk_limbs == m and ev.polys == 2
    assert all(out.ready[r] == (ev.id,) for r in range(P))
    kinds = [e.kind for e in tr.compute_events if e.gpu == 0]
    assert kinds.count("key_mult") == 4 and kinds.count("mod_down") == 1
    # ModDown runs over all 51 Q limbs on every GPU (Usp limbs, compiler.cc:2730).
    assert {e.limbs for e in tr.compute_events if e.kind == "mod_down"} == {51}


def test_agg_ks_traffic_p8():
    # PLAN 2.4 row 2 at P = 8: ring 24.5 MiB each way in 7 steps; switch reduce
    # receives 3.5 MiB in 1 step.
    tr = trace(8)
    agg_ks(tr, tr.ciphertext(51))
    (ev,) = tr.comm_events
    assert volume(ev, "ring").send[0] == 24.5 * MiB
    assert volume(ev, "switch_reduce").recv[0] == 3.5 * MiB


def test_hoisted_baby_steps_share_one_allgather():
    # PLAN 4.3: hoisted baby steps share one AllGather and one ModUp.
    tr = trace(8)
    outs = bcast_ks(tr, tr.ciphertext(51), rotations=5)
    assert len(outs) == 5 and len(tr.comm_events) == 1
    kinds = [e.kind for e in tr.compute_events if e.gpu == 3]
    assert kinds.count("mod_up") == 1 and kinds.count("key_mult") == 5


def test_relinearization_folds_both_polynomials():
    tr = trace(4)
    bcast_ks(tr, tr.ciphertext(51), kind=RELIN)
    kinds = [e.kind for e in tr.compute_events if e.gpu == 0]
    assert kinds == ["intt", "mod_up", "key_mult", "pmul", "mod_down"]


@pytest.mark.parametrize("P", [2, 4, 8])
def test_rescale_allgather(P):
    # PLAN 2.4 row 3: m = 2, only the owner of limb 50 has data.
    tr = trace(P)
    out = rescale(tr, tr.ciphertext(51))
    (ev,) = tr.comm_events
    assert ev.origin == Origin.RESCALE and ev.chunk_limbs == 2
    assert ev.real_limbs == tuple(2 if r == 50 % P else 0 for r in range(P))
    assert out.level == 50
    # Only the owner runs the INTT of the dropped limb.
    assert [e.gpu for e in tr.compute_events if e.kind == "intt"] == [50 % P]


def test_double_rescale_allgather():
    # Limbs 49 and 50 live on GPUs 1 and 2 at P = 8, one limb of each polynomial.
    tr = trace(8)
    out = rescale(tr, tr.ciphertext(51), drop=2)
    (ev,) = tr.comm_events
    assert ev.chunk_limbs == 2 and ev.real_limbs == (0, 2, 2, 0, 0, 0, 0, 0)
    assert out.level == 49


def test_modraise_allgather():
    # Cerium's bootstrap input is at level 2 (bootstrap.py:372), raised to 51
    # (:380): the AllGather carries limbs 0 and 1 of ct0 and ct1. ModRaise's own key
    # switch then gathers its 2 extension limbs from rank 51 % 8 = 3, as in the
    # compiled bootstrap_32K (E4: Drm m = 2 with 2 real slots, from partition 3).
    tr = trace(8)
    out = modraise(tr, tr.ciphertext(2), 51)
    ev, ext = tr.comm_events
    assert ev.origin == Origin.MODRAISE and ev.chunk_limbs == 2
    assert ev.real_limbs == (2, 2, 0, 0, 0, 0, 0, 0)
    assert ext.origin == Origin.MODRAISE and ext.chunk_limbs == 2
    assert ext.real_limbs == (0, 0, 0, 2, 0, 0, 0, 0)
    assert out.level == 51
    new = {e.gpu: e.limbs for e in tr.compute_events if e.kind == "modraise"}
    assert new == {0: 6, 1: 6, 2: 7, 3: 6, 4: 6, 5: 6, 6: 6, 7: 6}
    assert sum(new.values()) == 49


def test_single_gpu_has_no_collectives():
    tr = trace(1)
    ct = tr.ciphertext(51)
    (ct,) = bcast_ks(tr, ct)
    ct = agg_ks(tr, ct)
    ct = rescale(tr, ct)
    assert tr.comm_events == [] and len(tr.compute_events) > 0


def test_single_gpu_cost_matches_simfhe_key_switch():
    # At P = 1 the broadcast key switch is ordinary hybrid key switching with
    # dnum = 4 and K = 13: SimFHE's evaluator.key_switch at L = 51, PQ = 64 limbs.
    # It differs only by SimFHE's separate decompose step and per-digit INTTs.
    cp = CeriumParams(P=1)
    tr = Trace(cp)
    bcast_ks(tr, tr.ciphertext(51), kind=RELIN)
    ours = sum(e.mults + e.adds for e in tr.compute_events)
    ref = measure(
        lambda: evaluator.key_switch(
            cp.poly_ctxt(51, dnum=4), cp.poly_ctxt(64), params.GPU_ARCH_PARAMS
        )
    )
    assert ours == pytest.approx(ref.sw.mult + ref.sw.add, rel=0.02)


def test_special_limbs_are_replicated():
    # The K special limbs are computed on every GPU, so total work grows with P
    # while per-GPU work shrinks, but by less than P (PLAN 2.6).
    ops = {P: per_gpu_ops(_bcast(P)) for P in (1, 2, 4, 8)}
    per_gpu = [max(ops[P].values()) for P in (1, 2, 4, 8)]
    total = [sum(ops[P].values()) for P in (1, 2, 4, 8)]
    assert per_gpu == sorted(per_gpu, reverse=True)
    assert total == sorted(total)
    assert per_gpu[0] / per_gpu[3] < 8


def _bcast(P):
    tr = trace(P)
    bcast_ks(tr, tr.ciphertext(51))
    return tr


def test_fusion_off_splits_per_polynomial():
    # collective_fusion = off: one ReduceScatter per polynomial, m = 7 at P = 8.
    tr = trace(8, collective_fusion=False)
    agg_ks(tr, tr.ciphertext(51))
    assert [e.chunk_limbs for e in tr.comm_events] == [7, 7]
    assert len({e.id for e in tr.events}) == len(tr.events)


def test_ids_unique_and_scopes(tmp_path):
    tr = trace(4)
    with tr.scope("CTS.1"):
        (ct,) = bcast_ks(tr, tr.ciphertext(51))
        ct = agg_ks(tr, ct, giant_steps=2)
    ct = rescale(tr, ct)
    ids = [e.id for e in tr.events]
    assert len(ids) == len(set(ids))
    assert {e.scope for e in tr.events} == {
        "CTS.1/bcast_ks",
        "CTS.1/agg_ks",
        "rescale",
    }
    # Every dependency points to an earlier event.
    pos = {e.id: i for i, e in enumerate(tr.events)}
    assert all(pos[d] < pos[e.id] for e in tr.events for d in e.deps)
    write_jsonl(tr.events, tmp_path / "events.jsonl")


def test_special_prime_ids():
    # Cerium terms.h: extension limb i is prime 63 - i.
    assert special_prime_ids(13) == tuple(range(63, 50, -1))
    assert special_prime_ids(7) == (63, 62, 61, 60, 59, 58, 57)


def test_horizontal_fuse_merges_independent_gathers():
    # Two key switches of independent ciphertexts fuse into one AllGather whose
    # chunk is the sum; a dependent third does not, and it now waits for the fused
    # call (CeriumParams.bootstrap_horizontal_fusion).
    from simfhe.multigpu.lowering import fused, horizontal_fuse

    tr = trace(4)
    a = bcast_ks(tr, tr.ciphertext(9))[0]
    b = bcast_ks(tr, tr.ciphertext(9))[0]
    c = bcast_ks(tr, a)[0]
    assert len(tr.comm_events) == 3
    into = horizontal_fuse(tr)
    assert len(into) == 1
    first, last = tr.comm_events
    assert first.chunk_limbs == 6 and last.chunk_limbs == 3  # ceil(9 / 4) each
    ids = {e.id for e in tr.events}
    assert all(d in ids for e in tr.events for d in e.deps)
    pos = {e.id: i for i, e in enumerate(tr.events)}
    assert all(pos[d] < pos[e.id] for e in tr.events for d in e.deps)
    b2 = fused(b, into)
    assert all(d in ids for r in b2.ready for d in b2.deps(r))
    assert c.level == 9
