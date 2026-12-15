"""Work and traffic checks for slot-packed local producers."""

import pytest

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace, bcast_ks, relinearize
from simfhe.workloads.slot_cost import slot_cost
from simfhe.workloads.slot_gemm import slot_gemm


def make_plan(m=8192, k=8192, t=128, p=8, encrypted=False, **kwargs):
    return slot_gemm(
        m,
        k,
        t,
        p=p,
        n=8192,
        encrypted_left=encrypted,
        token_sharded=False,
        tile=1024,
        row_blocks=1,
        **kwargs,
    )


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_multiply_accumulate(encrypted, p):
    plan = make_plan(encrypted=encrypted, p=p)
    work = slot_cost(plan)
    products = 8192 * 8192 * 128 // (4096 * p)
    groups = plan["partial_ct"] * plan["giant"]
    coeffs = 8192 * 2
    assert plan["products"] == products
    if encrypted:
        # SimFHE GPU preset includes Karatsuba's four additions and three
        # multiplications per coefficient before summing the three components.
        assert work["mac_mults"] == coeffs * 3 * products
        assert work["mac_adds"] == coeffs * (4 * products + 3 * (products - groups))
        assert work["mac_hbm_bytes"] == 4 * coeffs * (4 * products + 3 * groups)
    else:
        assert work["mac_mults"] == coeffs * 2 * products
        assert work["mac_adds"] == coeffs * 2 * (products - groups)
        assert work["mac_hbm_bytes"] == 4 * coeffs * (3 * products + 2 * groups)
        assert work["relin_ops"] == work["relin_hbm_bytes"] == 0
    assert work["key_switches"] == plan["rotations"] + (groups if encrypted else 0)
    stages = ("baby", "mac", "relin", "giant")
    for metric in ("ops", "mults", "adds", "hbm_bytes"):
        assert work[metric] == sum(work[f"{s}_{metric}"] for s in stages)
    assert work["ops"] == work["mults"] + work["adds"]


def test_single_rank_rotation_templates():
    plan = make_plan(encrypted=True)
    work = slot_cost(plan)
    assert work["special_limbs"] == 2 and work["digits"] == 1
    cp = CeriumParams(logN=13, L=2, P=1)
    for stage, times in (
        ("baby", plan["right_ct"]),
        ("giant", plan["giant_rotations"]),
        ("relin", plan["relinearizations"]),
    ):
        tr = Trace(cp)
        x = tr.ciphertext(2)
        if stage == "relin":
            x.polys = 3
            relinearize(tr, x)
        else:
            bcast_ks(tr, x, rotations=plan["baby"] - 1 if stage == "baby" else 1)
        assert not tr.comm_events
        mul = sum(e.mults for e in tr.compute_events) * times
        add = sum(e.adds for e in tr.compute_events) * times
        size = sum(e.dram_bytes for e in tr.compute_events) * times
        if stage == "giant":
            add += times * 2 * 2 * 8192
            size += (plan["giant"] + 1) * plan["partial_ct"] * 2 * 2 * 8192 * 4
        assert (
            work[f"{stage}_mults"],
            work[f"{stage}_adds"],
            work[f"{stage}_hbm_bytes"],
        ) == (mul, add, size)


@pytest.mark.parametrize("encrypted", [False, True])
def test_perfect_key_reuse(encrypted):
    plan = make_plan(encrypted=encrypted)
    a = slot_cost(plan)
    b = slot_cost(plan, key_cache=True)
    per_key = 2 * 4 * 8192 * 4
    assert a["key_bytes"] == per_key * (plan["rotations"] + plan["relinearizations"])
    assert b["key_bytes"] == per_key * (
        plan["baby"] + plan["giant"] - 2 + int(encrypted)
    )
    assert a["distinct_key_bytes"] == b["key_bytes"]
    assert a["ops"] == b["ops"]
    assert a["hbm_bytes"] - b["hbm_bytes"] == a["key_bytes"] - b["key_bytes"] > 0


@pytest.mark.parametrize("baby", [1, 2, 32, 1024])
def test_identity_rotation_free(baby):
    plan = make_plan(baby=baby)
    for cached in (True, False):
        c = slot_cost(plan, key_cache=cached)
        if baby == 1:
            assert c["baby_ops"] == c["baby_hbm_bytes"] == 0
        if baby == 1024:
            assert c["giant_ops"] == c["giant_hbm_bytes"] == 0


def test_grid_and_column_scaling():
    # Four row partitions and two inner partitions can equally be charged as
    # a two-rank operation on a quarter of the rows or as a fully local tile.
    a = slot_cost(make_plan(m=2048, p=2))
    b = slot_cost(make_plan(m=2048, k=4096, p=1))
    assert a == b
    full = slot_cost(make_plan(m=2048, p=2, t=8192))
    assert full["ops"] == 64 * a["ops"] and full["hbm_bytes"] == 64 * a["hbm_bytes"]
    assert full["distinct_key_bytes"] == a["distinct_key_bytes"]


@pytest.mark.parametrize("kwargs", [dict(n=16384), dict(limbs=3), dict(word_bytes=8)])
def test_inconsistent_plans(kwargs):
    with pytest.raises(ValueError):
        slot_cost(make_plan(), **kwargs)
