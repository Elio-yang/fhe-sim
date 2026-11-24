"""Cerium's key-switching digit tables (PLAN Section 2.6).

Expected values come from cerium/compiler/backend/keyswitch_digits.cc (functions
get_keyswitch_dnum_*_28bit) and compiler_keyswitch.cc:69-99,199-227 (the K formula and
the digit splits), Cerium commit 6b48704.
"""

import os
from pathlib import Path

import pytest

from simfhe.multigpu import _cerium_digit_tables
from simfhe.multigpu.cerium_params import (
    aggregation_digits,
    digit_split,
    ks_digits,
    special_limbs,
)


@pytest.mark.parametrize(
    "P, g", [(1, 1), (2, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (8, 8), (16, 16)]
)
def test_broadcast_at_51_is_dnum_4_k_13(P, g):
    # keyswitch_digits.cc: every broadcast branch returns (1, 4) for level <= 51.
    assert ks_digits("broadcast", 51, P, g) == (1, 4)
    assert special_limbs("broadcast", 51, P, g) == 13


@pytest.mark.parametrize(
    "P, g, digits, K",
    [
        (1, 1, (1, 4), 13),  # keyswitch_digits.cc:53-60
        (2, 2, (2, 2), 13),  # :204-207
        (4, 4, (4, 1), 13),  # :149-150
        (8, 8, (8, 1), 7),  # :309-310, the only K = 7 case
        (8, 4, (4, 1), 13),  # :292-293, a 4-GPU EvalMod stream inside 8 GPUs
        (16, 16, (16, 1), 4),  # :419-420
    ],
)
def test_aggregation_at_51(P, g, digits, K):
    assert ks_digits("aggregation", 51, P, g) == digits
    assert special_limbs("aggregation", 51, P, g) == K


def test_broadcast_table_is_not_monotonic():
    # keyswitch_digits.cc:572-579 (inside "#if 1"): <=13: 1, <=22: 2, <=30: 1, <=42: 2.
    assert [ks_digits("broadcast", lv, 8, 1)[1] for lv in (13, 22, 30, 42)] == [
        1,
        2,
        1,
        2,
    ]


def test_digit_splits_at_51():
    # Broadcast: limb l in digit l % 4 (compiler_keyswitch.cc:82-97).
    split = digit_split("broadcast", 51, 8)
    assert [len(d) for d in split] == [13, 13, 13, 12]
    assert split[1][:3] == (1, 5, 9)
    # Aggregation on 8 GPUs: one contiguous local digit of all 51 limbs (:218-226).
    assert digit_split("aggregation", 51, 8) == [tuple(range(51))]
    # Aggregation on 2 GPUs, dnum_loc = 2: blocks of 26 and 25 limbs.
    assert [len(d) for d in digit_split("aggregation", 51, 2)] == [26, 25]
    for kind, P in (("broadcast", 4), ("aggregation", 2), ("aggregation", 8)):
        limbs = sorted(i for d in digit_split(kind, 51, P) for i in d)
        assert limbs == list(range(51))


def test_aggregation_digits_per_gpu():
    # A GPU's aggregation digit is a Cerium range intersected with its own limbs, so
    # every digit has at most K limbs (K from compiler_keyswitch.cc:199-227).
    d8 = aggregation_digits(51, 8)
    assert [len(d) for d in d8] == [1] * 8  # (8, 1): one range of all 51 limbs
    assert [len(d[0]) for d in d8] == [7, 7, 7, 6, 6, 6, 6, 6]  # K = 7
    assert d8[2][0] == (2, 10, 18, 26, 34, 42, 50)
    d2 = aggregation_digits(51, 2)  # (2, 2): ranges 0..25 and 26..50
    assert [[len(x) for x in d] for d in d2] == [[13, 13], [13, 12]]  # K = 13
    for P in (2, 4, 8, 16):
        K = special_limbs("aggregation", 51, P)
        digits = [x for d in aggregation_digits(51, P) for x in d]
        assert max(map(len, digits)) <= K
        assert sorted(i for x in digits for i in x) == list(range(51))


def test_missing_tables_raise():
    # Cerium throws for configurations it has no table for.
    with pytest.raises(KeyError):
        ks_digits("aggregation", 51, 32)
    with pytest.raises(ValueError):
        ks_digits("aggregation", 64, 8, 8)


CERIUM_SRC = os.environ.get("CERIUM_SRC")


@pytest.mark.skipif(not CERIUM_SRC, reason="set CERIUM_SRC to a Cerium checkout")
def test_generated_tables_match_cerium_source():
    # Regenerate from the C++ source and compare with the committed tables.
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "gen", root / "scripts" / "gen_cerium_digits.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    src = Path(CERIUM_SRC, "cerium/compiler/backend/keyswitch_digits.cc").read_text()
    assert gen.build_tables(src) == _cerium_digit_tables.DIGIT_TABLES
