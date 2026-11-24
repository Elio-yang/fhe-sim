"""Limb ownership across GPUs and the per-collective limb cap (PLAN Sections 2.2, 2.4).

Prime ids: Q limb i is prime i of the chain (prime_id = i). Special-prime ids are
settled with the key-switch lowering (A2).
"""

from dataclasses import dataclass, replace
from math import ceil
from typing import Iterable, List, Optional, Tuple

from simfhe.multigpu.cerium_params import (
    BLOCKED,
    CAP_ERROR,
    CAP_POLICIES,
    PLACEMENTS,
    ROUND_ROBIN,
)
from simfhe.multigpu.events import CommEvent, Collective

# Cerium's staging buffer holds this many limbs per rank (evaluator.cpp:49-53).
CERIUM_NCCL_BUFFER_MAX_LIMBS = 64


@dataclass(frozen=True)
class LimbLayout:
    """Which rank of a P-GPU group holds each of `limbs` Q limbs.

    placement "round_robin": limb i on rank i % P (Cerium,
    compiler/backend/compiler_partition.cc:449-452). "blocked": rank r holds the
    contiguous limbs [r * b, (r + 1) * b) with b = ceil(limbs / P); our what-if.
    Limbs never move when the level drops, so a blocked layout at a lower level must
    pass the block size of the level it was placed at (``block``).
    """

    limbs: int
    P: int
    placement: str = ROUND_ROBIN
    block: Optional[int] = None  # blocked placement only; default ceil(limbs / P)

    def __post_init__(self):
        if self.placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}")
        if self.P < 1 or self.limbs < 0:
            raise ValueError("need P >= 1 and limbs >= 0")

    def owner(self, i: int) -> int:
        if not 0 <= i < self.limbs:
            raise IndexError(f"limb {i} out of range 0..{self.limbs - 1}")
        if self.placement == BLOCKED:
            return min(i // (self.block or ceil(self.limbs / self.P)), self.P - 1)
        return i % self.P

    def limbs_of(self, rank: int) -> Tuple[int, ...]:
        return tuple(i for i in range(self.limbs) if self.owner(i) == rank)

    def rank_limbs(self, limb_ids: Iterable[int] = None) -> Tuple[Tuple[int, ...], ...]:
        """Per rank, the limbs among `limb_ids` (default: all) that it holds."""
        ids = range(self.limbs) if limb_ids is None else sorted(set(limb_ids))
        out = [[] for _ in range(self.P)]
        for i in ids:
            out[self.owner(i)].append(i)
        return tuple(tuple(r) for r in out)

    def counts(self) -> Tuple[int, ...]:
        return tuple(len(r) for r in self.rank_limbs())

    @property
    def max_local(self) -> int:
        """Largest number of limbs on one rank: ceil(limbs / P) for both placements."""
        return max(self.counts())

    def dropped_limbs(self, drop: int = 1) -> Tuple[Tuple[int, ...], ...]:
        """Per rank, which of the last `drop` limbs it holds (rescale: 1, double: 2)."""
        return self.rank_limbs(range(self.limbs - drop, self.limbs))


def apply_cap(
    event: CommEvent, cap: int, policy: str = "split", new_id=None
) -> List[CommEvent]:
    """Enforce max_limbs_per_collective on one call.

    If m <= cap the call is returned unchanged. Otherwise policy "split" cuts every
    rank's chunk into consecutive pieces of at most `cap` slots and returns one call
    per piece (OUR ASSUMPTION: Cerium has no split, it would assert). Policy "error"
    raises, as Cerium would.

    The pieces run back to back: piece 0 keeps the event's id and deps, piece k > 0
    gets a new id from ``new_id()`` (default: event.id + k, the same convention as
    ``CommEvent.from_rank_limbs(fusion=False)``) and depends on piece k - 1. Each
    piece records ``part = k``. Anything that depended on the event should depend on
    the last piece.
    """
    if policy not in CAP_POLICIES:
        raise ValueError(f"policy must be one of {CAP_POLICIES}")
    m = event.chunk_limbs
    if m <= cap:
        return [event]
    if policy == CAP_ERROR:
        raise ValueError(
            f"collective {event.id} carries {m} limbs per rank, over the cap of {cap}"
        )
    pieces = []
    for k, start in enumerate(range(0, m, cap)):
        slots = tuple(s[start : start + cap] for s in event.slots)
        if k == 0:
            pieces.append(replace(event, slots=slots, part=0))
        else:
            pid = new_id() if new_id is not None else event.id + k
            pieces.append(
                replace(event, id=pid, slots=slots, part=k, deps=(pieces[-1].id,))
            )
    return pieces


def cerium_limit_warnings(event: CommEvent) -> List[str]:
    """Where Cerium itself would fail on this call; for the run summary.

    Two different limits, both from runtime/execution/evaluator.cpp:
    - the debug-build asserts "size < NCCL_BUFFER_MAX_LIMBS" (64). For AllGather the
      asserted size is the whole gathered buffer, P * m slots (:1186, :1213); for
      ReduceScatter and AllReduce it is the m output slots (:1293, :1408).
    - the staging buffer itself, N * 64 * P words (:49-53), which bounds m <= 64 for
      AllGather and ReduceScatter and m <= 64 * P for AllReduce. Release builds (the
      default in build_cerium.sh) compile the asserts out, so only this one binds.
    """
    cap = CERIUM_NCCL_BUFFER_MAX_LIMBS
    m, P = event.chunk_limbs, event.P
    warnings = []
    asserted = P * m if event.collective == Collective.ALLGATHER else m
    if asserted >= cap:
        warnings.append(
            f"collective {event.id} ({event.collective.value}, m={m}, P={P}): "
            f"Cerium debug assert fails ({asserted} >= {cap})"
        )
    buffer_limit = cap * P if event.collective == Collective.ALLREDUCE else cap
    if m > buffer_limit:
        warnings.append(
            f"collective {event.id} ({event.collective.value}, m={m}, P={P}): "
            f"overflows Cerium's staging buffer ({m} > {buffer_limit} limbs)"
        )
    return warnings
