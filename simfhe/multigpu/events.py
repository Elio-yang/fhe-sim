"""Event records of a multi-GPU FHE trace (PLAN Section 4.2).

A workload becomes per-GPU ``ComputeEvent``s, group-wide ``CommEvent``s and per-GPU
``HostCopyEvent``s (host-to-GPU copies, e.g. streamed weights) with dependencies. ``Packet`` is a stub for the packet-level model (Milestone D).

Chunk layout of a CommEvent. Every rank of the group puts one chunk of m limbs (N * m
words) on the wire, as in Cerium (compiler/backend/cuda_kernel.cc:709-841):
- AllGather: chunk r is what rank r contributes; m is the largest number of limbs any
  rank holds.
- ReduceScatter: chunk r is the part of the buffer whose sum lands on rank r; m is the
  largest number of limbs any rank receives.
- AllReduce: there is one buffer of m limbs, m being the destination's full limb
  count; "chunk r" is rank r's input, with zeros where rank r has no limb.
A slot that holds no limb is sent as zeros (padding). ``slots[r]`` lists, for every
slot of chunk r, the prime id of the limb in it, or None for padding. Real limbs come
first within each polynomial's section of the chunk, padding after, as in Cerium.
"""

import csv
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence, Tuple


class Collective(str, Enum):
    """The three NCCL collectives Cerium uses (runtime/cuda/nccl_ops.cu:245-341)."""

    ALLGATHER = "allgather"
    REDUCESCATTER = "reducescatter"
    ALLREDUCE = "allreduce"


class Origin(str, Enum):
    """Which FHE operation produced a collective (PLAN Section 4.3)."""

    BCAST_KS = "bcast_ks"
    AGG_KS = "agg_ks"
    RESCALE = "rescale"
    MODRAISE = "modraise"
    CROSS_PARTITION = "cross_partition"


class PayloadKind(str, Enum):
    """What a byte on the wire is, i.e. what the switch can see (PLAN Section 4.8)."""

    CIPHERTEXT = "ciphertext"
    ZERO_PAD = "zero_pad"
    PLAINTEXT = "plaintext"
    KEY = "key"
    WEIGHT = "weight"


@dataclass
class ComputeEvent:
    """One kernel on one GPU; its cost comes from SimFHE at the local limb count."""

    id: int
    gpu: int
    kind: str  # e.g. "intt", "mod_up", "key_mult", "mod_down"
    limbs: int  # limbs this GPU processes
    mults: float = 0  # modular multiplications
    adds: float = 0  # modular additions
    dram_bytes: float = 0  # HBM traffic
    stream: str = "compute"
    deps: Tuple[int, ...] = ()
    scope: str = ""  # hierarchical label, e.g. "bootstrap/CTS.2/agg_ks"
    count: int = 1  # identical repeats represented by this one event
    kernels: int = 1  # GPU kernel launches this event stands for (launch overhead)
    # Structured detail for later passes, e.g. the basis conversions inside a ModUp
    # or ModDown: {"bconv": [[in_limbs, out_limbs], ...], "op": "bcast_ks"}.
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        d = dict(self.__dict__)
        d["deps"] = list(self.deps)
        return d


@dataclass
class HostCopyEvent:
    """One host-to-GPU copy on a GPU's copy stream (cudaMemcpyAsync over the host
    link), e.g. Llama's streamed plaintext weights (PLAN 2.6, C3)."""

    id: int
    gpu: int
    nbytes: float  # bytes over the host link (all repeats: nbytes * count)
    deps: Tuple[int, ...] = ()
    scope: str = ""
    count: int = 1
    kind: str = "h2d"

    def to_dict(self):
        d = dict(self.__dict__)
        d["deps"] = list(self.deps)
        return d


@dataclass
class SwitchOpEvent:
    """One basis conversion computed in the switch (F5, Milestone G1): every GPU of
    ``group`` sends ``up_limbs[r]`` limbs, the switch does ``macs`` modular MACs, and
    every GPU receives ``down_limbs[r]`` limbs (all for one repeat; x count)."""

    id: int
    group: Tuple[int, ...]
    kind: str  # "bconv_modup" | "bconv_moddown"
    up_limbs: Tuple[int, ...]
    down_limbs: Tuple[int, ...]
    macs: float
    in_limbs: int  # input limbs streamed through the engine (SRAM)
    limb_bytes: int
    N: int
    word_bytes: int
    deps: Tuple[int, ...] = ()
    scope: str = ""
    count: int = 1

    def to_dict(self):
        d = dict(self.__dict__)
        d["deps"] = list(self.deps)
        d["group"] = list(self.group)
        return d


Slots = Tuple[Optional[int], ...]


@dataclass
class CommEvent:
    """One collective call over a group of GPUs (see the module docstring)."""

    id: int
    group: Tuple[int, ...]  # GPU ids; rank r is group[r]
    collective: Collective
    slots: Tuple[Slots, ...]  # per rank: prime id per slot, None = zero padding
    limb_bytes: int  # bytes of one limb on the wire (N * word_bytes)
    origin: Origin
    polys: int = 1  # polynomials fused into this call
    deps: Tuple[int, ...] = ()
    scope: str = ""
    count: int = 1
    part: int = 0  # index of this piece when a call is split by the limb cap
    # A point-to-point send modeled as a 2-rank AllGather (task_only mapping): only
    # real limbs cross the link, so the empty rank sends nothing back.
    one_way: bool = False

    def __post_init__(self):
        self.group = tuple(self.group)
        self.deps = tuple(self.deps)
        self.slots = tuple(tuple(s) for s in self.slots)
        self.collective = Collective(self.collective)
        self.origin = Origin(self.origin)
        if len(self.slots) != len(self.group):
            raise ValueError("need one chunk layout per rank")
        if len({len(s) for s in self.slots}) > 1:
            raise ValueError("every rank must send the same number of slots")

    # -- sizes -------------------------------------------------------------------

    @property
    def P(self) -> int:
        return len(self.group)

    @property
    def chunk_limbs(self) -> int:
        """m: limbs each rank puts on the wire; NCCL count = N * m words."""
        return len(self.slots[0]) if self.slots else 0

    @property
    def real_limbs(self) -> Tuple[int, ...]:
        """Per rank: limbs of chunk r that carry data (the rest is padding)."""
        return tuple(sum(p is not None for p in s) for s in self.slots)

    @property
    def padding_limbs(self) -> Tuple[int, ...]:
        return tuple(self.chunk_limbs - r for r in self.real_limbs)

    @property
    def prime_ids(self) -> Tuple[Tuple[int, ...], ...]:
        """Per rank: the prime of each real limb in chunk r, in slot order."""
        return tuple(tuple(p for p in s if p is not None) for s in self.slots)

    @property
    def chunk_bytes(self) -> int:
        """Bytes per rank in the NCCL call (sendcount for AllGather)."""
        return self.chunk_limbs * self.limb_bytes

    @property
    def buffer_bytes(self) -> int:
        """S, the collective's full buffer as nccl-tests defines it (PLAN 5.2).

        The gathered output for AllGather, the full input for ReduceScatter, the
        buffer for AllReduce.
        """
        if self.collective == Collective.ALLREDUCE:
            return self.chunk_bytes
        return self.P * self.chunk_bytes

    @property
    def padding_fraction(self) -> float:
        """Share of the P * m rank slots that are zeros."""
        total = self.P * self.chunk_limbs
        return 1 - sum(self.real_limbs) / total if total else 0.0

    # -- construction ------------------------------------------------------------

    @classmethod
    def from_rank_limbs(
        cls,
        id: int,
        group: Sequence[int],
        collective,
        rank_limbs: Sequence[Sequence[Sequence[int]]],
        limb_bytes: int,
        origin,
        fusion: bool = True,
        **kwargs,
    ):
        """Build the call(s) for one or more polynomials, with Cerium's size rules.

        rank_limbs[k][r] lists the limb (prime) ids of polynomial k in chunk r (for
        AllReduce: the limbs rank r contributes). For each polynomial, m_k is the
        largest per-rank count (AllGather: compiler/backend/cuda_kernel.cc:719-722;
        ReduceScatter: :770-773) or the size of the full destination basis
        (AllReduce: :819).
        With fusion (Cerium's horizontal fusion, cuda_kernel.cc:1484) one call
        carries all polynomials and m = sum of m_k; without, there is one call per
        polynomial, with ids id, id + 1, ... Returns a list of CommEvents.
        """
        collective = Collective(collective)
        sections = []  # per polynomial: per-rank slot tuples
        for poly in rank_limbs:
            if len(poly) != len(group):
                raise ValueError("need one limb list per rank")
            if collective == Collective.ALLREDUCE:
                dest = sorted(set().union(*map(set, poly)))
                sections.append(
                    [tuple(p if p in set(r) else None for p in dest) for r in poly]
                )
            else:
                m = max(len(r) for r in poly)
                sections.append([tuple(r) + (None,) * (m - len(r)) for r in poly])
        if fusion:
            slots = [sum((sec[r] for sec in sections), ()) for r in range(len(group))]
            return [
                cls(
                    id,
                    tuple(group),
                    collective,
                    slots,
                    limb_bytes,
                    origin,
                    polys=len(sections),
                    **kwargs,
                )
            ]
        return [
            cls(id + k, tuple(group), collective, sec, limb_bytes, origin, **kwargs)
            for k, sec in enumerate(sections)
        ]

    def to_dict(self):
        """Flat record for JSON/CSV, with the derived sizes included."""
        return {
            "id": self.id,
            "group": list(self.group),
            "collective": self.collective.value,
            "origin": self.origin.value,
            "polys": self.polys,
            "chunk_limbs": self.chunk_limbs,
            "real_limbs": list(self.real_limbs),
            "prime_ids": [list(p) for p in self.prime_ids],
            "slots": [list(s) for s in self.slots],
            "limb_bytes": self.limb_bytes,
            "chunk_bytes": self.chunk_bytes,
            "buffer_bytes": self.buffer_bytes,
            "padding_fraction": self.padding_fraction,
            "deps": list(self.deps),
            "scope": self.scope,
            "count": self.count,
            "part": self.part,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            id=d["id"],
            group=tuple(d["group"]),
            collective=d["collective"],
            slots=tuple(tuple(s) for s in d["slots"]),
            limb_bytes=d["limb_bytes"],
            origin=d["origin"],
            polys=d.get("polys", 1),
            deps=tuple(d.get("deps", ())),
            scope=d.get("scope", ""),
            count=d.get("count", 1),
            part=d.get("part", 0),
            one_way=d.get("one_way", False),
        )


@dataclass
class Packet:
    """Stub for the packet-level model (Milestone D; PLAN Section 4.2)."""

    src: int
    dst: Optional[int]  # None when sent to a multicast group
    collective_id: int
    payload_bytes: int
    kind: PayloadKind
    mcast_group: Optional[Tuple[int, ...]] = None
    chunk: int = 0
    offset: int = 0
    prime_id: Optional[int] = None
    encrypted_on_link: bool = False


# -- writers ---------------------------------------------------------------------

_CSV_LIST_FIELDS = ("group", "real_limbs", "prime_ids", "slots", "deps")


def write_jsonl(events, path):
    """One JSON object per line."""
    with open(path, "w") as f:
        for e in events:
            f.write(json.dumps(e.to_dict()) + "\n")


def read_comm_jsonl(path):
    with open(path) as f:
        return [CommEvent.from_dict(json.loads(line)) for line in f if line.strip()]


def write_csv(events, path):
    """One row per event; list fields are JSON-encoded."""
    rows = [e.to_dict() for e in events]
    if not rows:
        open(path, "w").close()
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(v) if k in _CSV_LIST_FIELDS else v
                    for k, v in row.items()
                }
            )


__all__ = [
    "Collective",
    "Origin",
    "PayloadKind",
    "ComputeEvent",
    "CommEvent",
    "Packet",
    "write_jsonl",
    "read_comm_jsonl",
    "write_csv",
]
