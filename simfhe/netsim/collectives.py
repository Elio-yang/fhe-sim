"""Bytes each GPU sends and receives per collective algorithm (PLAN Section 5.2).

Formulas only: no timing yet (that is the analytic model, A3). For every rank the
result gives wire bytes and real (non-padding) bytes, sent and received, plus the
number of algorithm steps. For switch algorithms, "send" is GPU to switch and "recv"
is switch to GPU.

Algorithms (P ranks, chunk of m limbs, S = buffer_bytes as in nccl-tests):
- ring: AllGather and ReduceScatter take P - 1 steps, each rank sends and receives
  (P - 1) chunks; AllReduce is ReduceScatter then AllGather over S / P pieces,
  2 (P - 1) steps, 2 (P - 1) S / P each way.
- direct: one step of P - 1 concurrent sends of one chunk (AllGather,
  ReduceScatter); AllReduce is ReduceScatter then AllGather, 2 steps.
- switch_multicast (F1): AllGather only. Each rank sends its chunk once; the switch
  replicates it to the other P - 1 ranks. 1 step.
- switch_reduce (F2/F3): ReduceScatter: each rank sends its P - 1 partial chunks,
  the switch adds them and sends each rank its sum (1 step). AllReduce: reduce, then
  multicast the result (2 steps; send = recv = S).

eliminate_padding (F4): only real limbs go on the wire. This is our assumption of an
FHE-aware switch or a variable-size software collective; Cerium always pads.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

from simfhe.multigpu.events import Collective, CommEvent


class Algorithm(str, Enum):
    RING = "ring"
    DIRECT = "direct"
    SWITCH_MULTICAST = "switch_multicast"
    SWITCH_REDUCE = "switch_reduce"


SUPPORTED = {
    Algorithm.RING: {
        Collective.ALLGATHER,
        Collective.REDUCESCATTER,
        Collective.ALLREDUCE,
    },
    Algorithm.DIRECT: {
        Collective.ALLGATHER,
        Collective.REDUCESCATTER,
        Collective.ALLREDUCE,
    },
    Algorithm.SWITCH_MULTICAST: {Collective.ALLGATHER},
    Algorithm.SWITCH_REDUCE: {Collective.REDUCESCATTER, Collective.ALLREDUCE},
}


@dataclass(frozen=True)
class Volume:
    """Per-rank byte counts for one collective call."""

    send: Tuple[int, ...]
    recv: Tuple[int, ...]
    send_real: Tuple[int, ...]
    recv_real: Tuple[int, ...]
    steps: int

    @property
    def wire_bytes(self) -> int:
        """Bytes the GPUs put on their links (GPU to peer or GPU to switch)."""
        return sum(self.send)

    @property
    def zero_fraction(self) -> float:
        """Share of the sent bytes that are zero padding."""
        return 1 - sum(self.send_real) / self.wire_bytes if self.wire_bytes else 0.0


def volume(
    event: CommEvent, algorithm="ring", eliminate_padding: bool = False
) -> Volume:
    """Bytes per rank for `event` under `algorithm` (see the module docstring)."""
    algorithm = Algorithm(algorithm)
    coll = event.collective
    if coll not in SUPPORTED[algorithm]:
        raise ValueError(f"{algorithm.value} does not implement {coll.value}")
    P, m, lb = event.P, event.chunk_limbs, event.limb_bytes
    real = event.real_limbs
    total = sum(real)

    if P == 1:
        zero = (0,)
        return Volume(zero, zero, zero, zero, 0)

    if coll == Collective.ALLREDUCE:
        return _allreduce(event, algorithm, eliminate_padding)

    if coll == Collective.ALLGATHER:
        if algorithm == Algorithm.RING:
            # Step t: rank r forwards chunk (r - t) % P to rank r + 1, t = 0..P-2,
            # so it sends every chunk except chunk r + 1 and receives all but its own.
            s_real = [total - real[(r + 1) % P] for r in range(P)]
            steps = P - 1
        elif algorithm == Algorithm.DIRECT:
            # Rank r sends its own chunk to each of the P - 1 others.
            s_real = [(P - 1) * real[r] for r in range(P)]
            steps = 1
        else:  # switch multicast: own chunk once
            s_real = list(real)
            steps = 1
        r_real = [total - real[r] for r in range(P)]
        if eliminate_padding:
            send, recv = s_real, r_real
        else:
            sent_chunks = 1 if algorithm == Algorithm.SWITCH_MULTICAST else P - 1
            send = [sent_chunks * m] * P
            recv = [(P - 1) * m] * P
    else:  # ReduceScatter
        # Chunk d is the part summed onto rank d. Ring, direct and switch reduce all
        # send every partial chunk except one's own (ring: step t sends the partial
        # sum of chunk (r - t - 1) % P), and receive P - 1 chunks (ring, direct) or
        # the one reduced chunk (switch).
        s_real = [total - real[r] for r in range(P)]
        if algorithm == Algorithm.SWITCH_REDUCE:
            r_real = list(real)
            recv_chunks = 1
        elif algorithm == Algorithm.RING:
            # Rank r receives from r - 1 every chunk except chunk r - 1.
            r_real = [total - real[(r - 1) % P] for r in range(P)]
            recv_chunks = P - 1
        else:  # direct: P - 1 partial copies of its own chunk
            r_real = [(P - 1) * real[r] for r in range(P)]
            recv_chunks = P - 1
        steps = P - 1 if algorithm == Algorithm.RING else 1
        if eliminate_padding:
            send, recv = s_real, r_real
        else:
            send = [(P - 1) * m] * P
            recv = [recv_chunks * m] * P

    def b(xs):
        return tuple(x * lb for x in xs)

    return Volume(b(send), b(recv), b(s_real), b(r_real), steps)


def _allreduce(event: CommEvent, algorithm: Algorithm, eliminate_padding: bool):
    """AllReduce of one m-limb buffer.

    A buffer position is counted as real on the wire if any rank contributes a limb
    there (after the reduction it holds data); in Cerium's AllReduce every rank has
    partials for every limb, so nothing is padding.
    """
    P, m, lb = event.P, event.chunk_limbs, event.limb_bytes
    real_positions = sum(
        any(event.slots[r][j] is not None for r in range(P)) for j in range(m)
    )
    S = m * lb
    S_real = real_positions * lb
    if algorithm == Algorithm.SWITCH_REDUCE:
        # Reduce in the switch, then multicast: each rank sends S and receives S.
        send = recv = S
        send_real = recv_real = S_real
        steps = 2
    else:
        # Ring and direct both move 2 (P - 1) / P of the buffer each way. Floor
        # division is exact for P a power of two; otherwise (P = 12) it is off by
        # less than one byte.
        send = recv = 2 * (P - 1) * S // P
        send_real = recv_real = 2 * (P - 1) * S_real // P
        steps = 2 * (P - 1) if algorithm == Algorithm.RING else 2
    if eliminate_padding:
        send, recv = send_real, recv_real
    return Volume((send,) * P, (recv,) * P, (send_real,) * P, (recv_real,) * P, steps)
