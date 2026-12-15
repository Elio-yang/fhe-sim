"""L2: packet-level discrete-event model of one collective on one switch (Milestone D).

Scope: a single collective call on a single non-blocking switch (the NVSwitch star of
PLAN 5.1), for the switch-sizing questions of E7 (reduction buffer vs arrival skew,
MTU, incast). Whole traces stay on L1 / L1.5; this model checks them at packet
granularity and sizes the switch.

Topology and flow control (D1):
- every GPU has an uplink (GPU -> switch) and a downlink (switch -> GPU), each a port
  that serializes one packet at a time at ``link_GBps`` and adds ``link_latency_us``
  of propagation;
- the switch has one output queue per downlink with ``port_buffer_bytes`` of space.
  Credit-based flow control: a GPU sends a packet only when every output queue it
  targets has credit, else the packet waits at the head of the GPU's uplink queue
  (head-of-line blocking). A credit is taken when the packet is sent and returns to
  the senders ``link_latency_us`` after the downlink has sent the packet (over the
  reverse link), so a credit loop takes 2 link latencies + the switch traversal
  (1.3 us by default; at 721.8 GB/s a bandwidth-delay product of about 0.94 MB);
- packets carry ``header_bytes`` on top of at most ``mtu_bytes`` of payload;
- a packet log (one row per packet delivery) is kept on request.

Switch hardware (D2):
- multicast group table: a multicast packet is replicated to every member's output
  queue (switch_multicast, F1);
- reduction (switch_reduce, F2/F3): packets for the same (destination, offset) are
  summed in a reduction buffer entry until all contributions have arrived; each
  output port has an adder of ``adder_GBps`` (payload); the completed sum goes to the
  destination's output queue. GPUs send their partials interleaved packet by packet
  (offset outer, destination inner), so entries fill together; the peak
  reduction-buffer occupancy is reported and grows with the arrival skew.
  Optional reduction_pool_bytes stripes MTU-sized slots equally across
  destinations. The first sender reserves a (destination, offset) before
  transmission. All its peers may contribute to the same slot, including a
  late sender. A slot is reused only after the last add and a reverse-link
  credit. No extra bytes are charged for credit signaling or slot metadata.

Algorithms (P ranks, chunk c = S / P bytes):
- ring AllGather / ReduceScatter: P - 1 steps; rank r forwards packet k of step t
  once it has received packet k of step t - 1 (per-packet pipelining);
- direct AllGather: each rank sends its chunk to every peer (incast of P - 1 flows on
  every downlink);
- switch_multicast AllGather: each rank sends its chunk once, replicated by the
  switch;
- switch_reduce ReduceScatter: each rank sends its P - 1 partial chunks; the switch
  sums the P - 1 contributions per destination and sends one chunk to each.
Each rank starts at its own time (``start_us``: arrival skew).
"""

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

ALGS = ("ring_ag", "ring_rs", "direct_ag", "switch_multicast", "switch_reduce")


@dataclass(frozen=True)
class SwitchHW:
    link_GBps: float = 18 * 40.1  # per GPU and direction (B200 NVLink, NCCL's number)
    link_latency_us: float = 0.5  # per link (GPU -> switch or switch -> GPU)
    switch_latency_us: float = 0.3  # traversal (lookup, crossbar)
    mtu_bytes: int = 4096
    header_bytes: int = 64
    # per output queue; the default covers the credit loop's bandwidth-delay product
    # (2 link latencies + switch = 1.3 us at 721.8 GB/s, about 0.94 MB)
    port_buffer_bytes: int = 1024 * 1024
    adder_GBps: float = 1000.0  # reduction adder throughput per output port (payload)
    log_packets: bool = False
    # Optional per-source credit window; returned after ingress service.
    input_buffer_bytes: Optional[int] = None
    # None preserves the original unconstrained accumulation policy.
    reduction_pool_bytes: Optional[int] = None


@dataclass
class PacketResult:
    alg: str
    P: int
    S: int
    time_us: float  # last delivery
    finish_us: List[float]  # per rank, when it has all its data
    wire_bytes: int  # bytes sent on uplinks (headers included)
    down_bytes: int  # bytes sent on downlinks
    packets: int
    max_queue_bytes: int  # peak occupancy of any output queue
    max_reduction_bytes: int  # peak reduction-buffer occupancy (switch_reduce)
    hol_wait_us: float  # mean time a packet waited at its GPU for credits
    log: List[tuple] = field(default_factory=list)
    max_input_reserved: int = 0
    max_slot_reserved: int = 0  # bytes, including in-flight data and credits
    slot_wait_us: List[float] = field(default_factory=list)  # per-source stalls


class _Sim:
    def __init__(self, hw: SwitchHW, P: int):
        self.hw, self.P = hw, P
        self.t = 0.0
        self.q: List[tuple] = []
        self.seq = 0
        self.up_queue = [deque() for _ in range(P)]
        self.in_use = [0] * P
        self.max_in = 0
        self.up_busy = [False] * P
        self.down_queue = [deque() for _ in range(P)]
        self.down_busy = [False] * P
        self.down_bytes_q = [0] * P  # the switch's truth: bytes in each output queue
        # the senders' view of each output queue: credits taken when a packet is
        # sent, returned link_latency_us after the downlink has sent it (credits
        # travel back over the link), so the loop is 2 links + switch
        self.credits_used = [0] * P
        self.wire = self.down_wire = self.packets = 0
        self.max_q = 0
        self.red: Dict[tuple, list] = {}  # (dest, key) -> [count, bytes]
        self.red_bytes = self.max_red = 0
        self.window = (hw.reduction_pool_bytes or 0) // (P * hw.mtu_bytes)
        self.reserved = [set() for _ in range(P)]
        self.reserved_bytes = self.peak_reserved = 0
        self.slot_wait_us = [0.0] * P
        self.wait_since = [None] * P
        self.waiters = {}
        self.adder_free = [0.0] * P  # one adder per output port
        self.hol = 0.0
        self.log: List[tuple] = []

    def at(self, t, kind, *args):
        self.seq += 1
        heapq.heappush(self.q, (t, self.seq, kind, args))

    def tx_us(self, nbytes):
        return nbytes / (1e3 * self.hw.link_GBps)

    # -- GPU side --------------------------------------------------------------------
    def send(self, src, pkt):
        """pkt = (dests tuple, payload bytes, tag); queued on src's uplink."""
        self.up_queue[src].append((self.t, pkt))
        self.try_up(src)

    def _room(self, dests, size):
        return all(
            self.credits_used[d] + size <= self.hw.port_buffer_bytes for d in dests
        )

    def reserve_slot(self, src, d, k):
        # Sender order is monotonically increasing in k at each destination.
        # Only the previous generation of the same physical slot can block
        # admission. Its missing peers need only earlier offsets to progress.
        previous = k - self.window
        if previous in self.reserved[d]:
            if self.wait_since[src] is None:
                self.wait_since[src] = self.t
                self.waiters.setdefault((d, previous), []).append(src)
            return False
        if k not in self.reserved[d]:
            self.reserved[d].add(k)
            self.reserved_bytes += self.hw.mtu_bytes
            self.peak_reserved = max(self.peak_reserved, self.reserved_bytes)
        return True

    def release_slot(self, d, k):
        self.reserved[d].remove(k)
        self.reserved_bytes -= self.hw.mtu_bytes
        for src in self.waiters.pop((d, k), ()):
            self.slot_wait_us[src] += self.t - self.wait_since[src]
            self.wait_since[src] = None
            self.try_up(src)

    def try_up(self, src):
        if self.up_busy[src] or not self.up_queue[src]:
            return
        t0, (dests, payload, tag) = self.up_queue[src][0]
        size = payload + self.hw.header_bytes
        targets = dests if tag[0] != "red" else ()
        if targets and not self._room(targets, size):
            return  # wait for credits (retried when a downlink frees space)
        if self.hw.input_buffer_bytes is not None and (
            self.in_use[src] + size > self.hw.input_buffer_bytes
        ):
            return
        if tag[0] == "red" and self.window:
            if not self.reserve_slot(src, dests[0], tag[1]):
                return
        if self.hw.input_buffer_bytes is not None:
            self.in_use[src] += size
            self.max_in = max(self.max_in, self.in_use[src])
        self.up_queue[src].popleft()
        self.hol += self.t - t0
        for d in targets:
            self.credits_used[d] += size
        self.up_busy[src] = True
        self.wire += size
        self.packets += 1
        done = self.t + self.tx_us(size)
        self.at(done, "up_done", src)
        arrive = done + self.hw.link_latency_us + self.hw.switch_latency_us
        self.at(arrive, "at_switch", src, (dests, payload, tag), size)

    # -- switch side -----------------------------------------------------------------
    def at_switch(self, src, pkt, size):
        dests, payload, tag = pkt
        if tag[0] == "red":  # reduction: accumulate (dest, key) contributions
            _, key, need = tag
            d = dests[0]
            entry = self.red.setdefault((d, key), [0, 0])
            if entry[0] == 0:
                entry[1] = payload
                self.red_bytes += payload
                self.max_red = max(self.max_red, self.red_bytes)
            entry[0] += 1
            start = max(self.t, self.adder_free[d])
            self.adder_free[d] = start + payload / (1e3 * self.hw.adder_GBps)
            if self.hw.input_buffer_bytes is not None:
                self.at(
                    self.adder_free[d] + self.hw.link_latency_us,
                    "input_credit",
                    src,
                    size,
                )
            if entry[0] == need:
                del self.red[(d, key)]
                self.at(self.adder_free[d], "red_done", d, payload, key, entry[1])
            return
        if self.hw.input_buffer_bytes is not None:
            self.at(self.t + self.hw.link_latency_us, "input_credit", src, size)
        for d in dests:
            self.enqueue_down(d, payload, tag, size, credited=True)

    def red_done(self, d, payload, key, held):
        self.red_bytes -= held
        if self.window:
            self.at(self.t + self.hw.link_latency_us, "slot_credit", d, key)
        size = payload + self.hw.header_bytes
        # a sum comes from the switch's own reduction buffer: no sender credit
        self.enqueue_down(d, payload, ("sum", key), size, credited=False)

    def enqueue_down(self, d, payload, tag, size, credited):
        self.down_queue[d].append((payload, tag, size, credited))
        self.down_bytes_q[d] += size
        self.max_q = max(self.max_q, self.down_bytes_q[d])
        self.try_down(d)

    def try_down(self, d):
        if self.down_busy[d] or not self.down_queue[d]:
            return
        payload, tag, size, credited = self.down_queue[d].popleft()
        self.down_busy[d] = True
        self.down_wire += size
        done = self.t + self.tx_us(size)
        self.at(done, "down_done", d, size)
        if credited:  # the credit reaches the senders one link latency later
            self.at(done + self.hw.link_latency_us, "credit", d, size)
        self.at(done + self.hw.link_latency_us, "at_gpu", d, payload, tag)


def run_collective(
    alg: str,
    P: int,
    S: int,
    hw: Optional[SwitchHW] = None,
    start_us: Optional[Sequence[float]] = None,
) -> PacketResult:
    """Simulate one collective of buffer S bytes on P GPUs (see the module docstring)."""
    if alg not in ALGS:
        raise ValueError(f"alg must be one of {ALGS}")
    hw = hw or SwitchHW()
    if P < 2 or S <= 0 or S % P or hw.mtu_bytes <= 0:
        raise ValueError("need at least two ranks and equal nonempty chunks")
    if start_us is not None and len(start_us) != P:
        raise ValueError("need one start time per rank")
    packet = min(S // P, hw.mtu_bytes) + hw.header_bytes
    if hw.input_buffer_bytes is not None and hw.input_buffer_bytes < packet:
        raise ValueError("input window smaller than one packet")
    if hw.port_buffer_bytes < packet:
        raise ValueError("output window smaller than one packet")
    if hw.reduction_pool_bytes is not None and (
        alg != "switch_reduce" or hw.reduction_pool_bytes < P * hw.mtu_bytes
    ):
        raise ValueError("finite state requires switch_reduce and one slot per rank")
    sim = _Sim(hw, P)
    start = list(start_us) if start_us is not None else [0.0] * P
    c = S // P
    mtu = hw.mtu_bytes
    sizes = [mtu] * (c // mtu) + ([c % mtu] if c % mtu else [])
    npk = len(sizes)
    finish = [0.0] * P
    got = [0] * P  # packets received per rank
    need = [0] * P

    if alg in ("ring_ag", "ring_rs"):
        need = [(P - 1) * npk] * P
    elif alg in ("direct_ag", "switch_multicast"):
        need = [(P - 1) * npk] * P
    else:  # switch_reduce
        need = [npk] * P

    def start_rank(r):
        if alg in ("ring_ag", "ring_rs"):
            for k, sz in enumerate(sizes):
                sim.send(r, (((r + 1) % P,), sz, ("ring", 1, k)))
        elif alg == "direct_ag":  # packets interleaved over the destinations
            for k, sz in enumerate(sizes):
                for j in range(1, P):
                    sim.send(r, (((r + j) % P,), sz, ("p2p", r, k)))
        elif alg == "switch_multicast":
            others = tuple(d for d in range(P) if d != r)
            for k, sz in enumerate(sizes):
                sim.send(r, (others, sz, ("mc", r, k)))
        else:  # switch_reduce: P - 1 partial chunks, interleaved packet by packet
            # (offset k outer), so every reduction entry fills at about the same time
            for k, sz in enumerate(sizes):
                for j in range(1, P):
                    d = (r + j) % P
                    sim.send(r, ((d,), sz, ("red", k, P - 1)))

    for r in range(P):
        sim.at(start[r], "start", r)

    while sim.q:
        t, _, kind, args = heapq.heappop(sim.q)
        sim.t = t
        if kind == "start":
            start_rank(args[0])
        elif kind == "up_done":
            src = args[0]
            sim.up_busy[src] = False
            sim.try_up(src)
        elif kind == "at_switch":
            sim.at_switch(*args)
        elif kind == "red_done":
            sim.red_done(*args)
        elif kind == "down_done":
            d, size = args
            sim.down_busy[d] = False
            sim.down_bytes_q[d] -= size
            sim.try_down(d)
        elif kind == "slot_credit":
            sim.release_slot(*args)
        elif kind == "input_credit":
            src, size = args
            sim.in_use[src] -= size
            sim.try_up(src)
        elif kind == "credit":
            d, size = args
            sim.credits_used[d] -= size
            for src in range(P):  # credits returned: senders may proceed
                sim.try_up(src)
        elif kind == "at_gpu":
            d, payload, tag = args
            got[d] += 1
            if hw.log_packets:
                sim.log.append((t, d, payload, tag))
            if got[d] == need[d]:
                finish[d] = t
            if tag[0] == "ring" and tag[1] < P - 1:  # forward on the next step
                _, step, k = tag
                sim.send(d, (((d + 1) % P,), payload, ("ring", step + 1, k)))

    if sim.window and (
        sim.reserved_bytes
        or sim.waiters
        or sim.red
        or sim.red_bytes
        or sim.max_red > sim.peak_reserved
        or sim.peak_reserved > hw.reduction_pool_bytes
    ):
        raise RuntimeError("invalid reduction slot accounting")
    if got != need or (alg == "switch_reduce" and sim.max_q > hw.port_buffer_bytes):
        raise RuntimeError("incomplete collective or reduction output overflow")
    return PacketResult(
        alg=alg,
        P=P,
        S=S,
        time_us=max(finish) if finish else 0.0,
        finish_us=finish,
        wire_bytes=sim.wire,
        down_bytes=sim.down_wire,
        packets=sim.packets,
        max_queue_bytes=sim.max_q,
        max_reduction_bytes=sim.max_red,
        hol_wait_us=sim.hol / max(1, sim.packets),
        log=sim.log,
        max_input_reserved=sim.max_in,
        max_slot_reserved=sim.peak_reserved,
        slot_wait_us=sim.slot_wait_us,
    )


def ideal_time_us(alg: str, P: int, S: int, hw: Optional[SwitchHW] = None) -> float:
    """The L1 alpha-beta time of the same collective on the same switch (no header,
    no queueing): steps x (2 link latencies + switch) + bytes on the busiest link."""
    hw = hw or SwitchHW()
    c = S / P
    lat = 2 * hw.link_latency_us + hw.switch_latency_us
    bw = 1e3 * hw.link_GBps
    if alg in ("ring_ag", "ring_rs"):
        return (P - 1) * lat + (P - 1) * c / bw
    if alg in ("direct_ag", "switch_reduce"):
        return lat + (P - 1) * c / bw
    return lat + (P - 1) * c / bw  # multicast: the downlink receives P - 1 chunks


__all__ = ["SwitchHW", "PacketResult", "run_collective", "ideal_time_us", "ALGS"]
