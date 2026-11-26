"""List scheduler for a Trace: per-GPU compute and comm streams (PLAN 4.1, step 5).

Each GPU has one compute stream, one comm stream and one host-copy stream (copies
over the host link, GpuModel.host_copy_us; Cerium prefetches streamed weights on a
separate stream). Events are issued in trace
(program) order; each starts as soon as its dependencies are done and its stream is
free (in-order streams, as-early-as-possible start). A collective occupies the comm
stream of every GPU in its group and starts when all of them are free.

Knobs (ScheduleConfig):
- serialize_collectives (default on, Cerium as implemented): a GPU runs one collective
  at a time, in program order. Cerium chains every collective after the previous one
  through false dependencies on the shared staging buffer (prev_nccl,
  runtime/execution/function_execution.cpp:703,892-943). Off: a collective waits only
  for its data dependencies, and collectives may overlap (L1 has no link contention;
  that is L1.5).
- staging_copies (default off): Cerium copies each collective's data into and out of
  the staging buffer (three graph nodes per collective). On: that HBM copy time is
  added to the collective (sizes in _staging_us).
- zero_copy (default off; overrides staging_copies): a what-if with NCCL user-buffer
  registration and no staging. Reductions then pay a separate mod fix-up pass over
  their own limbs, which an F3 (mod-aware) switch reduction removes.

A switch basis conversion (F5, SwitchOpEvent) occupies the comm stream of every GPU
in its group (serialized with the collectives) and one lane of the switch compute
engine (net.switch_compute.lanes) for its whole duration
(switch_compute.time_switch_op: one switch step, like switch_reduce).

L1.5 (link_queues, Milestone B2): the bandwidth part of a collective is cut into
chunks of chunk_bytes (at most max_chunks per event). Every link it uses (each GPU's
uplink and downlink, CollectiveTiming.links) is a FIFO queue: a chunk takes the
earliest window at or after the previous chunk's end in which all of its links are
free (backfilling gaps, since links serve by arrival time). With no other traffic on
those links the chunks run back to back and the collective takes exactly its L1
time; when collectives overlap on a link (serialize_collectives off, or groups
sharing GPUs), they queue. Latency and staging stay as in L1, before and after.

Every event also records its binding predecessor (the dependency or stream
predecessor that set its start), from which the critical path is read.
"""

from bisect import bisect_right, insort
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import (
    Collective,
    CommEvent,
    ComputeEvent,
    HostCopyEvent,
    SwitchOpEvent,
)
from simfhe.multigpu.gpu_model import GpuModel
from simfhe.netsim.analytic import CollectiveTiming, NetConfig, time_collective
from simfhe.netsim.switch_compute import time_switch_op
from simfhe.obs.log import (
    COMM,
    COMPUTE,
    HOST,
    LINK,
    SWITCH_COMPUTE,
    Interval,
    IntervalLog,
)


@dataclass(frozen=True)
class ScheduleConfig:
    serialize_collectives: bool = True
    staging_copies: bool = False
    zero_copy: bool = False
    # L1.5 (Milestone B2): FIFO link queues at chunk granularity (see module doc).
    link_queues: bool = False
    chunk_bytes: int = 512 * 1024  # one NCCL Simple step
    max_chunks: int = 64  # per event (larger chunks beyond that)
    # Branch simai-scale: per-event collective times (us, one call) from another
    # network model (simfhe/netsim/cosim.py: the scale-out flow model); events not
    # listed keep the analytic L1 time.
    comm_time_us: Optional[Dict[int, float]] = None


@dataclass
class ScheduleResult:
    trace: object
    net: NetConfig
    gpu: GpuModel
    config: ScheduleConfig
    log: IntervalLog
    start: Dict[int, float] = field(default_factory=dict)
    end: Dict[int, float] = field(default_factory=dict)
    pred: Dict[int, Optional[int]] = field(default_factory=dict)
    timings: Dict[int, CollectiveTiming] = field(default_factory=dict)
    staging_us: Dict[int, float] = field(default_factory=dict)
    switch_timings: Dict[int, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def makespan(self) -> float:
        return max(self.end.values(), default=0.0)

    @property
    def gpus(self) -> List[int]:
        out = set()
        for e in self.trace.events:
            out |= set(e.group) if hasattr(e, "group") else {e.gpu}
        return sorted(out)

    def event(self, eid: int):
        return self._by_id[eid]

    def __post_init__(self):
        self._by_id = {e.id: e for e in self.trace.events}


def _lane_slot(busy, ready, dur):
    """Earliest start >= ready of a gap of length dur in a lane's sorted busy
    intervals, and the event that ends right before it (or None)."""
    t, blocker = ready, None
    # lanes hold non-overlapping intervals, so ends are sorted too: skip to the last
    # interval starting at or before ready
    i = max(0, bisect_right(busy, (ready, float("inf"), float("inf"))) - 1)
    for s, e, eid in busy[i:]:
        if e <= t:
            continue
        if s >= t + dur:
            break
        t, blocker = e, eid
    return t, blocker


def _pick_lane(lanes, ready, dur):
    """(lane, start, blocking event): the lane where the switch op can start first.
    A lane serves requests by arrival time, so a later-issued op may use an idle gap
    (unlike the in-order GPU streams)."""
    best = None
    for k, busy in enumerate(lanes):
        t, blocker = _lane_slot(busy, ready, dur)
        if best is None or t < best[1]:
            best = (k, t, blocker)
    return best


def _hbm_us(nbytes: float, gpu: GpuModel) -> float:
    return nbytes / (1e3 * gpu.hbm_bw_GBps * gpu.hbm_bw_eff)


def _real_positions(ev: CommEvent) -> int:
    """Limbs of an AllReduce buffer that any rank contributes."""
    m = ev.chunk_limbs
    return sum(any(s[j] is not None for s in ev.slots) for j in range(m))


def _staging_us(ev: CommEvent, gpu: GpuModel) -> float:
    """HBM time to copy one call's data into and out of the staging buffer.

    Cerium copies only real limbs (the counts come from its gather / scatter pointer
    lists), per rank (runtime/execution/evaluator.cpp; drm = AllGather :1175-1196,
    ags = ReduceScatter :1278-1310, ard = AllReduce :1393-1420):
    - AllGather: in = own real limbs, out = all real limbs (the gathered ones);
    - ReduceScatter: in = all real limbs (the full partial sums), out = own limbs;
    - AllReduce: in = out = all real limbs.
    Each copy reads and writes, so moved = 2 * (in + out) limbs, plus 2 launches. The
    slowest rank sets the time. The mod fix-up after a reduction is fused into the
    copy-out (copy_from_nccl_buffer_with_mod), so it costs no extra pass.
    """
    real = ev.real_limbs
    total = sum(real)
    worst = 0.0
    for r in range(ev.P):
        if ev.collective == Collective.ALLGATHER:
            lin, lout = real[r], total
        elif ev.collective == Collective.REDUCESCATTER:
            lin, lout = total, real[r]
        else:
            lin = lout = _real_positions(ev)
        worst = max(worst, 2 * (lin + lout) * ev.limb_bytes)
    return _hbm_us(worst, gpu) + 2 * gpu.kernel_fixed_us


def _fixup_us(ev: CommEvent, timing, net: NetConfig, gpu: GpuModel) -> float:
    """zero_copy only: the separate mod fix-up pass after a reduction.

    Without staging there is no copy-out to fuse the fix-up into, so a ReduceScatter
    or AllReduce reads and writes the own result limbs once more, unless the switch
    reduced mod q (F3 with switch_reduce). Our assumption.
    """
    if ev.collective == Collective.ALLGATHER:
        return 0.0
    if net.switch.F3 and timing.algorithm == "switch_reduce":
        return 0.0
    own = max(ev.real_limbs)
    if ev.collective == Collective.ALLREDUCE:
        own = _real_positions(ev)
    return _hbm_us(2 * own * ev.limb_bytes, gpu) + gpu.kernel_fixed_us


def schedule(
    trace,
    net: NetConfig = None,
    gpu: GpuModel = None,
    config: ScheduleConfig = None,
) -> ScheduleResult:
    """Schedule every event of ``trace``; returns times and the interval log."""
    net = net or NetConfig()
    gpu = gpu or GpuModel()
    config = config or ScheduleConfig()
    cp: CeriumParams = getattr(trace, "cp", None) or CeriumParams()
    res = ScheduleResult(trace, net, gpu, config, IntervalLog())
    if len(res.gpus) > net.fabric.max_gpus:
        res.warnings.append(
            f"hypothetical: {len(res.gpus)} GPUs on one {net.fabric.name} switch "
            f"(the real system has {net.fabric.max_gpus})"
        )
    sw = net.switch
    if (
        (sw.F5 or sw.F6 or sw.F7 or sw.F7_stream)
        and cp.P > 1
        and not (cp.switch_bconv or cp.switch_rescale or cp.switch_accumulate)
    ):
        res.warnings.append(
            "F5 requested but switch compute is unavailable under confidential "
            "computing (no NVLS in CC, FHE flows not exempt): GPU key switches"
        )
    host_gpus = len({e.gpu for e in trace.events if isinstance(e, HostCopyEvent)})
    links_busy: Dict[str, List[list]] = {}  # L1.5: per link, sorted [start, end]
    # busy intervals per switch lane, sorted: (start, end, event id)
    lanes: List[List[tuple]] = [[] for _ in range(net.switch_compute.lanes)]
    free: Dict[tuple, float] = {}  # (gpu, stream) -> time the stream is free
    last: Dict[tuple, int] = {}  # (gpu, stream) -> last event id on it

    for ev in trace.events:
        ready, pred = 0.0, None
        for d in ev.deps:  # the latest-finishing dependency binds
            if pred is None or res.end[d] > ready:
                ready, pred = res.end[d], d

        if isinstance(ev, ComputeEvent):
            key = (ev.gpu, COMPUTE)
            start = ready
            if free.get(key, 0.0) > start:
                start, pred = free[key], last[key]
            dur = gpu.kernel_time_us(ev)
            res.log.add(
                Interval(
                    f"gpu{ev.gpu}.compute",
                    start,
                    start + dur,
                    ev.kind,
                    COMPUTE,
                    ev.id,
                    ev.scope,
                    args={"limbs": ev.limbs, "bound": gpu.bound(ev)},
                )
            )
            free[key], last[key] = start + dur, ev.id
        elif isinstance(ev, SwitchOpEvent):
            timing = time_switch_op(ev, net, net.switch_compute)
            res.switch_timings[ev.id] = timing
            start = ready
            if config.serialize_collectives:
                for g in ev.group:
                    key = (g, COMM)
                    if free.get(key, 0.0) > start:
                        start, pred = free[key], last[key]
            dur = timing.time_us * ev.count
            lane, at, blocker = _pick_lane(lanes, start, dur)
            if at > start:
                start, pred = at, blocker
            n = len(ev.group)
            for r, g in enumerate(ev.group):
                res.log.add(
                    Interval(
                        f"gpu{g}.{COMM}",
                        start,
                        start + dur,
                        ev.kind,
                        COMM,
                        ev.id,
                        ev.scope,
                        bytes=(ev.up_limbs[r] + ev.down_limbs[r])
                        * ev.limb_bytes
                        * ev.count,
                        real_bytes=(ev.up_limbs[r] + ev.down_limbs[r])
                        * ev.limb_bytes
                        * ev.count,
                        args={"switch_lane": lane, "macs": ev.macs},
                    )
                )
                key = (g, COMM)
                free[key], last[key] = max(free.get(key, 0.0), start + dur), ev.id
            res.log.add(
                Interval(
                    f"switch.lane{lane}",
                    start,
                    start + dur,
                    ev.kind,
                    SWITCH_COMPUTE,
                    ev.id,
                    ev.scope,
                    args={"macs": ev.macs * ev.count, "gpus": n},
                )
            )
            insort(lanes[lane], (start, start + dur, ev.id))
        elif isinstance(ev, HostCopyEvent):
            key = (ev.gpu, HOST)
            start = ready
            if free.get(key, 0.0) > start:
                start, pred = free[key], last[key]
            dur = gpu.host_copy_us(ev.nbytes, host_gpus) * ev.count
            res.log.add(
                Interval(
                    f"gpu{ev.gpu}.{HOST}",
                    start,
                    start + dur,
                    ev.kind,
                    HOST,
                    ev.id,
                    ev.scope,
                    bytes=ev.nbytes * ev.count,
                    real_bytes=ev.nbytes * ev.count,
                )
            )
            free[key], last[key] = start + dur, ev.id
        else:
            timing = time_collective(ev, net, cp)
            res.timings[ev.id] = timing
            if config.zero_copy:
                stage = _fixup_us(ev, timing, net, gpu)
            elif config.staging_copies:
                stage = _staging_us(ev, gpu)
            else:
                stage = 0.0
            res.staging_us[ev.id] = stage
            start = ready
            if config.serialize_collectives:
                for g in ev.group:
                    key = (g, COMM)
                    if free.get(key, 0.0) > start:
                        start, pred = free[key], last[key]
            base = timing.time_us
            if config.comm_time_us is not None and ev.id in config.comm_time_us:
                base = config.comm_time_us[ev.id]
            dur = (base + stage) * ev.count
            queued = None
            if config.link_queues and timing.bandwidth_us > 0 and timing.max_link_bytes:
                queued = _queue_chunks(
                    links_busy, ev, timing, start, stage, config, net
                )
                dur = queued[1] - start
            for r, g in enumerate(ev.group):
                res.log.add(
                    Interval(
                        f"gpu{g}.comm",
                        start,
                        start + dur,
                        ev.collective.value,
                        COMM,
                        ev.id,
                        ev.scope,
                        bytes=timing.volume.send[r] * ev.count,
                        real_bytes=timing.volume.send_real[r] * ev.count,
                        args={
                            "algorithm": timing.algorithm,
                            "origin": timing.origin,
                            "latency_us": timing.latency_us,
                            "bandwidth_us": timing.bandwidth_us,
                            "chunk_limbs": ev.chunk_limbs,
                        },
                    )
                )
                key = (g, COMM)
                free[key], last[key] = max(free.get(key, 0.0), start + dur), ev.id
            if queued is None:
                _log_links(res, ev, timing, start + stage / 2)
            else:
                _log_queued(
                    res, ev, timing, queued[0], queued[1] - stage * ev.count / 2
                )
        res.start[ev.id], res.end[ev.id] = start, start + dur
        res.pred[ev.id] = pred
    return res


def _link_free_at(busy: List[list], t: float, dur: float) -> float:
    """Earliest start >= t of a free window of length dur in a sorted busy list."""
    i = max(0, bisect_right(busy, [t, float("inf")]) - 1)
    for s, e in busy[i:]:
        if e <= t:
            continue
        if s >= t + dur:
            break
        t = e
    return t


def _reserve(busy: List[list], s: float, e: float):
    i = bisect_right(busy, [s, float("inf")])
    if i and busy[i - 1][1] >= s - 1e-9:  # merge with the interval just before
        busy[i - 1][1] = max(busy[i - 1][1], e)
        return
    busy.insert(i, [s, e])


def _queue_chunks(links_busy, ev, timing, start, stage, config, net):
    """L1.5: place the collective's chunks on its links; returns (first chunk start,
    end of the event including the trailing staging)."""
    names = [n for n, (b, _) in timing.links(net.fabric).items() if b > 0]
    total_bytes = timing.max_link_bytes * ev.count
    k = max(1, min(config.max_chunks, -(-int(total_bytes) // config.chunk_bytes)))
    chunk_us = timing.bandwidth_us * ev.count / k
    t = start + (timing.latency_us + stage / 2) * ev.count
    first = None
    for _ in range(k):
        while True:  # a common window on every link
            moved = False
            for n in names:
                tn = _link_free_at(links_busy.setdefault(n, []), t, chunk_us)
                if tn > t + 1e-12:
                    t, moved = tn, True
            if not moved:
                break
        for n in names:
            _reserve(links_busy[n], t, t + chunk_us)
        first = t if first is None else first
        t += chunk_us
    return first, t + stage * ev.count / 2


def _log_queued(res, ev, t, begin, end):
    """L1.5 link intervals: one per link from the first to the last chunk."""
    for name, (nbytes, real) in t.links(res.net.fabric).items():
        if nbytes <= 0:
            continue
        res.log.add(
            Interval(
                f"{LINK}:{name}",
                begin,
                end,
                ev.collective.value,
                LINK,
                ev.id,
                ev.scope,
                bytes=nbytes * ev.count,
                real_bytes=real * ev.count,
                args={"algorithm": t.algorithm, "origin": t.origin, "queued": True},
            )
        )


def _log_links(res: ScheduleResult, ev: CommEvent, t: CollectiveTiming, t0: float):
    """Busy intervals per link: after the latency part, for bytes / link bandwidth."""
    if not t.max_link_bytes or not t.bandwidth_us:
        return
    link_bw = t.max_link_bytes / t.bandwidth_us  # bytes per us on the busiest link
    begin = t0 + t.latency_us
    for name, (nbytes, real) in t.links(res.net.fabric).items():
        if nbytes <= 0:
            continue
        res.log.add(
            Interval(
                f"{LINK}:{name}",
                begin,
                begin + nbytes / link_bw * ev.count,
                ev.collective.value,
                LINK,
                ev.id,
                ev.scope,
                bytes=nbytes * ev.count,
                real_bytes=real * ev.count,
                args={"algorithm": t.algorithm, "origin": t.origin},
            )
        )
