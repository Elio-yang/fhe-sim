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

Every event also records its binding predecessor (the dependency or stream
predecessor that set its start), from which the critical path is read.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, HostCopyEvent
from simfhe.multigpu.gpu_model import GpuModel
from simfhe.netsim.analytic import CollectiveTiming, NetConfig, time_collective
from simfhe.obs.log import COMM, COMPUTE, HOST, LINK, Interval, IntervalLog


@dataclass(frozen=True)
class ScheduleConfig:
    serialize_collectives: bool = True
    staging_copies: bool = False
    zero_copy: bool = False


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
    warnings: List[str] = field(default_factory=list)

    @property
    def makespan(self) -> float:
        return max(self.end.values(), default=0.0)

    @property
    def gpus(self) -> List[int]:
        out = set()
        for e in self.trace.events:
            out |= set(e.group) if isinstance(e, CommEvent) else {e.gpu}
        return sorted(out)

    def event(self, eid: int):
        return self._by_id[eid]

    def __post_init__(self):
        self._by_id = {e.id: e for e in self.trace.events}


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
    host_gpus = len({e.gpu for e in trace.events if isinstance(e, HostCopyEvent)})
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
            dur = (timing.time_us + stage) * ev.count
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
            _log_links(res, ev, timing, start + stage / 2)
        res.start[ev.id], res.end[ev.id] = start, start + dur
        res.pred[ev.id] = pred
    return res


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
