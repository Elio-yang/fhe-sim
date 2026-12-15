"""L1 analytic timing of one collective on a switch fabric (PLAN Sections 4.5, 5.3).

time = latency part + (bytes on the busiest link) / (effective link bandwidth)

Two latency/bandwidth models, chosen by ``NetConfig.latency_model``:

- "nccl" (default): NCCL 2.32's own tuning model, so defaults trace back to a real
  library (src/tuning/ring.cc, nvls.cc, cost_model.cc, model.h).
  - ring: lat = baseLat + steps * hwLat (times the Blackwell ring plateau factor),
    bandwidth = busBW (* protocol factor); this equals NCCL's lat + S / algBW with
    algBW = busBW * P / steps, since the ring's busiest link carries S * steps / P.
  - switch algorithms use NCCL's NVLS model: lat = 25 us; AllGather / ReduceScatter
    bandwidth busBW * eff * (nCh - 1) / nCh * (P - 1) / P against S; AllReduce
    2 * busBW * eff * (nCh - 1) / nCh, times P / (2 (P - 1)). The NVLS bandwidth is
    turned into an effective per-link bandwidth, so F4 (fewer bytes on the links)
    shortens the bandwidth part proportionally (our assumption).
  - direct is not an NCCL algorithm: ring constants with 1 step (2 for AllReduce)
    (our assumption).
- "alpha_beta": our idealized fabric. Each step costs 2 hops + one switch traversal;
  lat = collective_sync_us + steps * (2 * hop_latency_us + switch_latency_ns / 1000);
  bandwidth = link bandwidth * link_efficiency.

Confidential computing (security.SecurityConfig) scales link bandwidth by cc_bw_factor,
adds crypto_latency_us per step, and removes the switch features unless a what-if
knob keeps them.
"""

from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent
from simfhe.netsim.collectives import SUPPORTED, Algorithm, Volume, volume
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.security import SecurityConfig
from simfhe.netsim.switch_compute import SwitchCompute
from simfhe.netsim.topo_time import topo_time
from simfhe.netsim.topology import Fabric

NCCL = "nccl"
ALPHA_BETA = "alpha_beta"
LATENCY_MODELS = (NCCL, ALPHA_BETA)

PROTOCOLS = ("ll", "ll128", "simple")

# NCCL 2.32 src/tuning/cost_model.cc:148-170 (ncclTunerConstantsDefaults), in us.
NCCL_BASE_LAT = {"ring": {"ll": 6.6, "ll128": 14.0, "simple": 8.4}}
NCCL_HW_LAT_NVLINK = {
    "ring": {"ll": 0.6, "ll128": 1.9, "simple": 3.4},
    "nvls": {"simple": 25.0},
}
# src/tuning/ring.cc: LL halves the bus bandwidth (clamped to llMaxBw), LL128 * 0.92.
NCCL_RING_PROTO_FACTOR = {"ll": 0.5, "ll128": 0.92, "simple": 1.0}
# src/tuning/cost_model.cc llMaxBws, single node: Hopper 141.0, Blackwell 2 * 141.2.
NCCL_LL_MAX_BW = {True: 2 * 141.2, False: 141.0}  # keyed by Fabric.blackwell_nvlink


@dataclass(frozen=True)
class SwitchFeatures:
    """The computable switch (PLAN 4.7). All off by default.

    F1: multicast (AllGather in one step). F2: integer-add reduction
    (ReduceScatter / AllReduce in the switch; needs P * q < 2^32, else the call falls
    back). F3: mod-aware reduction (no overflow limit). F4: padding elimination
    (only real limbs cross the links, for the switch algorithms).

    policy "force" (default): an enabled feature always uses the switch algorithm.
    policy "available": an enabled feature only adds the switch algorithm as a
    candidate next to the default ones, and the lowest predicted time wins, so turning
    a feature on never makes a collective slower.
    """

    F1: bool = False
    F2: bool = False
    F3: bool = False
    F4: bool = False
    # F5: in-switch basis conversion (Milestone G1). A structural choice: the
    # broadcast key switch is lowered differently (run.build sets
    # CeriumParams.switch_bconv), so the policy does not apply to it.
    F5: bool = False
    # G2 what-ifs, structural like F5 (lowered differently; run.build sets the
    # CeriumParams flags):
    # F6: rescale assist: the switch reduces the dropped limb(s) per destination
    #     (the BConv of a DoubleRescale) and sends each GPU its converted limbs;
    # F7: stateful accumulators: the switch sums the aggregation key switch's
    #     (L + K)-limb partials before ModDown, so each GPU ModDowns only its own
    #     limbs (no replicated ModDown, no ReduceScatter); F7_stream streams every
    #     giant step's partial as it is produced (overlap, more bytes).
    F6: bool = False
    F7: bool = False
    F7_stream: bool = False
    policy: str = "force"

    def __post_init__(self):
        if self.policy not in ("force", "available"):
            raise ValueError("switch policy must be 'force' or 'available'")


@dataclass(frozen=True)
class NetConfig:
    """Network knobs of one run (PLAN 5.4 and 7.5)."""

    fabric: Fabric = field(default_factory=Fabric)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    switch: SwitchFeatures = field(default_factory=SwitchFeatures)
    switch_compute: SwitchCompute = field(default_factory=SwitchCompute)
    latency_model: str = NCCL
    protocol: str = "simple"
    # Algorithm used when no switch feature applies (or one falls back): ring,
    # direct, switch_multicast / switch_reduce, or nccl_like (fastest of ring and
    # NVLS, as NCCL's tuner picks).
    allgather: str = "ring"
    reducescatter: str = "ring"
    allreduce: str = "ring"
    # NCCL details: ring channels for the plateau rule, NVLS channels for its
    # (nCh - 1) / nCh bandwidth factor, and NVLS CTAs (None: one per channel; NCCL
    # launches 24 on Blackwell). Our guesses for 8 x B200; knobs.
    nccl_channels: int = 16
    nvls_channels: int = 16
    nvls_ctas: Optional[int] = None
    # alpha_beta model only (our assumptions).
    collective_sync_us: float = 2.0
    link_efficiency: float = 1.0
    # Sensitivity knobs, both models: the latency part is multiplied by
    # latency_scale, and collective_overhead_us is added to every call.
    latency_scale: float = 1.0
    collective_overhead_us: float = 0.0
    # Sensitivity study only: also price LL and LL128 rings alongside Simple.
    # No channel tuning, protocol eligibility filtering or runtime profiling.
    compare_ring_protocols: bool = False
    # Hold data movement fixed while testing switch call overhead.
    nvls_startup_us: float = NCCL_HW_LAT_NVLINK["nvls"]["simple"]
    # Multiply the transfer component after protocol caps, before selection.
    transfer_scale: float = 1.0
    budget: Optional[SwitchBudget] = None

    def __post_init__(self):
        if self.budget and (not self.fabric.legacy_switch or self.switch.F3):
            raise ValueError(
                "switch budgets require a single switch with plain integer addition"
            )
        for coll in ("allgather", "reducescatter", "allreduce"):
            alg = getattr(self, coll)
            if alg in (NCCL_LIKE, BEST):
                continue
            if alg not in {a.value for a in Algorithm}:
                raise ValueError(f"unknown {coll} algorithm {alg!r}")
            if Collective(coll) not in SUPPORTED[Algorithm(alg)]:
                raise ValueError(f"{alg} does not implement {coll}")
        if self.latency_model not in LATENCY_MODELS:
            raise ValueError(f"latency_model must be one of {LATENCY_MODELS}")
        if self.protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if self.nvls_startup_us < 0:
            raise ValueError("negative NVLS startup")
        if self.transfer_scale < 0 or self.nccl_channels <= 0:
            raise ValueError(
                "need a nonnegative transfer scale and positive channel count"
            )
        if self.compare_ring_protocols and (
            self.protocol != "simple"
            or self.latency_model != NCCL
            or not self.fabric.legacy_switch
        ):
            raise ValueError(
                "protocol comparison requires NCCL Simple on a single switch"
            )

    def to_dict(self):
        return asdict(self)


@dataclass
class CollectiveTiming:
    """Timing and traffic of one collective call (one row of collectives.csv)."""

    event_id: int
    collective: str
    origin: str
    algorithm: str
    protocol: str
    P: int
    steps: int
    chunk_limbs: int
    buffer_bytes: int  # S, as in nccl-tests
    wire_bytes: int  # bytes the GPUs sent
    real_bytes: int  # of which not padding
    max_link_bytes: int
    latency_us: float
    bandwidth_us: float
    encrypted: bool
    eliminate_padding: bool
    volume: Volume
    group: Tuple[int, ...]
    notes: List[str] = field(default_factory=list)

    @property
    def time_us(self) -> float:
        return self.latency_us + self.bandwidth_us

    @property
    def bound(self) -> str:
        """ "latency" or "bandwidth": which part dominates."""
        return "latency" if self.latency_us >= self.bandwidth_us else "bandwidth"

    @property
    def algbw_GBps(self) -> float:
        """S / time, as nccl-tests reports it."""
        return self.buffer_bytes / (1e3 * self.time_us) if self.time_us else 0.0

    @property
    def busbw_GBps(self) -> float:
        """algBW times NCCL's bus factor: 2 (P - 1) / P for AllReduce, else (P - 1) / P."""
        P = self.P
        factor = 2 * (P - 1) / P if self.collective == "allreduce" else (P - 1) / P
        return self.algbw_GBps * factor

    def links(self, fabric: Fabric) -> Dict[str, Tuple[int, int]]:
        """Bytes per link and direction: {link name: (bytes, real bytes)}."""
        out = {}
        v = self.volume
        for r, g in enumerate(self.group):
            out[fabric.uplink(g)] = (v.send[r], v.send_real[r])
            out[fabric.downlink(g)] = (v.recv[r], v.recv_real[r])
        return out

    def to_row(self) -> dict:
        return {
            "id": self.event_id,
            "collective": self.collective,
            "origin": self.origin,
            "algorithm": self.algorithm,
            "protocol": self.protocol,
            "P": self.P,
            "steps": self.steps,
            "chunk_limbs": self.chunk_limbs,
            "buffer_bytes": self.buffer_bytes,
            "wire_bytes": self.wire_bytes,
            "real_bytes": self.real_bytes,
            "padding_bytes": self.wire_bytes - self.real_bytes,
            "max_link_bytes": self.max_link_bytes,
            "latency_us": self.latency_us,
            "bandwidth_us": self.bandwidth_us,
            "time_us": self.time_us,
            "bound": self.bound,
            "algbw_GBps": self.algbw_GBps,
            "busbw_GBps": self.busbw_GBps,
            "encrypted": self.encrypted,
            "eliminate_padding": self.eliminate_padding,
            "notes": "; ".join(self.notes),
        }


NCCL_LIKE = "nccl_like"
BEST = "best"  # B1: lowest predicted time over every algorithm the fabric allows
SWITCH_ALGS = (Algorithm.SWITCH_MULTICAST, Algorithm.SWITCH_REDUCE)
TOPO_ALGS = (Algorithm.HALVING_DOUBLING, Algorithm.TREE, Algorithm.HIERARCHICAL)


def _switch_ok(fabric: Fabric, P: int) -> bool:
    """NVLS-like switch algorithms need a group inside one switch dimension."""
    if not fabric.nvls:
        return False
    dims = fabric.group_dims(P)
    return len(dims) <= 1 and (not dims or dims[0].kind == "switch")


def _best_candidates(coll: Collective, P: int, fabric: Fabric, fits: bool, model=NCCL):
    # Direct (one shot) is not an NCCL algorithm: priced at baseLat + 1 hwLat it is
    # not NCCL's cost, so "best" offers it only under the alpha_beta model.
    cands = [Algorithm.RING] if model == NCCL else [Algorithm.RING, Algorithm.DIRECT]
    if P & (P - 1) == 0:
        cands.append(Algorithm.HALVING_DOUBLING)
    if coll == Collective.ALLREDUCE:
        cands.append(Algorithm.TREE)
    if len(fabric.group_dims(P)) > 1:
        cands.append(Algorithm.HIERARCHICAL)
    if _switch_ok(fabric, P) and (coll == Collective.ALLGATHER or fits):
        cands.append(
            Algorithm.SWITCH_MULTICAST
            if coll == Collective.ALLGATHER
            else Algorithm.SWITCH_REDUCE
        )
    return cands


def candidate_algorithms(event: CommEvent, net: NetConfig, cp: CeriumParams = None):
    """(candidate algorithms, notes) for ``event``; time_collective picks the fastest.

    - Switch features force the switch algorithm: F1 for AllGather, F2/F3 for
      ReduceScatter and AllReduce (F2 only while P * q < 2^32).
    - "nccl_like" (per collective type) offers ring and, when the fabric has NVLS and
      the reduction cannot overflow, the NVLS (switch) algorithm: the lowest predicted
      time wins, as in NCCL's tuner (src/tuning/tuning.cc).
    - Under CC, switch algorithms are dropped unless nvls_in_cc or fhe_flows_exempt.
    """
    cp = cp or CeriumParams()
    coll, P, notes = event.collective, event.P, []
    feat = net.switch
    default = {
        Collective.ALLGATHER: net.allgather,
        Collective.REDUCESCATTER: net.reducescatter,
        Collective.ALLREDUCE: net.allreduce,
    }[coll]
    switch_alg = (
        Algorithm.SWITCH_MULTICAST
        if coll == Collective.ALLGATHER
        else Algorithm.SWITCH_REDUCE
    )
    fits = coll == Collective.ALLGATHER or cp.int_add_fits(P)

    def fallback():
        if default == NCCL_LIKE:
            cands = [Algorithm.RING]
            if net.fabric.nvls and fits and _switch_ok(net.fabric, P):
                cands.append(switch_alg)
            return cands
        if default == BEST:
            return _best_candidates(coll, P, net.fabric, fits, net.latency_model)
        return [Algorithm(default)]

    wanted = feat.F1 if coll == Collective.ALLGATHER else (feat.F2 or feat.F3)
    if wanted and (coll == Collective.ALLGATHER or feat.F3 or fits):
        if feat.policy == "force":
            cands = [switch_alg]
        else:
            cands = fallback()
            cands += [switch_alg] if switch_alg not in cands else []
    elif wanted:
        notes.append(
            f"F2 integer add would overflow (P={P}, P*q >= 2^32): fell back to "
            f"{default}"
        )
        cands = [a for a in fallback() if a not in SWITCH_ALGS] or [Algorithm.RING]
    else:
        cands = fallback()
    if not net.security.switch_features_available():
        kept = [a for a in cands if a not in SWITCH_ALGS]
        if len(kept) < len(cands):
            notes.append(
                "switch features unavailable under CC: fell back to "
                + "/".join(a.value for a in kept or [Algorithm.RING])
            )
        cands = kept or [Algorithm.RING]
    return cands, notes


def select_algorithm(event: CommEvent, net: NetConfig, cp: CeriumParams = None):
    """(algorithm, eliminate_padding, notes) actually used for ``event``."""
    t = time_collective(event, net, cp)
    return Algorithm(t.algorithm), t.eliminate_padding, t.notes


def _ring_plateau(net: NetConfig, coll: Collective, P: int, S: int, steps: int):
    """NCCL's Blackwell single-NVLink-domain ring/Simple latency factor (ring.cc)."""
    if not (net.fabric.blackwell_nvlink and net.protocol == "simple"):
        return 1.0
    per_rank_channel = S / (net.nccl_channels * P)
    if per_rank_channel < 64:
        return 1.0
    max_delta, delta = 0.4, 0.1  # plateauFactor 1.4 for compCap >= 80
    step_scale = 1.0 - (delta / max_delta) ** max(0, steps - 1)
    eff = max_delta
    if per_rank_channel > 256 * 1024:
        eff -= delta * min(1.0, (per_rank_channel - 256 * 1024) / (256.0 * 1024))
    return 1.0 + step_scale * eff


def _nccl_model(alg, coll, P, S, steps, plain: Volume, net: NetConfig, notes):
    """(latency_us, effective link bandwidth GB/s) under NCCL's tuning model."""
    fab, proto = net.fabric, net.protocol
    bus = fab.bus_bw_GBps
    if alg in (Algorithm.SWITCH_MULTICAST, Algorithm.SWITCH_REDUCE):
        if proto != "simple":
            notes.append("NVLS runs the Simple protocol only")
        lat = net.nvls_startup_us
        ch = (net.nvls_channels - 1) / net.nvls_channels
        if coll == Collective.ALLREDUCE:
            nvls_bw = 2 * bus * fab.nvls_efficiency * ch * P / (2 * (P - 1))
        else:
            nvls_bw = bus * fab.nvls_efficiency * ch * (P - 1) / P
            # nvls.cc:56-62,114: on Blackwell, AllGather / ReduceScatter bandwidth
            # follows the NVLS CTAs when there are fewer CTAs than channels, and a
            # CTA-limited ReduceScatter costs 5 us more.
            ctas = net.nvls_ctas
            if fab.blackwell_nvlink and ctas is not None and ctas < net.nvls_channels:
                nvls_bw *= ctas / net.nvls_channels
                if coll == Collective.REDUCESCATTER:
                    lat += 5.0
        t_bw = S / (1e3 * nvls_bw)  # NCCL's bandwidth time for the padded call
        max_link = max(max(plain.send), max(plain.recv))
        return lat, max_link / (1e3 * t_bw)
    base = NCCL_BASE_LAT["ring"][proto]
    hw = NCCL_HW_LAT_NVLINK["ring"][proto]
    lat = base + steps * hw
    if alg == Algorithm.RING:
        lat *= _ring_plateau(net, coll, P, S, steps)
    link_bw = bus * NCCL_RING_PROTO_FACTOR[proto]
    if proto == "ll":
        link_bw = min(link_bw, NCCL_LL_MAX_BW[fab.blackwell_nvlink])
    if proto == "ll128" and alg == Algorithm.RING:
        # NCCL src/tuning/cost_model.cc, perChMaxRingLL128Bws, one node.
        per_channel = (
            40.0
            if fab.blackwell_nvlink
            else (36.7 if fab.name.startswith("h100") else 20.0)
        )
        link_bw = min(link_bw, net.nccl_channels * per_channel)
    return lat, link_bw


def switch_step(net: NetConfig, P: int):
    """(latency_us, link GB/s) of one switch step (GPU -> switch or switch -> GPU),
    as switch_multicast / switch_reduce use under the chosen latency model: NVLS
    latency and NVLS link efficiency (nccl), or one alpha-beta step. CC and the
    sensitivity knobs apply as for collectives."""
    fab = net.fabric
    if net.latency_model == NCCL:
        lat = net.nvls_startup_us
        bw = fab.bus_bw_GBps * fab.nvls_efficiency
    else:
        lat, bw = _alpha_beta_model(1, net)
    lat = lat * net.latency_scale + net.collective_overhead_us
    if net.security.link_encrypted() and P > 1:
        bw *= net.security.cc_bw_factor
        lat += net.security.crypto_latency_us
    return lat, bw


def _alpha_beta_model(steps, net: NetConfig):
    fab = net.fabric
    step = 2 * fab.hop_latency_us + fab.switch_latency_ns / 1000.0
    return net.collective_sync_us + steps * step, fab.bus_bw_GBps * net.link_efficiency


def time_collective(
    event: CommEvent, net: Optional[NetConfig] = None, cp: CeriumParams = None
) -> CollectiveTiming:
    """L1 timing of one collective call (see the module docstring).

    With several candidate algorithms ("nccl_like") the fastest one is used, and a
    note records every candidate's predicted time.
    """
    net = net or NetConfig()
    cands, notes = candidate_algorithms(event, net, cp)
    timings = [_time_with(event, a, net, list(notes)) for a in cands]
    if net.compare_ring_protocols and Algorithm.RING in cands:
        for proto in ("ll", "ll128"):
            timings.append(
                _time_with(
                    event,
                    Algorithm.RING,
                    replace(net, protocol=proto, compare_ring_protocols=False),
                    list(notes),
                )
            )
    best = min(timings, key=lambda t: t.time_us)
    if len(timings) > 1:
        default = {
            Collective.ALLGATHER: net.allgather,
            Collective.REDUCESCATTER: net.reducescatter,
            Collective.ALLREDUCE: net.allreduce,
        }[event.collective]
        who = "nccl_like" if default == NCCL_LIKE else "switch policy available"
        best.notes.append(
            f"{who} chose "
            + best.algorithm
            + " ("
            + ", ".join(
                f"{t.algorithm}/{t.protocol} {t.time_us:.1f} us"
                if net.compare_ring_protocols
                else f"{t.algorithm} {t.time_us:.1f} us"
                for t in timings
            )
            + ")"
        )
    return best


def _time_with(event: CommEvent, alg: Algorithm, net: NetConfig, notes):
    f4 = bool(net.switch.F4 and alg in SWITCH_ALGS) or event.one_way
    vol = volume(event, alg, eliminate_padding=f4)
    P, S, coll = event.P, event.buffer_bytes, event.collective
    steps = vol.steps
    max_link = max(max(vol.send), max(vol.recv)) if P > 1 else 0
    encrypted = net.security.link_encrypted() and P > 1

    if P == 1:
        lat, bw_us = 0.0, 0.0
    elif alg in SWITCH_ALGS and net.budget:
        lat = net.budget.call_us * net.latency_scale + net.collective_overhead_us
        line = net.fabric.bus_bw_GBps
        if encrypted:
            line *= net.security.cc_bw_factor
            lat += net.security.crypto_latency_us
        bw_us, limit = net.budget.service(coll, P, line, max(vol.send), max(vol.recv))
        notes.append("switch service limited by " + limit)
    elif alg in TOPO_ALGS or (not net.fabric.legacy_switch and alg not in SWITCH_ALGS):
        # B1: per-message model on the fabric's dimensions (topo_time).
        padded = volume(event, alg)
        ratio = max(vol.send) / max(padded.send) if max(padded.send) else 1.0
        lat, bw_us, steps = topo_time(
            alg.value, coll, P, S * ratio, net.fabric, net.latency_model, net
        )
        if (
            alg == Algorithm.RING
            and net.latency_model == NCCL
            and net.fabric.hw_lat_kind == "nvlink"
            and len(net.fabric.group_dims(P)) <= 1
        ):
            # NCCL's Blackwell single-NVLink-domain ring factor, as on the switch
            lat *= _ring_plateau(net, coll, P, S, steps)
        lat = lat * net.latency_scale + net.collective_overhead_us
        if encrypted:
            bw_us /= net.security.cc_bw_factor
            lat += steps * net.security.crypto_latency_us
    else:
        if net.latency_model == NCCL:
            plain = volume(event, alg) if f4 else vol
            lat, link_bw = _nccl_model(alg, coll, P, S, steps, plain, net, notes)
        else:
            lat, link_bw = _alpha_beta_model(steps, net)
        lat = lat * net.latency_scale + net.collective_overhead_us
        if encrypted:
            link_bw *= net.security.cc_bw_factor
            lat += steps * net.security.crypto_latency_us
        bw_us = max_link / (1e3 * link_bw)

    return CollectiveTiming(
        event_id=event.id,
        collective=coll.value,
        origin=event.origin.value,
        algorithm=alg.value,
        protocol="simple" if alg in SWITCH_ALGS else net.protocol,
        P=P,
        steps=steps,
        chunk_limbs=event.chunk_limbs,
        buffer_bytes=S,
        wire_bytes=vol.wire_bytes,
        real_bytes=sum(vol.send_real),
        max_link_bytes=max_link,
        latency_us=lat,
        bandwidth_us=bw_us * net.transfer_scale,
        encrypted=encrypted,
        eliminate_padding=f4,
        volume=vol,
        group=event.group,
        notes=notes,
    )
