"""A P4-programmable switch (research prototype, first order; branch p4-switch).

What if the switch were a P4 RMT / PISA pipeline (Tofino-like) instead of an NVLink
switch with NVLS? Every assumption is a field of ``P4Switch`` (config: system.p4):

A1 Data plane: a P4 pipeline on the switch ports at the fabric's line rate.
   ``where``: "scaleup" (the NVSwitch dimension, a what-if), "scaleout" (a P4 ToR on
   the inter-server NIC dimension of a multi-server fabric such as b200x16, as
   deployed today), or "both".
A2 ALUs: 32-bit stateful ALUs (add, compare, conditional subtract), no multiplier.
   F1 (multicast), F2 (integer add) and F4 (padding elimination: zero slots are not
   sent) are native. F3 (sum mod q_j) needs a second pass (recirculation,
   ``modadd_passes`` = 2), halving aggregation throughput. F7 (accumulating the
   aggregation key switch's partials) is adds only, so it runs in the pipeline.
   F5 / F6 need modular multiplies: unavailable on pure RMT (run.build turns them
   off with a warning). "P4 + extern" (``mac_rate_per_s`` set): modular MAC units
   next to the pipeline (FPGA / Trio / SmartNIC-like) at that rate, as the
   SwitchCompute engine of F5.
A3 Transport: a SwitchML-style host protocol (slots, sequence numbers, lossless
   fabric, no retransmissions modeled). One in-network call costs
   ``call_latency_us`` (switch traversal under 1 us plus host launch and sync),
   replacing NVLS's 25 us for switch_multicast / switch_reduce and the switch ops
   (F5-F7).
A4 Packets: aggregation packets carry ``payload_bytes`` (64 x 32-bit values = 256 B)
   behind ``header_bytes`` (64 B); multicast replicates full ``mtu_bytes`` packets at
   line rate. ``agg_rate_fraction`` scales the reduction / accumulation throughput
   per port relative to line rate; it stands in for the pipeline's packet rate and
   recirculation limits (a Tofino-class pipe at NVLink port speed would be a few
   percent).
A5 Register memory: ``reg_bytes`` of aggregation slots. A worker can have at most
   reg_bytes in flight per slot loop (two link latencies plus the switch traversal,
   about 1.3 us on NVLink) plus ``skew_us`` of arrival skew, so the aggregation
   bandwidth per port is at most reg_bytes / (loop + skew).
A6 Trust: honest-but-curious switch, as for F1-F7. Under confidential computing the
   switch features are off unless FHE flows are exempt (unchanged rule).

Timing (L1, analytic._time_with and topo_time):
- switch algorithms on a P4 dimension: latency = call_latency_us (no NVLS constant
  or plateau, under either latency model); bandwidth = line rate x payload /
  (payload + header) x agg_rate_fraction / passes, capped by the register window,
  for reductions; line rate x mtu / (mtu + header) for multicast;
- switch ops (F5-F7): one call (call_latency_us), up and down at the aggregation
  bandwidth; F7's adds cost no extra time in the pipeline; F5 / F6 MACs run at
  mac_rate_per_s (extern only);
- scale-out: the inter-server stage of a hierarchical collective becomes one
  SHARP-like P4 call at the ToR: latency call_latency_us + the NIC hop latency,
  bandwidth the NIC rate x the same packet efficiency (it replaces the inter-server
  ring).
"""

from dataclasses import dataclass
from typing import Optional

WHERE = ("scaleup", "scaleout", "both")


@dataclass(frozen=True)
class P4Switch:
    enabled: bool = False
    where: str = "scaleup"
    call_latency_us: float = 3.0
    payload_bytes: int = 256
    header_bytes: int = 64
    mtu_bytes: int = 4096
    agg_rate_fraction: float = 1.0
    modadd_passes: int = 2
    reg_bytes: float = 16 * 2**20
    skew_us: float = 0.0
    # the slot loop: 2 link latencies + traversal (b200x8: 2 x 0.5 + 0.3 us, as the
    # L2 packet model)
    slot_loop_us: float = 1.3
    mac_rate_per_s: Optional[float] = None  # None: pure RMT (no modular multiplies)

    def __post_init__(self):
        for k in ("call_latency_us", "agg_rate_fraction", "reg_bytes", "skew_us"):
            object.__setattr__(self, k, float(getattr(self, k)))  # YAML "3e7" is a str
        if self.mac_rate_per_s is not None:
            object.__setattr__(self, "mac_rate_per_s", float(self.mac_rate_per_s))
        if self.where not in WHERE:
            raise ValueError(f"p4.where must be one of {WHERE}")
        if not 0 < self.agg_rate_fraction <= 1:
            raise ValueError("p4.agg_rate_fraction must be in (0, 1]")
        if self.modadd_passes < 1 or self.payload_bytes <= 0:
            raise ValueError("p4.modadd_passes and payload_bytes must be positive")

    @property
    def scaleup(self) -> bool:
        return self.enabled and self.where in ("scaleup", "both")

    @property
    def scaleout(self) -> bool:
        return self.enabled and self.where in ("scaleout", "both")

    @property
    def extern(self) -> bool:
        """Modular MAC units next to the pipeline (F5 / F6 possible)."""
        return self.mac_rate_per_s is not None

    def window_GBps(self) -> float:
        """Register-window cap on the aggregation bandwidth per port (A5)."""
        return self.reg_bytes / (1e3 * (self.slot_loop_us + self.skew_us))

    def agg_GBps(self, line_GBps: float, mod: bool = False) -> float:
        """Reduction / accumulation bandwidth per port (A4, A5; ``mod``: F3)."""
        eff = self.payload_bytes / (self.payload_bytes + self.header_bytes)
        bw = line_GBps * eff * self.agg_rate_fraction
        if mod:
            bw /= self.modadd_passes
        return min(bw, self.window_GBps())

    def span(self, dims, reduce: bool):
        """(extra latency us, per-GPU bandwidth GB/s) of one P4 call on a group that
        spans several dimensions (servers): the ToR joins the call (an extra NIC
        hop per higher dimension), and dimension i carries a GPU's data spread over
        the NICs of the GPUs below it (the in-server switch aggregates or
        replicates first), so it supports bw_i x (GPUs below i). First order."""
        lat, bws, below = 0.0, [], 1
        for i, d in enumerate(dims):
            rate = (
                self.agg_GBps(d.bw_GBps) if reduce else self.multicast_GBps(d.bw_GBps)
            )
            bws.append(rate * below)
            if i >= 1:
                lat += d.latency_us
            below *= d.size
        return lat, min(bws)

    def multicast_GBps(self, line_GBps: float) -> float:
        """Multicast bandwidth per port: full MTU packets at line rate (A4)."""
        return line_GBps * self.mtu_bytes / (self.mtu_bytes + self.header_bytes)
