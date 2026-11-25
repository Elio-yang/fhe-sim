"""In-switch compute engine for F5, fast basis conversion in the switch (Milestone G1).

Under limb partitioning the switch is the only place where all RNS residues of a
coefficient meet. BConv (sum over i of [x_i qhat_i^-1]_{q_i} * (qhat_i mod p_j) mod p_j)
is a cross-limb, hence cross-GPU, multiply-accumulate with public constants, so a
switch can compute it on residues without any secret. Every in-switch operand is a
ciphertext residue or a public constant; the open issue is integrity, not
confidentiality.

One switch BConv (a SwitchOpEvent) is: UP (each GPU sends its input limbs), the MACs
in the switch, DOWN (each GPU receives its output limbs). That is the shape of an
in-switch ReduceScatter (switch_reduce), so it is ONE switch step (GPU -> switch ->
GPU), as switch_reduce and NVLS pay one latency in the simulator.
Timing (L1, ``time_switch_op``):
- one step latency as switch_multicast / switch_reduce under the chosen latency model
  (``analytic.switch_step``), times ``step_latency_scale``;
- up and down: bytes / link bandwidth on the busiest GPU's link;
- compute = op_latency_us + MACs / (mac_rate_per_s / lanes), one lane per BConv;
- streaming: step latency + op latency + max(up, MACs, down);
  store-and-forward: step latency + up + op latency + MACs + down.
SRAM: streaming holds in_limbs x block_coeffs words per BConv in flight,
store-and-forward in_limbs x N words; the peak over the run is reported (times the
lanes that can be busy at once), not enforced.

Knobs (system.switch_compute), all our assumptions:
- mac_rate_per_s: aggregate modular MACs per second. ``gpu_equivalents`` expresses a
  rate in calibrated B200s: one GPU-equivalent = the GPU's modular op rate / 2 MACs/s
  (a MAC is one multiply and one add in the GPU op counts);
- lanes (1): independent BConv engines; concurrent BConvs contend for them;
- op_latency_us (1.0): pipeline fill;
- streaming (true);
- block_coeffs (1024): streaming block size;
- sram_bytes (None): capacity, only reported against the requirement;
- step_latency_scale (1.0): scales the step latency of switch BConvs only (NVLS's
  25 us is NCCL software overhead; a dedicated engine would have its own).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SwitchCompute:
    mac_rate_per_s: float = 1.0e12
    lanes: int = 1
    op_latency_us: float = 1.0
    streaming: bool = True
    block_coeffs: int = 1024
    sram_bytes: Optional[float] = None
    step_latency_scale: float = 1.0

    def __post_init__(self):
        if self.mac_rate_per_s <= 0:
            raise ValueError("mac_rate_per_s must be positive")
        if self.lanes < 1:
            raise ValueError("lanes must be at least 1")

    def compute_us(self, macs: float) -> float:
        return self.op_latency_us + macs / (self.mac_rate_per_s / self.lanes) * 1e6

    def sram_needed(self, in_limbs: int, N: int, word_bytes: int) -> float:
        coeffs = self.block_coeffs if self.streaming else N
        return in_limbs * coeffs * word_bytes


def gpu_equivalent_rate(gpu) -> float:
    """MACs per second of one calibrated GPU doing BConv (mult + add per MAC)."""
    return gpu.mod_ops_per_s * gpu.ops_eff / 2


@dataclass
class SwitchOpTiming:
    """L1 timing of one switch BConv (all repeats: ``* count`` in the scheduler)."""

    latency_us: float  # step latency + op latency
    up_us: float
    compute_us: float  # MACs / lane rate (without op latency)
    down_us: float
    time_us: float
    up_bytes: float  # all GPUs
    down_bytes: float
    macs: float
    sram_bytes: float


def time_switch_op(ev, net, sc: SwitchCompute) -> SwitchOpTiming:
    """Time one SwitchOpEvent under ``net`` (latency model, fabric, CC)."""
    from simfhe.netsim.analytic import switch_step

    lat, bw = switch_step(net, len(ev.group))
    p4 = net.p4
    if not p4.scaleup:  # a P4 call has its own latency (p4.call_latency_us)
        lat *= sc.step_latency_scale
    up = [n * ev.limb_bytes for n in ev.up_limbs]
    down = [n * ev.limb_bytes for n in ev.down_limbs]
    t_up = max(up) / (1e3 * bw)
    t_down = max(down) / (1e3 * bw)
    if p4.scaleup and ev.kind == "accumulate" and not p4.extern:
        t_comp = 0.0  # F7's adds run in the P4 pipeline at the aggregation rate
    elif p4.scaleup and p4.extern:
        t_comp = ev.macs / (p4.mac_rate_per_s / sc.lanes) * 1e6
    else:
        t_comp = ev.macs / (sc.mac_rate_per_s / sc.lanes) * 1e6
    fixed = lat + sc.op_latency_us
    if sc.streaming:
        t = fixed + max(t_up, t_comp, t_down)
    else:
        t = fixed + t_up + t_comp + t_down
    return SwitchOpTiming(
        latency_us=fixed,
        up_us=t_up,
        compute_us=t_comp,
        down_us=t_down,
        time_us=t,
        up_bytes=sum(up),
        down_bytes=sum(down),
        macs=ev.macs,
        sram_bytes=sc.sram_needed(ev.in_limbs, ev.N, ev.word_bytes),
    )
