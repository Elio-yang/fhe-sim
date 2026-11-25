"""Roofline time of one ComputeEvent on one GPU (PLAN Section 4.4).

time = launches * kernel_launch_us + max(HBM bytes / effective HBM bandwidth,
                                          modular ops / effective op rate)

All values are knobs and rough on purpose (PLAN 0, 10: "a rough roofline with one
scale factor"). HBM bandwidths are the vendors' nominal numbers; the modular-op rates
are our order-of-magnitude guesses (32-bit integer throughput divided by the few
instructions one modular multiply-add takes). ``ops_eff`` and ``hbm_bw_eff`` are the
calibration knobs: the bootstrap sanity check (E3) sets them so the 1-GPU B200
bootstrap takes about 14.5 ms, then compares the 2/4/8-GPU trend with Cerium Table 1.

Launch overhead (our assumption, derived from Cerium): CUDA graphs give Cerium 7% on
bootstrap (paper Section 6.5.3) over 472 fused kernels (Section 6.5.2), i.e. graphs
remove about 14.5 ms * 0.07 / 472 = 2.1 us per kernel. What remains with graphs is
taken as 0.5 us per kernel (``kernel_launch_us``). Our lowering is not fused: one
ComputeEvent stands for a Cerium kernel group, and ``kernels`` counts its INTT /
BConv / NTT sub-kernels. ``launch_per="event"`` (default) charges one launch per
ComputeEvent, as if each group were one fused kernel; "kernel" charges every
sub-kernel.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class GpuModel:
    name: str = "b200"
    hbm_bw_GBps: float = 8000.0  # B200 HBM3e, nominal
    mod_ops_per_s: float = 4.0e12  # our guess: modular mults + adds per second
    hbm_bw_eff: float = 0.8
    ops_eff: float = 1.0
    kernel_launch_us: float = 0.5  # with CUDA graphs; see the module docstring
    launch_per: str = "event"  # "event" (fused group) or "kernel" (every sub-kernel)
    comm_sm_fraction: float = 0.0  # SMs taken by NCCL kernels (reserved; not used yet)
    # Sensitivity knob, not a fit: small kernels underuse the GPU. With k > 0 a kernel
    # over `limbs` limbs runs at efficiency limbs / (limbs + k). Default 0 (off).
    small_kernel_k: float = 0.0

    def __post_init__(self):
        if self.launch_per not in ("event", "kernel"):
            raise ValueError("launch_per must be 'event' or 'kernel'")

    def launches(self, ev) -> int:
        return ev.kernels if self.launch_per == "kernel" else 1

    def kernel_time_us(self, ev) -> float:
        """Duration of ComputeEvent ``ev`` (all ``ev.count`` repeats), in us."""
        mem_us = ev.dram_bytes / (1e3 * self.hbm_bw_GBps * self.hbm_bw_eff)
        ops_us = (ev.mults + ev.adds) / (self.mod_ops_per_s * self.ops_eff) * 1e6
        eff = 1.0
        if self.small_kernel_k > 0 and ev.limbs > 0:
            eff = ev.limbs / (ev.limbs + self.small_kernel_k)
        return ev.count * (
            self.launches(ev) * self.kernel_launch_us + max(mem_us, ops_us) / eff
        )

    def bound(self, ev) -> str:
        mem_us = ev.dram_bytes / (1e3 * self.hbm_bw_GBps * self.hbm_bw_eff)
        ops_us = (ev.mults + ev.adds) / (self.mod_ops_per_s * self.ops_eff) * 1e6
        return "memory" if mem_us >= ops_us else "compute"


PRESETS = {
    "b200": GpuModel(),
    "h100": GpuModel(name="h100", hbm_bw_GBps=3350.0, mod_ops_per_s=2.7e12),
    "a100": GpuModel(name="a100", hbm_bw_GBps=2039.0, mod_ops_per_s=1.4e12),
}


def gpu_model(name: str = "b200", **overrides) -> GpuModel:
    if name not in PRESETS:
        raise KeyError(f"unknown GPU preset {name!r}; known: {sorted(PRESETS)}")
    return replace(PRESETS[name], **overrides)
