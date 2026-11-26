"""Time of one ComputeEvent on one GPU: an affine roofline (PLAN Section 4.4).

time = launches * kernel_fixed_us + max(HBM bytes / effective HBM bandwidth,
                                        modular ops / effective op rate) / eff

- The second term is the work: a roofline over SimFHE's op counts and the kernel IO
  model's HBM bytes. HBM bandwidths are the vendors' nominal numbers; the modular-op
  rates are our order-of-magnitude guesses. ``ops_eff`` and ``hbm_bw_eff`` are scaled
  together by one calibration factor (E3, C0).
- ``kernel_fixed_us`` is a fixed cost per kernel that does not shrink with the work:
  the launch / CUDA-graph node gap plus the ramp-up and tail of a small grid. It
  matters because the number of kernels per GPU stays about constant as P grows (673
  at P = 1, 521 at P = 8 for a bootstrap) while the work per kernel shrinks, so a
  fixed per-kernel cost is a scaling limiter of its own. The C0 calibration fits it
  together with the scale factor (fit on P = 1 and P = 8; P = 2 and 4 held out).
  For scale: Cerium's CUDA graphs save 7% of the bootstrap (paper Section 6.5.3) over
  472 kernels (Section 6.5.2), about 2.1 us removed per kernel; what remains after
  graphs is what kernel_fixed_us models. The dataclass default (0.5 us) is only a
  placeholder; experiments use the calibrated value (experiments/common.py).
- ``launch_per="event"`` (default) charges one fixed cost per ComputeEvent, i.e. per
  fused Cerium kernel group; "kernel" charges each INTT / BConv / NTT sub-kernel.
- ``kernel_launch_us`` is the old name of kernel_fixed_us and still works.
- ``small_kernel_k`` (sensitivity only): efficiency eff = limbs / (limbs + k).
"""

from dataclasses import dataclass, replace
from typing import Optional, Tuple


@dataclass(frozen=True)
class GpuModel:
    name: str = "b200"
    hbm_bw_GBps: float = 8000.0  # B200 HBM3e, nominal
    mod_ops_per_s: float = 4.0e12  # our guess: modular mults + adds per second
    hbm_bw_eff: float = 0.8
    ops_eff: float = 1.0
    kernel_fixed_us: float = 0.5  # fixed cost per kernel; see the module docstring
    launch_per: str = "event"  # "event" (fused group) or "kernel" (every sub-kernel)
    comm_sm_fraction: float = 0.0  # SMs taken by NCCL kernels (reserved; not used yet)
    small_kernel_k: float = 0.0  # sensitivity knob; 0 = off
    # Host link (C3; our assumptions): PCIe Gen5 x16 per GPU, 64 GB/s per direction,
    # ``host_link_eff`` of it achieved by a pinned-memory copy, and
    # ``host_link_share`` GPUs behind one PCIe switch uplink to the CPU (DGX-style
    # boards pair GPUs on a switch), so concurrent copies split the uplink.
    host_link_GBps: float = 64.0
    host_link_eff: float = 0.85
    host_link_share: int = 2
    host_copy_latency_us: float = 10.0
    # F8 upper bound (G2 what-if): kernels of these kinds run elsewhere (e.g. in a
    # switch) and take no GPU time at all; e.g. ("mod_up", "mod_down", "key_mult").
    offload_kinds: Tuple[str, ...] = ()
    # Memory model (simfhe/obs/memory.py; branch simai-scale): HBM capacity per GPU in
    # decimal GB as vendors state it, and what the runtime keeps for itself (CUDA
    # context, NCCL buffers; our guess) in GiB. B200 in a DGX B200 / HGX B200 server:
    # 1,440 GB for 8 GPUs = 180 GB each (NVIDIA DGX B200 datasheet; 192 GB is the
    # chip's HBM3e figure).
    hbm_GB: float = 180.0
    hbm_reserved_GiB: float = 4.0
    kernel_launch_us: Optional[float] = None  # deprecated alias of kernel_fixed_us

    def __post_init__(self):
        if self.launch_per not in ("event", "kernel"):
            raise ValueError("launch_per must be 'event' or 'kernel'")
        if self.kernel_launch_us is not None:
            object.__setattr__(self, "kernel_fixed_us", self.kernel_launch_us)
            object.__setattr__(self, "kernel_launch_us", None)

    def launches(self, ev) -> int:
        return ev.kernels if self.launch_per == "kernel" else 1

    def fixed_us(self, ev) -> float:
        """The fixed per-kernel part of ``ev`` (all repeats), in us."""
        return ev.count * self.launches(ev) * self.kernel_fixed_us

    def work_us(self, ev) -> float:
        """The roofline (work) part of ``ev`` (all repeats), in us."""
        mem_us = ev.dram_bytes / (1e3 * self.hbm_bw_GBps * self.hbm_bw_eff)
        ops_us = (ev.mults + ev.adds) / (self.mod_ops_per_s * self.ops_eff) * 1e6
        eff = 1.0
        if self.small_kernel_k > 0 and ev.limbs > 0:
            eff = ev.limbs / (ev.limbs + self.small_kernel_k)
        return ev.count * max(mem_us, ops_us) / eff

    def kernel_time_us(self, ev) -> float:
        """Duration of ComputeEvent ``ev`` (all ``ev.count`` repeats), in us."""
        if self.offload_kinds and ev.kind in self.offload_kinds:
            return 0.0
        if ev.meta and "duration_us" in ev.meta:  # trace replay (Milestone E)
            return ev.meta["duration_us"] * ev.count
        return self.fixed_us(ev) + self.work_us(ev)

    @property
    def hbm_usable_GiB(self) -> float:
        """Capacity the memory model checks against: hbm_GB in GiB minus the reserve."""
        return self.hbm_GB * 1e9 / 2**30 - self.hbm_reserved_GiB

    def host_copy_us(self, nbytes: float, gpus: int = 1) -> float:
        """One host-to-GPU copy of ``nbytes`` while ``gpus`` GPUs stream (each uplink
        is shared by min(host_link_share, gpus) of them)."""
        share = max(1, min(self.host_link_share, gpus))
        bw = self.host_link_GBps * self.host_link_eff / share  # GB/s
        return self.host_copy_latency_us + nbytes / (1e3 * bw)

    def bound(self, ev) -> str:
        mem_us = ev.dram_bytes / (1e3 * self.hbm_bw_GBps * self.hbm_bw_eff)
        ops_us = (ev.mults + ev.adds) / (self.mod_ops_per_s * self.ops_eff) * 1e6
        return "memory" if mem_us >= ops_us else "compute"


PRESETS = {
    "b200": GpuModel(),
    "h100": GpuModel(
        name="h100", hbm_bw_GBps=3350.0, mod_ops_per_s=2.7e12, hbm_GB=80.0
    ),
    "a100": GpuModel(
        name="a100",
        hbm_bw_GBps=2039.0,
        mod_ops_per_s=1.4e12,
        host_link_GBps=32.0,
        hbm_GB=80.0,
    ),
}

# C0 calibration (experiments/c0_accuracy.py, results/c0_accuracy): kernel_fixed_us and
# one scale on ops_eff and hbm_bw_eff, fitted on the 1- and 8-GPU Cerium B200 bootstrap
# (14.5 and 7.5 ms, Cerium Table 1); P = 2 and 4 held out. The "<gpu>_cerium" presets
# are what every baseline config and experiment uses; tests/test_c0_accuracy.py checks
# that a fresh fit reproduces these numbers.
CERIUM_KERNEL_FIXED_US = 4.631
CERIUM_SCALE = 1.5982469359699063
for _name in ("b200", "h100", "a100"):
    _base = PRESETS[_name]
    PRESETS[f"{_name}_cerium"] = replace(
        _base,
        name=f"{_name}_cerium",
        kernel_fixed_us=CERIUM_KERNEL_FIXED_US,
        launch_per="event",
        ops_eff=_base.ops_eff * CERIUM_SCALE,
        hbm_bw_eff=_base.hbm_bw_eff * CERIUM_SCALE,
    )


def gpu_model(name: str = "b200", **overrides) -> GpuModel:
    if name not in PRESETS:
        raise KeyError(f"unknown GPU preset {name!r}; known: {sorted(PRESETS)}")
    return replace(PRESETS[name], **overrides)
