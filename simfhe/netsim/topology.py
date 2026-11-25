"""Fabric description for the analytic network model (PLAN Section 5.1).

Milestone A models one building block: a single logical switch (NVSwitch-like) with
P GPUs, each with one uplink (GPU to switch) and one downlink (switch to GPU) per
direction. Other blocks (FullyConnected, Ring, PCIe, multi-dimensional) come in B1.

Every field is a knob. Defaults come from NCCL 2.32 (``src/graph/topo.h``,
``src/tuning/model.h``) and are marked; nominal link speeds are for reference only.
"""

from dataclasses import dataclass, replace
from typing import Optional

SWITCH = "switch"


@dataclass(frozen=True)
class Fabric:
    """One switch with P GPUs attached.

    links_per_gpu, nccl_link_bw_GBps: NVLinks per GPU and the per-link bandwidth NCCL
      assumes (SM100_NVLINK_BW = 40.1, SM90_NVLINK_BW = 20.6, topo.h:24-26). Their
      product is the per-GPU bus bandwidth of NCCL's ring model.
    link_bw_GBps: per-GPU, per-direction bandwidth override (None: use the product
      above). nominal_link_bw_GBps is the marketing number, kept for reference.
    nvls_efficiency: NCCL's NVLS efficiency factor (Hopper 0.85, Blackwell 0.74,
      model.h nvlsEfficiency). nvls: whether the switch offers NVLS at all (NVSwitch
      on H100 and B200 does).
    blackwell_nvlink: enables NCCL's Blackwell ring "plateau" latency factor
      (tuning/ring.cc, ringSimplePlateau).
    hop_latency_us, switch_latency_ns: per-hop and switch traversal latency, used by
      the alpha-beta latency model (our assumption, PLAN 7.5).
    max_gpus: GPUs on the real system. More GPUs still run (limits are relaxed), with
      a "hypothetical" warning in the run summary.
    """

    name: str = "b200x8"
    kind: str = SWITCH
    max_gpus: int = 8  # GPUs on the real system; larger P runs as a what-if
    links_per_gpu: int = 18
    nccl_link_bw_GBps: float = 40.1
    link_bw_GBps: Optional[float] = None
    nominal_link_bw_GBps: float = 900.0
    nvls_efficiency: float = 0.74
    nvls: bool = True  # the switch supports NVLS (multicast and uint32 sum)
    blackwell_nvlink: bool = True
    hop_latency_us: float = 1.0
    switch_latency_ns: float = 300.0

    @property
    def bus_bw_GBps(self) -> float:
        """Per-GPU, per-direction bandwidth the models use."""
        if self.link_bw_GBps is not None:
            return self.link_bw_GBps
        return self.links_per_gpu * self.nccl_link_bw_GBps

    def uplink(self, gpu: int) -> str:
        return f"gpu{gpu}->sw"

    def downlink(self, gpu: int) -> str:
        return f"sw->gpu{gpu}"


PRESETS = {
    # DGX/HGX B200: 18 NVLink 5 links, 900 GB/s nominal, NCCL assumes 40.1 GB/s each.
    "b200x8": Fabric(),
    # DGX/HGX H100: 18 NVLink 4 links, 450 GB/s nominal, NCCL assumes 20.6 GB/s each.
    "h100x8": Fabric(
        name="h100x8",
        nccl_link_bw_GBps=20.6,
        nominal_link_bw_GBps=450.0,
        nvls_efficiency=0.85,
        blackwell_nvlink=False,
    ),
    # DGX A100: 12 NVLink 3 links (600 GB/s nominal), NCCL assumes 20.0 GB/s each
    # (SM80_NVLINK_BW, topo.h:23); NVSwitch gen 2 has no NVLS.
    "a100x8": Fabric(
        name="a100x8",
        links_per_gpu=12,
        nccl_link_bw_GBps=20.0,
        nominal_link_bw_GBps=300.0,
        nvls_efficiency=0.0,
        nvls=False,
        blackwell_nvlink=False,
    ),
}


def fabric(name: str = "b200x8", **overrides) -> Fabric:
    """A preset with optional field overrides, e.g. fabric("b200x8", link_bw_GBps=900)."""
    if name not in PRESETS:
        raise KeyError(f"unknown fabric preset {name!r}; known: {sorted(PRESETS)}")
    return replace(PRESETS[name], **overrides)
