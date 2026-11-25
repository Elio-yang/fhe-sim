"""Fabric description for the analytic network model (PLAN Section 5.1).

Milestone A modeled one building block: a single logical switch (NVSwitch-like) with
P GPUs, each with one uplink (GPU to switch) and one downlink (switch to GPU) per
direction. B1 adds the other blocks as dimensions (``Dim``), as in ASTRA-sim: a
fabric is a list of dimensions, e.g. two 8-GPU servers are [Switch(8), Switch(2)].
- switch: 2 hops between any two GPUs; non-blocking; the only block with NVLS (F1-F5);
- fully_connected: 1 hop; each GPU's bandwidth is split over its size - 1 peer links;
- ring: bidirectional ring, a GPU's bandwidth split over its 2 neighbor links;
  min(d, size - d) hops between GPUs d apart;
- pcie: a PCIe switch tree, modeled as a switch with PCIe bandwidth and latency and
  no NVLS.
A fabric without ``dims`` is the Milestone A single switch (unchanged).
A group of n GPUs (contiguous, aligned, as Cerium's sub-groups) lives in the first
dimension when n <= its size, else spans the first dimensions whose sizes multiply
to n.

Every field is a knob. Defaults come from NCCL 2.32 (``src/graph/topo.h``,
``src/tuning/model.h``) and are marked; nominal link speeds are for reference only.
"""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

SWITCH = "switch"
FULLY_CONNECTED = "fully_connected"
RING = "ring"
PCIE = "pcie"
KINDS = (SWITCH, FULLY_CONNECTED, RING, PCIE)


@dataclass(frozen=True)
class Dim:
    """One fabric dimension: ``size`` GPUs (or groups) connected by one block.

    bw_GBps is per GPU and direction over all of this dimension's links;
    latency_us is per hop."""

    kind: str
    size: int
    bw_GBps: float
    latency_us: float = 1.0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"dimension kind must be one of {KINDS}")
        if self.size < 1:
            raise ValueError("dimension size must be at least 1")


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
    # B1: dimensions (empty = one switch of max_gpus GPUs at bus_bw_GBps).
    dims: Tuple[Dim, ...] = ()
    hw_lat_kind: str = "nvlink"  # NCCL hwLat table: "nvlink" or "pcie" (and "net")

    @property
    def bus_bw_GBps(self) -> float:
        """Per-GPU, per-direction bandwidth the models use."""
        if self.link_bw_GBps is not None:
            return self.link_bw_GBps
        return self.links_per_gpu * self.nccl_link_bw_GBps

    @property
    def dimensions(self) -> Tuple[Dim, ...]:
        if self.dims:
            return tuple(self.dims)
        return (Dim(SWITCH, self.max_gpus, self.bus_bw_GBps, self.hop_latency_us),)

    @property
    def legacy_switch(self) -> bool:
        """The Milestone A single switch (the original, unchanged cost model)."""
        return not self.dims

    def group_dims(self, n: int) -> Tuple[Dim, ...]:
        """The dimensions a contiguous group of n GPUs uses, each with the number of
        group members along it (the last one possibly partial)."""
        out, left = [], n
        for d in self.dimensions:
            if left <= 1:
                break
            k = min(d.size, left)
            out.append(replace(d, size=k))
            left = -(-left // k)
        if left > 1:  # more GPUs than the fabric: extend the last dimension
            last = out[-1] if out else self.dimensions[-1]
            out[-1:] = [replace(last, size=last.size * left)]
        return tuple(out)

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


# B1 presets (PLAN 5.1). Bandwidths per GPU and direction; NCCL-derived where NCCL
# has a number (B200 NVLink 18 x 40.1; PCIe Gen5 x16: 48 GB/s), else ours.
_NV = 18 * 40.1
PRESETS.update(
    {
        # 4 GPUs fully connected by NVLink: each pair gets a third of a GPU's links.
        "mesh4": Fabric(
            name="mesh4",
            max_gpus=4,
            nvls=False,
            dims=(Dim(FULLY_CONNECTED, 4, _NV, 1.0),),
        ),
        # 8 GPUs in an NVLink ring: a GPU's links split over its two neighbors.
        "ring8": Fabric(name="ring8", nvls=False, dims=(Dim(RING, 8, _NV, 1.0),)),
        # PCIe Gen5 x16 per GPU (NCCL derives 48 GB/s), PCIe latencies, no NVLS.
        "pcie8": Fabric(
            name="pcie8",
            nvls=False,
            blackwell_nvlink=False,
            hw_lat_kind="pcie",
            dims=(Dim(PCIE, 8, 48.0, 2.0),),
        ),
        # Two B200 servers: NVSwitch inside, one 400 Gb/s NIC per GPU between them.
        "b200x16": Fabric(
            name="b200x16",
            max_gpus=16,
            dims=(Dim(SWITCH, 8, _NV, 1.0), Dim(SWITCH, 2, 50.0, 5.0)),
        ),
        # What-ifs (branch p4-switch): the same 16 GPUs as 4 servers of 4 and 8
        # servers of 2 (one NIC per GPU), for the scale-out trend at P = 16 (Cerium
        # has key-switch digit tables up to 16 GPUs).
        "b200x16_4srv": Fabric(
            name="b200x16_4srv",
            max_gpus=16,
            dims=(Dim(SWITCH, 4, _NV, 1.0), Dim(SWITCH, 4, 50.0, 5.0)),
        ),
        "b200x16_8srv": Fabric(
            name="b200x16_8srv",
            max_gpus=16,
            dims=(Dim(SWITCH, 2, _NV, 1.0), Dim(SWITCH, 8, 50.0, 5.0)),
        ),
        # What-if: one larger NVLink domain (a single switch: the Milestone A model).
        "nvl16": Fabric(name="nvl16", max_gpus=16),
        "nvl32": Fabric(name="nvl32", max_gpus=32),
        "nvl64": Fabric(name="nvl64", max_gpus=64),
    }
)


def fabric(name: str = "b200x8", **overrides) -> Fabric:
    """A preset with optional field overrides, e.g. fabric("b200x8", link_bw_GBps=900)."""
    if name not in PRESETS:
        raise KeyError(f"unknown fabric preset {name!r}; known: {sorted(PRESETS)}")
    return replace(PRESETS[name], **overrides)
