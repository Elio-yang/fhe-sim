"""Scale-out cluster topologies (branch simai-scale; after SimAI's topology templates).

A cluster is ``servers`` x ``gpus_per_server`` GPUs. Inside a server the GPUs share an
NVLink switch (per-GPU ``nvlink_GBps`` each way). Every GPU has its own NIC
(``nic_GBps`` each way, e.g. 400 Gb/s = 50 GB/s) into the scale-out network:

- "rail" (rail-optimized, as NVIDIA Spectrum-X and Alibaba HPN): NIC i of every server
  connects to the leaf switch of rail i; up to ``servers_per_leaf`` servers share one
  leaf per rail; leaves connect to a spine layer whose uplink capacity is the leaf's
  downlink capacity divided by ``oversubscription``;
- "tor" (classic data center): all NICs of a server connect to one top-of-rack switch;
  ToRs connect to the spine (same oversubscription rule).

Links are directed, with a capacity (GB/s) and a latency (us). ``path(src, dst)`` is
the list of link ids a flow takes:
- same server: GPU -> NVLink switch -> GPU;
- different servers, rail: the same local rank goes straight through its rail's leaf
  (or leaf -> spine -> leaf across pods); a different local rank first crosses
  NVLink to the GPU of the destination's rail in the source server (NCCL's PXN), then
  that rail;
- different servers, tor: GPU -> ToR (-> spine -> ToR) -> GPU.
Spine choice is a deterministic hash of the endpoints and a ``salt`` (ECMP-like; the
NCCL channel, since each channel is its own connection and hashes separately). First order: no
packet-level congestion control (SimAI uses ns-3 for that); the flow model shares
link capacity max-min fairly (simfhe/netsim/flowsim.py).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

TEMPLATES = ("rail", "tor")


@dataclass(frozen=True)
class Cluster:
    servers: int = 2
    gpus_per_server: int = 8
    nvlink_GBps: float = 18 * 40.1  # B200, NCCL's per-GPU number
    nvlink_lat_us: float = 0.5  # per hop
    nic_GBps: float = 50.0  # 400 Gb/s per GPU
    nic_lat_us: float = 2.0  # per hop (NIC + switch), our assumption
    template: str = "rail"
    servers_per_leaf: int = 64
    spines: int = 8
    oversubscription: float = 1.0

    def __post_init__(self):
        if self.template not in TEMPLATES:
            raise ValueError(f"cluster template must be one of {TEMPLATES}")
        if self.servers < 1 or self.gpus_per_server < 1:
            raise ValueError("servers and gpus_per_server must be positive")

    @property
    def gpus(self) -> int:
        return self.servers * self.gpus_per_server

    def server(self, g: int) -> int:
        return g // self.gpus_per_server

    def local(self, g: int) -> int:
        return g % self.gpus_per_server

    def pod(self, server: int) -> int:
        return server // self.servers_per_leaf

    @property
    def pods(self) -> int:
        return -(-self.servers // self.servers_per_leaf)


@dataclass
class LinkGraph:
    cluster: Cluster
    cap: List[float] = field(default_factory=list)  # GB/s
    lat: List[float] = field(default_factory=list)  # us
    name: List[str] = field(default_factory=list)
    index: Dict[str, int] = field(default_factory=dict)

    def add(self, name: str, cap: float, lat: float) -> int:
        if name not in self.index:
            self.index[name] = len(self.cap)
            self.cap.append(cap)
            self.lat.append(lat)
            self.name.append(name)
        return self.index[name]

    def link(self, name: str) -> int:
        return self.index[name]


def build_links(c: Cluster) -> LinkGraph:
    """Every directed link of the cluster."""
    lg = LinkGraph(c)
    n = c.gpus_per_server
    for g in range(c.gpus):
        s = c.server(g)
        lg.add(f"g{g}>nv{s}", c.nvlink_GBps, c.nvlink_lat_us)
        lg.add(f"nv{s}>g{g}", c.nvlink_GBps, c.nvlink_lat_us)
        lg.add(f"g{g}>net", c.nic_GBps, c.nic_lat_us)
        lg.add(f"net>g{g}", c.nic_GBps, c.nic_lat_us)
    # leaf (rail or ToR) to spine uplinks: downlink capacity / oversubscription
    if c.template == "rail":
        leaves = [(r, p) for r in range(n) for p in range(c.pods)]
        down = min(c.servers_per_leaf, c.servers) * c.nic_GBps
    else:
        leaves = [(s, 0) for s in range(c.servers)]
        down = n * c.nic_GBps
    up = down / c.oversubscription / c.spines
    for a, p in leaves:
        for k in range(c.spines):
            lg.add(f"leaf{a}.{p}>sp{k}", up, c.nic_lat_us)
            lg.add(f"sp{k}>leaf{a}.{p}", up, c.nic_lat_us)
    return lg


def path(lg: LinkGraph, src: int, dst: int, salt: int = 0) -> Tuple[int, ...]:
    """Link ids from GPU src to GPU dst (see the module docstring)."""
    c = lg.cluster
    if src == dst:
        return ()
    ss, ds = c.server(src), c.server(dst)
    if ss == ds:
        return (lg.link(f"g{src}>nv{ss}"), lg.link(f"nv{ds}>g{dst}"))
    out: List[int] = []
    hop = src
    if c.template == "rail" and c.local(src) != c.local(dst):
        # PXN: cross NVLink to the source server's GPU on the destination's rail
        hop = ss * c.gpus_per_server + c.local(dst)
        out += [lg.link(f"g{src}>nv{ss}"), lg.link(f"nv{ss}>g{hop}")]
    out.append(lg.link(f"g{hop}>net"))
    if c.template == "rail":
        a = b = c.local(dst)
        pa, pb = c.pod(ss), c.pod(ds)
    else:
        a, b, pa, pb = ss, ds, 0, 0
    if (a, pa) != (b, pb):  # through the spine
        k = (src * 7919 + dst + salt * 104729) % c.spines
        out += [lg.link(f"leaf{a}.{pa}>sp{k}"), lg.link(f"sp{k}>leaf{b}.{pb}")]
    out.append(lg.link(f"net>g{dst}"))
    return tuple(out)
