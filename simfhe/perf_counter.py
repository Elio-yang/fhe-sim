"""Performance counters returned by every simulated operation.

Each profiled function returns a ``PerfCounter`` holding only its *own* cost. The
profiler records these in a call tree, and ``report.accumulate`` sums each node's
children into it to get inclusive totals.
"""

from dataclasses import dataclass, field, fields


def _sum_fields(a, b):
    """Return a new dataclass of a's type whose fields are the element-wise sums."""
    return type(a)(
        **{f.name: getattr(a, f.name) + getattr(b, f.name) for f in fields(a)}
    )


@dataclass
class ArchCounter:
    """Architecture-level cost: cycles and DRAM traffic in bytes.

    Cycle counts come in two variants: ``sm`` is the slow (FPGA-like) model, which
    adds the functional-unit latency, and ``fm`` is the fast (ASIC-like) model.
    Automorphism cycles are given for the worst case (``wc``) and the best case (``bc``).
    The default memory model keeps nothing on chip between operations.
    """

    add_cyc_sm: float = 0
    mult_cyc_sm: float = 0
    add_cyc_fm: float = 0
    mult_cyc_fm: float = 0

    # NTT cycles, and the overhead of generating twiddle factors on the fly (otf).
    ntt_cyc_sm: float = 0
    ntt_otf_cyc_sm: float = 0
    ntt_cyc_fm: float = 0
    ntt_otf_cyc_fm: float = 0

    # Basis conversion cycles.
    bsc_cyc_sm: float = 0
    bsc_cyc_fm: float = 0

    auto_cyc_sm_wc: float = 0
    auto_cyc_sm_bc: float = 0
    auto_cyc_fm_wc: float = 0
    auto_cyc_fm_bc: float = 0

    # DRAM traffic: limb reads/writes, and reads of key-switching keys.
    dram_limb_rd: float = 0
    dram_limb_wr: float = 0
    dram_auto_rd: float = 0

    def __add__(self, other):
        return _sum_fields(self, other)

    @property
    def dram_total_rdwr_small(self):
        """All DRAM traffic: limb reads and writes plus key reads."""
        return self.dram_limb_rd + self.dram_limb_wr + self.dram_auto_rd

    @property
    def total_cycle_sm_bc(self):
        return self.add_cyc_sm + self.mult_cyc_sm + self.auto_cyc_sm_bc

    @property
    def total_cycle_fm_bc(self):
        return self.add_cyc_fm + self.mult_cyc_fm + self.auto_cyc_fm_bc

    @property
    def total_cycle_sm_wc(self):
        return self.add_cyc_sm + self.mult_cyc_sm + self.auto_cyc_sm_wc

    @property
    def total_cycle_fm_wc(self):
        return self.add_cyc_fm + self.mult_cyc_fm + self.auto_cyc_fm_wc


@dataclass
class SWCounter:
    """Software-level cost: modular multiplications, additions and NTTs."""

    mult: int = 0
    add: int = 0
    ntt: int = 0

    def __add__(self, other):
        return _sum_fields(self, other)

    @property
    def total_ops(self):
        return self.mult + self.add


@dataclass
class PerfCounter:
    sw: SWCounter = field(default_factory=SWCounter)
    arch: ArchCounter = field(default_factory=ArchCounter)

    def __add__(self, other):
        return PerfCounter(sw=self.sw + other.sw, arch=self.arch + other.arch)
