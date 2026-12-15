"""Streaming service limits for one logical switch (GB/s, microseconds).
The data path is a hypothetical replacement for switch collectives only.
Credits cover whole packets. Each active port gets 1/ports of the banks and
the storage window scales with group size. No bank conflicts or retransmits.
"""

from dataclasses import dataclass
from math import ceil

from simfhe.multigpu.events import Collective


@dataclass(frozen=True)
class SwitchBudget:
    ports: int = 8
    clock_GHz: float = 1.0
    lanes: int = 160  # registered uint32 updates per logical port per cycle
    packet_lanes: int = 3  # packets per port per cycle
    bank_bits: int = 256  # one single-port access per cycle
    banks: int = 512  # shared across the switch, each bank 4 KiB
    input_KiB: int = 1024
    output_KiB: int = 1024
    credit_us: float = 1.3
    skew_us: float = 0.0  # slack for slot reuse, not an additional link delay
    call_us: float = 3.0
    payload: int = 256
    multicast_payload: int = 4096
    header: int = 64

    def __post_init__(self):
        if (
            min(
                self.ports,
                self.clock_GHz,
                self.lanes,
                self.packet_lanes,
                self.banks,
                self.credit_us,
                self.payload,
                self.multicast_payload,
            )
            <= 0
        ):
            raise ValueError("service rates and capacities must be positive")
        if self.bank_bits not in (32, 256) or self.banks % self.ports:
            raise ValueError("use an integral number of supported banks per port")
        if min(self.skew_us, self.header, self.call_us) < 0:
            raise ValueError("negative switch timing or header size")
        if (
            min(self.input_KiB, self.output_KiB) * 1024
            < max(self.payload, self.multicast_payload) + self.header
        ):
            raise ValueError("credit windows must fit a complete packet")

    def rates(self, coll, group, line):
        """One port's limits in payload GB/s, before link direction is applied."""
        if not 2 <= group <= self.ports or line <= 0:
            raise ValueError("invalid group or link")
        red = coll != Collective.ALLGATHER
        p = self.payload if red else self.multicast_payload
        frame = p + self.header
        rates = dict(
            link=line * p / frame,
            parser=self.packet_lanes * p * self.clock_GHz,
            input=(1024 * self.input_KiB // frame) * p / (1000 * self.credit_us),
            output=(1024 * self.output_KiB // frame) * p / (1000 * self.credit_us),
        )
        if red:
            # One read and one write for every word including first/last updates.
            rates["add"] = 4 * self.lanes * self.clock_GHz
            rates["banks"] = (
                self.banks * self.bank_bits * self.clock_GHz / (16 * self.ports)
            )
            # Distinct sum bytes per source byte: P/(P-1) for RS, 1 for AR.
            factor = (group - 1) / group if coll == Collective.REDUCESCATTER else 1
            slots = self.banks * 4096 * group / self.ports
            rates["slots"] = slots * factor / (1000 * (self.credit_us + self.skew_us))
        return rates

    def service(self, coll, group, line, send, recv):
        """Streaming lower bound on data time, and limiting resource."""
        rates = self.rates(coll, group, line)
        demand = {
            k: send
            if k in ("input", "add", "banks", "slots")
            else recv
            if k == "output"
            else max(send, recv)
            for k in rates
        }
        # An RS engine owns one destination. Uneven compacted chunks can
        # concentrate work even if the largest input is nearly balanced.
        if coll == Collective.REDUCESCATTER:
            for k in ("add", "banks", "slots", "tags"):
                if k in rates:
                    demand[k] = (group - 1) * recv
        times = {k: demand[k] / (1000 * r) for k, r in rates.items()}
        limit = max(times, key=times.get)
        return times[limit], limit

    def area(self, line=721.8):
        """Nangate45 and 4 KiB FakeRAM area proxies, mm^2. See scripts/switch_area."""

        def ram(kib, width):
            return ceil(kib / 4) * {32: 16406.082, 256: 33990.259}[width] / 1e6

        # For a separate, full-store queue, every wire byte needs two
        # accesses. The credit-window size alone only bounds capacity.
        full_kib = 4 * ceil(2 * line / (4 * self.clock_GHz))
        return dict(
            store_queues_mm2=self.ports
            * (
                ram(max(self.input_KiB, full_kib), 32)
                + ram(max(self.output_KiB, full_kib), 32)
            ),
            lane_mm2=self.lanes * self.ports * 412.3 / 1e6,
            state_mm2=ram(self.banks * 4, self.bank_bits),
            queues_mm2=self.ports
            * (ram(self.input_KiB, 32) + ram(self.output_KiB, 32)),
        )
