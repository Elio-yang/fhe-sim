"""Sensitivity to packet format, recirculation and state-port throughput.

Without modifying the reference fabric, charge constrained read-modify-write
throughput and per-slot tag accesses. The tag memory is separate. A second
pass consumes the same parser, adder and bank resources again. No second hop.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from itertools import product

from experiments.common import RESULTS, out_dir, with_scale, write_csv
from experiments.critical_path import config
from experiments.switch_budget import budget_net
from simfhe import run
from simfhe.multigpu.events import Collective
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import suite


@dataclass(frozen=True)
class Service(SwitchBudget):
    passes: int = 1
    issue_interval: int = 1
    tag_bytes: int = 16
    tag_ports: int = 3  # independent 16-byte one-read/one-write banks per port

    def rates(self, coll, group, line):
        rates = super().rates(coll, group, line)
        if coll != Collective.ALLGATHER:
            rates["parser"] /= self.passes
            rates["add"] /= self.passes
            rates["banks"] /= self.passes * self.issue_interval
            rates["tags"] = self.tag_ports * self.payload * self.clock_GHz / self.passes
        return rates


def rows():
    with (RESULTS / "critical_path/comparisons.csv").open() as f:
        row = next(
            x
            for x in csv.DictReader(f)
            if x["app"] == "bootstrap"
            and x["P"] == "8"
            and x["variant"] == "base"
            and x["protocols"] == "expanded"
        )
    cp, net, gpu, sched = run.build(
        with_scale(config(8, float(row["fixed_us"]), True), float(row["scale"]))
    )
    tr = Trace(cp)
    suite.build_app(tr, "bootstrap")
    base = schedule(tr, net, gpu, sched).makespan
    for startup in (3, 5, 10, 25):
        result = schedule(tr, replace(net, nvls_startup_us=startup), gpu, sched)
        yield dict(
            scenario="startup only",
            startup_us=startup,
            time_us=result.makespan,
            saving_pct=100 * (1 - result.makespan / base),
        )
    for (payload, header, credit), passes, issue_interval, tags in product(
        [
            (128, 16, 1.0),
            (128, 64, 1.3),
            (256, 64, 1.3),
            (512, 64, 1.3),
            (1024, 64, 1.3),
        ],
        [1, 2],
        [1, 2, 4],
        [1, 2, 3],
    ):
        hw = Service(
            payload=payload,
            header=header,
            credit_us=credit,
            passes=passes,
            issue_interval=issue_interval,
            tag_ports=tags,
        )
        line = net.fabric.bus_bw_GBps
        rates = hw.rates(Collective.REDUCESCATTER, 8, line)
        limit = min(rates, key=rates.get)
        rate = rates[limit]
        nslots = hw.banks * 4096 // payload
        for policy in ("force", "fallback"):
            result = schedule(tr, budget_net(net, hw, policy), gpu, sched)
            yield dict(
                scenario="switch",
                startup_us=hw.call_us,
                credit_us=credit,
                payload_B=payload,
                header_B=hw.header,
                passes=passes,
                issue_interval=issue_interval,
                tag_ports=tags,
                policy=policy,
                slots=nslots,
                metadata_KiB=nslots * hw.tag_bytes / 1024,
                link_GBps=line,
                payload_GBps=rate,
                packets_Gps=rate / payload,
                tag_RW_GBps=2 * rate / payload * hw.tag_bytes * hw.ports * passes,
                bottleneck=limit,
                time_us=result.makespan,
                saving_pct=100 * (1 - result.makespan / base),
                switch_reductions=sum(
                    t.algorithm == "switch_reduce" for t in result.timings.values()
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    write_csv(out_dir("gemm_system", parser.parse_args().out) / "service.csv", rows())
