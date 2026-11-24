"""Run profiling targets and turn their call trees into tables."""

import csv
import os
from dataclasses import dataclass, field
from typing import Dict, List

import tabulate

from simfhe import report
from simfhe.profiler import Profiler

# Column name -> counter attribute. Values are reported in units of 1e9.
REPORT_ATTRS = {
    "total ops": "sw.total_ops",
    "total mult": "sw.mult",
    "dram total": "arch.dram_total_rdwr_small",
    "dram limb rd": "arch.dram_limb_rd",
    "dram limb wr": "arch.dram_limb_wr",
    "dram key rd": "arch.dram_auto_rd",
}


@dataclass
class Target:
    """A function to profile, e.g. ``Target("bootstrap.bootstrap", 1, [params])``.

    ``depth`` is how many levels of the call tree to show in tables.
    """

    name: str
    depth: int
    args: List = field(default_factory=list)
    kwargs: Dict = field(default_factory=dict)


def generate_profile(target: Target) -> Profiler:
    profiler = Profiler(target.name)
    profiler.profile(target.name, *target.args, **target.kwargs)
    return profiler


def generate_flamegraph(profiler: Profiler, attr: str, suffix=""):
    graph_name = f"{profiler.name}_{attr}"
    if suffix:
        graph_name += f"_{suffix}"
    report.flamegraph(graph_name, profiler.data, attr)


def get_headers(attr_dict=REPORT_ATTRS):
    return ["fn"] + list(attr_dict)


def get_table(data, attr_dict, depth):
    """One row per function: indented name, then one value per attribute."""
    columns = report.get_table(data, attr_dict.values(), depth)
    return [list(row) for row in zip(*columns)]


def run_single(target: Target, attr_dict=REPORT_ATTRS):
    return run_multiple([target], attr_dict)


def run_multiple(targets, attr_dict=REPORT_ATTRS):
    rows = []
    for target in targets:
        tree = report.accumulate(generate_profile(target).data)
        rows += get_table(tree, attr_dict, target.depth)
    return get_headers(attr_dict), rows


def compare_bootstrap(schemes, attr_dict=REPORT_ATTRS):
    """Top-level bootstrap cost for each parameter set, one row each."""
    return run_multiple(
        [Target("bootstrap.bootstrap", 1, [p]) for p in schemes], attr_dict
    )


def print_table(headers, data):
    tabulate.PRESERVE_WHITESPACE = True
    print(tabulate.tabulate(data, headers=headers))
    tabulate.PRESERVE_WHITESPACE = False


def save_csv(headers, data, filepath):
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w") as csvfile:
        writer = csv.writer(csvfile, dialect="excel")
        writer.writerow(headers)
        writer.writerows(data)
