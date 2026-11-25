"""The interval log: every busy interval of every resource (PLAN 7.1).

Resources are named ``gpu<g>.compute``, ``gpu<g>.comm`` and ``link:<name>`` (e.g.
``link:gpu3->sw``). All metrics are computed from this log afterwards, so a new metric
never needs new instrumentation.
"""

import csv
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Tuple

COMPUTE = "compute"
COMM = "comm"
LINK = "link"
HOST = "host"
SWITCH_COMPUTE = "switch_compute"


@dataclass
class Interval:
    resource: str
    start: float  # us
    end: float  # us
    label: str  # e.g. the kernel kind or the collective
    kind: str  # "compute", "comm" or "link"
    event_id: int = -1
    scope: str = ""
    bytes: float = 0.0
    real_bytes: float = 0.0
    args: Dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


class IntervalLog:
    def __init__(self):
        self.intervals: List[Interval] = []

    def add(self, interval: Interval):
        if interval.end < interval.start:
            raise ValueError("interval ends before it starts")
        self.intervals.append(interval)

    def on(self, resource: str) -> List[Interval]:
        return [i for i in self.intervals if i.resource == resource]

    def resources(self) -> List[str]:
        return sorted({i.resource for i in self.intervals})

    @property
    def end(self) -> float:
        return max((i.end for i in self.intervals), default=0.0)

    def write_csv(self, path):
        cols = [
            "resource",
            "start",
            "end",
            "label",
            "kind",
            "event_id",
            "scope",
            "bytes",
            "real_bytes",
            "args",
        ]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for i in self.intervals:
                row = asdict(i)
                row["args"] = json.dumps(row["args"])
                w.writerow(row)


# -- interval algebra on [start, end) spans ---------------------------------------------

Span = Tuple[float, float]


def union(spans: Iterable[Span]) -> List[Span]:
    """Merge overlapping spans; returns sorted disjoint spans."""
    out: List[List[float]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def length(spans: Iterable[Span]) -> float:
    return sum(e - s for s, e in union(spans))


def intersect_length(a: Iterable[Span], b: Iterable[Span]) -> float:
    """Total length of the overlap of two span sets."""
    a, b = union(a), union(b)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total
