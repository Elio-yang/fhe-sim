"""Flow-level network simulation with max-min fair sharing (branch simai-scale).

SimAI decomposes NCCL collectives into point-to-point flows and runs them on ns-3.
This is the flow-level counterpart: every flow has a path of directed links, a size
and a release condition (a time and the flows it waits for); while active, link
capacity is shared max-min fairly (progressive filling). Events are releases and
completions; rates are recomputed at each event. A flow pays its path latency once
before it starts moving data (store-and-forward of the first packet is ignored).

``Flow.group`` lets the caller collect completion times per collective.
"""

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


@dataclass
class Flow:
    id: int
    path: Tuple[int, ...]
    nbytes: float
    release_us: float = 0.0
    after: Tuple[int, ...] = ()  # flow ids that must finish first
    delay_us: float = 0.0  # extra latency after the release (e.g. a step overhead)
    group: object = None
    # results
    start_us: float = field(default=-1.0)
    end_us: float = field(default=-1.0)


def max_min_rates(active: Sequence[Flow], cap: Sequence[float]) -> Dict[int, float]:
    """Progressive filling: rates in GB/s (= bytes per ns) per active flow id."""
    rates: Dict[int, float] = {}
    flows = [f for f in active if f.path]
    for f in active:
        if not f.path:
            rates[f.id] = float("inf")
    remaining: Dict[int, float] = {}
    count: Dict[int, int] = {}
    users: Dict[int, List[Flow]] = {}
    for f in flows:
        for link in f.path:
            users.setdefault(link, []).append(f)
            remaining[link] = cap[link]
            count[link] = count.get(link, 0) + 1
    fixed = set()
    while len(fixed) < len(flows):
        share, best = min(
            (remaining[link] / n, link) for link, n in count.items() if n > 0
        )
        for f in users[best]:
            if f.id in fixed:
                continue
            rates[f.id] = share
            fixed.add(f.id)
            for link in f.path:
                remaining[link] -= share
                count[link] -= 1
    return rates


def simulate(flows: List[Flow], cap: Sequence[float], lat: Sequence[float]):
    """Run the flows; fills start_us / end_us. Returns the makespan (us)."""
    by_id = {f.id: f for f in flows}
    waiting: Dict[int, int] = {f.id: len(f.after) for f in flows}
    children: Dict[int, List[int]] = {}
    for f in flows:
        for a in f.after:
            children.setdefault(a, []).append(f.id)
    # pending releases: (time, flow id)
    pending: List[Tuple[float, int]] = []
    for f in flows:
        if not f.after:
            t = f.release_us + f.delay_us + sum(lat[link] for link in f.path)
            heapq.heappush(pending, (t, f.id))
    active: Dict[int, Flow] = {}
    left: Dict[int, float] = {}
    now = 0.0
    rates: Dict[int, float] = {}
    while pending or active:
        # next completion at the current rates (bytes / (GB/s) = ns -> us)
        t_done, done_id = float("inf"), None
        for i in active:
            r = rates.get(i, 0.0)
            t = now + (left[i] / (1e3 * r) if r > 0 else float("inf"))
            if r == float("inf"):
                t = now
            if t < t_done:
                t_done, done_id = t, i
        t_rel = pending[0][0] if pending else float("inf")
        t_next = min(t_done, t_rel)
        if t_next == float("inf"):
            raise RuntimeError("flow simulation stalled (zero-capacity link?)")
        for i in active:  # move data until t_next
            r = rates.get(i, 0.0)
            if r != float("inf"):
                left[i] -= 1e3 * r * (t_next - now)
        now = t_next
        changed = False
        while pending and pending[0][0] <= now + 1e-12:
            _, i = heapq.heappop(pending)
            f = by_id[i]
            f.start_us = now
            active[i], left[i] = f, float(f.nbytes)
            changed = True
        finished = [
            i for i in active if left[i] <= 1e-6 or rates.get(i) == float("inf")
        ]
        if done_id is not None and t_done <= now + 1e-12 and done_id not in finished:
            finished.append(done_id)
        for i in finished:
            f = active.pop(i)
            left.pop(i, None)
            f.end_us = now
            changed = True
            for ch in children.get(i, ()):
                waiting[ch] -= 1
                if waiting[ch] == 0:
                    c = by_id[ch]
                    t = max(now, c.release_us) + c.delay_us
                    t += sum(lat[link] for link in c.path)
                    heapq.heappush(pending, (t, ch))
        if changed:
            rates = max_min_rates(list(active.values()), cap)
    return max((f.end_us for f in flows), default=0.0)
