"""Observability: the interval log, metrics derived from it, and run exports (PLAN 7).

- ``log``: the single raw log of busy intervals (resource, start, end, label, ...).
- ``metrics``: every summary, per-GPU, per-collective and per-link metric, computed
  from the log after the run.
- ``export``: the run directory (config.json, summary.json, CSVs, timeline.json).
"""
