"""Network models for multi-GPU FHE traffic (PLAN Section 5).

- ``collectives``: bytes per rank and step counts for each collective algorithm.
- ``topology``: the switch fabric and its presets (b200x8, h100x8).
- ``security``: confidential-computing knobs and payload classification.
- ``analytic``: L1 timing of one collective (NCCL's tuning model, or alpha-beta),
  switch-feature selection (F1-F4), bytes per link.
"""
