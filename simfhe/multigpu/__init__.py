"""Multi-GPU model of Cerium-style CKKS (PLAN Section 4).

- ``cerium_params``: Cerium's parameters, the multi-GPU knobs and the key-switching
  digit tables (generated into ``_cerium_digit_tables``).
- ``limbs``: limb ownership across GPUs, padding, and the per-collective limb cap.
- ``events``: compute and communication event records and their writers.
- ``lowering``: a ``Trace`` builder that lowers key switching, rescale and ModRaise
  into per-GPU ComputeEvents (SimFHE op counts) and CommEvents.
"""
