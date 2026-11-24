# Development status

Dev log for the multi-GPU, network-focused extension of SimFHE. The plan is in
`docs/PLAN.md`, and the workflow and entry format are in `docs/WORKFLOW.md`. Newest entry
first.

## 2026-11-24 18:20  A1  Foundations: Cerium preset, limb layout, sizes, events  [done]
- Implemented:
  - `PolyContext.word_bytes`, optional. The default `None` keeps N * limbs * logq / 8;
    Cerium contexts use 4-byte words.
  - `CeriumParams`: Cerium's ring and modulus values, plus the multi-GPU knobs, each
    documented as Cerium behavior or our assumption:
    - `limb_placement`;
    - `max_limbs_per_collective` = 63;
    - `cap_policy` = split (our assumption);
    - `collective_fusion` = on.
  - Cerium's full key-switch digit tables (levels 1-63, P and group sizes 1-16),
    generated from keyswitch_digits.cc, with `ks_digits`, `special_limbs` (K) and
    `digit_split`.
  - `LimbLayout`: limb i on GPU i % P, or blocked as a what-if.
  - `CommEvent`: per-rank slot layouts with padding, built with Cerium's chunk rules
    (max per rank; the full basis for AllReduce; fusion sums the polynomials). Also
    `ComputeEvent`, a `Packet` stub, and JSONL/CSV writers.
  - `apply_cap`, and `cerium_limit_warnings`, which reports where Cerium's asserts or
    staging buffer would fail.
  - `netsim.collectives.volume`: per-rank bytes and step counts (formulas only) for
    ring, direct, switch_multicast and switch_reduce, with optional padding
    elimination (F4).
- Files:
  - simfhe/params.py
  - simfhe/multigpu/{__init__,cerium_params,_cerium_digit_tables,limbs,events}.py
  - simfhe/netsim/{__init__,collectives}.py
  - scripts/gen_cerium_digits.py
  - tests/test_multigpu_sizes.py, tests/test_cerium_digits.py
  - docs/PLAN.md (Sections 2.4 and 2.6, knob table 7.5)
  - pyproject.toml (ruff excludes the generated table)
- Tests: `CERIUM_SRC=<Cerium checkout> pytest`: 80 passed. Without CERIUM_SRC, 1 test
  is skipped (the check that regenerating the tables reproduces the committed file).
  The full-tree regression hash is unchanged on Python 3.10.12.
- Experiments: none
- Report-ready: yes: report Table 2 (PLAN 2.4 worked sizes). Each value is asserted in
  tests/test_multigpu_sizes.py.
- Commit: 0737df7; review follow-ups in the next commit (A1 review notes 1-3)
- Open issues / next:
  - Special-prime ids are not assigned yet; they come in A2.
  - The run-summary warning for collectives over the cap will use
    `cerium_limit_warnings` once the summary exists (A4).
  - P outside Cerium's tables (32, 64) raises in `ks_digits`; a fallback rule is
    needed for B1.
  - Next step: A2 (lowering).

## 2026-11-24  setup  Handoff to fhe-sim-dev  [done]
- Implemented: development moves to the `fhe-sim-dev` session on the server. The plan's
  milestones were regrouped into A to F (`docs/PLAN.md` Section 9), and the workload
  input and config design was added (Section 4.10).
- Files: docs/PLAN.md, docs/WORKFLOW.md, docs/STATUS.md
- Tests: pytest: 36 passed
- Report-ready: no
- Open issues / next: A1 (foundations).

## 2026-11-24  pre-A  Cleanup and plan  [done]
- Implemented:
  - Restructured into the `simfhe/` package (with `workloads/`), `experiments/`,
    `scripts/`, `prototypes/`, `tests/` and `docs/`.
  - Removed dead code. The profiler now wraps each function once, counters sum every
    field, logging calls are fixed, and the ladders are defined once.
  - Every output matched the pre-refactor baseline exactly: the full call trees of all
    targets under 15 presets, the default experiment, the fft-sweep CSV and all scripts.
- Files: see commits 33c4270 to cdc7cb8
- Tests: pytest: 36 passed
- Report-ready: no
- Open issues / next: start Milestone A.
