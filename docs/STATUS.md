# Development status

Dev log for the multi-GPU, network-focused extension of SimFHE. The plan is in
`docs/PLAN.md`, and the workflow and entry format are in `docs/WORKFLOW.md`. Newest entry
first.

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
