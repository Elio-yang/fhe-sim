# Development workflow

Two Claude Code sessions share this repository (`git@github.com:Elio-yang/fhe-sim.git`,
branch `master`):

| Session | Where | Role |
|---|---|---|
| `fhe-sim-dev` | server (more compute, persistent) | implements the plan, writes tests, runs experiments, keeps `docs/STATUS.md`, commits and pushes |
| `fhe-sim` | the user's laptop | pulls, reviews code, runs independent checks, and owns the course report |

The [ACM course report](../acm-template/) and its PDF are included in this repository.
The laptop also syncs the ACM sources to Overleaf. The server reports new results
to the laptop for review before they enter the manuscript.

## The loop

1. **Pick the next step** from `docs/PLAN.md` Section 9, in order (A1, A2, ...).
2. **Implement it with tests.** Follow the rules below.
3. **Log it** in `docs/STATUS.md` (format below).
4. **Commit and push** to `origin master`. Keep commits small: one plan step or less,
   with a clear message.
5. **Ask for review.** Send `fhe-sim` a message starting with `REVIEW:` that gives:
   - the step and commit hash;
   - what changed;
   - how to run the tests;
   - anything you are unsure about.
6. **Review.** `fhe-sim` pulls, reads the code and runs its own checks. It replies
   `REVIEW OK`, or with findings. Fix the findings, push, and ask again.
7. **Hand results to the report.** When a result belongs in the report, send a message
   starting with `READY FOR REPORT:`. Name the item (for example "Table 2", "Figure 4:
   bootstrap traffic profile", "H1 result") and the committed files to use.
   `fhe-sim` then updates the draft and may ask for changes (labels, units, extra runs).

You can work on the next step while a review is pending. Fix review findings before
starting another step.

## Rules

- **Do not change existing results.** `pytest` must pass. `tests/test_runner.py` pins
  the single-GPU bootstrap totals. Any change to existing code must leave every
  existing output identical unless the change is meant to fix a bug, and then the
  commit says so.
- **Put new code where Section 4.9 of the plan says:** `simfhe/multigpu/`,
  `simfhe/netsim/`, `simfhe/obs/` and `simfhe/workloads/`.
- **Keep the scope exploratory (plan Section 0).** Hardware limits are relaxed, every
  assumption is a named config knob, and trends matter more than exact numbers.
- **Make runs reproducible.** Every run writes its resolved config. Figures come from
  scripts in `experiments/`.
- **Put report results under `results/<experiment>/`** (tracked in git):
  - the config;
  - `summary.json`;
  - the CSVs a figure needs;
  - the figure as PDF;
  - the command that produced them.

  `data/` is for scratch output and is ignored.
- **Write docs in plain ASCII, or LaTeX math where a symbol is needed.** This applies to
  every doc file, including this one, `STATUS.md` and `PLAN.md`. No emoji and no
  Unicode symbols (arrows, check marks, Greek letters, section signs, en dashes).
- **The deadline is the Dec 3 presentation.** Milestone A should be report-ready by
  Dec 1.

## STATUS.md format

Newest entry first:

```
## YYYY-MM-DD HH:MM  <step>  <title>  [done | in progress | blocked]
- Implemented: what now works, in a sentence or two
- Files: paths added or changed
- Tests: command and result (e.g. "pytest: 52 passed")
- Experiments: command, output path, key numbers
- Report-ready: no | yes: <item> -> <files>
- Commit: <hash>
- Open issues / next: ...
```
