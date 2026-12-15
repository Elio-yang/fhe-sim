"""Render independent plots for all numerical figures and the switch controls."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "acm-template"
MODULES = ("validation", "suite_bars", "system_plots", "trace_plot")
FIGURES = {
    4: "validation",
    5: "phases",
    6: "trace",
    7: "scaling",
    8: "suite",
    9: "applications",
    11: "width",
    12: "grid",
    13: "moves",
    14: "restore",
    15: "overlap",
    16: "capacity",
    17: "slots",
    18: "budget",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "build/plots")
    args = parser.parse_args()
    source, out = args.results.resolve(), args.out.resolve()
    for reference in (ROOT / "results", source, PAPER):
        if out == reference or reference in out.parents:
            parser.error("Use an output directory outside the paper and input data")
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs"
    env = dict(os.environ, PLOT_INPUT_DIR=str(inputs), PLOT_CHECK_DIR=str(out))
    env.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))

    def run(script, *args):
        subprocess.run([sys.executable, script, *args], cwd=ROOT, env=env, check=True)

    run(PAPER / "scripts/refresh_data.py", "--results", source, "--dest", inputs)
    for module in MODULES:
        run(PAPER / "figures/gen" / (module + ".py"))
    run(
        ROOT / "scripts/control_table.py",
        "--results",
        source,
        "--out",
        out / "controls.tex",
    )
    if (out / "controls.tex").read_bytes() != (
        PAPER / "tables/controls.tex"
    ).read_bytes():
        raise SystemExit("Regenerated switch-control values differ from Table 3.")
    for index, stem in FIGURES.items():
        path = out / f"paper_{stem}.pdf"
        if not path.read_bytes().startswith(b"%PDF"):
            raise SystemExit(f"Could not render Figure {index} at {path}")
        print(f"Fig. {index:2}  {path.name}")
    print(f"PASS: {len(FIGURES)} numerical figures and Table 3 in {out}")


if __name__ == "__main__":
    main()
