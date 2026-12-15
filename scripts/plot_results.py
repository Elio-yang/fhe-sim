"""Generate the CKKS performance plots, bootstrap timeline and control table."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.control_table import render

MODULES = ("validation", "suite_bars", "system_plots", "trace_plot")
PLOTS = (
    "validation",
    "phases",
    "trace",
    "scaling",
    "suite",
    "applications",
    "width",
    "grid",
    "moves",
    "restore",
    "overlap",
    "capacity",
    "slots",
    "budget",
)
CONTROLS = Path("switch_budget/controls.csv")


def control_table(source):
    """Check the displayed savings against the reference run before exporting."""
    text = render(source / CONTROLS)
    if text != render(ROOT / "results" / CONTROLS):
        raise ValueError("Switch savings differ from the reference controls")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "build/plots")
    args = parser.parse_args(argv)
    source, out = args.results.resolve(), args.out.resolve()
    for reference in (ROOT / "results", source):
        if out == reference or reference in out.parents or out in reference.parents:
            parser.error("Choose a plot directory separate from the input data")
    if not (source / CONTROLS).is_file():
        parser.error(f"Missing {source / CONTROLS}. Supply reference or full results.")
    table = control_table(source)
    out.mkdir(parents=True, exist_ok=True)
    # Keep each renderer's matplotlib settings isolated. A previous plot must
    # never satisfy a file check when the current run failed to generate it.
    with TemporaryDirectory(dir=out) as tmp:
        env = dict(os.environ, SIMFHE_RESULTS_DIR=str(source), SIMFHE_PLOT_DIR=tmp)
        env.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
        for module in MODULES:
            subprocess.run(
                [sys.executable, "-m", "scripts.plots." + module],
                cwd=ROOT,
                env=env,
                check=True,
            )
        for stem in PLOTS:
            path = Path(tmp) / f"{stem}.pdf"
            with path.open("rb") as f:
                if f.read(5) != b"%PDF-":
                    raise ValueError(f"Invalid plot {path.name}")
        (Path(tmp) / "controls.tex").write_text(table)
        for path in sorted(Path(tmp).iterdir()):
            path.replace(out / path.name)
            print(path.name)
    print(f"PASS: {len(PLOTS)} plots, timeline and switch controls in {out}")


if __name__ == "__main__":
    main()
