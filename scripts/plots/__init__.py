"""Plot inputs and destinations supplied by scripts/plot_results.py."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("SIMFHE_RESULTS_DIR", ROOT / "results"))
OUT = Path(os.environ.get("SIMFHE_PLOT_DIR", ROOT / "build/plots"))
