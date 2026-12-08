"""f53 and f54: what the ridge removal changed, and what it did not.

Both read committed CSVs rather than recomputing, so the figures and the numbers
quoted beside them in ``docs/results/step-3-06-ridge-removal.md`` cannot drift apart.
``extract_drift_curvature.py`` writes the first two; the calibration gate writes
the third.

Usage::

    python scripts/extract_drift_curvature.py <run-directory>
    python scripts/run_drift_calibration_gate.py
    python scripts/make_step3_ridge_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import calibration_gate_figure, drift_curvature_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    eigenvalues = pd.read_csv(args.data / "step3_drift_eigenvalues.csv")
    careers = pd.read_csv(args.data / "step3_drift_curvature.csv")
    written = save_both_modes(
        lambda mode: drift_curvature_figure(eigenvalues, careers, mode=mode),
        args.out,
        "f53_drift_curvature",
    )
    gate = pd.read_csv(args.data / "step3_drift_calibration.csv")
    written += save_both_modes(
        lambda mode: calibration_gate_figure(gate, mode=mode),
        args.out,
        "f54_calibration_gate",
    )
    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
