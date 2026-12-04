"""Render f72: observer drift measured from overlapping pairs on the real record.

Reads only the tables the measurement commits, so the figure cannot show a number
no CSV carries::

    docs/results/data/step3_overlap_drift.csv         the fits, per covariate
    docs/results/data/step3_overlap_drift_points.csv  the variogram curves

Usage::

    taskset -c 32-47 python scripts/measure_observer_overlap_drift.py
    python scripts/make_step3_overlap_drift_figure.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import overlap_drift_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)

    fits = pd.read_csv(DATA / "step3_overlap_drift.csv")
    points = pd.read_csv(DATA / "step3_overlap_drift_points.csv")
    written = save_both_modes(
        lambda mode: overlap_drift_figure(points, fits, mode),
        args.out,
        "f72_overlap_drift",
    )
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
