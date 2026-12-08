"""Render f74: the drift signal against the composition confound.

Reads only committed tables::

    docs/results/data/step3_drift_cohort_synthetic.csv   the planted control
    docs/results/data/step3_overlap_drift_cohort.csv     the real record

Usage::

    python scripts/make_step3_cohort_synthetic.py
    taskset -c 40-55 env JAX_PLATFORMS=cpu python scripts/measure_drift_cohort.py
    python scripts/make_step3_drift_cohort_figure.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import drift_cohort_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)

    synthetic = pd.read_csv(DATA / "step3_drift_cohort_synthetic.csv")
    record = pd.read_csv(DATA / "step3_overlap_drift_cohort.csv")
    written = save_both_modes(
        lambda mode: drift_cohort_figure(synthetic, record, mode),
        args.out,
        "f74_drift_cohort",
    )
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
