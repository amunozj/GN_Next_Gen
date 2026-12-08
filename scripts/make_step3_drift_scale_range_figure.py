"""Render f73: the declared scale's effect inside the defensible range.

Reads only committed tables, so the figure cannot show a number no CSV carries::

    docs/results/data/step3_drift_scale_range.csv      the four arms
    docs/results/data/step3_drift_reproducibility.csv  the same arms, refitted
    docs/results/data/step3_overlap_drift.csv          the measured scale

Usage::

    python scripts/summarize_step3_runs.py --roots outputs/step3/drift_scale_range \\
        --out docs/results/data/step3_drift_scale_range.csv
    python scripts/make_step3_drift_reproducibility.py
    python scripts/make_step3_drift_scale_range_figure.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import drift_scale_range_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)

    arms = pd.read_csv(DATA / "step3_drift_scale_range.csv")
    repro = pd.read_csv(DATA / "step3_drift_reproducibility.csv")
    measured = pd.read_csv(DATA / "step3_overlap_drift.csv")
    written = save_both_modes(
        lambda mode: drift_scale_range_figure(arms, repro, measured, mode),
        args.out,
        "f73_drift_scale_range",
    )
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
