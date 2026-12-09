"""Render f99 and f100: the OU drift prior and the gates it had to clear.

Reads only committed tables, so neither figure can show a number no CSV carries::

    docs/results/data/step3_drift_correlation_length.csv          G-OU-4, the fits
    docs/results/data/step3_drift_correlation_length_profile.csv  G-OU-4, the RSS profile
    docs/results/data/step3_overlap_drift_points.csv              the pair curve
    docs/results/data/step3_ou_prior_arms.csv                     G-OU-1 and G-OU-3

Usage::

    python scripts/measure_drift_correlation_length.py
    python scripts/make_step3_ou_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import (  # noqa: E402
    drift_correlation_length_figure,
    ou_conditioning_figure,
)
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)

    fits = pd.read_csv(DATA / "step3_drift_correlation_length.csv")
    profile = pd.read_csv(DATA / "step3_drift_correlation_length_profile.csv")
    points = pd.read_csv(DATA / "step3_overlap_drift_points.csv")
    arms = pd.read_csv(DATA / "step3_ou_prior_arms.csv")

    written = save_both_modes(
        lambda mode: drift_correlation_length_figure(profile, fits, points, mode),
        args.out,
        "f99_drift_correlation_length",
    )
    written += save_both_modes(
        lambda mode: ou_conditioning_figure(arms, mode),
        args.out,
        "f100_ou_conditioning",
    )
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
