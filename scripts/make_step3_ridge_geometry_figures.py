"""f61, f62 and f63: where the level-drift ridge runs, and what flattens it.

Named for the *geometry*, not the ridge, because ``make_step3_ridge_figures.py``
already exists and draws f53 and f54 for the ridge-**removal** work.  Two different
measurements, two scripts.

All three read committed CSVs, so a figure and the number quoted beside it in
``docs/results/step-3-10-the-ridge.md`` cannot drift apart.

Usage::

    python scripts/ridge_geometry.py --bed small --arms walk centred --seeds N
    python scripts/ridge_geometry.py --bed benchmark
    python scripts/ridge_geometry.py --collate outputs/step3/ridge
    python scripts/make_step3_ridge_geometry_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import (  # noqa: E402
    ridge_content_figure,
    ridge_pricing_figure,
    ridge_spectrum_figure,
)
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    geometry = pd.read_csv(args.data / "step3_ridge_geometry.csv")
    directions = pd.read_csv(args.data / "step3_ridge_directions.csv")
    pricing = pd.read_csv(args.data / "step3_ridge_pricing.csv")

    observers = args.data / "step3_gain_observers.csv"
    gain = pd.read_csv(observers) if observers.is_file() else None

    written = []
    written += save_both_modes(
        lambda mode: ridge_spectrum_figure(geometry, directions, mode=mode),
        args.out,
        "f61_ridge_spectrum",
    )
    # **f62 and f63 are small worlds only, and that is a decision not an omission.**
    # The benchmark's joint curvature is indefinite -- ~99% of each block's mass
    # is non-positive -- so its singular values come back above 1 and its
    # singular vectors are not the canonical directions of anything.  Their ramp
    # fractions and observer shares would plot perfectly happily and mean
    # nothing.  f61's third panel is where the benchmark appears, because there
    # the failure is the measurement.
    small = geometry[geometry["bed"] == "small"]
    written += save_both_modes(
        lambda mode: ridge_content_figure(
            small, directions[directions["bed"] == "small"], gain, mode=mode
        ),
        args.out,
        "f62_ridge_content",
    )
    written += save_both_modes(
        lambda mode: ridge_pricing_figure(pricing[pricing["bed"] == "small"], small, mode=mode),
        args.out,
        "f63_ridge_pricing",
    )
    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
