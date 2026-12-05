"""Render f77 and f78, the two figures the drift-conversion report rests on.

Both read committed CSVs and nothing else, so neither can show a number no table
carries::

    docs/results/data/step3_drift_elasticity.csv            f77, written by
    docs/results/data/step3_drift_conversion_observers.csv  measure_drift_conversion.py
    docs/results/data/step3_drift_forward_curves.csv        f78, same script
    docs/results/data/step3_drift_forward_scan.csv
    docs/results/data/step3_drift_conversion.csv

Usage::

    python scripts/measure_drift_conversion.py
    python scripts/make_step3_conversion_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import (  # noqa: E402
    drift_elasticity_figure,
    drift_forward_match_figure,
)
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--out", default=str(FIGURES))
    parser.add_argument("--only", nargs="+", default=["f77", "f78"], choices=["f77", "f78"])
    args = parser.parse_args(argv)

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    if "f77" in args.only:
        field = pd.read_csv(data / "step3_drift_elasticity.csv")
        observers = pd.read_csv(data / "step3_drift_conversion_observers.csv")
        written += save_both_modes(
            lambda mode: drift_elasticity_figure(field, observers, mode),
            out,
            "f77_drift_elasticity",
        )

    if "f78" in args.only:
        curves = pd.read_csv(data / "step3_drift_forward_curves.csv")
        scan = pd.read_csv(data / "step3_drift_forward_scan.csv")
        summary = pd.read_csv(data / "step3_drift_conversion.csv")
        written += save_both_modes(
            lambda mode: drift_forward_match_figure(curves, scan, summary, mode),
            out,
            "f78_drift_forward_match",
        )

    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size // 1024} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
