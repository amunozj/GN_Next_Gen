"""f57 and f58: does the drift block recover real drift, and what is a gain worth?

Both read committed CSVs rather than recomputing, so a figure and the number
quoted beside it in ``docs/results/step-3-08-drift-recovery.md`` cannot drift apart.

Usage::

    python scripts/run_benchmark_truth.py --scenario S9
    python scripts/analyse_drift_absorption.py --scenario S7 S9
    python scripts/godambe_drift.py --scenario S7
    python scripts/make_step3_drift_recovery_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import drift_recovery_figure, godambe_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    written = []

    observers = args.data / "step3_drift_absorption.csv"
    found = args.data / "step3_drift_recovery.csv"
    gaps = args.data / "step3_benchmark_truth.csv"
    if observers.is_file() and found.is_file():
        written += save_both_modes(
            lambda mode: drift_recovery_figure(
                pd.read_csv(observers),
                pd.read_csv(found),
                pd.read_csv(gaps) if gaps.is_file() else None,
                mode=mode,
            ),
            args.out,
            "f57_drift_recovery",
        )

    godambe = args.data / "step3_godambe.csv"
    if godambe.is_file() and gaps.is_file():
        written += save_both_modes(
            lambda mode: godambe_figure(pd.read_csv(godambe), pd.read_csv(gaps), mode=mode),
            args.out,
            "f58_godambe_expectation",
        )

    if not written:
        raise SystemExit("no inputs on disk; run the measurement scripts first")
    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
