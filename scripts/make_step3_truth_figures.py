"""f55 and f56: the truth comparison, and what the drift absorbs where there is none.

Both read committed CSVs rather than recomputing, so a figure and the number
quoted beside it in ``docs/results/step-3-07-benchmark-truth.md`` cannot drift
apart.  f55 additionally needs the full objective matrix, which is per-world JSON
rather than a column, so it is loaded from the run directory.

Usage::

    python scripts/run_benchmark_truth.py --scenario S7
    python scripts/analyse_drift_absorption.py
    python scripts/make_step3_truth_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402
from gn_next_gen.viz.network import drift_absorption_figure, truth_comparison_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"
RUNS = OUTPUTS / "step3" / "benchmark_truth"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="S7")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    written = []

    comparison = args.data / "step3_benchmark_truth.csv"
    if comparison.is_file():
        table = pd.read_csv(comparison)
        # The objective ladder lives in the per-world JSON, not in the flat CSV.
        table["objectives"] = [
            json.loads(
                (
                    args.runs / row["scenario"] / f"seed-{int(row['seed'])}" / "comparison.json"
                ).read_text()
            )["objectives"]
            for _, row in table.iterrows()
        ]
        written += save_both_modes(
            lambda mode: truth_comparison_figure(table, mode=mode),
            args.out,
            "f55_truth_comparison",
        )

    observers = args.data / "step3_drift_absorption.csv"
    ranking = args.data / "step3_drift_absorption_scores.csv"
    walk = args.data / "step3_drift_absorption_walk.csv"
    if observers.is_file() and ranking.is_file():
        written += save_both_modes(
            lambda mode: drift_absorption_figure(
                pd.read_csv(observers),
                pd.read_csv(ranking),
                pd.read_csv(walk) if walk.is_file() else None,
                mode=mode,
            ),
            args.out,
            "f56_drift_absorption",
        )

    if not written:
        raise SystemExit("no inputs on disk; run run_benchmark_truth.py first")
    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
