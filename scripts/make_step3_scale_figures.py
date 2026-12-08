"""f64, f65 and f66: does the ridge repair carry from 30 observers to ~355?

The 30-observer measurement is in ``docs/results/step-3-10-the-ridge.md``: the walk's
worst level-drift section has condition 339 and re-centring takes it to 31.  The
same measurement on the benchmark is **not estimable** -- the joint curvature is
indefinite at every one of those fitted points -- so the question is answered by
*fitting* the centred arm there and reading what a non-stationary point still
supports.

All three figures read committed CSVs, so a figure and the number quoted beside it
in ``docs/results/step-3-11-the-ridge-at-scale.md`` cannot drift apart.

Usage::

    python scripts/run_benchmark_truth.py --drift-model centred --scenario S7
    python scripts/analyse_drift_absorption.py --arm centred --scenario S7 S9
    python scripts/make_step3_scale_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import (  # noqa: E402
    scale_excess_figure,
    scale_mode_figure,
    scale_recovery_figure,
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

    arm = pd.read_csv(args.data / "step3_centred_arm.csv")
    walk_observers = pd.read_csv(args.data / "step3_drift_absorption.csv")
    centred_observers = pd.read_csv(args.data / "step3_drift_absorption_centred.csv")
    walk_recovery = pd.read_csv(args.data / "step3_drift_recovery.csv")
    centred_recovery = pd.read_csv(args.data / "step3_drift_recovery_centred.csv")

    written = []
    written += save_both_modes(
        lambda mode: scale_mode_figure(arm, mode=mode), args.out, "f64_scale_mode"
    )
    written += save_both_modes(
        lambda mode: scale_excess_figure(arm, mode=mode), args.out, "f65_scale_excess"
    )
    written += save_both_modes(
        lambda mode: scale_recovery_figure(
            walk_observers, centred_observers, walk_recovery, centred_recovery, mode=mode
        ),
        args.out,
        "f66_scale_recovery",
    )
    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
