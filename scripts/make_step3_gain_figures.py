"""f59 and f60: what the gain is made of, and whether a real mode removes it.

Both read committed CSVs, so a figure and the number quoted beside it in
``docs/results/step-3-09-where-the-gain-lives.md`` cannot drift apart.

Usage::

    python scripts/localize_gain.py --scenario S7 S9
    python scripts/small_scale_arms.py --seeds 1 2 3 4 5 6 7 8 9 10
    python scripts/make_step3_gain_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import gain_decomposition_figure, small_scale_figure  # noqa: E402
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

    terms = args.data / "step3_gain_terms.csv"
    observers = args.data / "step3_gain_observers.csv"
    if terms.is_file() and observers.is_file():
        written += save_both_modes(
            lambda mode: gain_decomposition_figure(
                pd.read_csv(terms), pd.read_csv(observers), mode=mode
            ),
            args.out,
            "f59_gain_decomposition",
        )

    arms = args.data / "step3_small_scale_arms.csv"
    ratios = args.data / "step3_small_scale_ratios.csv"
    if arms.is_file():
        written += save_both_modes(
            lambda mode: small_scale_figure(
                pd.read_csv(arms),
                pd.read_csv(ratios) if ratios.is_file() else None,
                mode=mode,
            ),
            args.out,
            "f60_small_scale_arms",
        )

    if not written:
        raise SystemExit("no inputs on disk; run the measurement scripts first")
    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
