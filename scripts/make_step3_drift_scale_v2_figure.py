"""Render f75: the d_eff curve against the declared scale, and walk against linear.

Reads only the committed arm table::

    docs/results/data/step3_drift_scale_v2.csv

Usage::

    python scripts/summarize_step3_runs.py --roots outputs/step3/drift_scale_v2 \\
        --out docs/results/data/step3_drift_scale_v2.csv
    python scripts/make_step3_drift_scale_v2_figure.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import drift_scale_v2_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)

    arms = pd.read_csv(DATA / "step3_drift_scale_v2.csv")
    written = save_both_modes(
        lambda mode: drift_scale_v2_figure(arms, mode), args.out, "f75_drift_scale_v2"
    )
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
