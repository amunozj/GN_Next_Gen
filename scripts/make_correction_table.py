#!/usr/bin/env python
"""The acceptance card under ``corr-neither`` against ``corr-both``.

Batch C of the step-3-24 plan: 51 released worlds x {NetCal, NetCal-M} x two
tagged arms, both refitted in one batch so neither is scored against the
released grid.

**Pooled from ``scores.csv``, not from ``headline_reported.csv``.**  The scorer
writes its ``--tag`` into the ``perturbation`` column, and ``headline_scores``
drops every row with a non-empty ``perturbation`` as a structural-ensemble row --
so a tagged arm's headline tables come out empty.  Every tagged re-score on disk
has that shape (covdrift, netcalh, covpair, breaks), and the convention those
reports used is the one used here: :func:`_balanced`, a scenario-balanced mean
over ``POOLED_SCENARIOS``, taken straight from the per-cell table.

The paired difference is reported beside the pooled one.  The two arms are
refits of the same 51 worlds, so pairing removes the world-to-world variance
that otherwise swamps a small change -- and the sign test beside it needs no
distributional assumption at all.

Usage::

    python scripts/make_correction_table.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.scoring import POOLED_SCENARIOS  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

NEITHER = OUTPUTS / "step2" / "scores-corr-neither"
BOTH = OUTPUTS / "step2" / "scores-corr-both"
DATA = DOCS / "results" / "data"

METHODS = ("NetCal", "NetCal-M")

#: Card metrics that are read straight off a cell, with whether lower is better.
DIRECT = {
    "crmse_yearly": True,
    "bias_yearly": None,
    "interval_width_90": True,
    "crps_yearly": True,
    "acuity_rmse": True,
}
#: Coverage is scored as |empirical - nominal|, which is what the card's bar is.
COVERAGE = {"coverage_50": 0.50, "coverage_68": 0.68, "coverage_90": 0.90, "coverage_95": 0.95}


def _balanced(frame: pd.DataFrame, column: str) -> float:
    """The step's one pooling convention: scenario-balanced, never a row mean."""
    inside = frame[frame["scenario"].isin(POOLED_SCENARIOS)]
    return float(inside.groupby("scenario")[column].mean().mean())


def _cells(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path / "scores.csv")
    for metric, nominal in COVERAGE.items():
        frame[f"{metric}_error"] = (frame[metric] - nominal).abs()
    return frame


def compare(method: str, neither: pd.DataFrame, both: pd.DataFrame) -> list[dict]:
    left = neither[neither["method"] == method]
    right = both[both["method"] == method]
    key = ["scenario", "seed"]
    metrics = list(DIRECT) + [f"{m}_error" for m in COVERAGE]
    paired = (
        left[left["scenario"].isin(POOLED_SCENARIOS)]
        .set_index(key)
        .sort_index()
        .join(
            right[right["scenario"].isin(POOLED_SCENARIOS)].set_index(key).sort_index(),
            suffixes=("_neither", "_both"),
            how="inner",
        )
    )
    rows = []
    for metric in metrics:
        before, after = _balanced(left, metric), _balanced(right, metric)
        difference = paired[f"{metric}_both"].to_numpy(dtype=float) - paired[
            f"{metric}_neither"
        ].to_numpy(dtype=float)
        good = np.isfinite(difference)
        difference = difference[good]
        rows.append(
            {
                "method": method,
                "metric": metric,
                "pooled_neither": before,
                "pooled_both": after,
                "pooled_delta": after - before,
                "pooled_rel_delta": (after - before) / abs(before) if before else float("nan"),
                "n_paired": int(len(difference)),
                "median_paired_delta": float(np.median(difference)) if len(difference) else np.nan,
                # Distribution-free: how often the corrected arm is the smaller of
                # the two on the same world.  5% of 30 is 1.5, so a split near
                # 15-15 is no change whatever the pooled means do.
                "n_worlds_better": int((difference < 0).sum()),
                "n_worlds_worse": int((difference > 0).sum()),
                # Two-sided sign test on the paired difference.  **Eighteen of
                # these are computed, so one below 0.05 is the expected haul from
                # noise alone** -- read the column as a whole, not row by row.
                "p_sign": float(
                    binomtest(
                        int((difference < 0).sum()),
                        int((difference != 0).sum()),
                        0.5,
                    ).pvalue
                )
                if (difference != 0).any()
                else float("nan"),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    for path in (NEITHER, BOTH):
        if not (path / "scores.csv").is_file():
            print(f"missing {path / 'scores.csv'}; run score_benchmark.py --tag first")
            return 1
    neither, both = _cells(NEITHER), _cells(BOTH)

    rows: list[dict] = []
    for method in METHODS:
        rows += compare(method, neither, both)
    frame = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "step3_corr_card.csv", index=False, lineterminator="\n")

    pd.set_option("display.width", 220)
    print(
        f"pooled over {tuple(POOLED_SCENARIOS)}, scenario-balanced; paired over the same worlds\n"
    )
    print(
        frame[
            [
                "method",
                "metric",
                "pooled_neither",
                "pooled_both",
                "pooled_rel_delta",
                "n_worlds_better",
                "n_worlds_worse",
                "p_sign",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nwrote {out / 'step3_corr_card.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
