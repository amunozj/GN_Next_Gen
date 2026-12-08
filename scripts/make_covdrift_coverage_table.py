"""Put the covariance-fix re-score beside the released grid, as one table.

**What this measures, and what it cannot.** Step 3's verification says coverage
cannot be judged at all until the mode is a mode, and the mode is still not
reached.  So this is a *change*, not a level: the released NetCal arms built
their Godambe sandwich over ``level_block_indices`` alone, leaving all 4,170
drift parameters of a benchmark world outside the covariance; the re-score adds
that block
(``--covariance-drift``) and changes nothing else.  Two diagnosed worlds said
90% coverage would move 0.549 -> 0.863 and 0.379 -> 0.922.  This asks whether
that holds over 51.

The released cells are **not re-fitted**: the re-score wrote every cell under
``seed-NNNN__covdrift/``, so the eleven baselines' files are the same bytes they
were, which is what makes the before column a fair comparison rather than a
second measurement.

Writes ``docs/results/data/step3_covdrift_coverage.csv`` -- one row per
(scenario, method, nominal) with the empirical coverage before and after and
both deviations -- and ``step3_covdrift_cost.csv``, the price in interval width,
CRPS and PIT KS, with the baselines' own values beside it so the comparison is
not NetCal against itself.

Usage::

    python scripts/make_covdrift_coverage_table.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

RELEASED = OUTPUTS / "step2" / "scores"
RESCORED = OUTPUTS / "step2" / "scores_covdrift"
DATA = DOCS / "results" / "data"

#: The two arms the re-score covers.  ``NetCal-H`` is out of scope here -- it was
#: measured separately on 2026-12-04 (report 16), on its own co-fitted pair, and
#: the H^-1 x covariance-drift cell is deliberately not crossed with this one.
#: The eleven baselines are untouched by construction.
ARMS = ("NetCal", "NetCal-M")

#: The pool every Step 2 and Step 3 number is quoted on: S1 is a different span
#: and S5 has detection off, so neither is a test of calibration.
POOL = ("S2", "S3", "S4")

#: Reference methods for the cost table.  ``CEA17`` because it is the arm NetCal
#: is actually competing with on CRPS, and ``null-prior`` because it is what
#: covering-by-being-uninformative looks like.
REFERENCE = ("CEA17", "HoSc98", "null-prior")

COST_COLUMNS = ("interval_width_90", "crps_yearly", "pit_ks")


def coverage_table(released: Path, rescored: Path) -> pd.DataFrame:
    before = pd.read_csv(released / "coverage.csv")
    after = pd.read_csv(rescored / "coverage.csv")
    before = before[before["method"].isin(ARMS)]
    merged = before.merge(
        after, on=["scenario", "method", "nominal"], suffixes=("_before", "_after")
    )
    if len(merged) != len(after):
        raise SystemExit(
            f"{len(after)} re-scored coverage rows but {len(merged)} matched the released "
            "table; a scenario or level is present on one side only and the before/after "
            "pairing would be silently incomplete."
        )
    merged["deviation_before"] = merged["empirical_before"] - merged["nominal"]
    merged["deviation_after"] = merged["empirical_after"] - merged["nominal"]
    merged["passes_before"] = merged["deviation_before"].abs() <= 0.10
    merged["passes_after"] = merged["deviation_after"].abs() <= 0.10
    return merged.sort_values(["scenario", "method", "nominal"]).reset_index(drop=True)


def cost_table(released: Path, rescored: Path) -> pd.DataFrame:
    before = pd.read_csv(released / "scores.csv")
    after = pd.read_csv(rescored / "scores.csv")
    before = before[before["scenario"].isin(POOL)]
    after = after[after["scenario"].isin(POOL)]

    rows = []
    for method in ARMS:
        for column in COST_COLUMNS:
            value_before = before.loc[before["method"] == method, column].mean()
            value_after = after.loc[after["method"] == method, column].mean()
            rows.append(
                {
                    "method": method,
                    "metric": column,
                    "before": value_before,
                    "after": value_after,
                    "ratio_after_over_before": value_after / value_before,
                }
            )
    # The reference arms have one value each: they were not re-scored, because
    # nothing about them changed.  Carried in the same table so a reader comparing
    # NetCal's new width against CEA17's does not have to open a second file.
    for method in REFERENCE:
        for column in COST_COLUMNS:
            value = before.loc[before["method"] == method, column].mean()
            rows.append(
                {
                    "method": method,
                    "metric": column,
                    "before": value,
                    "after": value,
                    "ratio_after_over_before": 1.0,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", default=str(RELEASED))
    parser.add_argument("--rescored", default=str(RESCORED))
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    coverage = coverage_table(Path(args.released), Path(args.rescored))
    coverage.to_csv(out / "step3_covdrift_coverage.csv", index=False, lineterminator="\n")
    cost = cost_table(Path(args.released), Path(args.rescored))
    cost.to_csv(out / "step3_covdrift_cost.csv", index=False, lineterminator="\n")

    print(f"wrote {out / 'step3_covdrift_coverage.csv'}  ({len(coverage)} rows)")
    print(f"wrote {out / 'step3_covdrift_cost.csv'}  ({len(cost)} rows)\n")

    pooled = coverage[coverage["scenario"] == "pooled"]
    show = pooled[
        [
            "method",
            "nominal",
            "empirical_before",
            "deviation_before",
            "empirical_after",
            "deviation_after",
        ]
    ]
    print("pooled coverage, before -> after (the bar is 0.10 absolute):")
    print(show.round(3).to_string(index=False))
    print("\nlevels inside the bar, of four:")
    for method, block in pooled.groupby("method"):
        print(
            f"  {method:9s} before {int(block['passes_before'].sum())}  "
            f"after {int(block['passes_after'].sum())}"
        )
    print("\nthe price, pooled over S2-S4:")
    print(cost.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
