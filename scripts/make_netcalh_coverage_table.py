"""Price the Godambe correction: the sandwich against the plain Hessian inverse.

``NetCal`` expands its covariance from the Godambe sandwich ``V``; ``NetCal-H``
is the same fit reading the naive ``H^-1`` instead
(``inference/composite.py:698`` against ``:739``, selected by
``expand_covariance(..., which=)``).  Both are computed on **every** fit, so the
two arms differ in one line and nothing else.  Until now "the Godambe correction
was necessary" was an argument from a small-network measurement rather than a
benchmark result.

**Both arms were re-fitted together**, 51 worlds x 2 methods = 102 cells under
``seed-NNNN__netcalh/``, because the released ``NetCal`` cells are from
2026-11-25, were CPU-pinned, and carry no ``ensemble`` key at all.  Scoring the
new ``NetCal-H`` against them would have measured "H^-1 now against V three
weeks ago on another device", and the same arm's mean moves 6.7% between CPU and
GPU (``step3_device_probe.csv``).  The released cells are left untouched; the
``_released`` column here is for context only and is **not** the comparison.

**The convergence disclaimer applies here exactly as it does to every other
NetCal coverage number**: Step 3's verification says coverage cannot be judged
at all until the mode is a mode, and the mode is not reached.  This is a
contrast between two covariances computed at the same point, not a statement
that either is calibrated.

Writes ``docs/results/data/step3_netcalh_coverage.csv`` and
``step3_netcalh_cost.csv``.

Usage::

    python scripts/make_netcalh_coverage_table.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

RESCORED = OUTPUTS / "step2" / "scores_netcalh"
RELEASED = OUTPUTS / "step2" / "scores"
DATA = DOCS / "results" / "data"

#: The two arms, co-fitted.  ``NetCal`` is the sandwich, ``NetCal-H`` the naive
#: inverse Hessian.
ARMS = ("NetCal", "NetCal-H")

#: The pool every Step 2 and Step 3 number is quoted on: S1 is a different span
#: and S5 has detection off, so neither is a test of calibration.
POOL = ("S2", "S3", "S4")

COST_COLUMNS = ("interval_width_90", "crps_yearly", "pit_ks")

#: The deviation bar this project already uses for coverage, everywhere.
DEVIATION_BAR = 0.10


def coverage_table(rescored: Path, released: Path) -> pd.DataFrame:
    """Both arms side by side, from the **same** scoring directory."""
    scored = pd.read_csv(rescored / "coverage.csv")
    sandwich = scored[scored["method"] == "NetCal"].drop(columns=["method"])
    naive = scored[scored["method"] == "NetCal-H"].drop(columns=["method"])
    merged = sandwich.merge(naive, on=["scenario", "nominal"], suffixes=("_sandwich", "_naive"))
    if len(merged) != len(naive):
        raise SystemExit(
            f"{len(naive)} naive rows but {len(merged)} paired with a sandwich row; a "
            "scenario or level is present on one side only and the pairing would be "
            "silently incomplete."
        )

    # Context only: the released NetCal, fitted three weeks earlier on CPU.
    old = pd.read_csv(released / "coverage.csv")
    old = old[old["method"] == "NetCal"][["scenario", "nominal", "empirical"]]
    old = old.rename(columns={"empirical": "empirical_released"})
    merged = merged.merge(old, on=["scenario", "nominal"], how="left")

    merged["deviation_sandwich"] = merged["empirical_sandwich"] - merged["nominal"]
    merged["deviation_naive"] = merged["empirical_naive"] - merged["nominal"]
    merged["deficit"] = merged["empirical_sandwich"] - merged["empirical_naive"]
    merged["ratio_sandwich_over_naive"] = merged["empirical_sandwich"] / merged["empirical_naive"]
    merged["passes_sandwich"] = merged["deviation_sandwich"].abs() <= DEVIATION_BAR
    merged["passes_naive"] = merged["deviation_naive"].abs() <= DEVIATION_BAR
    return merged.sort_values(["scenario", "nominal"]).reset_index(drop=True)


def method_spread(released: Path, nominal: float = 0.90) -> pd.DataFrame:
    """The grid's own method-to-method spread, read three ways.

    The pre-committed criterion said the correction is called necessary if the
    naive arm's coverage falls below the sandwich's "by more than the grid's own
    method-to-method spread".  **That bar does not name a statistic**, and the
    three natural readings do not agree -- a criterion defect under
    [ADR-013](../docs/06_decisions/ADR-013-gate-design-at-one-core-count.md)
    rule 1, recorded here rather than resolved by choosing the flattering one.
    The nine non-NetCal methods are used, because NetCal and NetCal-M are the
    thing being measured.
    """
    coverage = pd.read_csv(released / "coverage.csv")
    pooled = coverage[(coverage["scenario"] == "pooled") & (coverage["nominal"] == nominal)]
    others = pooled[~pooled["method"].isin(("NetCal", "NetCal-M"))]["empirical"].dropna()
    return pd.DataFrame(
        [
            {"reading": "range", "value": float(others.max() - others.min()), "n": len(others)},
            {"reading": "sd", "value": float(others.std(ddof=1)), "n": len(others)},
            {
                "reading": "iqr",
                "value": float(others.quantile(0.75) - others.quantile(0.25)),
                "n": len(others),
            },
        ]
    )


def cost_table(rescored: Path) -> pd.DataFrame:
    scores = pd.read_csv(rescored / "scores.csv")
    scores = scores[scores["scenario"].isin(POOL)]
    rows = []
    for column in COST_COLUMNS:
        sandwich = scores.loc[scores["method"] == "NetCal", column].mean()
        naive = scores.loc[scores["method"] == "NetCal-H", column].mean()
        rows.append(
            {
                "metric": column,
                "sandwich": sandwich,
                "naive": naive,
                "ratio_sandwich_over_naive": sandwich / naive,
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescored", default=str(RESCORED))
    parser.add_argument("--released", default=str(RELEASED))
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    coverage = coverage_table(Path(args.rescored), Path(args.released))
    coverage.to_csv(out / "step3_netcalh_coverage.csv", index=False, lineterminator="\n")
    cost = cost_table(Path(args.rescored))
    cost.to_csv(out / "step3_netcalh_cost.csv", index=False, lineterminator="\n")
    spread = method_spread(Path(args.released))
    spread.to_csv(out / "step3_netcalh_method_spread.csv", index=False, lineterminator="\n")

    print(f"wrote {out / 'step3_netcalh_coverage.csv'}  ({len(coverage)} rows)")
    print(f"wrote {out / 'step3_netcalh_cost.csv'}  ({len(cost)} rows)")
    print(f"wrote {out / 'step3_netcalh_method_spread.csv'}  ({len(spread)} rows)\n")

    pooled = coverage[coverage["scenario"] == "pooled"]
    print("pooled coverage, sandwich against naive (the deviation bar is 0.10):")
    print(
        pooled[
            [
                "nominal",
                "empirical_sandwich",
                "deviation_sandwich",
                "empirical_naive",
                "deviation_naive",
                "deficit",
                "ratio_sandwich_over_naive",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    ok_sandwich = int(pooled["passes_sandwich"].sum())
    ok_naive = int(pooled["passes_naive"].sum())
    print(
        f"\nlevels inside the {DEVIATION_BAR:.2f} bar, of four: "
        f"sandwich {ok_sandwich}  naive {ok_naive}"
    )

    deficit_90 = float(pooled.loc[pooled["nominal"] == 0.90, "deficit"].iloc[0])
    print(f"\nthe pre-committed criterion, read three ways (deficit at 90% = {deficit_90:.4f}):")
    for row in spread.itertuples():
        verdict = "necessary" if deficit_90 > row.value else "NOT met"
        print(
            f"  spread as {row.reading:5s} = {row.value:.4f}  ->  {verdict}"
            f"   ({deficit_90 / row.value:.2f}x)"
        )
    print("  the three readings disagree: recorded as a criterion defect, not resolved here.")

    print("\nthe price, pooled over S2-S4:")
    print(cost.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
