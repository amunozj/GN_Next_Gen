"""The covariance-drift contrast, read off one job instead of two.

**Why this exists.**  ``make_covdrift_coverage_table.py`` reads the re-scored arm
from ``scores_covdrift/`` and its *before* column from the released
``scores/`` -- a GPU refit of 2026-12-02 against CPU cells of 2026-11-25, fitted
either side of ``aa83c6b``.  ``covariance_drift`` is read only after ``theta`` is
final and ``combine_series`` builds ``gn`` from ``theta`` alone, so the flag cannot
move a point estimate; it moved on 51 of 51 worlds.  ``run_cov_pair.py`` refits both
arms in one job, and this reads that job.

Three tables, written to ``docs/results/data/``:

``step3_covpair_coverage.csv``
    Coverage per scenario, arm and nominal level, both arms from one tag.
``step3_covpair_cost.csv``
    Width, CRPS and PIT KS for both arms, with the untouched reference methods
    beside them so the comparison is not NetCal against itself.
``step3_covpair_paired.csv``
    **The table that decides what resolves.**  Every contrast as a paired
    per-world difference with its standard error, so a pooled gap is read against
    its own spread instead of against a threshold.  The point-error row is the
    control: the two arms cannot legitimately differ there, so whatever it shows is
    this job's own fit noise.
``step3_covpair_noise.csv``
    The same control in absolute terms, per world and pooled.

Usage::

    python scripts/make_covpair_table.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.scoring import POOLED_SCENARIOS  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

PAIRED = OUTPUTS / "step2" / "scores_covpair"
RELEASED = OUTPUTS / "step2" / "scores"
CROSS_JOB = OUTPUTS / "step2" / "scores_covdrift"
DATA = DOCS / "results" / "data"

#: The level-block arm and the drift-block arm, in that order.
LEVELS, DRIFT = "NetCal", "NetCal-D"

#: Untouched by this job and carried for scale: the arm NetCal competes with on
#: CRPS, the best published point error, and what covering-by-saying-nothing costs.
REFERENCE = ("CEA17", "HoSc98", "null-prior")

COST_COLUMNS = ("interval_width_90", "crps_yearly", "pit_ks")

#: Identical in exact arithmetic between the two arms; any difference is fit noise.
POINT_COLUMNS = ("bias_yearly", "crmse_yearly")


def _balanced(frame: pd.DataFrame, column: str) -> float:
    """The step's one pooling convention: scenario-balanced, never a row mean."""
    inside = frame[frame["scenario"].isin(POOLED_SCENARIOS)]
    return float(inside.groupby("scenario")[column].mean().mean())


def noise_table(paired: pd.DataFrame) -> pd.DataFrame:
    """What the two arms disagree by where they cannot legitimately disagree."""
    joined = _pair(paired, LEVELS, DRIFT)
    rows = []
    for column in POINT_COLUMNS:
        difference = (joined[f"{column}_levels"] - joined[f"{column}_drift"]).abs()
        rows.append(
            {
                "metric": column,
                "n_worlds": int(len(difference)),
                "n_identical": int((difference == 0).sum()),
                "median_abs_difference": float(difference.median()),
                "max_abs_difference": float(difference.max()),
                "pooled_levels": _balanced(paired[paired["method"] == LEVELS], column),
                "pooled_drift": _balanced(paired[paired["method"] == DRIFT], column),
            }
        )
    out = pd.DataFrame(rows)
    out["pooled_abs_difference"] = (out["pooled_levels"] - out["pooled_drift"]).abs()
    return out


def _pair(frame: pd.DataFrame, left_method: str, right_method: str) -> pd.DataFrame:
    """One row per world, both arms side by side, over the pooled scenarios."""
    inside = frame[frame["scenario"].isin(POOLED_SCENARIOS)]
    key = ["scenario", "seed"]
    left = inside[inside["method"] == left_method].set_index(key).sort_index()
    right = inside[inside["method"] == right_method].set_index(key).sort_index()
    joined = left.join(right, suffixes=("_levels", "_drift"), how="inner")
    if len(joined) != len(left) or len(joined) != len(right):
        raise SystemExit(
            f"{len(left)} {left_method} cells and {len(right)} {right_method} cells matched on "
            f"{len(joined)} worlds; the pairing is incomplete and no contrast is readable."
        )
    return joined


#: |t| above this is a difference the 30 worlds resolve.  Two standard errors,
#: stated before the numbers were seen, and applied to every row alike -- including
#: the point-error control, which is the row that is supposed to fail it.
RESOLVES_AT = 2.0

#: Every contrast the report quotes, paired per world.  The first two are the
#: control: no covariance block can move a point estimate.
PAIRED_METRICS = (
    "crmse_yearly",
    "bias_yearly",
    "coverage_50",
    "coverage_68",
    "coverage_90",
    "coverage_95",
    "interval_width_90",
    "crps_yearly",
)


def paired_table(paired: pd.DataFrame, released: pd.DataFrame, cross: pd.DataFrame):
    """Each contrast as a paired difference, with the spread that reads it.

    **This replaces a threshold that could not have worked.**  The plan priced the
    contrast against a fixed 0.01 on the pooled point error, taken from the one
    number the ``netcalh`` job happened to produce.  A pooled difference has a
    standard error, and that job's 0.001 was 30 per-world differences of median
    0.021 cancelling; it was a coincidence, not a floor.  Here every row carries
    its own.
    """
    rows = []
    for label, frame, left_method, right_method in (
        ("drift block vs level block, one job", paired, LEVELS, DRIFT),
        ("same arm, released vs covdrift job", None, "NetCal", "NetCal"),
    ):
        for metric in PAIRED_METRICS:
            if frame is None:
                left = released[released["method"] == left_method]
                right = cross[cross["method"] == right_method]
                joined = _pair(
                    pd.concat(
                        [left.assign(method="A"), right.assign(method="B")], ignore_index=True
                    ),
                    "A",
                    "B",
                )
            else:
                joined = _pair(frame, left_method, right_method)
            difference = (joined[f"{metric}_drift"] - joined[f"{metric}_levels"]).dropna()
            if difference.empty:
                continue
            se = float(difference.std(ddof=1) / np.sqrt(len(difference)))
            rows.append(
                {
                    "contrast": label,
                    "metric": metric,
                    "n_worlds": int(len(difference)),
                    "mean_difference": float(difference.mean()),
                    "sd_difference": float(difference.std(ddof=1)),
                    "standard_error": se,
                    "t": float(difference.mean() / se) if se else float("nan"),
                    "n_positive": int((difference > 0).sum()),
                    "resolves": bool(abs(difference.mean() / se) > RESOLVES_AT) if se else False,
                }
            )
    return pd.DataFrame(rows)


def coverage_table(paired: Path) -> pd.DataFrame:
    coverage = pd.read_csv(paired / "coverage.csv")
    levels = coverage[coverage["method"] == LEVELS]
    drift = coverage[coverage["method"] == DRIFT]
    merged = levels.merge(drift, on=["scenario", "nominal"], suffixes=("_levels", "_drift"))
    if len(merged) != len(drift):
        raise SystemExit(
            f"{len(drift)} drift-arm coverage rows but {len(merged)} matched the level arm; "
            "a scenario or level is present on one side only."
        )
    merged["deviation_levels"] = merged["empirical_levels"] - merged["nominal"]
    merged["deviation_drift"] = merged["empirical_drift"] - merged["nominal"]
    merged["passes_levels"] = merged["deviation_levels"].abs() <= 0.10
    merged["passes_drift"] = merged["deviation_drift"].abs() <= 0.10
    keep = [
        "scenario",
        "nominal",
        "empirical_levels",
        "deviation_levels",
        "passes_levels",
        "empirical_drift",
        "deviation_drift",
        "passes_drift",
    ]
    return merged[keep].sort_values(["scenario", "nominal"]).reset_index(drop=True)


def cost_table(paired: pd.DataFrame, released: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in COST_COLUMNS:
        value_levels = _balanced(paired[paired["method"] == LEVELS], column)
        value_drift = _balanced(paired[paired["method"] == DRIFT], column)
        rows.append(
            {
                "method": "NetCal (one job)",
                "metric": column,
                "levels": value_levels,
                "drift": value_drift,
                "ratio_drift_over_levels": value_drift / value_levels,
            }
        )
    for method in REFERENCE:
        for column in COST_COLUMNS:
            value = _balanced(released[released["method"] == method], column)
            rows.append(
                {
                    "method": method,
                    "metric": column,
                    "levels": value,
                    "drift": value,
                    "ratio_drift_over_levels": 1.0,
                }
            )
    return pd.DataFrame(rows)


def cross_job_table(paired: pd.DataFrame, released: pd.DataFrame, cross: pd.DataFrame):
    """What the old before/after contrast was worth, now that a clean one exists."""
    rows = []
    for label, frame, method in (
        ("released NetCal, CPU, 2026-11-25, mu=-2.0", released, "NetCal"),
        ("covdrift NetCal, GPU, 2026-12-02, mu=-2.0", cross, "NetCal"),
        ("covpair levels arm, this job", paired, LEVELS),
        ("covpair drift arm, this job", paired, DRIFT),
    ):
        subset = frame[frame["method"] == method]
        rows.append(
            {
                "arm": label,
                "crmse_yearly": _balanced(subset, "crmse_yearly"),
                "bias_yearly": _balanced(subset, "bias_yearly"),
                "coverage_90": _balanced(subset, "coverage_90"),
                "interval_width_90": _balanced(subset, "interval_width_90"),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", default=str(PAIRED))
    parser.add_argument("--released", default=str(RELEASED))
    parser.add_argument("--cross-job", default=str(CROSS_JOB))
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paired = pd.read_csv(Path(args.paired) / "scores.csv")
    released = pd.read_csv(Path(args.released) / "scores.csv")
    cross = pd.read_csv(Path(args.cross_job) / "scores.csv")

    noise = noise_table(paired)
    noise.to_csv(out / "step3_covpair_noise.csv", index=False, lineterminator="\n")
    differences = paired_table(paired, released, cross)
    differences.to_csv(out / "step3_covpair_paired.csv", index=False, lineterminator="\n")
    coverage = coverage_table(Path(args.paired))
    coverage.to_csv(out / "step3_covpair_coverage.csv", index=False, lineterminator="\n")
    cost = cost_table(paired, released)
    cost.to_csv(out / "step3_covpair_cost.csv", index=False, lineterminator="\n")
    arms = cross_job_table(paired, released, cross)
    arms.to_csv(out / "step3_covpair_arms.csv", index=False, lineterminator="\n")

    print("every contrast as a paired per-world difference (|t| > 2 resolves):")
    print(differences.round(4).to_string(index=False))
    print("\nthe same control in absolute terms -- the two arms cannot differ here:")
    print(noise.round(4).to_string(index=False))
    print("\npooled coverage, level block -> drift block (the bar is 0.10 absolute):")
    print(coverage[coverage["scenario"] == "pooled"].round(3).to_string(index=False))
    print("\nthe price, pooled over S2-S4:")
    print(cost.round(3).to_string(index=False))
    print("\nthe same arm across jobs, for what the old contrast was reading:")
    print(arms.round(4).to_string(index=False))
    for name in ("paired", "noise", "coverage", "cost", "arms"):
        print(f"wrote {out / f'step3_covpair_{name}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
