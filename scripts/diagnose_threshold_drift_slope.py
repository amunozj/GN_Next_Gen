#!/usr/bin/env python
"""Is "coarse observers drift more" a property of the record, or of the estimator?

The 2x2 (ADR-016) found the fitted drift rising with the observer's own
threshold, which is the opposite of what a linear step assumes.  Before that can
mean anything, two things have to be ruled out.

**The space.**  ``observers.parquet``'s ``drift_log_range`` is the range of
``log_r``, the log *rate ratio* -- count space.  The model's ``sigma`` lives in
log *threshold*.  The two differ by the detection table's elasticity, which is
itself a rising function of threshold (``+0.66`` over the deployed table), so a
slope read off ``drift_log_range`` carries that ``+0.66`` whether or not any
observer drifts.  ``slots.parquet`` carries ``threshold_msh`` per slot, so the
threshold-space range is available and is what this reads.  ADR-014 rule 1 is
exactly this mistake, and it was made again here.

**The null.**  S7 plants ``drift_sigma = 0`` for every observer and no breaks, so
any slope fitted there is the estimator talking to itself.  S9 plants drift drawn
independently of threshold, so its true slope is 0 too.  Four planted worlds with
a known answer of zero bound what the estimator manufactures, and the record's
reading is only interesting if it sits outside that.

Usage::

    python scripts/diagnose_threshold_drift_slope.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark import store  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

#: The planted worlds with a fitted cell on disk and a true slope of zero.
NULL_WORLDS = (("S7", 20268122), ("S7", 20268123), ("S9", 20268122), ("S9", 20268123))
RECORD_ARMS = ("A-walk-500", "A-walk-200", "A-linear-500", "A-linear-200")


def _slope(threshold: np.ndarray, span: np.ndarray, n_slots: np.ndarray) -> tuple[float, float]:
    """``d log(span) / d log(threshold)``, career length controlled.

    ``log n_slots`` is in the design because a *range* grows with how many times
    you look, and leaving it out charges that growth to the threshold.
    """
    y = np.log(span)
    design = np.column_stack([np.ones(len(y)), np.log(threshold), np.log(n_slots)])
    good = np.isfinite(y) & np.isfinite(design).all(axis=1)
    y, design = y[good], design[good]
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    dof = len(y) - design.shape[1]
    errors = np.sqrt(np.diag(np.linalg.inv(design.T @ design)) * float(residual @ residual) / dof)
    return float(beta[1]), float(errors[1])


def _spans(slots: pd.DataFrame) -> pd.DataFrame:
    """Per station: the career range of log threshold, and of log rate."""
    grouped = slots.groupby("station").agg(
        log_threshold_range=(
            "threshold_msh",
            lambda v: float(np.log(v.max()) - np.log(v.min())),
        ),
        log_rate_range=("log_r", lambda v: float(v.max() - v.min())),
        threshold_msh=("threshold_msh", "median"),
        n_slots=("year", "size"),
    )
    return grouped.reset_index()


def null_rows() -> list[dict]:
    rows = []
    for scenario, seed in NULL_WORLDS:
        cell = OUTPUTS / "step3" / "benchmark_truth" / scenario / f"seed-{seed}" / "free"
        if not (cell / "slots.parquet").is_file():
            continue
        spans = _spans(pd.read_parquet(cell / "slots.parquet"))
        truth = store.read_sealed_parameters(scenario, seed)[
            ["station", "base_threshold_msh", "drift_sigma"]
        ]
        merged = spans.merge(truth, on="station", how="inner")
        merged = merged[(merged["n_slots"] > 1) & (merged["log_threshold_range"] > 0)]
        if len(merged) < 30:
            continue
        # Against the observer's **true** threshold, not the fitted one: a fitted
        # threshold shares its error with the fitted drift, which would correlate
        # the two sides of the regression on its own.
        beta, error = _slope(
            merged["base_threshold_msh"].to_numpy(dtype=float),
            merged["log_threshold_range"].to_numpy(dtype=float),
            merged["n_slots"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "world": f"{scenario}/{seed}",
                "kind": "planted null",
                "true_slope": 0.0,
                "planted_drift_sigma_max": float(merged["drift_sigma"].max()),
                "n_stations": int(len(merged)),
                "slope_log_threshold": beta,
                "slope_se": error,
                "sigmas_from_truth": beta / error,
            }
        )
    return rows


def record_rows(arms: tuple[str, ...]) -> list[dict]:
    rows = []
    for arm in arms:
        base = OUTPUTS / "step3" / "runs" / arm
        if not (base / "slots.parquet").is_file():
            continue
        spans = _spans(pd.read_parquet(base / "slots.parquet"))
        observers = pd.read_parquet(base / "observers.parquet")
        if "reached" in observers:
            spans = spans[spans["station"].isin(observers.loc[observers["reached"], "station"])]
        spans = spans[(spans["n_slots"] > 1) & (spans["log_threshold_range"] > 0)]
        if len(spans) < 30:
            continue
        threshold = spans["threshold_msh"].to_numpy(dtype=float)
        n_slots = spans["n_slots"].to_numpy(dtype=float)
        beta, error = _slope(threshold, spans["log_threshold_range"].to_numpy(dtype=float), n_slots)
        rate, rate_error = _slope(threshold, spans["log_rate_range"].to_numpy(dtype=float), n_slots)
        rows.append(
            {
                "world": arm,
                "kind": "record",
                "true_slope": float("nan"),
                "planted_drift_sigma_max": float("nan"),
                "n_stations": int(len(spans)),
                "slope_log_threshold": beta,
                "slope_se": error,
                "sigmas_from_truth": float("nan"),
                "slope_log_rate": rate,
                "slope_log_rate_se": rate_error,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=list(RECORD_ARMS))
    parser.add_argument("--out", default=str(DOCS / "results" / "data"))
    args = parser.parse_args(argv)

    nulls, record = null_rows(), record_rows(tuple(args.arms))
    if not nulls:
        print("no fitted null cell on disk; nothing to compare the record against")
        return 1
    frame = pd.DataFrame(nulls + record)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "step3_threshold_drift_slope.csv", index=False, lineterminator="\n")

    pd.set_option("display.width", 200)
    print("d log(career range of log THRESHOLD) / d log(threshold), slots controlled\n")
    print(
        frame[
            ["world", "kind", "n_stations", "slope_log_threshold", "slope_se", "sigmas_from_truth"]
        ]
        .round(3)
        .to_string(index=False)
    )

    null_slopes = np.array([r["slope_log_threshold"] for r in nulls])
    print(
        f"\nOn worlds whose true slope is ZERO the estimator returns "
        f"{null_slopes.min():+.3f} to {null_slopes.max():+.3f} "
        f"(mean {null_slopes.mean():+.3f}, "
        f"spread {null_slopes.max() - null_slopes.min():.3f})."
    )
    for row in record:
        inside = null_slopes.min() <= row["slope_log_threshold"] <= null_slopes.max()
        print(
            f"  {row['world']:16s} reads {row['slope_log_threshold']:+.3f} "
            f"-- {'INSIDE' if inside else 'outside'} that range"
        )
    print(f"\nwrote {out / 'step3_threshold_drift_slope.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
