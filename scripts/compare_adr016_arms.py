#!/usr/bin/env python
"""The ADR-016 2x2 on the record: what the drift parameterization and the
acuity ceiling each cost, read off the fitted arms.

The drift ladder could not answer this.  It asks whether the pair variogram can
*measure* a drift scale, and it fails in both spaces, which is a verdict on the
instrument.  Whether a linear step is the better *model* of observer acuity is a
question about how the arms fit the record, and these are the columns that bear
on it:

``career drift, % of own threshold``
    The PI's objection, stated as a number.  Under the walk the 1-sd career-end
    move is the same *proportion* for every observer; under a linear step it
    falls as the observer coarsens.  Reported by threshold decile, because the
    whole claim is about how it varies across the population.
``slots on the clip``
    Whether the ceiling is doing work or only removing room to wander.
``d_eff``, ``n_weak_modes``, ``median_inflation``
    What the arm costs in effective parameters and in how badly conditioned the
    covariance is.
``GN delta``
    What any of it changes about the answer, which is the only reason to care.

Usage::

    python scripts/compare_adr016_arms.py [--runs A-walk-500 ...] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

RUNS = (
    "A-walk-500",
    "A-walk-200",
    "A-linear-500",
    "A-linear-200",
    "A-linear-200-sigma2.24",
    "A-linear-200-sigma8.96",
)
#: The arm every other is read against: the released configuration.
BASELINE = "A-walk-500"


def _run_dir(name: str) -> Path:
    return OUTPUTS / "step3" / "runs" / name


def arm_summary(name: str) -> dict | None:
    """One row per arm, or None when the arm is not on disk yet."""
    base = _run_dir(name)
    if not (base / "meta.json").is_file():
        return None
    meta = json.loads((base / "meta.json").read_text())
    observers = pd.read_parquet(base / "observers.parquet")
    slots = pd.read_parquet(base / "slots.parquet")

    hi = float(meta.get("threshold_hi_msh", 500.0))
    lo = float(meta.get("threshold_lo_msh", 1.0))
    threshold = slots["threshold_msh"].to_numpy(dtype=float)
    on_ceiling = np.isclose(threshold, hi, rtol=1e-9)
    on_floor = np.isclose(threshold, lo, rtol=1e-9)

    reached = observers[observers["reached"]] if "reached" in observers else observers
    per_station = slots.groupby("station")["threshold_msh"].agg(
        lambda v: float(np.log(v.max()) - np.log(v.min()))
    )
    if "reached" in observers:
        per_station = per_station[
            per_station.index.isin(observers.loc[observers["reached"], "station"])
        ]
    threshold_span = per_station.to_numpy(dtype=float)
    span = reached["drift_log_range"].to_numpy(dtype=float)
    return {
        "arm": name,
        "drift_model": meta.get("drift_model"),
        "ceiling_msh": hi,
        "sigma_lin_msh": meta.get("drift_linear_sigma_msh"),
        "n_observers": int(len(observers)),
        "n_slots": int(len(slots)),
        "slots_on_ceiling": int(on_ceiling.sum()),
        "slots_on_floor": int(on_floor.sum()),
        "share_on_clip": float((on_ceiling | on_floor).mean()),
        # Count space, kept because earlier readings used it; see ``threshold_slope``.
        "drift_log_range_median": float(np.median(span)) if len(span) else float("nan"),
        "drift_log_range_p95": float(np.percentile(span, 95)) if len(span) else float("nan"),
        # **Threshold space, which is where the PI's objection lives.**  A span of
        # 0.68 is the "+-68% of base" the prior implies; what the record fits is
        # an order of magnitude smaller, and that is the answer to the objection.
        "threshold_span_median": float(np.median(threshold_span)),
        "threshold_span_p95": float(np.percentile(threshold_span, 95)),
        "threshold_span_max": float(threshold_span.max()),
        "threshold_median_msh": float(np.median(observers["recovered_threshold_msh"])),
        "d_eff": meta.get("d_eff"),
        "n_weak_modes": meta.get("n_weak_modes"),
        "median_inflation": meta.get("median_inflation"),
        "condition_number": meta.get("correction_condition_number"),
        "total_seconds": meta.get("total_seconds"),
    }


def drift_by_decile(name: str) -> pd.DataFrame | None:
    """Career drift span against the observer's own threshold, by decile.

    The PI's objection is in **log threshold**: a 1-sd career-end move of 0.68
    means the threshold wandered by about a factor of two.  So the span is read
    from ``slots.parquet``'s ``threshold_msh``, not from ``observers.parquet``'s
    ``drift_log_range`` -- that column is the span of ``log_r``, the log *rate
    ratio*, which is count space and carries the detection table's elasticity on
    top of any drift.  Both are returned so the gap stays visible.

    Under the walk the threshold-space span should be flat across deciles by
    construction; under a linear step it should fall as ``1/T``.  That contrast
    is the whole of ADR-016, and this is where it shows up on the record or does
    not.
    """
    base = _run_dir(name)
    if not (base / "slots.parquet").is_file():
        return None
    slots = pd.read_parquet(base / "slots.parquet")
    spans = (
        slots.groupby("station")
        .agg(
            log_threshold_range=(
                "threshold_msh",
                lambda v: float(np.log(v.max()) - np.log(v.min())),
            ),
            log_rate_range=("log_r", lambda v: float(v.max() - v.min())),
            threshold_msh=("threshold_msh", "median"),
        )
        .reset_index()
    )
    observers = pd.read_parquet(base / "observers.parquet")
    if "reached" in observers:
        spans = spans[spans["station"].isin(observers.loc[observers["reached"], "station"])]
    if len(spans) < 20:
        return None
    spans = spans.copy()
    spans["decile"] = pd.qcut(spans["threshold_msh"], 10, labels=False, duplicates="drop")
    out = spans.groupby("decile").agg(
        threshold_msh=("threshold_msh", "median"),
        log_threshold_range=("log_threshold_range", "median"),
        log_rate_range=("log_rate_range", "median"),
        n=("station", "size"),
    )
    out.insert(0, "arm", name)
    return out.reset_index()


def threshold_slope(name: str) -> dict | None:
    """How the fitted drift scales with the observer's own threshold.

    The linear step assumes ``sigma_o = sigma_lin / T``, so above the floor it
    imposes ``d log(drift) / d log T = -1`` in **log threshold**: a coarse
    observer should drift less.  The walk imposes 0.

    Read the span in the space the assumption is written in.
    ``observers.parquet``'s ``drift_log_range`` is the range of ``log_r``, the log
    *rate ratio* -- count space -- and converting it to threshold space means
    subtracting the detection table's elasticity, which is itself a rising
    function of threshold (``+0.66`` over the deployed table).  A slope read off
    ``drift_log_range`` therefore carries that ``+0.66`` whether or not anybody
    drifts.  This reads ``threshold_msh`` from ``slots.parquet`` instead, and
    reports the count-space slope beside it only so the gap is visible.

    ``log n_years`` is in the regression because a *span* grows with how long you
    watch, and leaving it out would charge that growth to the threshold.

    **The sign alone means nothing without the null.**  On planted worlds whose
    true slope is zero the same estimator returns -0.05 to +0.40
    (``scripts/diagnose_threshold_drift_slope.py``), so a reading inside that
    band is consistent with the estimator talking to itself.
    """
    base = _run_dir(name)
    if not (base / "slots.parquet").is_file():
        return None
    slots = pd.read_parquet(base / "slots.parquet")
    spans = (
        slots.groupby("station")
        .agg(
            log_threshold_range=(
                "threshold_msh",
                lambda v: float(np.log(v.max()) - np.log(v.min())),
            ),
            log_rate_range=("log_r", lambda v: float(v.max() - v.min())),
            threshold_msh=("threshold_msh", "median"),
            n_slots=("year", "size"),
        )
        .reset_index()
    )
    observers = pd.read_parquet(base / "observers.parquet")
    if "reached" in observers:
        spans = spans[spans["station"].isin(observers.loc[observers["reached"], "station"])]
    spans = spans[(spans["log_threshold_range"] > 0) & (spans["n_slots"] > 1)]
    if len(spans) < 20:
        return None

    def _fit(column: str) -> tuple[float, float]:
        y = np.log(spans[column].to_numpy(dtype=float))
        design = np.column_stack(
            [
                np.ones(len(spans)),
                np.log(spans["threshold_msh"].to_numpy(dtype=float)),
                np.log(spans["n_slots"].to_numpy(dtype=float)),
            ]
        )
        good = np.isfinite(y) & np.isfinite(design).all(axis=1)
        y, design = y[good], design[good]
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ beta
        dof = len(y) - design.shape[1]
        errors = np.sqrt(
            np.diag(np.linalg.inv(design.T @ design)) * float(residual @ residual) / dof
        )
        return float(beta[1]), float(errors[1])

    slope, error = _fit("log_threshold_range")
    rate_slope, rate_error = _fit("log_rate_range")
    meta = json.loads((base / "meta.json").read_text())
    prior = -1.0 if meta.get("drift_model") == "linear_step" else 0.0
    return {
        "arm": name,
        "drift_model": meta.get("drift_model"),
        "n": int(len(spans)),
        "slope_log_threshold": slope,
        "slope_se": error,
        "slope_log_rate": rate_slope,
        "slope_log_rate_se": rate_error,
        "slope_the_prior_imposes": prior,
        "sigmas_from_prior": float((slope - prior) / error),
    }


def prior_span_quantiles(name: str, *, n_draw: int = 600, seed: int = 20268122):
    """Where each fitted career span sits inside **that observer's own prior**.

    The comparison the report first made -- a population p95 of career spans
    against "0.68" -- confuses two things at once.  ``0.68`` is a *ratio*: the
    PI's objection was that a 1-sd career-end move is +68% of base, and
    ``exp(0.0821 * sqrt(40)) = 1.68``, so in log threshold the objection is
    **0.519**, not 0.68.  And a career *span* (max minus min) is not a career-end
    *move*: over the same 40-year walk the span averages 1.78x the absolute
    endpoint displacement, so a span read against an endpoint bar fails by
    construction.

    What is well posed is this: simulate each observer's own prior over their own
    slot years, at their own ``sigma_o``, and ask what quantile the fitted span
    sits at.  It is free of both units and career length, and under a prior the
    data agree with, those quantiles are uniform.  Breaks are not simulated --
    ``BREAK_SCALE`` fires on 8 of 5,477 opportunities on the record, so it moves
    no percentile reported here.
    """
    base = _run_dir(name)
    if not (base / "slots.parquet").is_file():
        return None
    meta = json.loads((base / "meta.json").read_text())
    slots = pd.read_parquet(base / "slots.parquet")
    observers = pd.read_parquet(base / "observers.parquet")
    keep = (
        set(observers.loc[observers["reached"], "station"])
        if "reached" in observers
        else set(slots["station"])
    )
    walk_sigma = float(np.exp(meta["drift_log_sigma_mean"]))
    sigma_lin = float(meta["drift_linear_sigma_msh"])
    floor = float(meta["drift_linear_t_floor_msh"])
    linear = meta["drift_model"] == "linear_step"

    rng = np.random.default_rng(seed)
    rows = []
    for station, group in slots.groupby("station"):
        if station not in keep or len(group) < 2:
            continue
        threshold = float(np.median(group["threshold_msh"]))
        sigma = sigma_lin / max(threshold, floor) if linear else walk_sigma
        gaps = np.diff(np.sort(group["year"].to_numpy(dtype=float)))
        steps = rng.standard_normal((n_draw, len(gaps))) * sigma * np.sqrt(np.maximum(gaps, 1.0))
        path = np.concatenate([np.zeros((n_draw, 1)), np.cumsum(steps, axis=1)], axis=1)
        draws = path.max(axis=1) - path.min(axis=1)
        fitted = float(np.log(group["threshold_msh"].max()) - np.log(group["threshold_msh"].min()))
        rows.append(
            {
                "arm": name,
                "station": int(station),
                "threshold_msh": threshold,
                "n_slots": int(len(group)),
                "sigma_o": sigma,
                "fitted_span": fitted,
                "prior_span_median": float(np.median(draws)),
                "prior_span_p95": float(np.percentile(draws, 95)),
                "quantile": float((fitted > draws).mean()),
            }
        )
    return pd.DataFrame(rows) if rows else None


def gn_delta(name: str, baseline: str) -> dict | None:
    """How far this arm's GN series sits from the baseline's, where both exist."""
    here, there = _run_dir(name) / "series.parquet", _run_dir(baseline) / "series.parquet"
    if not (here.is_file() and there.is_file()) or name == baseline:
        return None
    a = pd.read_parquet(here)[["date_ord", "gn"]]
    b = pd.read_parquet(there)[["date_ord", "gn"]].rename(columns={"gn": "gn_base"})
    merged = a.merge(b, on="date_ord", how="inner")
    if merged.empty:
        return None
    diff = merged["gn"].to_numpy() - merged["gn_base"].to_numpy()
    base = merged["gn_base"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(base > 0, diff / base, np.nan)
    return {
        "arm": name,
        "n_days_shared": int(len(merged)),
        "gn_mean_delta": float(np.mean(diff)),
        "gn_median_abs_delta": float(np.median(np.abs(diff))),
        "gn_p95_abs_delta": float(np.percentile(np.abs(diff), 95)),
        "gn_median_rel_delta": float(np.nanmedian(rel)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=list(RUNS))
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--out", default=str(DOCS / "results" / "data"))
    args = parser.parse_args(argv)

    rows = [r for r in (arm_summary(name) for name in args.runs) if r is not None]
    missing = [n for n in args.runs if arm_summary(n) is None]
    if not rows:
        print("no arm is on disk yet; nothing to compare")
        return 1
    summary = pd.DataFrame(rows)

    deciles = [d for d in (drift_by_decile(n) for n in args.runs) if d is not None]
    deltas = [d for d in (gn_delta(n, args.baseline) for n in args.runs) if d is not None]
    slopes = [s for s in (threshold_slope(n) for n in args.runs) if s is not None]
    quantiles = [q for q in (prior_span_quantiles(n) for n in args.runs) if q is not None]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "step3_adr016_arms.csv", index=False, lineterminator="\n")
    if deciles:
        pd.concat(deciles, ignore_index=True).to_csv(
            out / "step3_adr016_drift_by_decile.csv", index=False, lineterminator="\n"
        )
    if deltas:
        pd.DataFrame(deltas).to_csv(
            out / "step3_adr016_gn_delta.csv", index=False, lineterminator="\n"
        )
    if slopes:
        pd.DataFrame(slopes).to_csv(
            out / "step3_adr016_threshold_slope.csv", index=False, lineterminator="\n"
        )
    if quantiles:
        pd.concat(quantiles, ignore_index=True).to_csv(
            out / "step3_adr016_prior_quantile.csv", index=False, lineterminator="\n"
        )

    if quantiles:
        print("\n--- where the fitted span sits in the observer's OWN prior ---")
        print("(uniform is agreement: 5% above p95 and 5% below p5)")
        for frame in quantiles:
            q = frame["quantile"].to_numpy()
            print(
                f"  {frame['arm'].iloc[0]:24s} n={len(q):3d}  median {np.median(q):.3f}  "
                f"above own p95 {np.mean(q > 0.95):6.1%}  below own p5 {np.mean(q < 0.05):6.1%}"
            )

    pd.set_option("display.width", 200)
    print("\n--- the arms ---")
    print(
        summary[
            [
                "arm",
                "drift_model",
                "ceiling_msh",
                "sigma_lin_msh",
                "slots_on_ceiling",
                "share_on_clip",
                "drift_log_range_median",
                "drift_log_range_p95",
                "threshold_median_msh",
                "d_eff",
                "n_weak_modes",
            ]
        ].to_string(index=False)
    )
    if deciles:
        print("\n--- career drift span in log acuity, by threshold decile ---")
        print(
            pd.concat(deciles, ignore_index=True)
            .pivot_table(index="decile", columns="arm", values="log_threshold_range")
            .round(4)
            .to_string()
        )
    if slopes:
        print("\n--- d log(drift) / d log(threshold), career length controlled ---")
        print(pd.DataFrame(slopes).round(3).to_string(index=False))
    if deltas:
        print(f"\n--- GN against {args.baseline} ---")
        print(pd.DataFrame(deltas).to_string(index=False))
    if missing:
        print(f"\nnot on disk yet: {', '.join(missing)}")
    print(f"\nwrote {out / 'step3_adr016_arms.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
