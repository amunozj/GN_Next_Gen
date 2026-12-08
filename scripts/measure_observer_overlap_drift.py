#!/usr/bin/env python
"""Measure observer drift on the real record, from pairs rather than from a fit.

**What this is for.** The declared drift scale moves the series and nothing in
this project had ever measured it on the Sun.  Its whole provenance is Uto
(2023), a psychometrics simulation on essay raters, and every drift number here
with a known truth is synthetic.  Three routes through the calibration likelihood
have closed, because the joint objective is exactly invariant under
``(sigma, zeta) -> (c*sigma, zeta/c)`` and both marginal routes peak in the same
place on a world with no drift.

This takes a different road entirely: two observers watching the same Sun on the
same days give a count ratio that cancels the Sun, and the *variogram* of that
ratio against year lag separates drift from noise by shape --
``V(tau) = 2 sigma_white^2 + 2 sigma^2 tau``, noise in the intercept, drift in the
slope.  See :mod:`gn_next_gen.graph.drift_variogram` for the derivation and
``tests/test_drift_variogram.py`` for the recovery tests that had to pass before
this script was allowed to run.

**The control is the part that can sink it**, so it is not run once.  Two
observers with different thresholds respond differently to the cycle (ADR-011), so
their ratio carries an ~11-year signal that a variogram reads as a walk.  Three
covariates are run and all three are reported:

``none``
    No control, which prices the others.
``network``
    The record's own yearly median daily count over stations with at least
    ``--min-station-days`` days that year.  Model-free and spans 1610-2026.  Not
    circular: a *ratio* of two observers is invariant to the common multiplicative
    factor that this proxy measures, so the covariate and the response are
    different functionals of the counts.
``areas``
    The area-based activity level from the reference surveys (ADR-011's
    ``activity_level``), which owes nothing to any count.  Each survey's yearly
    log activity is standardized over its own span before averaging, because the
    surveys differ in depth and only the cycle's *shape* is needed -- the
    per-edge regression absorbs any power-law rescaling.

**KMAS is used once.**  This run takes KMAS as observer counts
(``kmas_role="observer_counts"``), so KMAS is excluded from the ``areas``
covariate, per ADR-009's single-use rule.

Usage::

    python scripts/measure_observer_overlap_drift.py            # full record
    python scripts/measure_observer_overlap_drift.py --n-boot 0  # skip the CI

Writes ``docs/results/data/step3_overlap_drift.csv`` (the fits) and
``step3_overlap_drift_points.csv`` (the variogram curves behind them).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.config import load_run_config, write_lineage  # noqa: E402
from gn_next_gen.graph import build_overlap_graph  # noqa: E402
from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    MAX_LAG,
    MIN_PAIRED_DAYS,
    MIN_YEARS,
    bootstrap_sigma,
    control_for_activity,
    variogram,
    yearly_log_ratios,
)
from gn_next_gen.graph.overlap import pair_table  # noqa: E402
from gn_next_gen.io import load_observations  # noqa: E402
from gn_next_gen.io.reference import load_day_status  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402
from gn_next_gen.reference.area_law import activity_level  # noqa: E402

DATA = DOCS / "results" / "data"

#: Lags drawn in the figure, past the fitted range, so the saturation that sets
#: :data:`gn_next_gen.graph.drift_variogram.MAX_LAG` is visible rather than cropped.
DISPLAY_LAG = 30

#: Reference surveys allowed to supply the area-based activity level.
#:
#: KMAS is absent on purpose: this run uses its observer counts, and ADR-009
#: permits one role per run.
AREA_SURVEYS: tuple[str, ...] = ("schwabe", "sporer", "rgo", "debrecen")

#: Days an observer must work in a year before it joins the network proxy's
#: median, so the proxy tracks activity rather than who happened to look.
MIN_STATION_DAYS = 50


def network_activity(network: pd.DataFrame, *, min_station_days: int) -> pd.Series:
    """Yearly median daily count over the stations that worked that year.

    The same statistic ``docs/results/raw-data-renovation.md`` used to show KMAS
    and SWPC holding a near-constant offset to the network through a full cycle.
    """
    frame = network.copy()
    frame["year"] = (frame["date_ord"] / 365.2425 + 1).astype(int)
    per = frame.groupby(["year", "station"]).agg(
        mean_groups=("groups", "mean"), n_days=("groups", "size")
    )
    per = per[per["n_days"] >= min_station_days]
    level = per.groupby("year")["mean_groups"].median()
    return level[level > 0]


def area_activity(*, sigma_days: float = 182.0) -> pd.Series:
    """Yearly activity shape from the reference surveys' areas, standardized.

    Each survey's yearly mean log activity is standardized over its own span and
    the available surveys are then averaged, so a shallow survey and a deep one
    contribute the same *shape* without one's depth masquerading as a level
    change at the splice.  Returned as ``exp(z)`` so that the caller's
    ``log(activity)`` is exactly the standardized shape.
    """
    status = load_day_status(list(AREA_SURVEYS))
    pieces = []
    for survey, block in status.groupby("survey"):
        level = activity_level(block, weighting="instantaneous", sigma_days=sigma_days)
        frame = pd.DataFrame({"activity": level})
        frame["year"] = (frame.index.to_numpy() / 365.2425 + 1).astype(int)
        yearly = frame[frame["activity"] > 0].groupby("year")["activity"].mean()
        log_yearly = np.log(yearly)
        if len(log_yearly) < 10 or not np.isfinite(log_yearly.std()) or log_yearly.std() == 0:
            continue
        pieces.append(((log_yearly - log_yearly.mean()) / log_yearly.std()).rename(str(survey)))
    if not pieces:
        raise RuntimeError("no reference survey produced a usable activity series")
    joined = pd.concat(pieces, axis=1)
    return np.exp(joined.mean(axis=1).dropna())


def build_pairs(config, *, quick: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The matched-pair table for the real record, and the network behind it."""
    params = config.params
    observation_options = dict(params["observations"])
    graph_options = dict(params["graph"])
    anchor_rows, _threshold = nw.anchor_observations("debrecen_21_23")
    observations = load_observations(
        release=config.release,
        duplicate_rule=config.duplicate_rule,
        # **The single-use rule**: KMAS's counts are the observers under test
        # here, so KMAS supplies no areas (ADR-009, and AREA_SURVEYS omits it).
        kmas_role="observer_counts",
        include_extension=observation_options.get("include_extension", True),
        extension_threshold=observation_options.get("extension_threshold", "anchor"),
        extension_post_v13_only=observation_options.get("extension_post_v13_only", False),
    )
    network = pd.concat(
        [
            observations[["date_ord", "station", "groups"]],
            anchor_rows[["date_ord", "station", "groups"]],
        ],
        ignore_index=True,
    )
    if quick:
        network = network[network["date_ord"] >= network["date_ord"].max() - 365 * 120]
    graph = build_overlap_graph(network, **graph_options)
    table = pair_table(network, graph, collapse=True)
    pairs = pd.DataFrame(
        {
            "edge": table.edge,
            "year": table.year,
            "count_a": table.count_a,
            "count_b": table.count_b,
            "weight": table.weight,
        }
    )
    # ``table.edges`` travels with the pairs because the ``edge`` column is a
    # positional index into it, not a pair of station ids -- a per-observer
    # decomposition of the edge slopes cannot be done without it.
    return (
        pairs,
        network,
        {
            "graph": graph_options,
            "pair_meta": table.meta,
            "edges": table.edges,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step3_network.yaml")
    parser.add_argument("--min-years", type=int, default=MIN_YEARS)
    parser.add_argument("--min-paired-days", type=int, default=MIN_PAIRED_DAYS)
    parser.add_argument("--min-station-days", type=int, default=MIN_STATION_DAYS)
    parser.add_argument("--max-lag", type=int, default=MAX_LAG)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--quick", action="store_true", help="last 120 years only, for a smoke run")
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    config = load_run_config(args.config)
    pairs, network, meta = build_pairs(config, quick=args.quick)
    print(f"pair rows {len(pairs):,}, edges {pairs['edge'].nunique():,}", flush=True)

    ratios = yearly_log_ratios(pairs, min_paired_days=args.min_paired_days)
    print(f"usable (edge, year) ratios: {len(ratios):,}", flush=True)

    covariates: dict[str, pd.Series | None] = {
        "none": None,
        "network": network_activity(network, min_station_days=args.min_station_days),
        "areas": area_activity(),
    }

    rows, points = [], []
    lag_ranges = sorted({10, 15, 20, 30, args.max_lag})
    for name, series in covariates.items():
        for min_years in sorted({10, 15, 20, 30, args.min_years}):
            controlled = control_for_activity(ratios, series, min_years=min_years)
            if controlled.empty or controlled["edge"].nunique() < 10:
                continue
            column = "residual"
            for max_lag in lag_ranges:
                result = variogram(controlled, column=column, max_lag=max_lag)
                headline = min_years == args.min_years and max_lag == args.max_lag
                lo = hi = float("nan")
                # The CI is expensive, so only at the headline configuration.
                if args.n_boot and headline:
                    draws = bootstrap_sigma(
                        controlled, column=column, max_lag=max_lag, n_boot=args.n_boot
                    )
                    finite = draws[np.isfinite(draws)]
                    if len(finite):
                        lo, hi = (float(x) for x in np.percentile(finite, [2.5, 97.5]))
                rows.append(
                    {
                        "covariate": name,
                        "min_years": min_years,
                        "max_lag": max_lag,
                        "n_edges": result.n_edges,
                        "n_edge_years": result.n_years,
                        # Which era the kept pairs come from.  The measurement
                        # is only as general as its overlaps are, and the long
                        # ones are modern, so a reader has to be able to see the
                        # span without re-running anything.
                        "year_lo": int(controlled["year"].min()),
                        "year_hi": int(controlled["year"].max()),
                        "year_q1": float(controlled["year"].quantile(0.25)),
                        "median_year": float(controlled["year"].median()),
                        "year_q3": float(controlled["year"].quantile(0.75)),
                        "frac_before_1900": float((controlled["year"] < 1900).mean()),
                        "slope": result.slope,
                        "intercept": result.intercept,
                        "expected_white": result.expected_white,
                        "sigma_rms": result.sigma_rms,
                        "mu_sigma": result.mu_sigma,
                        "sigma_lo": lo,
                        "sigma_hi": hi,
                        # All-NaN by design under ``none``, which fits no response.
                        "median_activity_slope": (
                            float(np.nanmedian(controlled["activity_slope"].to_numpy(dtype=float)))
                            if series is not None
                            else float("nan")
                        ),
                        "headline": bool(headline),
                    }
                )
                if headline:
                    # Points are drawn well past the fitted range on purpose: the
                    # saturation beyond ~13 years is why the fit stops at 15, and
                    # a figure that cropped it would hide the reason.
                    shown = variogram(controlled, column=column, max_lag=DISPLAY_LAG)
                    for lag, value, n in zip(shown.lag, shown.value, shown.n_pairs, strict=True):
                        points.append(
                            {
                                "covariate": name,
                                "lag": int(lag),
                                "variogram": float(value),
                                "n_pairs": int(n),
                                "fitted_range": bool(lag <= max_lag),
                                "fit": result.intercept + result.slope * float(lag),
                            }
                        )
                print(
                    f"  {name:8s} min_years={min_years:3d} max_lag={max_lag:3d}  "
                    f"edges={result.n_edges:5d}  sigma={result.sigma_rms:.4f}  "
                    f"mu={result.mu_sigma:+.2f}  intercept={result.intercept:.4f} "
                    f"(white {result.expected_white:.4f})",
                    flush=True,
                )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "step3_overlap_drift.csv", index=False)
    pd.DataFrame(points).to_csv(out / "step3_overlap_drift_points.csv", index=False)

    run_dir = OUTPUTS / "step3" / "overlap_drift"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_lineage(
        config,
        run_dir,
        extra={
            "script": "measure_observer_overlap_drift.py",
            "kmas_role": "observer_counts",
            "area_surveys": list(AREA_SURVEYS),
            "settings": vars(args),
            **meta,
        },
        filename="lineage_overlap_drift.json",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(frame[frame["headline"]].to_dict(orient="records"), indent=2, default=str) + "\n"
    )
    print(f"\nwrote {out / 'step3_overlap_drift.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
