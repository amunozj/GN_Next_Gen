"""Convert the pair drift measurement into the model's units, two ways.

Report 15 measured observer drift from 1,506 overlapping pairs and declared the
answer as ``DRIFT_LOG_SIGMA_MEAN``.  The measurement is in **log count**; the
constant is in **log acuity threshold**.  Nothing applied the factor between
them, and ``network.py:195`` has quoted that factor as ``~0.22`` in a comment
since before any of this, with no code behind it.

This script computes it, and then uses it two independent ways::

    the inverse route   edge slopes -> per-observer variances -> divide by each
                        observer's own |s| -> pool
    the forward route   plant a walk of a candidate scale in log threshold, push
                        it through the detection table at the record's own
                        thresholds, add the record's own counting noise, and scan
                        the scale until V(tau) matches

The forward route governs where they disagree: the inverse one linearizes a
**concave** map and carries a Jensen bias it cannot see.

**Two target spaces, and ``--drift-model`` picks.**  ``walk`` (the default)
converts into log acuity threshold, what ``DRIFT_LOG_SIGMA_MEAN`` declares,
dividing by ``|d log k / d log T|``.  ``linear_step`` converts into **MSH per
sqrt(year)**, what ``DRIFT_LINEAR_SIGMA_MSH`` declares, dividing by
``|d log k / d T|``.  Each writes its own files -- a ``_linear`` suffix -- rather
than sharing one with a column to tell them apart, because a reader who opens a
file and finds the other space's numbers in it is this script's whole reason for
existing.

The drop rule for a flat observer is read on the **log** elasticity in both
modes: flatness is a property of the table, not of the units the answer is wanted
in.

**Where the inputs come from, and why none of them is a refit.**  ``R1`` is the
released real-record fit.  Its ``slots.parquet`` carries ``threshold_msh``, which
is ``exp(log_T)`` after drift and clip -- where each observer actually sat.  Its
per-year activity is not written out, but it is recoverable exactly: ``log_split``
is pinned at -50, so ``log_r = log_k`` identically, and one activity per year
inverts the detection table against every slot of that year at once.  The
residual of that inversion is reported; it is the grid's own resolution or the
reconstruction is wrong.

**R1 was fitted at ``mu = -2``.**  That is a circularity worth naming: the
thresholds the conversion is evaluated at come from a fit that declared a drift
scale.  It is weak -- the elasticity depends on where an observer sits, which is
set by their counts, not by the declared drift -- and ``--iterate`` measures it
rather than arguing about it.

Usage::

    taskset -c 0-23 env JAX_PLATFORMS=cpu python scripts/measure_drift_conversion.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_observer_overlap_drift import build_pairs, network_activity  # noqa: E402

from gn_next_gen.config import load_run_config  # noqa: E402
from gn_next_gen.graph.drift_conversion import (  # noqa: E402
    convert,
    decompose,
    match_scale,
    pair_noise_variance,
    with_year_level_variance,
)
from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    MAX_LAG,
    MIN_PAIRED_DAYS,
    MIN_YEARS,
    control_for_activity,
    edge_slopes,
    variogram,
    yearly_log_ratios,
)
from gn_next_gen.models import emissions as em  # noqa: E402
from gn_next_gen.models.detection_elasticity import (  # noqa: E402
    check_discretization,
    elasticity_field,
    observer_elasticity,
    observer_slope_msh,
)
from gn_next_gen.models.network import (  # noqa: E402
    DRIFT_LINEAR_T_FLOOR_MSH,
    THRESHOLD_HI_MSH,
    THRESHOLD_LO_MSH,
)
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

DATA = DOCS / "results" / "data"
RUN = OUTPUTS / "step3" / "runs" / "R1"

#: The scan grid for the forward match.  0.1 in ``mu`` is the resolution any
#: interval read off it can express (ADR-013 rule 1), and the range brackets
#: both declared values and the scoping estimate.
MU_GRID = np.round(np.arange(-4.5, -1.0 + 1e-9, 0.1), 4)

#: The same grid for ``--drift-model linear_step``, where ``mu`` is
#: ``log(sigma_lin)`` with ``sigma_lin`` in **MSH per sqrt(year)**: ``exp(mu)``
#: runs from 0.2 to 40 MSH per sqrt-year.  The declared value, 4.48, sits at
#: ``mu = 1.50``, and both routes' answers (forward 1.500, inverse 2.003) land
#: well inside the grid rather than against an edge, which is what says the scan
#: found a minimum instead of running out of room.  Same 0.1 spacing, for the
#: same ADR-013 rule 1 reason.
MU_GRID_LINEAR = np.round(np.arange(-1.6, 3.7 + 1e-9, 0.1), 4)

#: Observers flatter than this in ``|d log k / d log T|`` are dropped before any
#: conversion, in **either** mode.
#:
#: Flatness is a property of the detection table, not of the units the answer is
#: wanted in: where the table is flat the observer's counts say nothing about its
#: threshold, and that is equally true whether the answer is to come out in log
#: acuity or in MSH.  So the drop rule is applied to the log elasticity in both
#: modes, rather than restating a bar in ``1/MSH`` where it would mean something
#: different at every threshold.
MIN_ELASTICITY = 0.02

#: Which conversion space each drift model declares its scale in.
#:
#: Two vocabularies meet here -- the model's (``walk``, ``linear_step``, the
#: values ``ParameterLayout.drift_model`` takes) and the conversion's (``log``,
#: ``linear_step``, the values :data:`CONVERSION_MODES` takes) -- and they are
#: not the same words.  Mapping them in one visible place beats a reader, or a
#: call site, having to know that ``walk`` means ``log``.
DRIFT_MODEL_SPACE = {"walk": "log", "linear_step": "linear_step"}


def run_detection_grid(meta: dict):
    """The detection table ``R1`` itself was fitted against."""
    return em.build_detection_grid(
        meta["activity_map"]["survey"],
        reference_threshold_msh=float(meta["activity_map"]["threshold_msh"]),
        source=meta.get("detection_source", "empirical"),
    )


def recover_activity(slots: pd.DataFrame, grid) -> tuple[pd.Series, pd.Series]:
    """One activity per year, inverted out of the fit's own ``log_r``.

    ``log_r = log_k(log_T, a_y) + log(1 + s)`` and ``log_split`` is pinned at
    -50, so the second term is zero to machine precision and every slot of a
    year is an independent reading of that year's activity through a table whose
    other argument is known.  Solved on the table's own activity nodes, weighted
    by observing days.

    Returns
    -------
    (activity, residual)
        Indexed by year; ``residual`` is the weighted rms mismatch in ``log k``,
        which must sit at the grid's resolution or the reconstruction is wrong.
    """
    log_t = np.log(slots["threshold_msh"].to_numpy(dtype=float))
    log_r = slots["log_r"].to_numpy(dtype=float)
    weight = slots["n_days"].to_numpy(dtype=float)
    nodes = np.asarray(grid.activity, dtype=float)

    activity, residual = {}, {}
    for year, index in slots.groupby("year").indices.items():
        own_t, own_r, own_w = log_t[index], log_r[index], weight[index]
        predicted = np.asarray(
            em.bilinear(
                grid.log_threshold,
                grid.activity,
                grid.log_k,
                own_t[:, None] * np.ones(len(nodes)),
                np.ones((len(own_t), 1)) * nodes,
            )
        )
        sse = (own_w[:, None] * (predicted - own_r[:, None]) ** 2).sum(axis=0)
        best = int(np.argmin(sse))
        activity[int(year)] = float(nodes[best])
        residual[int(year)] = float(np.sqrt(sse[best] / own_w.sum()))
    return pd.Series(activity).sort_index(), pd.Series(residual).sort_index()


def edge_year_table(controlled: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """The kept edge-years, with the two stations and the real year totals."""
    frame = controlled[["edge", "year", "sum_a", "sum_b", "n_days"]].copy()
    frame["station_a"] = edges["station_a"].to_numpy()[frame["edge"].to_numpy()]
    frame["station_b"] = edges["station_b"].to_numpy()[frame["edge"].to_numpy()]
    return frame


def bootstrap_conversion(
    slopes: pd.DataFrame,
    s_abs: pd.DataFrame,
    *,
    n_boot: int,
    ridge: float,
    seed: int,
    mode: str = "log",
) -> tuple[np.ndarray, np.ndarray]:
    """Resample edges, and push each resample through the whole chain.

    Resampling edges rather than observers, because the edge is the unit the
    measurement is made on; an observer's drift is only ever seen through the
    edges it belongs to.
    """
    rng = np.random.default_rng(seed)
    rms, mean_log = [], []
    for _ in range(n_boot):
        draw = slopes.iloc[rng.integers(0, len(slopes), len(slopes))]
        try:
            result = convert(decompose(draw, ridge=ridge), s_abs, min_elasticity=0.0, mode=mode)
        except (KeyError, ValueError):
            continue
        if np.isfinite(result.mu_rms):
            rms.append(result.mu_rms)
            mean_log.append(result.mu_mean_log)
    return np.array(rms), np.array(mean_log)


#: The record's own serial-correlation factor at a ten-day bandwidth, measured
#: in ``docs/results/data/step3_serial_inflation.csv``.  Quoted here rather than
#: read, because the sweep has to run without that file and the number is a
#: reading of it, not a parameter.
RECORD_INFLATION = 1.698


def _noise_sweep(
    slots, edge_years, grid, pooled, pairs, out: Path, *, max_lag, n_replicates, seed
) -> None:
    """The same scan under every noise model, from one build of the inputs.

    The four readings differ in **nothing** but the simulator's noise, which is
    what makes their spread the noise model's own contribution to the declared
    constant rather than a mixture of that and whatever else moved
    (ADR-013 rule 3).
    """
    counting, meta = pair_noise_variance(pairs, edge_years)
    inflated, _ = pair_noise_variance(pairs, edge_years, inflation=RECORD_INFLATION)
    whitened, year_level = with_year_level_variance(counting, pooled.intercept)
    arms = {
        "poisson": None,
        "measured": counting,
        "measured+inflated": inflated,
        "measured+white": whitened,
    }
    rows = []
    for name, variance in arms.items():
        match = match_scale(
            slots,
            edge_years,
            grid,
            pooled.value,
            mu_grid=MU_GRID,
            max_lag=max_lag,
            n_replicates=n_replicates,
            seed=seed,
            clip=(float(np.log(THRESHOLD_LO_MSH)), float(np.log(THRESHOLD_HI_MSH))),
            weights=pooled.n_pairs.astype(float),
            noise_variance=variance,
        )
        level = float(np.mean(variance)) * 2 if variance is not None else float("nan")
        rows.append(
            {
                "reading": name,
                "mu": match.mu_hat,
                "mu_lo": match.mu_lo,
                "mu_hi": match.mu_hi,
                "sigma": float(np.exp(match.mu_hat)),
                "simulated_floor": level,
                "observed_intercept": float(pooled.intercept),
                "expected_white": float(pooled.expected_white),
                "year_level_variance": year_level if "white" in name else 0.0,
                "inflation": RECORD_INFLATION if "inflated" in name else 1.0,
                "measured_over_poisson": meta["pooled_measured_over_poisson"],
                "curvature_simulated": match.curvature_at_hat,
                "curvature_observed": match.observed_curvature,
                "n_edge_years": int(len(edge_years)),
            }
        )
        print(
            f"  noise {name:18s} -> mu {match.mu_hat:+.3f} "
            f"[{match.mu_lo:+.3f}, {match.mu_hi:+.3f}]",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(out / "step3_forward_record.csv", index=False, lineterminator="\n")
    print(f"wrote {out / 'step3_forward_record.csv'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step3_network.yaml")
    parser.add_argument("--run", default=str(RUN), help="the fit whose thresholds are used")
    parser.add_argument("--covariate", default="network", choices=["none", "network"])
    parser.add_argument("--min-years", type=int, default=MIN_YEARS)
    parser.add_argument("--min-paired-days", type=int, default=MIN_PAIRED_DAYS)
    parser.add_argument("--max-lag", type=int, default=MAX_LAG)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--n-boot", type=int, default=400)
    parser.add_argument("--n-replicates", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--skip-forward", action="store_true")
    parser.add_argument(
        "--noise",
        choices=["measured", "poisson"],
        default="measured",
        help="the forward simulator's counting-noise model. 'measured' reads the "
        "floor off the days; 'poisson' is the superseded independent-Poisson one, "
        "which overstates the record's floor by 3.8x (report 18 section 6).",
    )
    parser.add_argument(
        "--inflation",
        type=float,
        default=1.0,
        help="serial-correlation correction on the measured floor. The record's "
        "own factor is about 1.7 (scripts/measure_serial_inflation.py); the "
        "default leaves it uncorrected so the correction is always explicit.",
    )
    parser.add_argument(
        "--noise-sweep",
        action="store_true",
        help="after the normal run, scan the record once under every noise model "
        "from the same inputs and write step3_forward_record.csv. The inputs are "
        "built once, so the four readings differ only in the model.",
    )
    parser.add_argument(
        "--white",
        choices=["none", "intercept"],
        default="none",
        help="add the white year-level term, calibrated to the observed "
        "variogram's own intercept, which turns the forward route into a slope "
        "matcher. Off unless asked for.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="add to step3_drift_conversion.csv instead of replacing it, so several "
        "fits' thresholds can be compared in one table",
    )
    parser.add_argument(
        "--drift-model",
        default="walk",
        choices=["walk", "linear_step"],
        help="which drift space the answer is declared in. walk (default) "
        "converts into log acuity threshold, dividing by |d log k / d log T|; "
        "linear_step converts into MSH per sqrt(year), dividing by "
        "|d log k / d T|. The second is the flatter divisor -- a factor of about "
        "2.2 across R1's fitted observers against 4.4 for the first -- which is "
        "what decides whether ADR-014 rule 3 allows a pooled division at all.",
    )
    parser.add_argument("--label", default=None, help="what to call this run in the table")
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(args.run)
    meta = json.loads((run / "meta.json").read_text())
    print(f"run {run.name}: fitted at drift_log_sigma_mean = {meta['drift_log_sigma_mean']}")

    grid = run_detection_grid(meta)
    slots = pd.read_parquet(run / "slots.parquet")
    observers = pd.read_parquet(run / "observers.parquet")
    activity, residual = recover_activity(slots, grid)
    print(
        f"activity recovered for {len(activity)} years; residual in log k: "
        f"median {residual.median():.4f}, p95 {residual.quantile(0.95):.4f}"
    )
    slots = slots.merge(activity.rename("activity"), left_on="year", right_index=True)
    slots["log_threshold"] = np.log(slots["threshold_msh"].to_numpy(dtype=float))

    # --- C1: the elasticity field, and one |s| per observer ---
    report = check_discretization(
        grid, slots["log_threshold"].to_numpy(), slots["activity"].to_numpy()
    )
    print(
        f"discretization: pooled {report.pooled_relative:.4%}, median pointwise "
        f"{report.median_abs_difference:.4f}, max pointwise {report.max_abs_difference:.4f} "
        f"-> {'agrees' if report.agrees else 'DOES NOT AGREE'}"
    )
    stations, log_slope = observer_elasticity(
        grid,
        slots["station"].to_numpy(),
        slots["log_threshold"].to_numpy(),
        slots["activity"].to_numpy(),
        slots["n_days"].to_numpy(dtype=float),
    )
    _stations_msh, msh_slope = observer_slope_msh(
        grid,
        slots["station"].to_numpy(),
        slots["log_threshold"].to_numpy(),
        slots["activity"].to_numpy(),
        slots["n_days"].to_numpy(dtype=float),
    )
    assert np.array_equal(stations, _stations_msh)
    # **The divisor depends on the space the answer is declared in; the drop rule
    # does not.**  Flatness is a property of the table, so the bar is read on the
    # log elasticity in both modes -- see MIN_ELASTICITY.
    s_values = msh_slope if args.drift_model == "linear_step" else log_slope
    keep = log_slope >= MIN_ELASTICITY
    s_abs = pd.DataFrame({"station": stations[keep], "s_abs": s_values[keep]})
    n_dropped_flat = int((~keep).sum())
    # **A separate file per space, not a column in one.**  The two answers have
    # different units, and a reader who opens one of these and finds the other's
    # numbers in it is exactly the ADR-014 failure.
    suffix = "_linear" if args.drift_model == "linear_step" else ""
    observer_csv = f"step3_drift_conversion_observers{suffix}.csv"
    summary_csv = f"step3_drift_conversion{suffix}.csv"
    units = "1/MSH" if args.drift_model == "linear_step" else "dimensionless"
    kept = s_values[keep]
    print(
        f"divisor ({args.drift_model}, {units}) over {len(s_abs)} observers: "
        f"median {np.median(kept):.6g}, "
        f"IQR {np.quantile(kept, 0.25):.6g}-{np.quantile(kept, 0.75):.6g}, "
        f"p95 {np.quantile(kept, 0.95):.6g}; {n_dropped_flat} dropped flat"
    )
    # ADR-014 rule 3: the spread of the divisor over the population it pools
    # decides whether a pooled division is admissible at all.  Printed in both
    # modes, because the whole case for the linear-step arm is that this number
    # is smaller there.
    p5, p95 = np.quantile(kept, [0.05, 0.95])
    spread = float(p95 / p5) if p5 > 0 else float("nan")
    print(f"divisor spread p95/p5: {spread:.2f} (ADR-014 rule 3 reads this)")

    field = elasticity_field(grid)
    pd.DataFrame(
        {
            "threshold_msh": np.repeat(np.exp(grid.log_threshold), len(grid.activity)),
            "activity": np.tile(grid.activity, len(grid.log_threshold)),
            "elasticity": field.reshape(-1),
        }
    ).to_csv(out / "step3_drift_elasticity.csv", index=False, lineterminator="\n")

    # --- the count-space measurement, rebuilt here so nothing is read second-hand ---
    config = load_run_config(args.config)
    pairs, network, pair_meta = build_pairs(config, quick=False)
    edges = pair_meta["edges"]
    ratios = yearly_log_ratios(pairs, min_paired_days=args.min_paired_days)
    series = None if args.covariate == "none" else network_activity(network, min_station_days=50)
    controlled = control_for_activity(ratios, series, min_years=args.min_years)
    pooled = variogram(controlled, max_lag=args.max_lag)
    print(
        f"count space: sigma {pooled.sigma_rms:.4f}, mu_count {pooled.mu_sigma:.4f}, "
        f"{pooled.n_edges} edges"
    )

    # --- C2: per-edge slopes, the graph solve, the conversion ---
    slopes = edge_slopes(controlled, edges, max_lag=args.max_lag)
    per_observer = decompose(slopes, ridge=args.ridge)
    space = DRIFT_MODEL_SPACE[args.drift_model]
    result = convert(per_observer, s_abs, min_elasticity=0.0, mode=space)
    boot_rms, boot_mean = bootstrap_conversion(
        slopes,
        s_abs,
        n_boot=args.n_boot,
        ridge=args.ridge,
        seed=args.seed,
        mode=space,
    )
    lo, hi = np.quantile(boot_rms, [0.025, 0.975]) if len(boot_rms) else (np.nan, np.nan)
    print(
        f"inverse route: mu_rms {result.mu_rms:.4f} [{lo:.4f}, {hi:.4f}], "
        f"mu_mean_log {result.mu_mean_log:.4f}, "
        f"{result.meta['n_observers_used']} observers "
        f"({result.meta['n_dropped_flat']} dropped flat)"
    )

    pd.DataFrame(
        {
            "station": result.station,
            "sigma_count": result.sigma_count,
            "s_abs": result.s_abs,
            "sigma_threshold": result.sigma_threshold,
            "n_edges": result.n_edges,
        }
    ).merge(
        observers[["station", "recovered_threshold_msh", "n_years"]], on="station", how="left"
    ).to_csv(out / observer_csv, index=False, lineterminator="\n")

    rows = [
        {
            "route": "inverse",
            "summary": "rms",
            "mu": result.mu_rms,
            "mu_lo": lo,
            "mu_hi": hi,
            "sigma": float(np.exp(result.mu_rms)),
            "n_observers": result.meta["n_observers_used"],
            "n_edges": int(len(slopes)),
            "mu_count": pooled.mu_sigma,
            "sigma_count": pooled.sigma_rms,
            "s_median": float(np.median(s_values)),
            "covariate": args.covariate,
            "ridge": args.ridge,
        },
        {
            "route": "inverse",
            "summary": "mean_log",
            "mu": result.mu_mean_log,
            "mu_lo": float(np.quantile(boot_mean, 0.025)) if len(boot_mean) else np.nan,
            "mu_hi": float(np.quantile(boot_mean, 0.975)) if len(boot_mean) else np.nan,
            "sigma": float(np.exp(result.mu_mean_log)),
            "n_observers": result.meta["n_observers_used"],
            "n_edges": int(len(slopes)),
            "mu_count": pooled.mu_sigma,
            "sigma_count": pooled.sigma_rms,
            "s_median": float(np.median(s_values)),
            "covariate": args.covariate,
            "ridge": args.ridge,
        },
    ]

    # --- C3: the forward match ---
    if not args.skip_forward:
        edge_years = edge_year_table(controlled, edges)
        # The simulator plants its own drift, so each slot's **base** threshold is
        # the observer's career mean rather than R1's drifted per-slot value --
        # using the latter would carry R1's fitted drift into a world that is
        # about to be given some.
        base = observers.set_index("station")["recovered_threshold_msh"]
        forward_slots = slots[["station", "year", "activity"]].copy()
        forward_slots["log_threshold"] = np.log(
            base.reindex(forward_slots["station"]).to_numpy(dtype=float)
        )
        forward_slots = forward_slots.dropna(subset=["log_threshold"])
        known = set(zip(forward_slots["station"], forward_slots["year"], strict=True))
        before = len(edge_years)
        edge_years = edge_years[
            [
                (int(a), int(y)) in known and (int(b), int(y)) in known
                for a, b, y in zip(
                    edge_years["station_a"],
                    edge_years["station_b"],
                    edge_years["year"],
                    strict=True,
                )
            ]
        ].reset_index(drop=True)
        print(
            f"forward: {len(edge_years)} of {before} edge-years have both slots "
            f"({len(forward_slots)} slots, {forward_slots['station'].nunique()} observers)"
        )
        observed = pooled.value
        noise_variance, noise_meta = (None, {})
        year_level = float("nan")
        if args.noise == "measured":
            noise_variance, noise_meta = pair_noise_variance(
                pairs, edge_years, inflation=args.inflation
            )
            if args.white == "intercept":
                noise_variance, year_level = with_year_level_variance(
                    noise_variance, pooled.intercept
                )
            print(
                f"noise: measured floor on {noise_meta['n_measured']} edge-years "
                f"({noise_meta['n_imputed']} imputed), pooled measured/Poisson "
                f"{noise_meta['pooled_measured_over_poisson']:.3f}, "
                f"inflation {args.inflation:.2f}, year-level term {year_level:.5f}"
            )
        match = match_scale(
            forward_slots,
            edge_years,
            grid,
            observed,
            mu_grid=(MU_GRID_LINEAR if args.drift_model == "linear_step" else MU_GRID),
            max_lag=args.max_lag,
            n_replicates=args.n_replicates,
            seed=args.seed,
            clip=(float(np.log(THRESHOLD_LO_MSH)), float(np.log(THRESHOLD_HI_MSH))),
            weights=pooled.n_pairs.astype(float),
            noise_variance=noise_variance,
            mode=DRIFT_MODEL_SPACE[args.drift_model],
            floor_msh=DRIFT_LINEAR_T_FLOOR_MSH,
        )
        print(f"forward route: mu_hat {match.mu_hat:.3f} [{match.mu_lo:.3f}, {match.mu_hi:.3f}]")
        print(
            f"curvature: simulated walk {match.curvature_at_hat:+.4f}, "
            f"observed {match.observed_curvature:+.4f} -- "
            + (
                "same sign, the map can explain the shape"
                if match.curvature_at_hat * match.observed_curvature > 0
                else "OPPOSITE SIGN: the map does not explain the observed shape"
            )
        )
        rows.append(
            {
                "route": "forward",
                "summary": "variogram_match",
                "mu": match.mu_hat,
                "mu_lo": match.mu_lo,
                "mu_hi": match.mu_hi,
                "sigma": float(np.exp(match.mu_hat)),
                "n_observers": int(forward_slots["station"].nunique()),
                "n_edges": int(edge_years["edge"].nunique()),
                "mu_count": pooled.mu_sigma,
                "sigma_count": pooled.sigma_rms,
                "s_median": float(np.median(s_values)),
                "covariate": args.covariate,
                "ridge": np.nan,
                "curvature_simulated": match.curvature_at_hat,
                "curvature_observed": match.observed_curvature,
                "noise": args.noise,
                "white": args.white,
                "year_level_variance": year_level,
                "inflation": float(args.inflation),
                "measured_over_poisson": float(
                    noise_meta.get("pooled_measured_over_poisson", np.nan)
                ),
            }
        )
        pd.DataFrame(
            {
                "lag": np.tile(match.lag, len(match.mu_grid)),
                "mu": np.repeat(match.mu_grid, len(match.lag)),
                "simulated": match.simulated.reshape(-1),
                "observed": np.tile(match.observed, len(match.mu_grid)),
            }
        ).to_csv(out / f"step3_drift_forward_curves{suffix}.csv", index=False, lineterminator="\n")
        pd.DataFrame({"mu": match.mu_grid, "sse": match.sse}).to_csv(
            out / f"step3_drift_forward_scan{suffix}.csv", index=False, lineterminator="\n"
        )

        # The sweep scans ``MU_GRID`` and writes one fixed filename, both in log
        # space.  Running it under the linear-step mode would scan the wrong
        # range and overwrite the log answer with numbers in other units -- the
        # ADR-014 failure exactly -- so it is refused rather than reinterpreted.
        if args.noise_sweep and args.drift_model != "walk":
            raise SystemExit("--noise-sweep is a log-space diagnostic; use --drift-model walk")
        if args.noise_sweep:
            _noise_sweep(
                forward_slots,
                edge_years,
                grid,
                pooled,
                pairs,
                out,
                max_lag=args.max_lag,
                n_replicates=args.n_replicates,
                seed=args.seed,
            )

    summary = pd.DataFrame(rows)
    summary["discretization_pooled"] = report.pooled_relative
    summary["activity_residual_median"] = float(residual.median())
    summary["run"] = args.label or run.name
    summary["run_drift_mu"] = float(meta["drift_log_sigma_mean"])
    summary["run_grad_max"] = float(meta.get("mode_grad_max", np.nan))
    # **How much of this fit sits on the acuity clip.**  A fit that has pushed
    # observers onto the bound is not saying where they are, and the elasticity
    # out there is several times what it is in the middle -- so this column is
    # the first thing to read before any row of this table is believed.
    at_bound = float(
        (
            (slots["threshold_msh"] >= THRESHOLD_HI_MSH * 0.999)
            | (slots["threshold_msh"] <= THRESHOLD_LO_MSH * 1.001)
        ).mean()
    )
    summary["share_at_acuity_bound"] = at_bound
    summary["threshold_median_msh"] = float(slots["threshold_msh"].median())
    print(
        f"this fit: {at_bound:.2%} of slots on the acuity clip, median threshold "
        f"{float(slots['threshold_msh'].median()):.1f} MSH"
    )

    summary["drift_model"] = args.drift_model
    # ADR-014 rule 1: the space is in the file, not inferable from the filename.
    summary["divisor_units"] = units
    summary["sigma_units"] = (
        "MSH per sqrt-year" if args.drift_model == "linear_step" else "log acuity per sqrt-year"
    )
    summary["divisor_spread_p95_over_p5"] = spread
    summary["n_dropped_flat"] = n_dropped_flat

    target = out / summary_csv
    if args.append and target.is_file():
        existing = pd.read_csv(target)
        existing = existing[existing["run"] != summary["run"].iloc[0]]
        summary = pd.concat([existing, summary], ignore_index=True)
    summary.to_csv(target, index=False, lineterminator="\n")
    print(f"\nwrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
