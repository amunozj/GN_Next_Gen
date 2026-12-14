r"""Turn a count-space drift measurement into the model's log-threshold units.

**The problem.** A pair log-ratio variogram measures drift in
``log(sum count_a) - log(sum count_b)``.  The model's ``sigma_o`` is the
innovation sd of **log acuity threshold**.  Report 15 published the first as the
second.  The bridge is
:func:`~gn_next_gen.models.detection_elasticity.elasticity`, and it is neither a
constant nor a scalar: over the record's own fitted thresholds ``|s|`` spans a
factor of forty.

**Two routes, because one of them can be wrong without showing it.**

``decompose`` + ``convert``
    The inverse route.  An edge's variogram slope is
    ``sigma_a^2 + sigma_b^2`` in count space, so the edge slopes are a linear
    system in the per-observer variances; solve it, divide each observer by its
    own ``|s_o|``, pool.  Cheap, and exactly as good as the linearization it
    assumes -- which, because ``log k`` is **concave** in ``log T``, carries a
    Jensen bias it cannot measure.

:func:`forward_variogram` + :func:`match_scale`
    The forward route.  Plant a walk of a candidate scale in log threshold, push
    it through the detection table at the record's own thresholds and activity,
    add the sampling noise the record's own matched-day counts imply, and run the
    *same* variogram.  Scan the scale until the simulated ``V(tau)`` matches the
    observed one.  No linearization, and the acuity clip, the heterogeneity, the
    noise floor and the curvature are all in it for free.

Where they agree, the conversion is believable.  Where they do not, the gap is
the Jensen term and the forward route governs, because it is the one that makes
no approximation.

**Everything here is in count space until it is explicitly converted**, and the
names say which: ``sigma_count`` against ``sigma_threshold``.  The units error
this module exists to fix happened because one name served both.

**Two target spaces, and the caller names which.**  ``mode="log"`` converts into
the walk's own units, a scale in log acuity threshold, dividing by
``|d log k / d log T|``.  ``mode="linear_step"`` converts into **MSH per
sqrt(year)** -- what ``drift_model="linear_step"`` declares -- dividing by
``|d log k / d T|``.  The second is the flatter divisor by a long way: the log
slope spans a factor of forty over the deployed table, the per-MSH slope about
2.2 across the record's fitted observers, which is the difference between a
pooled division ADR-014 rule 3 forbids and one it may allow.  Both routes report
the spread either way; the rule is that the reader sees it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gn_next_gen.models.emissions import DetectionGrid, bilinear

__all__ = [
    "CONVERSION_MODES",
    "ConversionResult",
    "ForwardMatch",
    "convert",
    "linear_step_scale",
    "decompose",
    "forward_variogram",
    "match_scale",
    "pair_noise_variance",
    "with_year_level_variance",
]


@dataclass(frozen=True)
class ConversionResult:
    """Per-observer drift, in both spaces, and the two pooled summaries."""

    station: np.ndarray
    sigma_count: np.ndarray
    s_abs: np.ndarray
    sigma_threshold: np.ndarray
    n_edges: np.ndarray

    #: ``log`` of the rms over observers -- what the walk model's single declared
    #: scalar has to be, because it is the value that matches total drift
    #: variance across the population.
    mu_rms: float = float("nan")
    #: The mean of ``log sigma_o`` -- what the ``marginal`` arm's prior is
    #: centred on.  The two differ by Jensen's inequality and both are reported,
    #: because the repo declares the scale in both places.
    mu_mean_log: float = float("nan")
    meta: dict = field(default_factory=dict)


def decompose(
    slopes: pd.DataFrame,
    *,
    ridge: float = 1e-3,
    max_iter: int = 500,
) -> pd.DataFrame:
    r"""Per-observer count-space drift variance, from the edge slopes.

    Solves, over the observers that appear in any edge,

    .. math::

        \min_x \sum_e w_e \left(x_a + x_b - b_e\right)^2
        + \lambda \sum_o \left(x_o - \bar{x}\right)^2,
        \qquad x \ge 0

    where ``b_e`` is the edge's variogram slope and ``x_o = sigma_o^2``.  The
    ridge pulls weakly-determined observers -- the ones on a single short edge --
    toward the population mean rather than to zero or to a bound; shrinking them
    to zero would say the record proved they do not drift, which it did not.

    Non-negativity is imposed by projected gradient rather than by clipping the
    inputs: an unbiased estimate of a small variance is negative about half the
    time, so clipping edge slopes first would bias the answer up.

    Parameters
    ----------
    slopes
        Output of :func:`~gn_next_gen.graph.drift_variogram.edge_slopes`.
    ridge
        ``lambda``.  Sweep it; the answer should not move much.
    max_iter
        Projected-gradient iterations.

    Returns
    -------
    DataFrame
        ``station, sigma_count, variance, n_edges, weight``.
    """
    stations = np.unique(
        np.concatenate([slopes["station_a"].to_numpy(), slopes["station_b"].to_numpy()])
    )
    index = {int(s): i for i, s in enumerate(stations)}
    row_a = np.array([index[int(s)] for s in slopes["station_a"]], dtype=np.int64)
    row_b = np.array([index[int(s)] for s in slopes["station_b"]], dtype=np.int64)
    target = slopes["slope"].to_numpy(dtype=float)
    weight = slopes["weight"].to_numpy(dtype=float)
    weight = weight / weight.mean()

    n = len(stations)
    # Start every observer at half the weighted mean edge slope: an edge carries
    # two observers, so that is the value at which the system is already solved
    # if they are all identical.
    start = max(float(np.average(target, weights=weight)) / 2.0, 1e-8)
    x = np.full(n, start)
    prior = start

    # Lipschitz bound for the projected gradient: each observer appears in at
    # most ``degree`` edges, each contributing 2*w to the curvature.
    degree = np.zeros(n)
    np.add.at(degree, row_a, weight)
    np.add.at(degree, row_b, weight)
    step = 1.0 / (2.0 * degree.max() + 2.0 * ridge + 1e-12)

    for _ in range(max_iter):
        residual = x[row_a] + x[row_b] - target
        gradient = np.zeros(n)
        np.add.at(gradient, row_a, 2.0 * weight * residual)
        np.add.at(gradient, row_b, 2.0 * weight * residual)
        gradient += 2.0 * ridge * (x - prior)
        x = np.maximum(x - step * gradient, 0.0)

    counts = np.zeros(n, dtype=np.int64)
    np.add.at(counts, row_a, 1)
    np.add.at(counts, row_b, 1)
    return pd.DataFrame(
        {
            "station": stations,
            "variance": x,
            "sigma_count": np.sqrt(x),
            "n_edges": counts,
            "weight": degree,
        }
    )


def convert(
    per_observer: pd.DataFrame,
    s_abs: pd.DataFrame,
    *,
    min_elasticity: float = 0.02,
    mode: str = "log",
) -> ConversionResult:
    """Divide each observer's count-space drift by its own slope.

    Parameters
    ----------
    per_observer
        Output of :func:`decompose`.
    s_abs
        ``station, s_abs``: the weighted mean slope for each observer. Which
        slope depends on ``mode`` -- ``|d log k / d log T|`` from
        :func:`~gn_next_gen.models.detection_elasticity.observer_elasticity`
        under ``"log"``, and ``|d log k / d T|`` from
        :func:`~gn_next_gen.models.detection_elasticity.observer_slope_msh`
        under ``"linear_step"``. The column keeps its name because every caller
        and every committed CSV keys on it; ``meta["mode"]`` says which it holds.
    min_elasticity
        Observers flatter than this are **dropped, not clipped**.  Where the
        table is flat the count says nothing about the threshold, so dividing
        gives an arbitrarily large drift that is an artifact of the division.
        How many are dropped is recorded in ``meta``.  Under ``"linear_step"``
        the slope is in ``1/MSH`` and runs two orders of magnitude smaller, so a
        caller passing a bar meant for the log slope would drop the whole
        population: pass one in the right units.
    mode
        Which space the answer is wanted in.  ``"log"`` returns a scale in log
        acuity threshold -- what ``drift_model="walk"`` declares -- and
        ``"linear_step"`` one in **MSH per sqrt(year)**, what
        ``drift_model="linear_step"`` declares.  The arithmetic is the same
        division either way; what changes is the slope handed in, and therefore
        the units of the answer.  ADR-014 rule 1: the space is named at the call,
        never inferred from context.

    Returns
    -------
    ConversionResult
        ``sigma_threshold`` carries the units ``mode`` asked for, and
        ``meta["mode"]`` records which.
    """
    if mode not in CONVERSION_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {CONVERSION_MODES}")
    merged = per_observer.merge(s_abs, on="station", how="inner")
    usable = merged[merged["s_abs"] >= min_elasticity].copy()
    usable["sigma_threshold"] = usable["sigma_count"] / usable["s_abs"]

    positive = usable[usable["sigma_threshold"] > 0]
    sigma = positive["sigma_threshold"].to_numpy(dtype=float)
    rms = float(np.sqrt(np.mean(sigma**2))) if len(sigma) else float("nan")
    return ConversionResult(
        station=usable["station"].to_numpy(),
        sigma_count=usable["sigma_count"].to_numpy(dtype=float),
        s_abs=usable["s_abs"].to_numpy(dtype=float),
        sigma_threshold=usable["sigma_threshold"].to_numpy(dtype=float),
        n_edges=usable["n_edges"].to_numpy(),
        mu_rms=float(np.log(rms)) if rms > 0 else float("nan"),
        mu_mean_log=float(np.mean(np.log(sigma))) if len(sigma) else float("nan"),
        meta={
            "n_observers_in": int(len(merged)),
            "n_observers_used": int(len(usable)),
            "n_dropped_flat": int((merged["s_abs"] < min_elasticity).sum()),
            "n_zero_drift": int(len(usable) - len(positive)),
            "min_elasticity": float(min_elasticity),
            "mode": mode,
            # ADR-014 rule 3: a pooled division is only admissible if the thing
            # divided by is nearly constant over the population it pools.  The
            # spread is reported whether or not it passes, because the rule is
            # that the reader sees it -- not that the code decides.
            "s_abs_p5": float(np.percentile(usable["s_abs"], 5)) if len(usable) else float("nan"),
            "s_abs_median": float(np.median(usable["s_abs"])) if len(usable) else float("nan"),
            "s_abs_p95": float(np.percentile(usable["s_abs"], 95)) if len(usable) else float("nan"),
            "s_abs_spread_p95_over_p5": (
                float(np.percentile(usable["s_abs"], 95) / np.percentile(usable["s_abs"], 5))
                if len(usable) and np.percentile(usable["s_abs"], 5) > 0
                else float("nan")
            ),
        },
    )


@dataclass(frozen=True)
class ForwardMatch:
    """A scan over declared scales, and the one whose forward variogram fits."""

    mu_grid: np.ndarray
    sse: np.ndarray
    simulated: np.ndarray
    observed: np.ndarray
    lag: np.ndarray
    mu_hat: float
    mu_lo: float
    mu_hi: float
    curvature_at_hat: float
    #: The same statistic on the real curve.  If a pure walk through the concave
    #: detection table reproduces the observed sign and size, the saturation is
    #: the map; if it does not, the saturation is a statement about observers.
    observed_curvature: float = float("nan")
    meta: dict = field(default_factory=dict)


#: The drift spaces a conversion can target.  ``"log"`` is the walk's own, a
#: scale in log acuity threshold; ``"linear_step"`` is a scale in **MSH per
#: sqrt(year)**, which is what ``drift_model="linear_step"`` declares.  The names
#: are the model's, so a reader never has to map one vocabulary onto another.
CONVERSION_MODES = ("log", "linear_step")


def linear_step_scale(
    base_log_threshold: np.ndarray,
    sigma_lin: float,
    *,
    floor_msh: float,
) -> np.ndarray:
    """``sigma_o = sigma_lin / max(T, floor)``, per slot.

    The one place either route divides, so the forward simulation and the
    inverse conversion cannot come apart -- and the same expression
    ``log_rate_ratio`` evaluates, including the floor, which is load-bearing:
    without it the scale diverges as ``T -> 0``, and it does so where the
    detection table is flattest and the likelihood cannot object.
    """
    threshold = np.maximum(np.exp(np.asarray(base_log_threshold, dtype=float)), float(floor_msh))
    return float(sigma_lin) / threshold


def _simulate_log_k(
    grid: DetectionGrid,
    base_log_threshold: np.ndarray,
    activity: np.ndarray,
    year: np.ndarray,
    station_index: np.ndarray,
    sigma: float | np.ndarray,
    rng: np.random.Generator,
    *,
    clip: tuple[float, float],
) -> np.ndarray:
    """One realization of ``log k`` per slot, under a walk of scale ``sigma``.

    The walk runs in **elapsed years** within each observer's own run of slots,
    with ``sqrt(gap)`` scaling, exactly as ``log_rate_ratio`` builds it -- a
    ten-year interruption must cost ten years of wandering, not one.  The run's
    first slot carries no innovation, which is the same pin the fit applies.

    ``sigma`` may be a scalar -- the walk, one declared scale in log threshold --
    or **one value per slot**, which is how the linear-step arm is planted: there
    the scale is ``sigma_lin / T``, so it varies across observers and the
    innovation it multiplies is the one at that slot.  Same code path either way,
    because the generator must plant what ``log_rate_ratio`` fits.
    """
    order = np.lexsort((year, station_index))
    log_k = np.empty(len(order), dtype=float)

    scale = np.broadcast_to(np.asarray(sigma, dtype=float), (len(order),))
    sorted_scale = scale[order]

    drift = np.zeros(len(order))
    start = 0
    sorted_station = station_index[order]
    sorted_year = year[order].astype(float)
    while start < len(order):
        stop = start + 1
        while stop < len(order) and sorted_station[stop] == sorted_station[start]:
            stop += 1
        years = sorted_year[start:stop]
        if len(years) > 1:
            gap = np.diff(years)
            steps = rng.normal(0.0, sorted_scale[start + 1 : stop] * np.sqrt(gap))
            drift[start + 1 : stop] = np.cumsum(steps)
        start = stop

    unsorted = np.empty(len(order))
    unsorted[order] = drift
    log_t = np.clip(base_log_threshold + unsorted, clip[0], clip[1])
    log_k[:] = np.asarray(bilinear(grid.log_threshold, grid.activity, grid.log_k, log_t, activity))
    return log_k


def _lag_pairs(edge: np.ndarray, year: np.ndarray, max_lag: int) -> tuple[np.ndarray, ...]:
    """Every within-edge year pair at a lag of 1..max_lag, as flat index arrays.

    Precomputed **once** and reused for every replicate and every candidate
    scale: which rows pair with which depends on the record's calendar alone,
    not on the realization, so recomputing it inside the scan would be the whole
    cost of the scan.
    """
    left, right, lags = [], [], []
    order = np.lexsort((year, edge))
    sorted_edge = edge[order]
    boundaries = np.flatnonzero(np.diff(sorted_edge)) + 1
    starts = np.concatenate([[0], boundaries])
    stops = np.concatenate([boundaries, [len(order)]])
    for begin, end in zip(starts, stops, strict=True):
        block = order[begin:end]
        if len(block) < 2:
            continue
        years = year[block].astype(np.int64)
        lag = years[None, :] - years[:, None]
        keep = (lag >= 1) & (lag <= max_lag)
        i, j = np.nonzero(keep)
        left.append(block[i])
        right.append(block[j])
        lags.append(lag[keep])
    if not left:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64)
    return (
        np.concatenate(left).astype(np.int64),
        np.concatenate(right).astype(np.int64),
        np.concatenate(lags).astype(np.int64),
    )


#: Fewest matched days in an edge-year before its day-level variance is read.
#: Below this the variance estimate is noisier than the thing it estimates, and
#: the row falls back to a rescaled Poisson value.
MIN_DAYS_FOR_NOISE = 5


def pair_noise_variance(
    pairs: pd.DataFrame,
    edge_years: pd.DataFrame,
    *,
    min_days: int = MIN_DAYS_FOR_NOISE,
    inflation: float = 1.0,
) -> tuple[np.ndarray, dict]:
    r"""``Var[log Σa − log Σb]`` per edge-year, measured on the days themselves.

    **Why this exists.**  :func:`forward_variogram` used to add counting noise as
    two *independent* Poisson draws, which makes the variogram floor
    ``2·mean(1/Σa + 1/Σb)``.  Two observers of the same Sun on the same days are
    not independent -- they are two thinnings of one group population, so the
    shared fluctuation cancels in their log ratio -- while each observer's own
    counts are over-dispersed relative to Poisson.  Measured, the first effect
    wins by about threefold, on the real record as much as on a planted world
    (`report 18 §6 <../../docs/results/step-3-18-the-drift-conversion.md>`_).

    **The estimator.**  Within one ``(edge, year)``, with ``c = Σa/Σb``,

    .. math::

        \mathrm{Var}\!\left[\log \Sigma_a - \log \Sigma_b\right]
        \;\approx\; n \, \mathrm{Var}_d\!\left(y_a - c\,y_b\right) / \Sigma_a^2

    to first order.  ``c`` puts the two observers on one scale and what is left
    is the day-level disagreement their ratio actually carries: no Poisson
    assumption, and no independence assumption between the two observers.

    Parameters
    ----------
    pairs
        The day-level matched-pair table: ``edge, year, count_a, count_b,
        weight``.  Collapsed is fine -- the estimator uses no day ordering.
    edge_years
        The year-level rows to return a variance for, in their own order.
    min_days
        Below this many matched days a row is not measured; see Notes.
    inflation
        Multiplier for serial correlation between days within a year, which the
        estimator cannot see and which can only raise the answer.  ``1.0`` leaves
        it uncorrected; pass a measured factor to correct it, and say which.

    Returns
    -------
    (variance, meta)
        ``variance`` is aligned to ``edge_years``' rows.

    Notes
    -----
    **Days within a year are assumed independent of each other.**  Group
    lifetimes are days to weeks and a group sitting near one observer's threshold
    is missed for its whole life, so the disagreement is serially correlated and
    this is an **under**-estimate.  It is therefore a *lower* bound on the floor,
    which makes any drift scale read against it an *upper* bound.  ``inflation``
    is the hook for a measured correction and is not applied by default.

    A row with too few days takes the independent-Poisson value rescaled by the
    pooled ``measured / Poisson`` ratio of the rows that were measured -- better
    than raw Poisson, which is wrong by the factor this function exists to
    measure, and honest about being an imputation.  ``meta["n_imputed"]`` counts
    them.
    """
    measured: dict[tuple[int, int], float] = {}
    poisson: dict[tuple[int, int], float] = {}
    for key, block in pairs.groupby(["edge", "year"], sort=False):
        a = block["count_a"].to_numpy(dtype=float)
        b = block["count_b"].to_numpy(dtype=float)
        w = block["weight"].to_numpy(dtype=float)
        sum_a, sum_b, n_days = float((a * w).sum()), float((b * w).sum()), float(w.sum())
        if sum_a <= 0 or sum_b <= 0:
            continue
        own_key = (int(key[0]), int(key[1]))
        poisson[own_key] = 1.0 / sum_a + 1.0 / sum_b
        if n_days < min_days:
            continue
        residual = a - (sum_a / sum_b) * b
        centred = residual - np.average(residual, weights=w)
        variance = float(np.average(centred**2, weights=w)) * n_days / (n_days - 1)
        measured[own_key] = n_days * variance / sum_a**2

    shared = [k for k in measured if k in poisson]
    ratio = (
        float(np.mean([measured[k] for k in shared]) / np.mean([poisson[k] for k in shared]))
        if shared
        else 1.0
    )

    out = np.empty(len(edge_years), dtype=float)
    n_imputed = 0
    keys = zip(edge_years["edge"].to_numpy(), edge_years["year"].to_numpy(), strict=True)
    for i, (edge, year) in enumerate(keys):
        own_key = (int(edge), int(year))
        if own_key in measured:
            out[i] = measured[own_key]
        else:
            n_imputed += 1
            out[i] = ratio * poisson.get(own_key, float(np.mean(list(poisson.values()))))
    out *= float(inflation)
    return out, {
        "n_measured": int(len(edge_years) - n_imputed),
        "n_imputed": int(n_imputed),
        "pooled_measured_over_poisson": ratio,
        "inflation": float(inflation),
        "min_days": int(min_days),
    }


def with_year_level_variance(
    variance: np.ndarray, observed_intercept: float
) -> tuple[np.ndarray, float]:
    r"""Add the white year-level term the counting floor does not contain.

    :func:`pair_noise_variance` reads the variance **within** a year and scales
    it to the year's total, so anything that moves an observer's whole year at
    once -- a season of haze, a change of eyepiece, a year of calling a pair of
    spots one group -- is invisible to it: it sits in that year's own mean.  It
    is not drift either, because it does not accumulate; a walk shows up in the
    variogram's **slope** and this shows up in its **intercept**.

    The observed variogram separates the two for free.  Its intercept is the
    ``tau -> 0`` limit, which a walk contributes nothing to, so

    .. math::  I \approx 2\,\overline{v_{\text{count}}} + 2\,\overline{v_{\text{year}}}

    and the second term is what is left after the first is measured.  It is
    added to every row, because nothing here says which observers carry it.

    **This makes the forward route a slope matcher, and that is the point.**
    Calibrating the simulated intercept to the observed one spends the intercept:
    the scan can no longer read drift out of the level, only out of the rise, and
    drift is a rise.  What it buys is a null that means something -- a world with
    no drift now has a flat curve the simulator can reproduce exactly, so a scan
    that still reports drift there is reporting its own defect.

    Returns the raised variance and the per-row term, which is zero when the
    counting floor already accounts for the whole intercept.
    """
    variance = np.asarray(variance, dtype=float)
    year_level = max(float(observed_intercept) / 2.0 - float(np.mean(variance)), 0.0)
    return variance + year_level, year_level


def forward_variogram(
    slots: pd.DataFrame,
    edge_years: pd.DataFrame,
    grid: DetectionGrid,
    sigma: float,
    *,
    max_lag: int,
    n_replicates: int,
    seed: int,
    clip: tuple[float, float],
    counting_noise: bool = True,
    noise_variance: np.ndarray | None = None,
    pairs: tuple[np.ndarray, ...] | None = None,
    rows: tuple[np.ndarray, np.ndarray] | None = None,
    mode: str = "log",
    floor_msh: float | None = None,
) -> np.ndarray:
    """``V(tau)`` a walk of scale ``sigma`` would produce, on this record's graph.

    Parameters
    ----------
    slots
        ``station, year, log_threshold, activity`` -- the record's own fitted
        thresholds and each year's activity.
    edge_years
        ``edge, year, station_a, station_b, sum_a, sum_b``: one row per edge-year
        the real measurement kept, carrying the real year totals so the
        simulated sampling noise is the real sampling noise.
    sigma
        The candidate scale.  Under ``mode="log"`` it is in **log threshold** per
        sqrt(year); under ``mode="linear_step"`` it is in **MSH** per sqrt(year),
        and is divided by each slot's own threshold before the walk is planted.
    mode, floor_msh
        Which drift space the candidate lives in, and the floor the linear-step
        division clamps at -- the model's own
        :data:`~gn_next_gen.models.network.DRIFT_LINEAR_T_FLOOR_MSH` when the
        caller does not say.  Planting a walk in one space and declaring the
        answer in the other is the ADR-014 defect itself, so the space is named
        at the call rather than inferred.
    counting_noise
        Add counting noise.  With it off the simulated variogram has no intercept
        and the match is to the slope alone, which is a diagnostic rather than
        the measurement.
    noise_variance
        ``Var[log Σa − log Σb]`` per edge-year, from :func:`pair_noise_variance`.
        **Pass it.**  Left out, the noise falls back to two independent Poisson
        draws, which is the model that was measured wrong by about threefold on
        the record and by 2.8-3.1x on the planted worlds -- it is kept only so
        the earlier readings can be reproduced.
    pairs, rows
        Precomputed index arrays from :func:`_lag_pairs` and
        :func:`forward_indices`.  Pass them when scanning, or every candidate
        scale pays to rebuild them.

    Returns
    -------
    numpy.ndarray
        ``V(tau)`` for ``tau = 1 .. max_lag``, pooled over replicates.
    """
    if rows is None:
        rows = forward_indices(slots, edge_years)
    rows_a, rows_b = rows
    if pairs is None:
        pairs = _lag_pairs(edge_years["edge"].to_numpy(), edge_years["year"].to_numpy(), max_lag)
    left, right, lag = pairs

    stations = np.unique(slots["station"].to_numpy())
    station_index = np.searchsorted(stations, slots["station"].to_numpy())
    base = slots["log_threshold"].to_numpy(dtype=float)
    activity = slots["activity"].to_numpy(dtype=float)
    year = slots["year"].to_numpy()
    total_a = edge_years["sum_a"].to_numpy(dtype=float)
    total_b = edge_years["sum_b"].to_numpy(dtype=float)
    sd_a = 1.0 / np.sqrt(np.maximum(total_a, 1.0))
    sd_b = 1.0 / np.sqrt(np.maximum(total_b, 1.0))
    sd_measured = (
        None if noise_variance is None else np.sqrt(np.maximum(np.asarray(noise_variance), 0.0))
    )
    if sd_measured is not None and len(sd_measured) != len(edge_years):
        raise ValueError(
            f"noise_variance has {len(sd_measured)} rows, edge_years has {len(edge_years)}"
        )

    if mode not in CONVERSION_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {CONVERSION_MODES}")
    if mode == "linear_step":
        if floor_msh is None:
            from gn_next_gen.models.network import DRIFT_LINEAR_T_FLOOR_MSH

            floor_msh = DRIFT_LINEAR_T_FLOOR_MSH
        planted = linear_step_scale(base, float(sigma), floor_msh=float(floor_msh))
    else:
        planted = float(sigma)

    rng = np.random.default_rng(seed)
    accumulated = np.zeros(max_lag + 1)
    counts = np.zeros(max_lag + 1, dtype=np.int64)

    for _ in range(n_replicates):
        log_k = _simulate_log_k(grid, base, activity, year, station_index, planted, rng, clip=clip)
        ratio = log_k[rows_a] - log_k[rows_b]
        if counting_noise and sd_measured is not None:
            # One draw per edge-year, because the measured variance is already
            # the variance of the whole ``log Σa − log Σb`` -- the two sides are
            # not separable once their correlation is in the number.
            ratio = ratio + rng.normal(0.0, sd_measured)
        elif counting_noise:
            # The superseded model, kept only to reproduce earlier readings: two
            # independent Poisson draws at the year totals.  ``sd of log(total)``
            # is ``1/sqrt(total)`` to first order **if** the two observers are
            # independent given the latent Sun, and measured, they are not.
            ratio = ratio + rng.normal(0.0, sd_a) - rng.normal(0.0, sd_b)
        difference = ratio[right] - ratio[left]
        np.add.at(accumulated, lag, difference**2)
        np.add.at(counts, lag, 1)

    return accumulated[1:] / np.maximum(counts[1:], 1)


def forward_indices(slots: pd.DataFrame, edge_years: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Which slot row each side of each edge-year refers to."""
    slot_of = {
        (int(s), int(y)): i
        for i, (s, y) in enumerate(
            zip(slots["station"].to_numpy(), slots["year"].to_numpy(), strict=True)
        )
    }
    rows_a = np.array(
        [
            slot_of[(int(a), int(y))]
            for a, y in zip(
                edge_years["station_a"].to_numpy(), edge_years["year"].to_numpy(), strict=True
            )
        ],
        dtype=np.int64,
    )
    rows_b = np.array(
        [
            slot_of[(int(b), int(y))]
            for b, y in zip(
                edge_years["station_b"].to_numpy(), edge_years["year"].to_numpy(), strict=True
            )
        ],
        dtype=np.int64,
    )
    return rows_a, rows_b


def match_scale(
    slots: pd.DataFrame,
    edge_years: pd.DataFrame,
    grid: DetectionGrid,
    observed: np.ndarray,
    *,
    mu_grid: np.ndarray,
    max_lag: int,
    n_replicates: int = 200,
    seed: int = 20261204,
    clip: tuple[float, float],
    weights: np.ndarray | None = None,
    noise_variance: np.ndarray | None = None,
    mode: str = "log",
    floor_msh: float | None = None,
) -> ForwardMatch:
    """Scan declared scales; return the one whose forward ``V(tau)`` fits best.

    The objective is the pair-count-weighted sum of squares between the
    simulated and the observed variogram over lags ``1..max_lag``.  **Weighting
    by pair count, not uniformly**: the same weighting the real fit uses, so the
    match is to the curve as the measurement reads it and not to its tail.

    ``noise_variance`` is handed to every call of :func:`forward_variogram` and
    is what the floor is built from; see that function for why leaving it out is
    a reproduction of a superseded reading rather than a default.

    The interval is a profile one: every ``mu`` whose SSE is within one
    replicate-to-replicate standard error of the minimum, widened by one node on
    each side because nothing finer than the grid is expressible.  It is not a
    posterior and is not claimed to be.

    ``mode`` says which space ``mu_grid`` lives in and is passed straight to
    :func:`forward_variogram`: ``log mu`` is a log-threshold scale under
    ``"log"`` and a **log MSH-per-sqrt-year** scale under ``"linear_step"``.  The
    returned ``mu`` carries the same units as the grid it was scanned over, and
    nothing here converts between them.
    """
    rows = forward_indices(slots, edge_years)
    pairs = _lag_pairs(edge_years["edge"].to_numpy(), edge_years["year"].to_numpy(), max_lag)
    lag = np.arange(1, max_lag + 1)
    if weights is None:
        weights = np.ones(max_lag, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()

    simulated = np.empty((len(mu_grid), max_lag))
    sse = np.empty(len(mu_grid))
    for i, mu in enumerate(mu_grid):
        curve = forward_variogram(
            slots,
            edge_years,
            grid,
            float(np.exp(mu)),
            max_lag=max_lag,
            n_replicates=n_replicates,
            seed=seed + i,
            clip=clip,
            noise_variance=noise_variance,
            pairs=pairs,
            rows=rows,
            mode=mode,
            floor_msh=floor_msh,
        )
        simulated[i] = curve
        sse[i] = float(np.sum(weights * (curve - observed) ** 2))

    best = int(np.argmin(sse))
    # The scan's own noise: refit the best node with a different seed and take
    # the SSE difference as one standard error.  A flat-bottomed objective then
    # widens the interval instead of pretending to a precision the scan has not
    # got.
    repeat = forward_variogram(
        slots,
        edge_years,
        grid,
        float(np.exp(mu_grid[best])),
        max_lag=max_lag,
        n_replicates=n_replicates,
        seed=seed + 9973,
        clip=clip,
        noise_variance=noise_variance,
        pairs=pairs,
        rows=rows,
        mode=mode,
        floor_msh=floor_msh,
    )
    noise = abs(float(np.sum(weights * (repeat - observed) ** 2)) - sse[best])
    inside = np.flatnonzero(sse <= sse[best] + max(noise, 1e-18))
    # **Never narrower than the grid can express.**  With enough replicates the
    # SSE noise shrinks below the spacing between nodes and the interval
    # collapses onto the single best node, which would claim a precision the
    # scan has not got: the truth may sit anywhere within half a step of it, and
    # nothing here can see where.  ADR-013 rule 1 -- a bar is read at the
    # resolution of the instrument reading it -- so the interval is widened to
    # the neighbouring nodes.
    lo_index = max(int(inside.min()) - 1, 0)
    hi_index = min(int(inside.max()) + 1, len(mu_grid) - 1)

    # Curvature as a share of ``V`` at the longest fitted lag -- the same
    # dimensionless statistic ``quadratic_share`` reports, so the simulated and
    # the observed numbers are directly comparable.  This is what tells a
    # saturation produced by the concave map apart from one produced by the
    # observers.
    def _curvature(curve: np.ndarray) -> float:
        return float(np.polyfit(lag, curve, 2)[0] * max_lag**2 / max(curve[-1], 1e-12))

    curvature = _curvature(simulated[best])
    observed_curvature = _curvature(np.asarray(observed, dtype=float))
    return ForwardMatch(
        mu_grid=np.asarray(mu_grid, dtype=float),
        sse=sse,
        simulated=simulated,
        observed=np.asarray(observed, dtype=float),
        lag=lag,
        mu_hat=float(mu_grid[best]),
        mu_lo=float(mu_grid[lo_index]),
        mu_hi=float(mu_grid[hi_index]),
        curvature_at_hat=curvature,
        observed_curvature=observed_curvature,
        meta={
            "n_replicates": int(n_replicates),
            "noise": "measured" if noise_variance is not None else "poisson",
            "n_edge_years": int(len(edge_years)),
            "n_slots": int(len(slots)),
            "sse_min": float(sse[best]),
            "sse_noise": float(noise),
            "grid_step": float(np.diff(mu_grid).mean()) if len(mu_grid) > 1 else float("nan"),
        },
    )
