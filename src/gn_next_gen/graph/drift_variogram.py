"""How fast observers really drift, measured from pairs rather than from a fit.

**Why this exists.** The drift scale ``sigma_o`` -- the sd of an observer's annual
innovation in log acuity -- is *declared* in this model, not fitted, and the
declaration is now the model rather than a prior the fit can slide along
(``network.DRIFT_SIGMA``).  Three routes to identifying it from the calibration
likelihood have closed: joint MAP is exactly invariant under
``(sigma, zeta) -> (c*sigma, zeta/c)``, and both marginal routes return a sharp
maximum that lands in the same place on a world with no drift at all (report 12,
T2 = 1.00x).  Meanwhile the declared value's whole provenance is Uto (2023), a
psychometrics simulation on essay raters, and every drift number in this project
with a known truth is synthetic.  Nothing had ever measured the quantity on the
real record.

**Why a variogram, and why on pairs.** Two observers who watch the same Sun on
the same days give a ratio that cancels the Sun: if ``y_a ~ k_a * N`` and
``y_b ~ k_b * N`` then ``log(sum y_a / sum y_b)`` estimates ``log k_a - log k_b``,
free of the latent count.  Under the model each ``log k`` is a random walk, so
that difference is the difference of two independent walks plus the sampling
noise of one year's counts, and its variogram is **linear in the lag with an
intercept**::

    V(tau) = E[ (R(y + tau) - R(y))^2 ] = 2 sigma_white^2 + (sigma_a^2 + sigma_b^2) * tau

The slope is the drift and the intercept is the noise.  That is the whole point:
white measurement error, however large, contributes only to the intercept, so it
cannot be mistaken for drift, and drift cannot hide inside it.  Pooled over pairs
with ``sigma_a^2 + sigma_b^2 = 2 E[sigma^2]``, the slope returns the rms scale

    sigma_rms = sqrt(slope / 2)

No optimizer, no mode, no Hessian, and nothing that the identifiability ridge can
touch -- the ridge is a property of the joint objective, and this never writes
one down.

.. warning::

   **Everything this module returns is in LOG COUNT, not log threshold.**
   ``sigma_rms`` and ``mu_sigma`` are the sd and log-sd of the annual innovation
   in ``log(sum count_a) - log(sum count_b)``.  The model's ``sigma_o`` is the
   innovation sd of an observer's **log acuity threshold**, and the two differ by
   ``d log k / d log T`` -- which over the real record's observers has a median
   of 0.253 and runs from 0.03 to 1.2.

   This docstring said ``sigma_rms`` was "directly comparable to
   ``exp(DRIFT_LOG_SIGMA_MEAN)``" until 2026-12-04, and report 14 declared it on
   that basis.  It is not.  Convert with
   :mod:`gn_next_gen.models.detection_elasticity` and
   :mod:`gn_next_gen.graph.drift_conversion` before comparing any number from
   here to a model constant.  ADR-014.

**What can go wrong, and what is done about it.** Two observers with different
thresholds respond differently to activity, because the group-area law moves with
the cycle (ADR-011), so their ratio carries an ~11-year periodic signal that a
variogram would read as a walk at the lags that matter most.  The activity
covariate is therefore not optional, and because the control is the step that can
sink the measurement, :func:`variogram` is run under several covariates and the
spread across them is reported rather than hidden -- see
``scripts/measure_observer_overlap_drift.py``.

This module is deliberately independent of :mod:`gn_next_gen.models.network`: it
imports no model, no layout and no objective, so a result here is evidence about
the record rather than an echo of the thing being calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: Fewest matched days in a year before that year's ratio is used at all.
#:
#: The yearly log ratio's sampling variance goes roughly as ``1/n_a + 1/n_b``, so
#: a year with a handful of matched days contributes an enormous intercept and a
#: little leverage.  Dropping those costs almost nothing and keeps the intercept
#: interpretable as a noise floor.
MIN_PAIRED_DAYS = 20

#: Fewest usable years on an edge before it enters the variogram.
#:
#: A slope in lag needs a span.  20 keeps **1,506** of the real record's 20,315
#: edges -- 40,299 edge-years spanning 1841-2018, though with an interquartile
#: range of 1983-2000 and only 2.3% before 1900, so this is a modern-record
#: measurement whatever the span says --
#: and still reaches lags past 30 years; the sensitivity to this choice is swept
#: over 10/15/20/30 and committed beside the headline rather than assumed.
MIN_YEARS = 20

#: Largest lag read, in years, and **the one judgement call in the estimator**.
#:
#: Measured on the record, ``V(tau)`` is strikingly linear from 1 to about 13
#: years and then flattens: 0.0165 at lag 1 rising evenly to 0.0459 at 13, then
#: 0.045-0.048 across 14-20.  A pure random walk cannot do that -- its variogram
#: is linear forever -- so **observer acuity is not an unbounded walk at career
#: length**, which is a finding about the model's drift prior and not a nuisance.
#: Past 20 the curve is non-monotone and the contributing edges are a different,
#: selected population (only the longest-lived pairs reach those lags, and the
#: pair count has fallen by 4x), so the far tail is read as a diagnostic rather
#: than fitted.
#:
#: 15 is therefore the default: the largest range over which the model being
#: fitted is the model the data shows.  Fitting through the saturation instead
#: *lowers* the slope and so understates the drift -- 30 gives mu = -3.59 against
#: 15's -3.4 -- so this choice is not the one that flatters the conclusion, and
#: the sweep over 10/15/20/30 is committed beside the headline either way.
MAX_LAG = 15


@dataclass(frozen=True)
class Variogram:
    """An empirical variogram and the line fitted through it.

    Attributes
    ----------
    lag
        Lags in years, ``1 .. max_lag``.
    value
        ``V(tau)``: mean squared difference of the yearly log ratio at that lag.
    n_pairs
        How many (edge, year) pairs went into each lag.
    slope, intercept
        Weighted least-squares fit of ``V = intercept + slope * lag``.
    sigma_rms
        ``sqrt(slope / 2)``, the per-observer drift scale per sqrt(year), **in
        log count**.  Not comparable to ``DRIFT_LOG_SIGMA_MEAN`` without the
        detection table's elasticity; see the module warning and ADR-014.
    mu_sigma
        ``log(sigma_rms)``.  Named ``mu_count`` wherever this project writes it
        down now, for the same reason.
    expected_white
        The intercept predicted from counting statistics alone,
        ``2 * mean(1/n_a + 1/n_b)``.  A check, not a fitted quantity: an
        intercept far above it means the per-year ratio is overdispersed
        relative to Poisson, which is expected and harmless here, while an
        intercept far *below* it would mean the years are not independent and
        the estimator's premise is wrong.
    n_edges, n_years
        Data behind the fit.
    """

    lag: np.ndarray
    value: np.ndarray
    n_pairs: np.ndarray
    slope: float
    intercept: float
    sigma_rms: float
    mu_sigma: float
    expected_white: float
    n_edges: int
    n_years: int
    meta: dict = field(default_factory=dict)


def yearly_log_ratios(
    pairs: pd.DataFrame,
    *,
    min_paired_days: int = MIN_PAIRED_DAYS,
) -> pd.DataFrame:
    """Collapse matched pairs to one log ratio per ``(edge, year)``.

    Parameters
    ----------
    pairs
        Long format with ``edge, year, count_a, count_b, weight`` -- the columns
        :class:`gn_next_gen.graph.overlap.PairTable` carries, where ``weight`` is
        how many identical matched days a collapsed row stands for.
    min_paired_days
        Years with fewer matched days than this are dropped.

    Returns
    -------
    DataFrame
        ``edge, year, log_ratio, n_days, sum_a, sum_b`` with one row per usable
        ``(edge, year)``.

    Notes
    -----
    The ratio is formed from the **year's totals**, not from a mean of daily
    ratios: a daily ratio is undefined whenever either observer reports zero, and
    spotless days are a large and informative part of this record.  Summing first
    keeps those days in the denominator of the year's exposure, and the year is
    dropped only if a whole year's total is zero for one of the two -- which is a
    real statement about that pair, not a missing value.
    """
    frame = pairs.copy()
    frame["wa"] = frame["count_a"] * frame["weight"]
    frame["wb"] = frame["count_b"] * frame["weight"]
    grouped = frame.groupby(["edge", "year"], sort=True).agg(
        sum_a=("wa", "sum"),
        sum_b=("wb", "sum"),
        n_days=("weight", "sum"),
    )
    grouped = grouped.reset_index()
    usable = grouped[
        (grouped["n_days"] >= min_paired_days) & (grouped["sum_a"] > 0) & (grouped["sum_b"] > 0)
    ].copy()
    usable["log_ratio"] = np.log(usable["sum_a"].to_numpy(dtype=float)) - np.log(
        usable["sum_b"].to_numpy(dtype=float)
    )
    return usable.reset_index(drop=True)


def control_for_activity(
    ratios: pd.DataFrame,
    activity: pd.Series | None,
    *,
    min_years: int = MIN_YEARS,
) -> pd.DataFrame:
    """Remove each edge's own activity response from its log ratio.

    Two observers with different thresholds remove different fractions of the
    group population as the cycle moves, so their ratio carries a periodic
    activity signal.  This regresses each edge's ``log_ratio`` on
    ``log(activity)`` **separately**, with its own intercept and slope, and
    returns the residual.

    Per-edge rather than pooled, and on ``log(activity)`` rather than on
    activity, because that is what makes the control robust to the activity
    proxy's own calibration: if a proxy is any power law in the true activity,
    ``log proxy = c + b log true``, then a per-edge linear fit absorbs ``c`` into
    the intercept and ``b`` into the slope.  The proxy therefore needs to track
    the cycle's *shape*, not its scale -- which is why a proxy spliced across
    surveys of differing depth is still usable here.

    Parameters
    ----------
    ratios
        Output of :func:`yearly_log_ratios`.
    activity
        Activity level indexed by year.  ``None`` returns the ratios
        uncontrolled, which is the arm that prices the control.
    min_years
        Edges with fewer usable years are dropped, before and after the join.

    Returns
    -------
    DataFrame
        ``ratios`` with a ``residual`` column, and ``activity_slope`` per edge.
    """
    frame = ratios.copy()
    counts = frame.groupby("edge")["year"].transform("size")
    frame = frame[counts >= min_years].copy()
    if activity is None:
        frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform(
            "mean"
        )
        frame["activity_slope"] = np.nan
        return frame.reset_index(drop=True)

    levels = pd.Series(activity, name="activity").astype(float)
    frame = frame.join(levels, on="year", how="inner")
    frame = frame[np.isfinite(frame["activity"]) & (frame["activity"] > 0)].copy()
    frame["log_activity"] = np.log(frame["activity"].to_numpy(dtype=float))
    counts = frame.groupby("edge")["year"].transform("size")
    frame = frame[counts >= min_years].copy()

    residuals = np.empty(len(frame), dtype=float)
    slopes = np.empty(len(frame), dtype=float)
    position = 0
    for _edge, block in frame.groupby("edge", sort=False):
        x = block["log_activity"].to_numpy(dtype=float)
        y = block["log_ratio"].to_numpy(dtype=float)
        n = len(x)
        spread = x - x.mean()
        denominator = float(spread @ spread)
        # A pair whose years all sit at one activity level says nothing about the
        # response; centring alone is the honest treatment there.
        slope = float(spread @ (y - y.mean()) / denominator) if denominator > 1e-12 else 0.0
        residuals[position : position + n] = y - y.mean() - slope * spread
        slopes[position : position + n] = slope
        position += n
    frame["residual"] = residuals
    frame["activity_slope"] = slopes
    return frame.reset_index(drop=True)


#: How the pooled variogram can rise with no drift at all, and the two ways out.
#:
#: ``V(tau)`` pools over ``(edge, year)`` pairs, and the number of contributing
#: pairs falls **inside** the fitted range -- 37,410 at lag 1 to 20,298 at lag 13
#: on the real record.  So the *population of edges changes with the lag*: long
#: lags are reachable only by long-lived pairs.  If those pairs carry a higher
#: ratio variance for any reason unrelated to drift -- a different era, a
#: different class of observer, more instrument changes -- then ``V`` rises with
#: ``tau`` and the slope is an artifact of composition rather than a measurement
#: of drift.  The first version of this module asserted the fitted range was safe
#: and never tested it (PI challenge, 2026-12-04: *"do we have observational
#: evidence that it happens?"*).
#:
#: ``cohort`` is the answer, and both settings below are composition-free in a
#: different way, so agreeing is worth more than either alone:
#:
#: ``"fixed"``
#:     Keep only edges that contribute a pair at **every** lag ``1..max_lag``.
#:     The edge set is then identical at every lag by construction, so no
#:     reweighting across edges can occur.  Strongest, and it may keep very few
#:     edges -- the count is reported rather than assumed.
#: ``"peredge"``
#:     Fit a slope **within** each edge and pool the slopes, weighted by each
#:     edge's pair count.  Composition cannot create a trend because no edge is
#:     ever compared against another.  Noisier per edge, but it uses every edge.
#: ``"all"``
#:     The pooled estimator as originally written, kept as the thing the other
#:     two are checked against.
COHORTS: tuple[str, ...] = ("all", "fixed", "peredge")


def _edge_pair_lags(years: np.ndarray, max_lag: int) -> np.ndarray:
    """Which lags in ``1..max_lag`` this edge contributes at least one pair to."""
    lag = years[None, :] - years[:, None]
    present = np.zeros(max_lag + 1, dtype=bool)
    inside = lag[(lag >= 1) & (lag <= max_lag)]
    present[np.unique(inside)] = True
    return present[1:]


def variogram(
    controlled: pd.DataFrame,
    *,
    column: str = "residual",
    max_lag: int = MAX_LAG,
    cohort: str = "all",
) -> Variogram:
    """The variogram of the per-edge series, and the drift scale it implies.

    Parameters
    ----------
    controlled
        Output of :func:`control_for_activity`; needs ``edge, year, n_days,
        sum_a, sum_b`` and ``column``.
    column
        Which series to difference -- ``residual`` after the activity control,
        or ``log_ratio`` to see what the control changed.
    max_lag
        Largest lag in years.
    cohort
        ``"all"``, ``"fixed"`` or ``"peredge"``; see :data:`COHORTS` for what
        each controls for and why two of them exist.

    Returns
    -------
    Variogram

    Notes
    -----
    The fit is weighted by the number of contributing pairs at each lag, which is
    the right weighting for a mean of squares whose variance falls as ``1/n``.
    Lag 0 is not fitted: it is identically zero by construction and would pin the
    intercept to the wrong thing.
    """
    if cohort not in COHORTS:
        raise ValueError(f"cohort must be one of {COHORTS}, got {cohort!r}")

    sums = np.zeros(max_lag + 1, dtype=float)
    counts = np.zeros(max_lag + 1, dtype=np.int64)
    kept_edges = 0
    per_edge: list[tuple[float, float]] = []
    # One row per kept edge under "fixed": that edge's own V(tau) at every lag.
    edge_curves: list[np.ndarray] = []
    for _edge, block in controlled.groupby("edge", sort=False):
        years = block["year"].to_numpy(dtype=np.int64)
        values = block[column].to_numpy(dtype=float)
        order = np.argsort(years)
        years, values = years[order], values[order]
        if cohort == "fixed" and not _edge_pair_lags(years, max_lag).all():
            # Not a dropped observation: an edge that cannot speak at every lag
            # would change the edge set between lags, which is the whole thing
            # this cohort exists to prevent.
            continue
        kept_edges += 1
        # All within-edge year pairs: the careers are short enough that the
        # quadratic is cheap, and using every pair rather than consecutive ones is
        # what gives the long lags any data at all.
        lag = years[None, :] - years[:, None]
        difference = values[None, :] - values[:, None]
        keep = (lag >= 1) & (lag <= max_lag)
        own_sums = np.zeros(max_lag + 1, dtype=float)
        own_counts = np.zeros(max_lag + 1, dtype=np.int64)
        np.add.at(own_sums, lag[keep], difference[keep] ** 2)
        np.add.at(own_counts, lag[keep], 1)
        sums += own_sums
        counts += own_counts
        have = own_counts[1:] > 0
        own_values = np.where(have, own_sums[1:] / np.maximum(own_counts[1:], 1), np.nan)
        if cohort == "fixed":
            # **Equal weight per edge, at every lag.**  Keeping the edge *set*
            # fixed is not enough on its own: a 40-year edge contributes far more
            # pairs at lag 15 than a 16-year one, so pooling raw pair counts still
            # re-weights the cohort as the lag grows.  The planted artifact in
            # ``simulate_composition_artifact`` only halves under a set-only fix
            # and collapses under this one -- which is how the gap was found.
            edge_curves.append(own_values)
        elif cohort == "peredge":
            # Two distinct lags minimum, or "slope" is whatever the single point
            # happens to be divided by its lag.
            if have.sum() < 2:
                continue
            own_lags = np.arange(1, max_lag + 1)[have].astype(float)
            own_weight = own_counts[1:][have].astype(float)
            root = np.sqrt(own_weight)
            design = np.column_stack([np.ones(len(own_lags)), own_lags])
            fit, *_ = np.linalg.lstsq(design * root[:, None], own_values[have] * root, rcond=None)
            per_edge.append((float(fit[1]), float(own_weight.sum())))

    lags = np.arange(1, max_lag + 1)
    values = np.where(counts[1:] > 0, sums[1:] / np.maximum(counts[1:], 1), np.nan)
    if cohort == "fixed" and edge_curves:
        # The curve every lag is read off is now the unweighted mean across a
        # fixed set of edges, so neither the membership nor the weighting can
        # move with the lag.
        values = np.nanmean(np.vstack(edge_curves), axis=0)
    usable = np.isfinite(values) & (counts[1:] > 0)
    weights = np.ones(int(usable.sum())) if cohort == "fixed" else counts[1:][usable].astype(float)
    design = np.column_stack([np.ones(int(usable.sum())), lags[usable].astype(float)])
    target = values[usable]
    root = np.sqrt(weights)
    solution, *_ = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)
    intercept, slope = float(solution[0]), float(solution[1])

    if cohort == "peredge":
        # The pooled intercept is still reported -- it is the noise floor and the
        # check against counting statistics -- but the slope is replaced by the
        # weighted mean of the within-edge slopes, which is the whole point.
        if not per_edge:
            slope = float("nan")
        else:
            rates = np.array([s for s, _ in per_edge], dtype=float)
            edge_weights = np.array([w for _, w in per_edge], dtype=float)
            slope = float(np.average(rates, weights=edge_weights))

    # The noise floor counting statistics alone would produce, as a check on the
    # intercept.  Poisson on each year's total, propagated through the log.
    inverse = 1.0 / controlled["sum_a"].to_numpy(dtype=float) + 1.0 / controlled["sum_b"].to_numpy(
        dtype=float
    )
    expected_white = 2.0 * float(np.mean(inverse))

    sigma_rms = float(np.sqrt(slope / 2.0)) if slope > 0 else float("nan")
    return Variogram(
        lag=lags,
        value=values,
        n_pairs=counts[1:],
        slope=slope,
        intercept=intercept,
        sigma_rms=sigma_rms,
        mu_sigma=float(np.log(sigma_rms)) if slope > 0 else float("nan"),
        expected_white=expected_white,
        n_edges=kept_edges,
        n_years=int(len(controlled)),
        meta={
            "column": column,
            "max_lag": int(max_lag),
            "cohort": cohort,
            # How much of the record each cohort actually used, so a cohort that
            # agrees on three edges cannot be read as agreeing on the record.
            "n_edges_offered": int(controlled["edge"].nunique()),
            "n_edge_slopes": len(per_edge),
        },
    )


def quadratic_share(
    controlled: pd.DataFrame,
    *,
    column: str = "residual",
    max_lag: int = MAX_LAG,
    cohort: str = "all",
) -> float:
    """How much of ``V(max_lag)`` a ``tau^2`` term accounts for: the shape test.

    The two drift shapes the model can carry have **different variogram shapes**,
    which is what lets them be told apart without fitting anything:

    ``walk``
        independent increments, so ``V(tau) = a + b*tau`` -- linear, and a
        ``tau^2`` term adds nothing.
    ``linear`` (one constant rate per observer)
        ``R(y + tau) - R(y) = (rate_a - rate_b) * tau`` exactly, so
        ``V(tau) = a + c*tau^2`` -- **quadratic**, and the share returned here is
        positive and large.

    Returned as ``c * max_lag**2 / V_fit(max_lag)`` rather than as ``c`` itself so
    it is dimensionless and comparable across worlds with different drift
    amplitudes -- S7, S9 and S10 differ by construction in how much drift they
    have, and the question here is only about its *shape*.

    On the real record this is **negative** under all three activity controls
    (-10% with a control on), which is the wrong sign for a trend: the curve
    grows sub-linearly, not super-linearly.  See report 14 section 11.
    """
    base = variogram(controlled, column=column, max_lag=max_lag, cohort=cohort)
    lags = base.lag.astype(float)
    values = np.asarray(base.value, dtype=float)
    weights = np.asarray(base.n_pairs, dtype=float)
    usable = np.isfinite(values) & (weights > 0)
    if usable.sum() < 3:
        return float("nan")
    # Equal weight under "fixed", for the reason variogram() gives: pair counts
    # still move with the lag even when the edge set does not.
    if cohort == "fixed":
        weights = np.ones_like(weights)
    design = np.column_stack([np.ones(int(usable.sum())), lags[usable], lags[usable] ** 2])
    root = np.sqrt(weights[usable])
    solution, *_ = np.linalg.lstsq(design * root[:, None], values[usable] * root, rcond=None)
    intercept, slope, curvature = (float(x) for x in solution)
    edge = float(lags[usable].max())
    fitted = intercept + slope * edge + curvature * edge**2
    if not np.isfinite(fitted) or abs(fitted) < 1e-12:
        return float("nan")
    return float(curvature * edge**2 / fitted)


#: Lengths the OU profile is evaluated on, in years.
#:
#: A grid and not an optimizer, for ADR-013 rule 1: a profile says how flat the
#: objective is, and a single fitted number would hide that this one is nearly
#: flat above 20 years.  Spaced to resolve the rise below 15 and the plateau
#: above it, and extended to 200 so "the data does not bound it from above" is
#: visible rather than asserted.
ELL_GRID = (
    2.0,
    3.0,
    5.0,
    8.0,
    10.0,
    13.0,
    15.0,
    20.0,
    25.0,
    30.0,
    40.0,
    60.0,
    100.0,
    200.0,
)


@dataclass(frozen=True)
class SaturatingFit:
    """An OU variogram fitted to the pair curve: ``V = a + 2 s^2 (1 - e^{-tau/ell})``.

    ``ell_hat`` is the profile's minimiser on :data:`ELL_GRID` and ``rss`` the
    weighted residual sum at each node, normalised so the minimum is one.  Read
    the profile, not the point: on the real record it is nearly flat above 20
    years, so the measurement **bounds ``ell`` from below and not from above**.
    """

    ell: np.ndarray
    rss: np.ndarray
    ell_hat: float
    intercept: float
    sill: float
    rss_linear: float
    rss_quadratic: float
    meta: dict


def saturating_fit(
    controlled: pd.DataFrame,
    *,
    column: str = "residual",
    max_lag: int = MAX_LAG,
    cohort: str = "all",
    ell_grid: tuple[float, ...] = ELL_GRID,
) -> SaturatingFit:
    """Fit the OU variogram, and price it against the walk's and the trend's.

    The three shapes the model can carry are told apart by the *shape* of
    ``V(tau)``, with no fit to any world:

    ``walk``
        independent increments, so ``V = a + b*tau`` -- a straight line that
        never stops rising.
    ``linear`` (one constant rate per observer)
        ``V = a + c*tau^2`` -- curving **upward**.
    ``ou`` (a walk with correlation length ``ell``)
        ``V = a + 2 s^2 (1 - exp(-tau/ell))`` -- curving **downward** and
        flattening at ``tau >> ell``.

    ``quadratic_share`` already reports that the record curves downward
    (``c < 0`` under all three activity controls), which is the wrong sign for a
    trend.  That is a saturation *proxy*: a downward parabola eventually turns
    over and goes negative, which no variogram does.  This fits the form that
    saturates instead, so the curvature has somewhere physical to live.

    **Linear in everything but ``ell``**, so the profile is exact: at each fixed
    ``ell`` the remaining two coefficients come from one weighted least squares,
    and the grid carries the only search.  That is why there is no optimizer here
    and no starting value to get wrong.
    """
    base = variogram(controlled, column=column, max_lag=max_lag, cohort=cohort)
    lags = np.asarray(base.lag, dtype=float)
    values = np.asarray(base.value, dtype=float)
    weights = np.asarray(base.n_pairs, dtype=float)
    usable = np.isfinite(values) & (weights > 0)
    if usable.sum() < 3:
        empty = np.full(len(ell_grid), np.nan)
        return SaturatingFit(
            ell=np.asarray(ell_grid, dtype=float),
            rss=empty,
            ell_hat=float("nan"),
            intercept=float("nan"),
            sill=float("nan"),
            rss_linear=float("nan"),
            rss_quadratic=float("nan"),
            meta={"column": column, "max_lag": max_lag, "cohort": cohort, "n_lags": 0},
        )
    # Equal weight under "fixed", for the reason variogram() gives: pair counts
    # still move with the lag even when the edge set does not.
    if cohort == "fixed":
        weights = np.ones_like(weights)
    lag = lags[usable]
    value = values[usable]
    root = np.sqrt(weights[usable])

    def _weighted_rss(design: np.ndarray) -> tuple[float, np.ndarray]:
        solution, *_ = np.linalg.lstsq(design * root[:, None], value * root, rcond=None)
        residual = (value - design @ solution) * root
        return float(residual @ residual), solution

    ones = np.ones(lag.size)
    rss_linear, _ = _weighted_rss(np.column_stack([ones, lag]))
    rss_quadratic, _ = _weighted_rss(np.column_stack([ones, lag, lag**2]))

    profile = np.empty(len(ell_grid))
    coefficients = []
    for i, ell in enumerate(ell_grid):
        # -expm1(-x) and not 1 - exp(-x): at the long-ell end of the grid the
        # argument is small and the naive form loses every significant digit.
        design = np.column_stack([ones, -np.expm1(-lag / float(ell))])
        profile[i], solution = _weighted_rss(design)
        coefficients.append(solution)
    best = int(np.argmin(profile))
    intercept, amplitude = (float(x) for x in coefficients[best])
    floor = profile[best]
    return SaturatingFit(
        ell=np.asarray(ell_grid, dtype=float),
        rss=profile / floor if floor > 0 else profile,
        ell_hat=float(ell_grid[best]),
        intercept=intercept,
        sill=amplitude,
        rss_linear=float(rss_linear / floor) if floor > 0 else float(rss_linear),
        rss_quadratic=float(rss_quadratic / floor) if floor > 0 else float(rss_quadratic),
        meta={
            "column": column,
            "max_lag": max_lag,
            "cohort": cohort,
            "n_lags": int(usable.sum()),
            "rss_floor": float(floor),
        },
    )


def edge_slopes(
    controlled: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    column: str = "residual",
    max_lag: int = MAX_LAG,
    min_lags: int = 2,
) -> pd.DataFrame:
    r"""One variogram slope per edge, with the edge's identity kept.

    The ``peredge`` cohort of :func:`variogram` already fits these and then
    averages them away.  This returns them labelled, because the slope of edge
    ``(a, b)`` is

    .. math::

        V_e(\tau) = 2\sigma^2_{\rm white} + (\sigma_a^2 + \sigma_b^2)\,\tau

    so a set of edge slopes is a **linear system in the per-observer drift
    variances** -- which is what lets a per-observer conversion be applied, and a
    pooled one cannot be.

    Parameters
    ----------
    controlled
        Output of :func:`control_for_activity`.
    edges
        ``PairTable.edges``: the ``station_a, station_b`` table the ``edge``
        column indexes into.  Required, because the edge label is a positional
        index and not a pair of station ids.

    Returns
    -------
    DataFrame
        ``edge, station_a, station_b, slope, intercept, weight, n_lags``, where
        ``weight`` is the number of contributing year pairs and ``slope`` is in
        **count** space, like everything else this module produces.

    Notes
    -----
    A slope may be negative.  It is not clipped here: an unbiased estimate of a
    small variance is negative about half the time, and clipping at this stage
    would bias the pooled answer upward.  The non-negativity belongs in the
    solve, applied once, to the quantity that has to be non-negative.
    """
    rows = []
    for edge, block in controlled.groupby("edge", sort=True):
        block = block.sort_values("year")
        years = block["year"].to_numpy(dtype=float)
        values = block[column].to_numpy(dtype=float)
        if len(years) < 2:
            continue
        lag = years[None, :] - years[:, None]
        difference = values[None, :] - values[:, None]
        keep = (lag >= 1) & (lag <= max_lag)
        sums = np.zeros(max_lag + 1, dtype=float)
        counts = np.zeros(max_lag + 1, dtype=np.int64)
        np.add.at(sums, lag[keep].astype(np.int64), difference[keep] ** 2)
        np.add.at(counts, lag[keep].astype(np.int64), 1)
        have = counts[1:] > 0
        if have.sum() < min_lags:
            continue
        own_values = sums[1:][have] / counts[1:][have]
        own_lags = np.arange(1, max_lag + 1)[have].astype(float)
        own_weight = counts[1:][have].astype(float)
        root = np.sqrt(own_weight)
        design = np.column_stack([np.ones(len(own_lags)), own_lags])
        fit, *_ = np.linalg.lstsq(design * root[:, None], own_values * root, rcond=None)
        station_a = int(edges["station_a"].iloc[int(edge)])
        station_b = int(edges["station_b"].iloc[int(edge)])
        rows.append(
            {
                "edge": int(edge),
                "station_a": station_a,
                "station_b": station_b,
                "slope": float(fit[1]),
                "intercept": float(fit[0]),
                "weight": float(own_weight.sum()),
                "n_lags": int(have.sum()),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_sigma(
    controlled: pd.DataFrame,
    *,
    column: str = "residual",
    max_lag: int = MAX_LAG,
    n_boot: int = 200,
    seed: int = 20261204,
    cohort: str = "all",
) -> np.ndarray:
    """Resample **edges** to get a confidence interval for ``sigma_rms``.

    Edges and not year-pairs: the year-pairs within one edge share two observers'
    walks and are therefore anything but independent, so resampling them would
    return an interval far too narrow.  The edge is the independent unit.

    ``cohort`` is passed straight through, so an interval is always an interval
    *for the estimator that produced the point estimate*.  Bootstrapping the
    pooled estimator and quoting it beside a cohort point estimate would be the
    same category error the cohorts exist to catch.
    """
    rng = np.random.default_rng(seed)
    edges = controlled["edge"].to_numpy()
    unique = np.unique(edges)
    blocks = {int(edge): block for edge, block in controlled.groupby("edge", sort=False)}
    out = np.empty(n_boot, dtype=float)
    for draw in range(n_boot):
        picked = rng.choice(unique, size=len(unique), replace=True)
        # Re-label so a twice-picked edge counts twice rather than collapsing.
        frames = []
        for position, edge in enumerate(picked):
            block = blocks[int(edge)].copy()
            block["edge"] = position
            frames.append(block)
        resampled = pd.concat(frames, ignore_index=True)
        out[draw] = variogram(resampled, column=column, max_lag=max_lag, cohort=cohort).sigma_rms
    return out


def bootstrap_ell(
    controlled: pd.DataFrame,
    *,
    column: str = "residual",
    max_lag: int = MAX_LAG,
    n_boot: int = 200,
    seed: int = 20261208,
    cohort: str = "all",
    ell_grid: tuple[float, ...] = ELL_GRID,
) -> np.ndarray:
    """Resample **edges** to get a confidence interval for :attr:`SaturatingFit.ell`.

    The sibling of :func:`bootstrap_sigma`, and edges for the same reason: the
    year-pairs inside one edge share two observers' walks, so resampling them
    returns an interval far too narrow.

    The draws land on :data:`ELL_GRID`, so the interval is a set of grid nodes
    and not a continuum.  That is what makes it readable as a **lower** bound and
    nothing more: the grid's top node absorbs every draw whose profile is flat to
    the right, and a quantile that lands there means "not resolved above", never
    "equal to 200".
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(controlled["edge"].to_numpy())
    blocks = {int(edge): block for edge, block in controlled.groupby("edge", sort=False)}
    out = np.empty(n_boot, dtype=float)
    for draw in range(n_boot):
        picked = rng.choice(unique, size=len(unique), replace=True)
        frames = []
        for position, edge in enumerate(picked):
            block = blocks[int(edge)].copy()
            block["edge"] = position
            frames.append(block)
        resampled = pd.concat(frames, ignore_index=True)
        out[draw] = saturating_fit(
            resampled, column=column, max_lag=max_lag, cohort=cohort, ell_grid=ell_grid
        ).ell_hat
    return out


def simulate_pairs(
    *,
    sigma: float,
    n_edges: int = 200,
    n_years: int = 40,
    days_per_year: int = 100,
    base_rate: float = 5.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Two independent walks per edge, observed as Poisson counts.

    The synthetic-recovery harness for :func:`variogram`: ``sigma = 0`` must
    return a flat variogram and a slope near zero, and ``sigma > 0`` must return
    that ``sigma`` back through ``sqrt(slope / 2)``.  Returns the shape
    :func:`yearly_log_ratios` produces, so the estimator is exercised exactly as
    it runs on the record.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for edge in range(n_edges):
        walk_a = np.cumsum(rng.normal(0.0, sigma, n_years))
        walk_b = np.cumsum(rng.normal(0.0, sigma, n_years))
        for index in range(n_years):
            rate_a = base_rate * np.exp(walk_a[index])
            rate_b = base_rate * np.exp(walk_b[index])
            sum_a = rng.poisson(rate_a * days_per_year)
            sum_b = rng.poisson(rate_b * days_per_year)
            if sum_a == 0 or sum_b == 0:
                continue
            rows.append((edge, 1900 + index, float(sum_a), float(sum_b), float(days_per_year)))
    frame = pd.DataFrame(rows, columns=["edge", "year", "sum_a", "sum_b", "n_days"])
    frame["log_ratio"] = np.log(frame["sum_a"]) - np.log(frame["sum_b"])
    return frame


def simulate_ou_pairs(
    *,
    sigma: float,
    ell: float,
    n_edges: int = 200,
    n_years: int = 40,
    days_per_year: int = 100,
    base_rate: float = 5.0,
    seed: int = 11,
) -> pd.DataFrame:
    """:func:`simulate_pairs`, but each observer's acuity is an OU process.

    The positive control for :func:`saturating_fit`, and the third shape the
    walk/trend discriminant did not cover.  ``ell`` is the correlation length in
    years; at ``ell >> n_years`` this is :func:`simulate_pairs` again, which is
    what makes the two comparable.

    The increments use the exact OU discretization
    ``sigma * sqrt((ell/2)(1 - exp(-2g/ell)))`` at a one-year gap, the same one
    ``models.network.log_rate_ratio`` applies, so a scale planted here means what
    the model would mean by it.
    """
    rng = np.random.default_rng(seed)
    phi = float(np.exp(-1.0 / ell))
    step = float(sigma * np.sqrt(0.5 * ell * -np.expm1(-2.0 / ell)))

    def _path() -> np.ndarray:
        out = np.zeros(n_years)
        for index in range(1, n_years):
            out[index] = phi * out[index - 1] + step * rng.normal()
        return out

    rows = []
    for edge in range(n_edges):
        path_a, path_b = _path(), _path()
        for index in range(n_years):
            sum_a = rng.poisson(base_rate * np.exp(path_a[index]) * days_per_year)
            sum_b = rng.poisson(base_rate * np.exp(path_b[index]) * days_per_year)
            if sum_a == 0 or sum_b == 0:
                continue
            rows.append((edge, 1900 + index, float(sum_a), float(sum_b), float(days_per_year)))
    frame = pd.DataFrame(rows, columns=["edge", "year", "sum_a", "sum_b", "n_days"])
    frame["log_ratio"] = np.log(frame["sum_a"]) - np.log(frame["sum_b"])
    return frame


def simulate_composition_artifact(
    *,
    n_edges: int = 400,
    min_years: int = 6,
    max_years: int = 40,
    low_sd: float = 0.02,
    high_sd: float = 0.12,
    seed: int = 31,
) -> pd.DataFrame:
    """A record with **no drift at all** whose pooled variogram rises anyway.

    This is the null the pooled estimator cannot pass and the reason
    :data:`COHORTS` exists.  Every edge here is stationary white noise -- no walk,
    no trend, nothing that grows with time separation -- but an edge's noise
    level rises with how long it lived.  Short edges are quiet and can only
    contribute at short lags; long edges are loud and are the only ones present
    at long lags.  So the pooled ``V(tau)`` climbs purely because the *population*
    changes with ``tau``, and ``sqrt(slope / 2)`` reports a drift scale for a
    world that has none.

    The real record has exactly this shape of exposure: its pair count falls from
    37,410 at lag 1 to 20,298 at lag 13, inside the fitted range.  A test that
    only checked the estimator on well-behaved worlds would never have found it.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for edge in range(n_edges):
        span = int(rng.integers(min_years, max_years + 1))
        # The confound itself: noise level tied to lifetime, drift nowhere.
        fraction = (span - min_years) / max(max_years - min_years, 1)
        sd = low_sd + (high_sd - low_sd) * fraction
        values = rng.normal(0.0, sd, span)
        for index in range(span):
            rows.append((edge, 1900 + index, 500.0, 500.0, 100.0, float(values[index])))
    frame = pd.DataFrame(rows, columns=["edge", "year", "sum_a", "sum_b", "n_days", "log_ratio"])
    frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform("mean")
    return frame


def simulate_trend_pairs(
    *,
    sigma: float,
    n_edges: int = 300,
    n_years: int = 40,
    days_per_year: int = 100,
    base_rate: float = 5.0,
    seed: int = 41,
) -> pd.DataFrame:
    """The directional counterpart of :func:`simulate_pairs`: a rate, not a walk.

    Each observer gets **one constant rate for life**, drawn so that the total
    drift over a career matches what :func:`simulate_pairs` accumulates at the
    same ``sigma`` -- ``rate ~ N(0, sigma / sqrt(n_years))`` gives an endpoint of
    sd ``sigma * sqrt(n_years)``, which is the walk's.  That matching is the
    whole point: the two worlds differ in *shape* and not in how much drift they
    contain, which is the same matching ``log_rate_ratio`` uses between its
    ``walk`` and ``linear`` arms (``scale = sigma / sqrt(career)``).

    Exists so :func:`quadratic_share` has a positive control.  A discriminant
    that only ever sees walks cannot be shown to detect a trend, and the real
    record's reading is worth nothing without that demonstration.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for edge in range(n_edges):
        rate_a, rate_b = rng.normal(0.0, sigma / np.sqrt(n_years), 2)
        for index in range(n_years):
            sum_a = rng.poisson(base_rate * np.exp(rate_a * index) * days_per_year)
            sum_b = rng.poisson(base_rate * np.exp(rate_b * index) * days_per_year)
            if sum_a == 0 or sum_b == 0:
                continue
            rows.append((edge, 1900 + index, float(sum_a), float(sum_b), float(days_per_year)))
    frame = pd.DataFrame(rows, columns=["edge", "year", "sum_a", "sum_b", "n_days"])
    frame["log_ratio"] = np.log(frame["sum_a"]) - np.log(frame["sum_b"])
    frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform("mean")
    return frame
