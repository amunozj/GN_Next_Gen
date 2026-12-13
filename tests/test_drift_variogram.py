"""Does the variogram estimator recover a drift scale it is given?

The estimator exists to answer a question no fit in this project has been able to
answer, so it is worth rather more scepticism than usual: these tests put known
walks in and check the number that comes out, including the two ways the answer
could be fake -- a slope manufactured from white noise, and a slope manufactured
from an activity signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gn_next_gen.graph import drift_variogram as dv
from gn_next_gen.graph.drift_variogram import (
    control_for_activity,
    quadratic_share,
    simulate_composition_artifact,
    simulate_pairs,
    simulate_trend_pairs,
    variogram,
    yearly_log_ratios,
)


def test_a_known_drift_scale_comes_back() -> None:
    """The headline: ``sqrt(slope / 2)`` returns the sigma that was simulated."""
    truth = 0.05
    frame = simulate_pairs(sigma=truth, n_edges=300, n_years=40, seed=11)
    frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform("mean")
    result = variogram(frame)
    assert result.slope > 0
    # 10% on sigma is 20% on the slope; the estimator is a mean of squares over
    # 300 edges, so this is a real test and not a tautology.
    assert result.sigma_rms == pytest.approx(truth, rel=0.10)


def test_a_second_scale_comes_back_too() -> None:
    """Twice the drift must read as twice the drift, not merely as 'more'."""
    low = simulate_pairs(sigma=0.03, n_edges=300, n_years=40, seed=12)
    high = simulate_pairs(sigma=0.06, n_edges=300, n_years=40, seed=12)
    out = []
    for frame in (low, high):
        frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform(
            "mean"
        )
        out.append(variogram(frame).sigma_rms)
    assert out[1] / out[0] == pytest.approx(2.0, rel=0.12)


def test_white_noise_alone_produces_no_slope() -> None:
    """**The test that matters most.**

    Sampling noise is large here -- far larger than the drift being looked for --
    so the estimator is only worth anything if noise lands in the intercept and
    stays there.  With ``sigma = 0`` every year's ratio is noise about a constant,
    and the slope must be indistinguishable from zero.
    """
    frame = simulate_pairs(sigma=0.0, n_edges=300, n_years=40, seed=13)
    frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform("mean")
    result = variogram(frame)
    # The intercept carries the noise, and it is not small.
    assert result.intercept > 0.5 * result.expected_white
    # Expressed as a drift scale, a spurious slope this size would be mistaken for
    # real drift, so the bar is on sigma rather than on the slope.
    spurious = np.sqrt(abs(result.slope) / 2.0)
    assert spurious < 0.01, f"white noise produced sigma_rms = {spurious:.4g}"


def test_an_activity_cycle_is_what_the_control_is_for() -> None:
    """An 11-year signal fakes a slope, and the control removes it.

    This is the failure mode that can sink the real measurement: two observers
    with different thresholds respond differently to the cycle, so their ratio
    oscillates.  Without the covariate that oscillation enters the variogram; with
    it, it should not.
    """
    frame = simulate_pairs(sigma=0.0, n_edges=200, n_years=44, seed=14)
    years = frame["year"].to_numpy()
    activity = 50.0 + 40.0 * np.sin(2 * np.pi * (years - 1900) / 11.0)
    # Each edge responds to activity with its own sign and size, as a real pair of
    # mismatched thresholds would.
    rng = np.random.default_rng(3)
    response = rng.normal(0.0, 0.30, frame["edge"].nunique())
    frame["log_ratio"] = frame["log_ratio"] + response[frame["edge"].to_numpy()] * np.log(activity)

    levels = pd.Series(
        50.0 + 40.0 * np.sin(2 * np.pi * (np.arange(1900, 1944) - 1900) / 11.0),
        index=np.arange(1900, 1944),
    )
    uncontrolled = control_for_activity(frame, None, min_years=20)
    controlled = control_for_activity(frame, levels, min_years=20)

    without = np.sqrt(abs(variogram(uncontrolled).slope) / 2.0)
    with_control = np.sqrt(abs(variogram(controlled).slope) / 2.0)
    # The uncontrolled reading invents drift; the controlled one does not.
    assert without > 3 * with_control
    assert with_control < 0.01, f"the control left sigma_rms = {with_control:.4g}"


def test_yearly_log_ratios_sums_before_dividing() -> None:
    """Zero-count days stay in the year's exposure instead of dropping out.

    A daily ratio is undefined on a spotless day and this record is full of them,
    so the year's totals are what the ratio is built from.  Here observer b
    reports nothing on one of two days: summing first gives ``log(4/2)``, while a
    mean of daily ratios would have had to discard the day.
    """
    pairs = pd.DataFrame(
        {
            "edge": [0, 0],
            "year": [1900, 1900],
            "count_a": [2, 2],
            "count_b": [2, 0],
            "weight": [1, 1],
        }
    )
    out = yearly_log_ratios(pairs, min_paired_days=2)
    assert len(out) == 1
    assert out.loc[0, "n_days"] == 2
    assert out.loc[0, "log_ratio"] == pytest.approx(np.log(4 / 2))


def test_a_year_with_too_few_matched_days_is_dropped() -> None:
    """The intercept stays interpretable only if thin years are excluded."""
    pairs = pd.DataFrame(
        {
            "edge": [0],
            "year": [1900],
            "count_a": [3],
            "count_b": [3],
            "weight": [5],
        }
    )
    assert yearly_log_ratios(pairs, min_paired_days=20).empty
    assert len(yearly_log_ratios(pairs, min_paired_days=5)) == 1


def test_an_edge_at_one_activity_level_gets_no_slope_fitted() -> None:
    """No leverage means no response fitted, rather than a divide by zero."""
    frame = pd.DataFrame(
        {
            "edge": [0] * 20,
            "year": list(range(1900, 1920)),
            "sum_a": [100.0] * 20,
            "sum_b": [100.0] * 20,
            "n_days": [50.0] * 20,
            "log_ratio": np.linspace(-0.1, 0.1, 20),
        }
    )
    levels = pd.Series(np.full(20, 42.0), index=np.arange(1900, 1920))
    out = control_for_activity(frame, levels, min_years=20)
    assert len(out) == 20
    assert np.all(out["activity_slope"] == 0.0)
    assert out["residual"].mean() == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------
# The confound the first version of this module asserted away
# --------------------------------------------------------------------------


def test_the_pooled_estimator_is_fooled_by_edge_composition() -> None:
    """A world with **no drift** whose pooled variogram rises anyway.

    This is the test that had to exist before the real-record number meant
    anything. ``V(tau)`` pools over edges, and on the record the pair count falls
    37,410 -> 20,298 *inside* the fitted range, so long lags are populated by a
    different set of edges than short ones. Here that exposure is planted
    deliberately: every edge is stationary white noise, but an edge's noise level
    rises with its lifetime. Nothing drifts, and the pooled slope says otherwise.

    If this test ever fails because the pooled estimator stops being fooled, the
    cohort machinery is no longer needed -- but it must fail loudly rather than
    be assumed.
    """
    frame = simulate_composition_artifact()
    pooled = variogram(frame, max_lag=15, cohort="all")
    assert pooled.slope > 0, "the artifact must produce a positive pooled slope"
    # It is not a rounding-level effect: the pooled estimator reports a drift
    # scale comparable to the one measured on the real record.
    assert pooled.sigma_rms > 0.010


@pytest.mark.parametrize("cohort", ["fixed", "peredge"])
def test_a_composition_free_cohort_is_not_fooled(cohort: str) -> None:
    """Both composition-free cohorts collapse the planted artifact.

    ``fixed`` holds the edge set *and* the per-edge weight constant across lags;
    ``peredge`` never compares two edges at all. They control for the same thing
    by different means, so agreement between them is worth more than either.
    """
    frame = simulate_composition_artifact()
    pooled = variogram(frame, max_lag=15, cohort="all")
    controlled = variogram(frame, max_lag=15, cohort=cohort)
    assert controlled.slope < pooled.slope / 5.0, (
        f"{cohort} must remove most of the artifact, not merely dent it: "
        f"{controlled.slope:.2e} against pooled {pooled.slope:.2e}"
    )
    assert controlled.sigma_rms < 0.005


@pytest.mark.parametrize("cohort", ["fixed", "peredge"])
def test_the_cohorts_still_recover_real_drift(cohort: str) -> None:
    """Being hard to fool is worthless if it also destroys the signal.

    The pair with the test above: on a world that genuinely drifts, every cohort
    has to return the same sigma the pooled estimator does. A conservative
    estimator that reported zero everywhere would pass the artifact test and be
    useless.
    """
    truth = 0.05
    frame = simulate_pairs(sigma=truth, n_edges=300, n_years=40, seed=11)
    frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform("mean")
    result = variogram(frame, max_lag=15, cohort=cohort)
    assert result.sigma_rms == pytest.approx(truth, rel=0.10)


def test_an_unknown_cohort_is_refused() -> None:
    """A typo must not silently fall through to the pooled estimator."""
    frame = simulate_pairs(sigma=0.05, n_edges=20, n_years=20, seed=3)
    frame["residual"] = frame["log_ratio"]
    with pytest.raises(ValueError, match="cohort must be one of"):
        variogram(frame, cohort="fixedd")


# --------------------------------------------------------------------------
# Walk against trend: the shape discriminant
# --------------------------------------------------------------------------


@pytest.mark.parametrize("cohort", ["all", "fixed", "peredge"])
def test_a_walk_has_no_quadratic_term(cohort: str) -> None:
    """A walk's variogram is linear, so the ``tau^2`` share is ~0."""
    frame = simulate_pairs(sigma=0.05, n_edges=300, n_years=40, seed=11)
    frame["residual"] = frame["log_ratio"] - frame.groupby("edge")["log_ratio"].transform("mean")
    assert abs(quadratic_share(frame, max_lag=15, cohort=cohort)) < 0.20


@pytest.mark.parametrize("cohort", ["all", "fixed", "peredge"])
def test_a_trend_is_mostly_quadratic(cohort: str) -> None:
    """A per-observer constant rate makes ``V(tau)`` quadratic, and loudly so.

    The pair with the test above, and the reason the real record's reading means
    anything: the discriminant separates the two shapes by roughly 0.85 on a
    statistic bounded near 1, so "the record looks like a walk" is a measurement
    and not an absence of evidence.
    """
    frame = simulate_trend_pairs(sigma=0.05, n_edges=300, n_years=40, seed=41)
    assert quadratic_share(frame, max_lag=15, cohort=cohort) > 0.50


def test_the_two_shapes_are_far_apart_on_the_discriminant() -> None:
    """Stated as a separation, because that is what the real record is read against."""
    walk = simulate_pairs(sigma=0.05, n_edges=300, n_years=40, seed=11)
    walk["residual"] = walk["log_ratio"] - walk.groupby("edge")["log_ratio"].transform("mean")
    trend = simulate_trend_pairs(sigma=0.05, n_edges=300, n_years=40, seed=41)
    gap = quadratic_share(trend, max_lag=15) - quadratic_share(walk, max_lag=15)
    assert gap > 0.60, f"the shapes must be distinguishable; gap was {gap:.3f}"


def test_the_trend_world_carries_the_same_total_drift_as_the_walk() -> None:
    """Matched amplitude, different shape -- or the discriminant is reading amplitude.

    If the trend world simply drifted *more*, a larger quadratic share would
    prove nothing about shape.  The matching is on **total career displacement**,
    which is what ``V`` at the full career lag measures: a walk accumulates
    ``2*sigma^2*tau`` and a rate of sd ``sigma/sqrt(N)`` accumulates
    ``2*(sigma^2/N)*tau^2``, equal at ``tau = N``.

    It is deliberately **not** asserted on ``sigma_rms``, and that is worth
    knowing: see :func:`test_sigma_rms_under_reports_a_trend`.
    """
    walk = simulate_pairs(sigma=0.05, n_edges=300, n_years=40, seed=11)
    walk["residual"] = walk["log_ratio"] - walk.groupby("edge")["log_ratio"].transform("mean")
    trend = simulate_trend_pairs(sigma=0.05, n_edges=300, n_years=40, seed=41)
    full = 39
    walk_total = variogram(walk, max_lag=full).value[-1]
    trend_total = variogram(trend, max_lag=full).value[-1]
    assert trend_total == pytest.approx(walk_total, rel=0.25), (
        f"same total drift required: {trend_total:.4f} against {walk_total:.4f}"
    )


def test_sigma_rms_under_reports_a_trend() -> None:
    """``sqrt(slope / 2)`` assumes a walk, so on a trend world it reads low.

    Not a defect -- the estimator is derived for a walk and says so -- but a
    caveat that has to exist somewhere a reader will find it. Fitting a straight
    line through a curve that is genuinely quadratic recovers a slope smaller
    than the drift implies, so **if the real record were directional, the
    published sigma would be an under-estimate**. The record's quadratic share is
    negative, which is why the published number stands; this test is what makes
    that reasoning checkable rather than asserted.
    """
    walk = simulate_pairs(sigma=0.05, n_edges=300, n_years=40, seed=11)
    walk["residual"] = walk["log_ratio"] - walk.groupby("edge")["log_ratio"].transform("mean")
    trend = simulate_trend_pairs(sigma=0.05, n_edges=300, n_years=40, seed=41)
    ratio = variogram(trend, max_lag=15).sigma_rms / variogram(walk, max_lag=15).sigma_rms
    assert 0.5 < ratio < 0.8, f"expected a ~40% under-read on a trend world, got {ratio:.2f}"


# ---------------------------------------------------------------------------
# The saturating (Ornstein-Uhlenbeck) shape: the third thing V(tau) can do.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("planted", [8.0, 20.0])
def test_a_planted_correlation_length_comes_back(planted):
    """The recovery test for :func:`saturating_fit`, at two planted lengths.

    Both land on a grid node, so this is the strongest form of the check the
    instrument can give: the profile's minimiser is the planted value exactly,
    not merely near it.
    """
    pairs = dv.simulate_ou_pairs(sigma=0.09, ell=planted, n_edges=300, n_years=50, seed=11)
    controlled = dv.control_for_activity(pairs, None)
    fit = dv.saturating_fit(controlled, column="log_ratio", max_lag=15)
    assert fit.ell_hat == pytest.approx(planted)


def test_a_walk_does_not_saturate():
    """**The test that matters most here**, and the null for the length.

    A walk has no correlation length, so the profile must not invent one: it has
    to run downhill all the way to the top of the grid, and a straight line has
    to fit the curve at least as well as the best saturating one.  Without this,
    ``saturating_fit`` returning a finite number on the record would say nothing
    -- every curve has a minimiser somewhere.
    """
    pairs = dv.simulate_pairs(sigma=0.09, n_edges=300, n_years=50, seed=11)
    controlled = dv.control_for_activity(pairs, None)
    fit = dv.saturating_fit(controlled, column="log_ratio", max_lag=15)
    assert fit.ell_hat == pytest.approx(max(dv.ELL_GRID))
    assert fit.rss_linear < 1.0


def test_the_profile_separates_a_short_length_from_a_walk():
    """The discriminant, stated as the gap the record has to clear.

    G-OU-4 reads the profile at a *short* length and asks whether the data
    excludes it.  That is only meaningful if the instrument can tell a short
    length from no length at all, so the two are measured against each other
    here: on an ``ell = 8`` world the profile at 8 is the floor, while on a walk
    the same node is far above it.
    """
    short = dv.saturating_fit(
        dv.control_for_activity(
            dv.simulate_ou_pairs(sigma=0.09, ell=8.0, n_edges=300, n_years=50, seed=11), None
        ),
        column="log_ratio",
        max_lag=15,
    )
    walk = dv.saturating_fit(
        dv.control_for_activity(
            dv.simulate_pairs(sigma=0.09, n_edges=300, n_years=50, seed=11), None
        ),
        column="log_ratio",
        max_lag=15,
    )
    node = list(dv.ELL_GRID).index(8.0)
    assert short.rss[node] == pytest.approx(1.0)
    assert walk.rss[node] > 2.0


def test_a_long_correlation_length_is_the_walk_again():
    """``ell >> career`` is the walk, in the estimator as well as in the model.

    The nesting the whole OU change rests on, checked where it is cheapest: a
    world generated with a correlation length far longer than any career is
    indistinguishable from a walk, so the profile must not find a finite length
    in it either.
    """
    pairs = dv.simulate_ou_pairs(sigma=0.09, ell=5000.0, n_edges=300, n_years=50, seed=11)
    fit = dv.saturating_fit(dv.control_for_activity(pairs, None), column="log_ratio", max_lag=15)
    assert fit.ell_hat >= 60.0
    assert fit.rss_linear < 1.5


def test_the_bootstrap_interval_brackets_a_planted_correlation_length():
    """:func:`bootstrap_ell` must cover the truth, and must not cover a walk's.

    Both halves are needed.  An interval that always contains 20 proves nothing
    if it also always contains every other node -- so the second half checks the
    interval is narrow enough to exclude the grid's top, which is where a walk
    sits by :func:`test_a_walk_does_not_saturate`.
    """
    pairs = dv.simulate_ou_pairs(sigma=0.09, ell=20.0, n_edges=300, n_years=50, seed=11)
    controlled = dv.control_for_activity(pairs, None)
    draws = dv.bootstrap_ell(controlled, column="log_ratio", max_lag=15, n_boot=40, seed=5)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    assert lo <= 20.0 <= hi
    assert hi < max(dv.ELL_GRID)


def test_the_bootstrap_resamples_edges_and_not_year_pairs():
    """The interval must widen when the independent unit shrinks.

    Resampling year-pairs rather than edges is the error this guards: the
    year-pairs inside one edge share two observers' walks, so an interval built
    on them is far too narrow.  Dropping to a tenth of the edges has to widen
    the interval -- if it does not, the resampling is not on edges.
    """
    pairs = dv.simulate_ou_pairs(sigma=0.09, ell=20.0, n_edges=300, n_years=50, seed=11)
    controlled = dv.control_for_activity(pairs, None)

    def width(frame):
        draws = dv.bootstrap_ell(frame, column="log_ratio", max_lag=15, n_boot=40, seed=5)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return hi - lo

    few = controlled[controlled["edge"] < controlled["edge"].min() + 30]
    assert width(few) > width(controlled)
