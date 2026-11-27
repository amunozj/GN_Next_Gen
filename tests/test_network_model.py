"""The concurrent network model: kernels, priors, and parameter recovery.

The recovery tests here use a **matched** simulator, which tests the solver and the
parameterization and nothing else.  That is deliberate and is the SDSS test: their
noise-free simulations reached about 0.1%, "so the residual error came from model
misspecification rather than from statistics".  Whatever the blind Step 2 benchmark
leaves over is therefore attributable to the emission model rather than to the fit.
A matched simulation is never a benchmark -- "benchmarks that reuse the same
generative model as the inference method will overstate performance".
"""

from __future__ import annotations

import datetime as dt

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from gn_next_gen.models import emissions as em
from gn_next_gen.models import network as nw
from gn_next_gen.models.activity_map import ActivityMap


@pytest.fixture(scope="module")
def detection() -> em.DetectionGrid:
    return em.detection_grid("rgo")


@pytest.fixture(scope="module")
def activity_map(detection) -> ActivityMap:
    return ActivityMap(
        survey="rgo",
        amplitude=0.2155,
        exponent=1.1414,
        r_log=0.995,
        residual_sd=0.11,
        gn_lo=0.17,
        gn_hi=10.5,
        n_days=37_000,
        threshold_msh=detection.reference_threshold_msh,
    )


@pytest.fixture(scope="module")
def small_network(detection, activity_map):
    return nw.simulate_matched_network(
        detection,
        n_observers=14,
        n_days=1400,
        activity_map=activity_map,
        seed=7,
    )


@pytest.fixture(scope="module")
def base_fit(small_network, detection, activity_map):
    """The default fit, computed once -- most tests only inspect it."""
    observations, _truth = small_network
    return _fit(observations, detection, activity_map)


def _fit(observations, detection, activity_map, **kwargs):
    defaults = dict(
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        kernel="conditional",
        fingerprint_weight=0.0,
        lambda_penalty=0.0,
        n_outer=2,
        correct=False,
        maxiter=250,
        min_overlap_days=30,
    )
    defaults.update(kwargs)
    return nw.calibrate_network(observations, **defaults)


def _true_log_r(fit, truth, detection):
    tmap = truth.set_index("station")["true_threshold_msh"]
    index = {int(y): i for i, y in enumerate(fit.inputs.years)}
    slot_activity = fit.inputs.activity[[index[int(y)] for y in fit.inputs.slot_year]]
    return np.asarray(detection(tmap.reindex(fit.inputs.slot_station).to_numpy(), slot_activity))


# --------------------------------------------------------------------------
# The anchor, and the degeneracy it removes
# --------------------------------------------------------------------------


def test_the_anchor_is_pinned_exactly(base_fit, detection):
    """``k_ref = 1`` is what makes the absolute scale identified at all (ADR-003).

    SDSS calls the unpinned version "the zero point of the calibration which is
    exactly degenerate"; here the pin is a hard constraint in ``_unpack``, so no
    amount of optimization can move it.
    """
    fit = base_fit
    anchor = fit.observers[fit.observers["station"] == nw.ANCHOR_STATION]
    assert len(anchor) == 1
    assert float(anchor["factor"].iloc[0]) == pytest.approx(1.0, abs=1e-9)
    assert float(anchor["recovered_threshold_msh"].iloc[0]) == pytest.approx(
        detection.reference_threshold_msh, rel=1e-9
    )


def test_the_anchor_cannot_be_moved_by_its_own_parameters(base_fit):
    fit = base_fit
    moved = fit.theta.copy()
    slices = fit.layout.slices()
    moved[slices["log_threshold"].start + fit.layout.anchor_row] += 3.0
    moved[slices["log_split"].start + fit.layout.anchor_row] += 3.0
    before = nw.composite_loglik(jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static)
    after = nw.composite_loglik(jnp.asarray(moved), fit.inputs, fit.layout, fit.static)
    assert float(before) == pytest.approx(float(after), rel=1e-10)


def test_a_common_shift_of_every_free_scale_is_rejected(base_fit):
    """The degeneracy the anchor removes: shifting everyone together must cost.

    Without the pin, multiplying every observer's detection by ``c`` and dividing
    the latent level by ``c`` leaves a binomial-Poisson marginal unchanged.  The
    anchor breaks it, so the objective has to fall when the free observers move
    together and the anchor does not.
    """
    fit = base_fit
    best = float(nw.composite_loglik(jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static))
    slices = fit.layout.slices()
    for shift in (-0.4, +0.4):
        moved = fit.theta.copy()
        block = np.arange(slices["log_threshold"].start, slices["log_threshold"].stop)
        free = np.delete(block, fit.layout.anchor_row)
        moved[free] += shift
        worse = float(nw.composite_loglik(jnp.asarray(moved), fit.inputs, fit.layout, fit.static))
        assert worse < best


# --------------------------------------------------------------------------
# Recovery
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_rate_ratio_recovers_on_a_matched_network(detection, activity_map):
    """``log r`` is the quantity the series divides by, so it is the one to check.

    Measured on a 30-observer matched network: bias **-0.020** and scatter
    **0.033** in ``log r``, i.e. about 2% on each observer's calibration factor.
    """
    observations, truth = nw.simulate_matched_network(
        detection, n_observers=30, n_days=3000, activity_map=activity_map, seed=1
    )
    fit = _fit(observations, detection, activity_map, maxiter=400, n_outer=3)
    got, _ = nw.log_rate_ratio(jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static)
    free = fit.inputs.slot_station != nw.ANCHOR_STATION
    error = np.asarray(got)[free] - _true_log_r(fit, truth, detection)[free]
    assert abs(float(error.mean())) < 0.10
    assert float(error.std()) < 0.15


@pytest.mark.slow
def test_the_threshold_is_weakly_identified_and_shrinks_to_its_prior(detection, activity_map):
    """Why an acuity-recovery figure must not be read as a goodness test.

    ``d log k / d log T`` is about **-0.24** near 35 MSH, so the data constrains the
    *threshold* roughly four times less well than the rate it implies.  The fitted
    threshold therefore shrinks toward its prior -- measured here as a bias of about
    +0.15 in log with a strongly negative correlation against the true threshold --
    while ``log r`` stays accurate to a few percent.  Step 2's f23 plots the
    threshold, so this is the caveat that belongs beside it, for the published
    methods as much as for this one.
    """
    observations, truth = nw.simulate_matched_network(
        detection, n_observers=30, n_days=3000, activity_map=activity_map, seed=1
    )
    fit = _fit(observations, detection, activity_map, maxiter=400, n_outer=3)
    _, log_threshold = nw.log_rate_ratio(jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static)
    tmap = truth.set_index("station")["true_threshold_msh"]
    free = fit.inputs.slot_station != nw.ANCHOR_STATION
    true_threshold = tmap.reindex(fit.inputs.slot_station).to_numpy()[free]
    error = np.log(np.exp(np.asarray(log_threshold))[free] / true_threshold)

    sensitivity = float(
        (detection(40.0, detection.activity_ref) - detection(30.0, detection.activity_ref))
        / (np.log(40.0) - np.log(30.0))
    )
    assert -0.4 < sensitivity < -0.1

    per_station = (
        pd.DataFrame(
            {
                "station": fit.inputs.slot_station[free],
                "error": error,
                "true": true_threshold,
            }
        )
        .groupby("station")
        .mean()
    )
    correlation = float(np.corrcoef(np.log(per_station["true"]), per_station["error"])[0, 1])
    assert correlation < -0.4, "threshold error should shrink toward the prior"


@pytest.mark.slow
def test_the_activity_fixed_point_converges(detection, activity_map):
    observations, _truth = nw.simulate_matched_network(
        detection, n_observers=20, n_days=2200, activity_map=activity_map, seed=3
    )
    fit = _fit(observations, detection, activity_map, n_outer=5, maxiter=300)
    assert fit.passes[-1]["max_log_activity_shift"] < 0.05
    assert len(fit.passes) <= 5


@pytest.mark.slow
def test_the_two_kernels_agree_at_moderate_counts(detection, activity_map):
    """Kernel B integrates the latent level where Kernel A eliminates it.

    Where counts are moderate both are valid and they should land in the same
    place; their disagreement elsewhere is the misspecification signal the
    equating section asks to be kept and reported.
    """
    observations, _truth = nw.simulate_matched_network(
        detection, n_observers=18, n_days=2000, activity_map=activity_map, seed=5
    )
    conditional = _fit(observations, detection, activity_map, kernel="conditional")
    marginal = _fit(observations, detection, activity_map, kernel="marginal")

    merged = conditional.observers.merge(marginal.observers, on="station", suffixes=("_a", "_b"))
    merged = merged[merged["station"] != nw.ANCHOR_STATION]
    disagreement = np.log(merged["factor_a"] / merged["factor_b"]).abs()
    assert float(disagreement.median()) < 0.5


# --------------------------------------------------------------------------
# The terms
# --------------------------------------------------------------------------


def test_zero_lag_pairs_use_a_plain_binomial(base_fit):
    """At ``dt = 0`` the kernel must be exactly binomial, not nearly so.

    Both branches are evaluated and selected rather than pushing the concentration
    to infinity, because differencing two very large ``gammaln`` values loses the
    precision the float64 accumulation exists to protect.
    """
    fit = base_fit
    static = dict(fit.static)
    static["kappa0"] = jnp.asarray(1.0)
    log_r, _ = nw.log_rate_ratio(jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static)

    exact = np.asarray(fit.static["rho"]) >= 1.0 - 1e-12
    assert exact.any(), "the fixture should contain same-day pairs"

    only_zero = dict(static)
    only_zero["weight"] = jnp.where(jnp.asarray(exact), static["weight"], 0.0)
    value = float(nw.pairwise_loglik_conditional(log_r, only_zero))

    # Recomputed by hand from the binomial pmf.
    from scipy.stats import binom

    r = np.exp(np.asarray(log_r))
    y_a = np.asarray(static["count_a"])[exact]
    y_b = np.asarray(static["count_b"])[exact]
    p = r[np.asarray(static["slot_a"])[exact]] / (
        r[np.asarray(static["slot_a"])[exact]] + r[np.asarray(static["slot_b"])[exact]]
    )
    weight = np.asarray(static["weight"])[exact]
    resample = np.asarray(static["year_weight"])[np.asarray(static["pair_year"])][exact]
    n = y_a + y_b
    manual = np.where(n > 0, binom.logpmf(y_a, n, p), 0.0)
    assert value == pytest.approx(float((weight * resample * manual).sum()), rel=1e-9)


def test_a_lag_is_overdispersed_relative_to_the_same_day(base_fit):
    """The lifetime-based decorrelation, replacing "+/-2 days is simultaneous"."""
    fit = base_fit
    log_r, _ = nw.log_rate_ratio(jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static)
    rho = np.asarray(fit.static["rho"])
    assert rho.max() >= 1.0 - 1e-12
    if float(rho.min()) >= 1.0 - 1e-12:
        pytest.skip("fixture has no lagged pairs")

    static = dict(fit.static)
    static["kappa0"] = jnp.asarray(5.0)
    lagged = rho < 1.0 - 1e-12
    base = dict(static)
    base["weight"] = jnp.where(jnp.asarray(lagged), static["weight"], 0.0)
    with_lag = float(nw.pairwise_loglik_conditional(log_r, base))

    pretend_simultaneous = dict(base)
    pretend_simultaneous["rho"] = jnp.ones_like(static["rho"])
    as_if = float(nw.pairwise_loglik_conditional(log_r, pretend_simultaneous))
    # Treating a lagged pair as simultaneous claims more information than there is,
    # so the honest likelihood is the lower one.
    assert with_lag < as_if


def test_the_reference_autocorrelation_decays_from_one():
    counts = np.sin(np.arange(900) / 9.0) + 3.0
    acf = nw.reference_autocorrelation(counts, 5)
    assert acf[0] == pytest.approx(1.0)
    assert len(acf) == 6
    assert np.all(acf <= 1.0)


def test_documented_breaks_get_a_free_jump_and_others_do_not(
    small_network, detection, activity_map
):
    observations, _truth = small_network
    station = int(observations["station"].iloc[0])
    year = int(np.floor(nw.decimal_year(observations["date_ord"].iloc[0]))[0])
    metadata = pd.DataFrame(
        {"station": [station], "date_ord": [observations["date_ord"].iloc[0]], "note": ["break"]}
    )
    fit = _fit(observations, detection, activity_map, metadata=metadata)
    documented = np.asarray(fit.static["documented"])
    assert documented.sum() == 1
    slot = fit.inputs.slot_of[(station, year)]
    assert documented[slot]

    # The innovation at a documented break carries no prior penalty.
    theta = fit.theta.copy()
    slices = fit.layout.slices()
    base = float(nw.log_prior(jnp.asarray(theta), fit.layout, fit.static))
    theta[slices["zeta"].start + slot] += 2.0
    assert float(nw.log_prior(jnp.asarray(theta), fit.layout, fit.static)) == pytest.approx(base)


def test_an_undocumented_innovation_is_penalised(base_fit):
    fit = base_fit
    theta = fit.theta.copy()
    slices = fit.layout.slices()
    base = float(nw.log_prior(jnp.asarray(theta), fit.layout, fit.static))
    theta[slices["zeta"].start] += 2.0
    assert float(nw.log_prior(jnp.asarray(theta), fit.layout, fit.static)) < base


def test_an_unknown_kernel_is_refused(small_network, detection, activity_map):
    observations, _truth = small_network
    with pytest.raises(ValueError, match="unknown kernel"):
        _fit(observations, detection, activity_map, kernel="vibes")


def test_a_network_without_the_anchor_is_refused(small_network, detection, activity_map):
    observations, _truth = small_network
    without = observations[observations["station"] != nw.ANCHOR_STATION]
    with pytest.raises(ValueError, match="anchor station"):
        _fit(without, detection, activity_map)


# --------------------------------------------------------------------------
# Anchors and the series contract
# --------------------------------------------------------------------------


def test_the_series_carries_the_uncertainty_split_step_two_requires(base_fit):
    """Without the split a yearly interval is too narrow by up to sqrt(365)."""
    fit = base_fit
    for column in ("date_ord", "gn", "gn_sd", "gn_sd_factor", "gn_sd_spread", "n_observers"):
        assert column in fit.series.columns
    assert (fit.series["gn"] >= 0).all()
    assert np.isfinite(fit.series["gn"]).all()


def test_the_observer_table_has_the_columns_the_scorer_reads(base_fit):
    fit = base_fit
    for column in (
        "station",
        "factor",
        "factor_sd",
        "recovered_threshold_msh",
        "n_hops",
        "reached",
    ):
        assert column in fit.observers.columns
    assert len(fit.observers) == fit.inputs.n_stations


@pytest.mark.parametrize(
    "anchoring,first_year,last_year",
    [("debrecen_21_23", 1974, 2012), ("rgo_15_19", 1911, 1969), ("rgo_12_19", 1877, 1969)],
)
def test_anchor_spans_match_adr_009(anchoring, first_year, last_year):
    """ADR-009 defines the anchors by cycle number, not by date."""
    first, last = nw.anchor_span(anchoring)
    assert int(nw.decimal_year(first)[0]) == first_year
    assert int(nw.decimal_year(last)[0]) == last_year


def test_an_unknown_anchoring_is_refused():
    with pytest.raises(ValueError, match="unknown anchoring"):
        nw.anchor_span("rgo_20_24")


@pytest.mark.slow
def test_anchor_observations_are_the_surveys_own_counts():
    frame, threshold = nw.anchor_observations("rgo_15_19")
    assert set(frame.columns) >= {"date_ord", "station", "groups"}
    assert (frame["station"] == nw.ANCHOR_STATION).all()
    assert threshold == pytest.approx(28.084, abs=0.01)
    first, last = nw.anchor_span("rgo_15_19")
    assert frame["date_ord"].min() >= first
    assert frame["date_ord"].max() <= last


# --------------------------------------------------------------------------
# Break detection (criterion A21)
# --------------------------------------------------------------------------


def _trajectory(station: int, years, values):
    return (
        np.full(len(years), station, dtype=np.int64),
        np.asarray(years, dtype=np.int64),
        np.asarray(values, dtype=float),
    )


def test_a_break_is_found_where_it_was_put_and_nowhere_else():
    """Synthetic recovery for the detector: one jump, in a known year.

    A career that drifts gently for twenty years and then steps by 0.8 in log.
    The step is the only thing the detector may report, and the year it reports is
    the boundary between the two slots -- which is as precise as a year-slotted
    trajectory can honestly be.
    """
    years = list(range(1800, 1821))
    values = [0.01 * (year - 1800) for year in years]
    for position, year in enumerate(years):
        if year >= 1810:
            values[position] += 0.8
    station, year_array, value_array = _trajectory(7, years, values)

    detections, opportunities = nw.detect_breaks(station, year_array, value_array, {7: 0.02})
    assert opportunities == len(years) - 1
    assert len(detections) == 1
    assert int(detections["year"].iloc[0]) == 1810
    assert detections["size"].iloc[0] == pytest.approx(0.81, abs=1e-9)
    assert detections["station"].iloc[0] == 7
    # The day is inside the reported year, which is what the scorer's one-year
    # matching tolerance is measured against.
    assert detections["date_ord"].iloc[0] == dt.date(1810, 1, 1).toordinal()


def test_a_quiet_career_raises_no_detection():
    """A diagnostic that fires on a clean trajectory is not a diagnostic."""
    years = list(range(1800, 1831))
    values = [0.03 * np.sin(0.4 * (year - 1800)) for year in years]
    detections, opportunities = nw.detect_breaks(*_trajectory(3, years, values), {3: 0.05})
    assert detections.empty
    assert opportunities == len(years) - 1


def test_the_bar_grows_with_a_gap_in_the_career():
    """A random walk left alone for a decade has wandered, and that is not a break.

    The same jump across a one-year step and across a twelve-year hole: the first
    is a break, the second is what ``sigma sqrt(gap)`` predicts anyway.  Without
    the scaling, every observer who stopped and came back would be reported as
    having changed instrument.
    """
    sigma = {5: 0.12}
    adjacent, _ = nw.detect_breaks(*_trajectory(5, [1850, 1851], [0.0, 0.5]), sigma)
    across_gap, _ = nw.detect_breaks(*_trajectory(5, [1850, 1862], [0.0, 0.5]), sigma)
    assert len(adjacent) == 1
    assert across_gap.empty


def test_two_observers_do_not_bleed_into_each_other():
    """The slot table is one long array, so the station boundary is load-bearing.

    Observer 1 ends high and observer 2 starts low; differencing the flat array
    without masking would invent a break at the seam.
    """
    station = np.array([1, 1, 2, 2], dtype=np.int64)
    year = np.array([1800, 1801, 1800, 1801], dtype=np.int64)
    value = np.array([2.0, 2.0, 0.0, 0.0])
    detections, opportunities = nw.detect_breaks(station, year, value, {1: 0.05, 2: 0.05})
    assert detections.empty
    # Three consecutive pairs in the flat array, but only two are within a career.
    assert opportunities == 2


# --------------------------------------------------------------------------
# The mode fit's box constraints, and why they exist
# --------------------------------------------------------------------------


def test_the_objective_goes_non_finite_where_the_bounds_forbid(
    small_network, detection, activity_map
):
    """The mechanism that was losing whole passes, demonstrated.

    Three entries of the vector are exponentiated inside the objective and ``exp``
    overflows past about 709, so a single unbounded line-search step makes the
    objective ``nan`` -- and on Step 3's R1 two of the four outer passes came back
    exactly that way, under scipy's ``ABNORMAL`` termination, with the failed
    pass's vector kept as the mode and the covariance computed at it.

    The Gaussian priors penalize such a step; they do not bound it. ``L-BFGS-B``
    has always had the "B".
    """
    observations, _truth = small_network
    inputs = nw.build_inputs(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        min_overlap_days=30,
    )
    layout = nw.layout_for(inputs)
    static = nw.make_static(inputs, kernel="conditional", fingerprint_weight=0.0)
    theta = np.asarray(nw.initial_parameters(inputs, layout), dtype=float)
    bounds = nw.parameter_bounds(layout)

    assert np.isfinite(float(nw.composite_loglik(jnp.asarray(theta), inputs, layout, static)))

    for name in ("log_split", "log_drift_sigma", "log_kappa0"):
        span = layout.slices()[name]
        overflowed = theta.copy()
        overflowed[span] = 800.0
        value = float(nw.composite_loglik(jnp.asarray(overflowed), inputs, layout, static))
        assert not np.isfinite(value), f"{name} should overflow the objective at exp(800)"
        # And the bound would have refused the step that got there.
        assert bounds[span.start][1] < 800.0


def test_the_bounds_cover_every_entry_and_hold_the_starting_point(
    small_network, detection, activity_map
):
    """A bound that binds at the start would shape the answer, not just guard it."""
    observations, _truth = small_network
    inputs = nw.build_inputs(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        min_overlap_days=30,
    )
    layout = nw.layout_for(inputs)
    bounds = nw.parameter_bounds(layout)
    assert len(bounds) == layout.size
    assert all(np.isfinite(low) and np.isfinite(high) for low, high in bounds)

    theta = np.asarray(nw.initial_parameters(inputs, layout), dtype=float)
    for value, (low, high) in zip(theta, bounds, strict=True):
        assert low <= value <= high

    # The threshold bound is the interval ``log_rate_ratio`` already clips to.
    # They have to agree: outside the clip the objective is exactly flat, which
    # manufactures a null curvature direction out of the optimizer leaving the
    # grid rather than out of the data.
    span = layout.slices()["log_threshold"]
    assert bounds[span.start] == (
        pytest.approx(float(np.log(nw.THRESHOLD_LO_MSH))),
        pytest.approx(float(np.log(nw.THRESHOLD_HI_MSH))),
    )


def test_a_pass_that_does_not_improve_is_not_allowed_to_set_the_mode(
    small_network, detection, activity_map
):
    """The guard, and the bookkeeping that makes a failure visible.

    Before this, the outer loop took ``fit.theta`` whatever scipy said about it.
    Every pass now records what it started from, what it reached, and whether it
    was accepted -- and ``meta`` carries the rejected count, so a run on disk can
    be asked the question that no run could answer before.
    """
    observations, _truth = small_network
    fit = _fit(observations, detection, activity_map, bounded=True)

    assert fit.meta["bounded"] is True
    assert "n_at_bound" in fit.meta
    assert fit.meta["n_passes_rejected"] == 0, "a healthy small network should reject nothing"
    for entry in fit.passes:
        assert np.isfinite(entry["objective"])
        assert entry["accepted"] is True
        # Accepted means it did not go backwards.
        assert entry["objective"] >= entry["objective_start"]


def test_the_bar_adapts_to_how_noisy_the_career_itself_is():
    """The correction that made the detector a detector.

    The first version scaled the bar by ``sigma_o`` from ``log_drift_sigma`` --
    the drift the *model* posits -- and over-detected badly: 366 detections
    against 42 true breaks on an S1 world, a false-alarm ratio of 0.995. A fitted
    trajectory wiggles for two reasons and that scale covers only one; estimation
    noise in a sparse observer-year is much the larger term.

    So the bar comes from the career's own standardized increments. Two careers
    with the *same* 0.45 step, one otherwise quiet and one visibly noisy: the step
    is a break in the quiet career and unremarkable in the noisy one. Neither
    conclusion is available to a detector using one global scale.

    Note what is *not* done here: ``n_sigma`` is not tuned against the benchmark's
    sealed break days. That would be fitting to the answer.
    """
    rng = np.random.default_rng(4)
    years = list(range(1800, 1826))

    quiet = [0.004 * (year - 1800) for year in years]
    noisy = list(rng.normal(0.0, 0.30, size=len(years)))
    for series in (quiet, noisy):
        for position, year in enumerate(years):
            if year >= 1815:
                series[position] += 0.45

    sigma = {1: 0.05, 2: 0.05}
    found_quiet, _ = nw.detect_breaks(*_trajectory(1, years, quiet), sigma)
    found_noisy, _ = nw.detect_breaks(*_trajectory(2, years, noisy), sigma)

    assert 1815 in set(found_quiet["year"].astype(int)), "a step out of a quiet career is a break"
    assert 1815 not in set(found_noisy["year"].astype(int)), (
        "the same step inside a career that scatters by 0.30 is not evidence of one"
    )
    # And the noisy career is not merely shifted -- it reports nothing at all,
    # where one global scale would have reported most of its twenty-five years.
    assert found_noisy.empty


# --------------------------------------------------------------------------
# The drift block, and the analytic prior the spectrum rests on
# --------------------------------------------------------------------------


def test_the_drift_block_excludes_what_the_prior_does_not_regularize(base_fit):
    """Two kinds of entry have no answer to "informed beyond the prior".

    The anchor's ``log_drift_sigma`` is pinned inside ``_unpack`` and carries zero
    curvature on both sides; a documented break's ``zeta`` is masked out of
    ``log_prior`` so its jump is free.  Whitening either by its prior is division
    by zero, so they are dropped here rather than discovered downstream as a NaN.
    """
    indices, prior = nw.drift_block_indices(base_fit.layout, base_fit.static)
    slices = base_fit.layout.slices()
    n_stations = base_fit.inputs.n_stations
    n_documented = int(np.count_nonzero(np.asarray(base_fit.static["documented"])))

    assert len(indices) == (n_stations - 1) + (base_fit.inputs.n_slots - n_documented)
    assert len(prior) == len(indices)
    assert (prior > 0).all(), "a whitenable block has strictly positive prior curvature"

    anchor_sigma = slices["log_drift_sigma"].start + base_fit.layout.anchor_row
    assert anchor_sigma not in set(indices.tolist())

    # The innovations are standardized, so their prior curvature is exactly one.
    zeta_entries = indices >= slices["zeta"].start
    assert np.allclose(prior[zeta_entries], 1.0)
    assert np.allclose(prior[~zeta_entries], 1.0 / nw.DRIFT_LOG_SIGMA_SD**2)


def test_the_drift_priors_curvature_is_exactly_the_identity(base_fit):
    """Why the spectrum can supply its prior instead of differentiating one.

    ``log_prior`` contributes ``-0.5 * zeta**2`` per innovation and a Gaussian per
    drift scale, so the block's prior Hessian is diagonal **to the bit** -- not
    nearly, exactly.  That is what makes a prior-whitened spectrum a measurement
    rather than a convention: whitening by the prior is already the
    parameterization.
    """
    from gn_next_gen.inference.composite import hessian_by_chunks

    indices, prior = nw.drift_block_indices(base_fit.layout, base_fit.static)
    full = jnp.asarray(base_fit.theta)

    def prior_only(sub):
        return nw.log_prior(full.at[indices].set(sub), base_fit.layout, base_fit.static)

    hessian = hessian_by_chunks(prior_only, np.asarray(base_fit.theta)[indices], chunk=8)
    curvature = -0.5 * (hessian + hessian.T)
    assert np.abs(curvature - np.diag(prior)).max() == 0.0


def test_the_smoothness_penalty_is_why_that_is_a_redefinition(detection, activity_map):
    """The second Hessian is dropped by moving a term, not by approximating one.

    ``deterministic_objective`` is ``log_prior + activity_spline_penalty``, and the
    spline reads ``obs_counts``: it is a data-dependent penalty, so the spectrum
    counts it as data.  This test pins the consequence -- on the drift block the
    spline's contribution is dense and **indefinite**, nothing like the identity --
    so nobody later "optimizes" ``godambe_correction`` by substituting ``I`` for
    its second Hessian and quietly changes what its numbers mean.

    ``lambda_penalty`` must be non-zero here; the default fixture turns the spline
    off, which would make the assertion vacuous.
    """
    from gn_next_gen.inference.composite import hessian_by_chunks

    observations, _truth = nw.simulate_matched_network(
        detection, n_observers=14, n_days=1400, activity_map=activity_map, seed=7
    )
    fit = _fit(observations, detection, activity_map, lambda_penalty=20.0)
    indices, prior = nw.drift_block_indices(fit.layout, fit.static)
    full = jnp.asarray(fit.theta)

    def deterministic(sub):
        vector = full.at[indices].set(sub)
        return nw.log_prior(vector, fit.layout, fit.static) + nw.activity_spline_penalty(
            nw.log_rate_ratio(vector, fit.inputs, fit.layout, fit.static)[0], fit.static
        )

    hessian = hessian_by_chunks(deterministic, np.asarray(fit.theta)[indices], chunk=8)
    spline = -0.5 * (hessian + hessian.T) - np.diag(prior)

    assert np.abs(spline).max() > 1e-6, "the spline is live on this block"
    assert float(np.linalg.eigvalsh(spline).min()) < 0.0, "and it is indefinite"
    assert (np.abs(spline) > 1e-12).mean() > 0.1, "and dense, not a diagonal correction"


def test_the_spectrum_decomposes_to_exactly_d_eff_per_slot(detection, activity_map):
    """The frame is the integer decomposed, which is what sets a knot spacing."""
    observations, _truth = nw.simulate_matched_network(
        detection, n_observers=14, n_days=1400, activity_map=activity_map, seed=7
    )
    fit = _fit(observations, detection, activity_map, lambda_penalty=20.0, drift_spectrum=True)
    spectrum = fit.meta["drift_spectrum"]
    frame = fit.meta["drift_spectrum_frame"]

    assert 0.0 <= spectrum["d_eff"] <= spectrum["n_block"]
    assert frame["shrinkage"].sum() == pytest.approx(spectrum["d_eff"], abs=1e-9)
    assert set(frame["kind"]) <= {"sigma", "zeta"}
    # Every zeta row names a real observer-year, so the decade aggregation is
    # a groupby rather than a reconstruction.
    zeta = frame[frame["kind"] == "zeta"]
    slots = {
        (int(s), int(y)) for s, y in zip(fit.inputs.slot_station, fit.inputs.slot_year, strict=True)
    }
    got = {(int(s), int(y)) for s, y in zip(zeta["station"], zeta["year"], strict=True)}
    assert got <= slots


def test_a_clipped_slot_is_counted_where_n_at_bound_cannot_see_it():
    """The clip is on ``log_threshold + drift``, which is not an entry of theta."""
    low = float(np.log(nw.THRESHOLD_LO_MSH))
    high = float(np.log(nw.THRESHOLD_HI_MSH))
    middle = 0.5 * (low + high)
    assert nw.count_clipped_slots(np.array([middle, middle, middle])) == 0
    assert nw.count_clipped_slots(np.array([low, middle, high])) == 2
    assert nw.count_clipped_slots(np.array([low - 1.0, high + 1.0])) == 2


# --------------------------------------------------------------------------
# A22: recovery with the noise taken out
# --------------------------------------------------------------------------


def _noise_free_recovery(detection, activity_map, *, n_observers=30, n_days=3000, seed=1):
    observations, truth = nw.simulate_matched_network(
        detection,
        n_observers=n_observers,
        n_days=n_days,
        activity_map=activity_map,
        noise_free=True,
        seed=seed,
    )
    fit = _fit(observations, detection, activity_map, maxiter=400, n_outer=3)
    log_r, log_threshold = nw.log_rate_ratio(
        jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static
    )
    free = fit.inputs.slot_station != nw.ANCHOR_STATION
    true_log_r = _true_log_r(fit, truth, detection)
    return fit, np.asarray(log_r), np.asarray(log_threshold), np.asarray(true_log_r), free


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason=(
        "A22 is not met and the miss is the finding. Measured bias -0.067 against "
        "a 1% bar, and it does NOT fall with information: -0.067 at 30x3000, "
        "-0.065 at 30x9000, -0.062 at 60x9000. A bias that survives more data is "
        "not prior shrinkage. It decomposes into a split rate pinned at its own "
        "prior (+0.028 in log, truth 0) and an acuity bent -0.096 to compensate, "
        "which is the product degeneracy the results doc already names: Kernel A "
        "identifies k and the split rate only as r = k(1+s). Strict, so that "
        "fixing the parameterization fails here and forces this note to be "
        "rewritten rather than silently passing."
    ),
)
def test_the_estimator_recovers_a_noise_free_network_to_one_percent(detection, activity_map):
    """The SDSS test: with the statistics removed, what is left is the model.

    Their noise-free simulations reached about 0.1%, "so the residual error came
    from model misspecification rather than from statistics".  The same test here
    is what lets the blind benchmark's residual be attributed -- and it says the
    attribution does not hold: a measurable part of Step 3's error is an
    identifiability defect in the emission parameterization, not misspecification
    of the Sun.
    """
    _fit_, log_r, _log_t, true_log_r, free = _noise_free_recovery(detection, activity_map)
    bias = float(np.mean(log_r[free] - true_log_r[free]))
    assert abs(bias) < 0.01


@pytest.mark.slow
def test_the_noise_free_bias_is_the_product_degeneracy_and_not_the_solver(detection, activity_map):
    """Where the noise-free miss comes from, pinned so it cannot drift unnoticed.

    ``log r = log k(T) + log(1 + s)`` and Kernel A sees only the product, so with
    no sampling noise to inform it the split rate simply sits at its prior and the
    acuity bends the other way to compensate.  Removing the noise is what makes
    that unambiguous -- on a noisy network the two are tangled with sampling error
    and the total looks like a respectable 2%.

    This test protects the *diagnosis*, so that a future change which moves the
    number also has to say which half moved.
    """
    fit, log_r, log_threshold, true_log_r, free = _noise_free_recovery(detection, activity_map)
    _lt, log_split, _lds, _zeta, _lk = nw._unpack(jnp.asarray(fit.theta), fit.layout)

    index = {int(y): i for i, y in enumerate(fit.inputs.years)}
    slot_activity = fit.inputs.activity[[index[int(y)] for y in fit.inputs.slot_year]]
    fitted_log_k = np.asarray(detection(np.exp(log_threshold), slot_activity))
    split = np.asarray(jnp.log1p(jnp.exp(log_split)))[np.asarray(fit.static["slot_station_row"])]

    # The identity the decomposition rests on, exact by construction.
    assert np.abs(fitted_log_k + split - log_r).max() < 1e-9

    # The split rate is pinned by its prior, because the data cannot see it.
    assert float(np.mean(split[free])) > 0.015, "the split sits near its prior, not at truth"
    # And the acuity bends further than the split alone would require, which is
    # what "identified only as a product" costs when the product is also pulled.
    acuity_bias = float(np.mean(fitted_log_k[free] - true_log_r[free]))
    assert acuity_bias < -0.03

    # The overdispersion, by contrast, behaves exactly as it should: noise-free
    # data has none, so kappa runs far above its prior centre of 5 instead of
    # being held there.  That is the control showing the fit is not simply stuck.
    assert float(np.exp(_lk)) > 100.0
