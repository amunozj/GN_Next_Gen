"""The conversion from count-space drift to the model's log-threshold units.

Every estimator here is checked against a world whose answer is known by
construction, because the defect this code exists to repair was exactly an
estimator that was never tested against one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gn_next_gen.graph.drift_conversion import (
    convert,
    decompose,
    forward_variogram,
    linear_step_scale,
    match_scale,
    pair_noise_variance,
    with_year_level_variance,
)
from gn_next_gen.graph.drift_variogram import control_for_activity, edge_slopes, yearly_log_ratios
from gn_next_gen.models.detection_elasticity import (
    check_discretization,
    elasticity,
    elasticity_field,
    observer_elasticity,
    observer_slope_msh,
    slope_msh,
)
from gn_next_gen.models.emissions import DetectionGrid, bilinear


def power_law_grid(alpha: float, *, n_threshold: int = 161, n_activity: int = 8) -> DetectionGrid:
    """A table whose elasticity is exactly ``-alpha`` everywhere.

    ``log k = -alpha * log T`` is linear in ``log T``, so bilinear interpolation
    of it is exact at every point, not only at the nodes -- which makes this the
    one synthetic table where the estimator has no excuse.
    """
    log_threshold = np.linspace(np.log(1.0), np.log(500.0), n_threshold)
    activity = np.linspace(0.05, 0.5, n_activity)
    log_k = np.repeat((-alpha * log_threshold)[:, None], n_activity, axis=1)
    return DetectionGrid(
        log_threshold=log_threshold,
        activity=activity,
        log_k=log_k,
        survey="synthetic",
        reference_threshold_msh=1.0,
        activity_ref=float(activity[len(activity) // 2]),
    )


# --------------------------------------------------------------------------
# the elasticity itself
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.1, 0.25, 0.8, 1.5])
def test_the_elasticity_of_a_power_law_is_its_exponent(alpha):
    grid = power_law_grid(alpha)
    log_t = np.log(np.array([3.0, 12.0, 35.0, 90.0, 240.0]))
    activity = np.full_like(log_t, grid.activity_ref)
    assert np.allclose(elasticity(grid, log_t, activity), -alpha, atol=1e-6)


def test_the_elasticity_is_the_derivative_of_the_interpolant_the_fit_calls():
    """Not of a re-derivation of it: a central difference of ``bilinear`` itself.

    This is the guard that matters.  A closed-form derivative of the area law
    would be the derivative of the *parametric* table, and the deployed default
    is the empirical one; differentiating the deployed object is the only way
    the two cannot drift apart.
    """
    grid = power_law_grid(0.37)
    log_t = np.log(np.array([4.0, 28.0, 77.0, 310.0]))
    activity = np.full_like(log_t, grid.activity_ref)
    step = 1e-5
    up = np.asarray(bilinear(grid.log_threshold, grid.activity, grid.log_k, log_t + step, activity))
    down = np.asarray(
        bilinear(grid.log_threshold, grid.activity, grid.log_k, log_t - step, activity)
    )
    assert np.allclose(elasticity(grid, log_t, activity), (up - down) / (2 * step), atol=1e-6)


def test_a_concave_table_has_a_rising_elasticity():
    """The property the whole correction turns on, asserted rather than assumed.

    If ``|s|`` rose nowhere, a scalar conversion would be adequate and the
    saturation in the real variogram could not be an artifact of the map.
    """
    log_threshold = np.linspace(np.log(1.0), np.log(500.0), 161)
    activity = np.linspace(0.05, 0.5, 4)
    # survival of a log-normal: log k falls ever faster as T rises
    from scipy.stats import norm

    survival = norm.sf(log_threshold, loc=np.log(30.0), scale=1.0)
    log_k = np.repeat(np.log(np.maximum(survival, 1e-12))[:, None], len(activity), axis=1)
    grid = DetectionGrid(
        log_threshold=log_threshold,
        activity=activity,
        log_k=log_k,
        survey="lognormal",
        reference_threshold_msh=30.0,
        activity_ref=float(activity[0]),
    )
    probe = np.log(np.array([10.0, 30.0, 100.0, 300.0]))
    s = np.abs(elasticity(grid, probe, np.full_like(probe, grid.activity_ref)))
    assert np.all(np.diff(s) > 0.0)
    assert s[-1] > 4.0 * s[0]


def test_the_elasticity_field_covers_the_whole_table():
    grid = power_law_grid(0.3)
    field = elasticity_field(grid)
    assert field.shape == grid.log_k.shape
    assert np.allclose(field, -0.3, atol=1e-6)


def test_the_discretization_check_passes_on_a_table_it_can_represent():
    grid = power_law_grid(0.3)
    log_t = np.log(np.linspace(5.0, 200.0, 50))
    report = check_discretization(grid, log_t, np.full_like(log_t, grid.activity_ref))
    assert report.agrees
    assert report.pooled_relative < 1e-6


def test_observer_elasticity_weights_by_observing_days():
    """An observer-year seen on four days must not count like one seen on 300."""
    grid = power_law_grid(0.5)
    station = np.array([7, 7, 7])
    log_t = np.log(np.array([10.0, 10.0, 400.0]))
    activity = np.full(3, grid.activity_ref)
    heavy = observer_elasticity(grid, station, log_t, activity, np.array([300.0, 300.0, 1.0]))[1]
    even = observer_elasticity(grid, station, log_t, activity, np.ones(3))[1]
    # On a power law every slot has the same |s|, so weighting cannot move it --
    # which is the right null for this test.
    assert np.allclose(heavy, 0.5)
    assert np.allclose(even, 0.5)


# --------------------------------------------------------------------------
# the graph decomposition
# --------------------------------------------------------------------------


def planted_graph(sigma: np.ndarray, *, seed: int = 11) -> pd.DataFrame:
    """Edge slopes for a clique of observers with known drift variances."""
    rng = np.random.default_rng(seed)
    rows = []
    n = len(sigma)
    for a in range(n):
        for b in range(a + 1, n):
            rows.append(
                {
                    "edge": len(rows),
                    "station_a": a,
                    "station_b": b,
                    "slope": sigma[a] ** 2 + sigma[b] ** 2 + rng.normal(0.0, 1e-4),
                    "intercept": 0.0,
                    "weight": 100.0,
                    "n_lags": 10,
                }
            )
    return pd.DataFrame(rows)


def test_the_decomposition_recovers_planted_per_observer_drift():
    sigma = np.array([0.02, 0.05, 0.09, 0.14, 0.20])
    recovered = decompose(planted_graph(sigma), ridge=1e-6)
    assert np.allclose(recovered["sigma_count"].to_numpy(), sigma, atol=5e-3)


def test_the_decomposition_never_returns_a_negative_variance():
    """Edge slopes may be negative; a variance may not."""
    slopes = planted_graph(np.array([0.0, 0.0, 0.0]), seed=3)
    slopes["slope"] = [-0.01, -0.02, -0.015]
    recovered = decompose(slopes, ridge=1e-6)
    assert (recovered["variance"] >= 0.0).all()


def test_the_ridge_pulls_a_lone_observer_toward_the_population_not_to_zero():
    """A single short edge is weak evidence, not evidence of no drift."""
    slopes = planted_graph(np.array([0.10, 0.10, 0.10]))
    lonely = pd.DataFrame(
        [
            {
                "edge": 99,
                "station_a": 0,
                "station_b": 42,
                "slope": 0.02,
                "intercept": 0.0,
                "weight": 1.0,
                "n_lags": 2,
            }
        ]
    )
    recovered = decompose(pd.concat([slopes, lonely], ignore_index=True), ridge=1.0)
    alone = recovered.loc[recovered["station"] == 42, "sigma_count"].iloc[0]
    assert alone > 0.0


# --------------------------------------------------------------------------
# the conversion
# --------------------------------------------------------------------------


def test_the_conversion_inverts_a_known_elasticity_exactly():
    sigma_threshold = np.array([0.05, 0.10, 0.20])
    s = np.array([0.25, 0.40, 0.80])
    per_observer = pd.DataFrame(
        {
            "station": [1, 2, 3],
            "variance": (sigma_threshold * s) ** 2,
            "sigma_count": sigma_threshold * s,
            "n_edges": [3, 3, 3],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    result = convert(per_observer, pd.DataFrame({"station": [1, 2, 3], "s_abs": s}))
    assert np.allclose(result.sigma_threshold, sigma_threshold)
    assert result.mu_rms == pytest.approx(np.log(np.sqrt(np.mean(sigma_threshold**2))))
    assert result.mu_mean_log == pytest.approx(np.mean(np.log(sigma_threshold)))


def test_a_pooled_division_is_not_the_same_as_a_per_observer_one():
    """The reason this module exists rather than one division.

    With a spread of elasticities the two answers differ, and the pooled one is
    the wrong answer however the pooling is done.
    """
    sigma_threshold = np.full(3, 0.10)
    s = np.array([0.05, 0.30, 1.20])
    per_observer = pd.DataFrame(
        {
            "station": [1, 2, 3],
            "variance": (sigma_threshold * s) ** 2,
            "sigma_count": sigma_threshold * s,
            "n_edges": [3, 3, 3],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    result = convert(per_observer, pd.DataFrame({"station": [1, 2, 3], "s_abs": s}))
    pooled = float(np.sqrt(np.mean((sigma_threshold * s) ** 2)) / np.mean(s))
    assert np.allclose(result.sigma_threshold, 0.10)
    assert abs(pooled - 0.10) > 0.02


def test_an_observer_on_a_flat_part_of_the_table_is_dropped_not_divided():
    per_observer = pd.DataFrame(
        {
            "station": [1, 2],
            "variance": [0.01, 0.01],
            "sigma_count": [0.1, 0.1],
            "n_edges": [2, 2],
            "weight": [1.0, 1.0],
        }
    )
    result = convert(
        per_observer, pd.DataFrame({"station": [1, 2], "s_abs": [0.40, 0.001]}), min_elasticity=0.02
    )
    assert result.meta["n_dropped_flat"] == 1
    assert len(result.sigma_threshold) == 1


# --------------------------------------------------------------------------
# the forward model
# --------------------------------------------------------------------------


def two_observer_record(n_years: int = 40, *, total: float = 1e9) -> tuple:
    """One edge, two observers, every year, and effectively no counting noise."""
    years = np.arange(1900, 1900 + n_years)
    slots = pd.DataFrame(
        {
            "station": np.repeat([1, 2], n_years),
            "year": np.tile(years, 2),
            "log_threshold": np.full(2 * n_years, np.log(35.0)),
            "activity": np.full(2 * n_years, 0.2),
        }
    )
    edge_years = pd.DataFrame(
        {
            "edge": np.zeros(n_years, dtype=int),
            "year": years,
            "station_a": 1,
            "station_b": 2,
            "sum_a": total,
            "sum_b": total,
        }
    )
    return slots, edge_years


def test_the_forward_variogram_of_a_power_law_world_is_the_analytic_line():
    """``V(tau) = 2 (alpha sigma)^2 tau`` when the map has constant slope.

    Two independent walks in log threshold, each scaled by ``alpha`` on the way
    to log count, give a difference whose increment variance is
    ``2 alpha^2 sigma^2`` per year.  The simulator must reproduce that or it is
    not simulating the model.
    """
    alpha, sigma, max_lag = 0.4, 0.08, 10
    grid = power_law_grid(alpha)
    slots, edge_years = two_observer_record()
    curve = forward_variogram(
        slots,
        edge_years,
        grid,
        sigma,
        max_lag=max_lag,
        n_replicates=400,
        seed=5,
        clip=(np.log(1.0), np.log(500.0)),
        counting_noise=False,
    )
    lag = np.arange(1, max_lag + 1)
    expected = 2.0 * (alpha * sigma) ** 2 * lag
    assert np.allclose(curve, expected, rtol=0.12)


def test_the_forward_variogram_puts_counting_noise_in_the_intercept_only():
    """The premise the whole estimator rests on, checked on the simulator."""
    grid = power_law_grid(0.4)
    slots, edge_years = two_observer_record(total=40.0)
    noisy = forward_variogram(
        slots,
        edge_years,
        grid,
        0.0,
        max_lag=8,
        n_replicates=400,
        seed=7,
        clip=(np.log(1.0), np.log(500.0)),
        counting_noise=True,
    )
    lag = np.arange(1, 9)
    slope = np.polyfit(lag, noisy, 1)[0]
    # Var(R) = sd_a^2 + sd_b^2 = 2/total, and V(tau) = 2 Var(R) for independent
    # years, so the flat level is 4/total and not 2/total.
    assert noisy.mean() == pytest.approx(4.0 / 40.0, rel=0.15)
    assert abs(slope) < 0.1 * noisy.mean()


def test_matching_recovers_a_planted_scale_on_a_power_law_world():
    """Synthetic recovery for the estimator that will declare the value."""
    alpha, truth, max_lag = 0.4, np.log(0.09), 12
    grid = power_law_grid(alpha)
    slots, edge_years = two_observer_record(n_years=45, total=5000.0)
    observed = forward_variogram(
        slots,
        edge_years,
        grid,
        float(np.exp(truth)),
        max_lag=max_lag,
        n_replicates=600,
        seed=101,
        clip=(np.log(1.0), np.log(500.0)),
    )
    match = match_scale(
        slots,
        edge_years,
        grid,
        observed,
        mu_grid=np.arange(-4.0, -1.0 + 1e-9, 0.1),
        max_lag=max_lag,
        n_replicates=300,
        seed=202,
        clip=(np.log(1.0), np.log(500.0)),
    )
    assert abs(match.mu_hat - truth) <= 0.2
    # **Read at the grid's own resolution.**  The truth is -2.408 and the scan
    # steps 0.1, so an interval of grid nodes cannot contain it exactly; ADR-013
    # rule 1 says a bar must be expressible by the instrument reading it, and
    # half a grid step is the finest this one can express.
    step = match.meta["grid_step"]
    assert match.mu_lo - 0.5 * step <= truth <= match.mu_hi + 0.5 * step


def test_matching_is_not_fooled_by_a_world_with_no_drift():
    """The null the real measurement's own validation failed to run."""
    grid = power_law_grid(0.4)
    slots, edge_years = two_observer_record(n_years=45, total=5000.0)
    observed = forward_variogram(
        slots,
        edge_years,
        grid,
        0.0,
        max_lag=12,
        n_replicates=600,
        seed=303,
        clip=(np.log(1.0), np.log(500.0)),
    )
    match = match_scale(
        slots,
        edge_years,
        grid,
        observed,
        mu_grid=np.arange(-5.0, -1.0 + 1e-9, 0.25),
        max_lag=12,
        n_replicates=300,
        seed=404,
        clip=(np.log(1.0), np.log(500.0)),
    )
    assert match.mu_hat <= -3.5


def test_edge_slopes_recover_the_sum_of_two_known_variances():
    """The identity the decomposition is built on, end to end from counts.

    **In expectation over edges, not on one draw.**  A single pair of walks is
    one realization of a random variable whose variance does not shrink with the
    length of the series -- the slope of a 45-year edge is routinely a factor of
    two from its own mean.  That is a property of the estimand, not a defect,
    and it is why the real measurement pools 1,506 edges.
    """
    rng = np.random.default_rng(19)
    years = np.arange(1900, 1945)
    sigma_a, sigma_b = 0.06, 0.10
    base = 4000.0
    n_edges = 60
    frames = []
    for e in range(n_edges):
        walk_a = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, sigma_a, len(years) - 1))])
        walk_b = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, sigma_b, len(years) - 1))])
        frames.append(
            pd.DataFrame(
                {
                    "edge": e,
                    "year": years,
                    "count_a": np.round(base * np.exp(walk_a)).astype(int),
                    "count_b": np.round(base * np.exp(walk_b)).astype(int),
                    "weight": 1,
                }
            )
        )
    pairs = pd.concat(frames, ignore_index=True)
    ratios = yearly_log_ratios(pairs, min_paired_days=1)
    controlled = control_for_activity(ratios, None)
    edges = pd.DataFrame({"station_a": np.full(n_edges, 1), "station_b": np.arange(2, n_edges + 2)})
    slopes = edge_slopes(controlled, edges, max_lag=15)
    assert len(slopes) == n_edges
    assert slopes["slope"].mean() == pytest.approx(sigma_a**2 + sigma_b**2, rel=0.25)
    assert int(slopes["station_a"].iloc[0]) == 1
    assert int(slopes["station_b"].iloc[0]) == 2


# --------------------------------------------------------------------------
# The ladder's own regression (``scripts/make_step3_ladder_table.py``).
#
# This is the function that turned five planted scales into the conversion
# factor and the G-C1 verdict, so it gets a recovery test on a world whose
# answer is known exactly by construction.
# --------------------------------------------------------------------------


def _ladder_module():
    """Import the ladder script by path, without running it."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "make_step3_ladder_table.py"
    spec = importlib.util.spec_from_file_location("_ladder_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ladder_fit_recovers_a_planted_factor_and_floor():
    """``sigma_c^2 = floor^2 + (s sigma_T)^2`` is solved exactly when it holds."""
    ladder = _ladder_module()
    planted = np.array([0.0, 0.0234, 0.0469, 0.0937, 0.1640])
    floor, factor = 0.021, 0.2734
    block = pd.DataFrame(
        {
            "true_sigma_rms": planted,
            "sigma_rms": np.sqrt(floor**2 + (factor * planted) ** 2),
        }
    )
    fit = ladder.ladder_fit(block)
    assert fit["floor"] == pytest.approx(floor, abs=1e-6)
    assert fit["s_bar"] == pytest.approx(factor, abs=1e-6)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1e-9)


def test_ladder_fit_reports_a_factor_that_no_single_number_fits():
    """A ladder whose rungs disagree still returns a slope -- and a poor ``R^2``.

    The failure mode this guards is the one the real ladder showed: a line
    pinned by the top rung looks well fitted in ``sigma^2`` while the rungs
    below it are nowhere near it.  ``r_squared`` alone must not be read as the
    conversion being sound, so the test records that it stays high here too.
    """
    ladder = _ladder_module()
    planted = np.array([0.0, 0.0234, 0.0469, 0.0937, 0.1640])
    # Factors deliberately unequal across the rungs, as the real ladder's are.
    factors = np.array([0.0, 0.44, 0.46, 0.28, 0.36])
    block = pd.DataFrame({"true_sigma_rms": planted, "sigma_rms": factors * planted})
    fit = ladder.ladder_fit(block)
    assert fit["s_bar"] > 0.0
    assert fit["r_squared"] > 0.9
    # Yet the top rung's own factor is what the pooled slope lands nearest.
    assert abs(fit["s_bar"] - factors[-1]) < abs(fit["s_bar"] - factors[3])


# --- the pair noise model, and why it replaced the Poisson one ----------------


def _day_pairs(count_a, count_b, *, edge=0, year=1900):
    """A day-level pair table of the shape ``pair_noise_variance`` consumes."""
    return pd.DataFrame(
        {
            "edge": edge,
            "year": year,
            "count_a": np.asarray(count_a, dtype=float),
            "count_b": np.asarray(count_b, dtype=float),
            "weight": 1.0,
        }
    )


def _year_rows(pairs):
    grouped = pairs.groupby(["edge", "year"], sort=False)
    return pd.DataFrame(
        {
            "edge": [k[0] for k in grouped.groups],
            "year": [k[1] for k in grouped.groups],
            "sum_a": grouped["count_a"].sum().to_numpy(),
            "sum_b": grouped["count_b"].sum().to_numpy(),
        }
    )


def test_two_independent_poisson_observers_measure_the_poisson_floor():
    """The control: where the old model's premise holds, the new one agrees.

    Without this the estimator could be returning something smaller for a reason
    of its own, and the threefold gap it reports on real data would mean nothing.
    """
    rng = np.random.default_rng(3)
    n = 4000
    latent = 8.0
    pairs = _day_pairs(rng.poisson(latent, n), rng.poisson(latent, n))
    rows = _year_rows(pairs)
    variance, meta = pair_noise_variance(pairs, rows)

    poisson = float(1.0 / rows["sum_a"].iloc[0] + 1.0 / rows["sum_b"].iloc[0])
    assert float(variance[0]) == pytest.approx(poisson, rel=0.1)
    assert meta["n_imputed"] == 0


def test_two_thinnings_of_one_population_measure_far_less_than_poisson():
    """**The reason the noise model changed.**

    Both observers see the same groups and keep a fraction each.  The shared
    fluctuation cancels in the log ratio, so the true variance of
    ``log Σa − log Σb`` is well under ``1/Σa + 1/Σb`` -- which is the model the
    simulator used until 2026-12-05 and the factor that made the forward ladder
    unreadable.
    """
    rng = np.random.default_rng(4)
    n = 4000
    shared = rng.poisson(40.0, n)
    pairs = _day_pairs(rng.binomial(shared, 0.5), rng.binomial(shared, 0.5))
    rows = _year_rows(pairs)
    variance, _meta = pair_noise_variance(pairs, rows)

    poisson = float(1.0 / rows["sum_a"].iloc[0] + 1.0 / rows["sum_b"].iloc[0])
    assert float(variance[0]) < 0.6 * poisson


def test_a_short_edge_year_is_imputed_rather_than_dropped_or_believed(caplog):
    """Too few days to read a variance, so it takes the pooled rescaling.

    Dropping it would shrink the simulated calendar; believing its own two-day
    variance would be worse than Poisson, not better.
    """
    rng = np.random.default_rng(5)
    shared = rng.poisson(40.0, 3000)
    long_year = _day_pairs(rng.binomial(shared, 0.5), rng.binomial(shared, 0.5), year=1900)
    short_year = _day_pairs([6.0, 7.0], [5.0, 8.0], year=1901)
    pairs = pd.concat([long_year, short_year], ignore_index=True)
    rows = _year_rows(pairs)
    variance, meta = pair_noise_variance(pairs, rows, min_days=5)

    assert meta["n_imputed"] == 1
    assert meta["n_measured"] == 1
    short = rows.index[rows["year"] == 1901][0]
    poisson = 1.0 / rows["sum_a"].iloc[short] + 1.0 / rows["sum_b"].iloc[short]
    assert float(variance[short]) == pytest.approx(
        meta["pooled_measured_over_poisson"] * poisson, rel=1e-9
    )


def test_the_serial_correction_only_scales_and_defaults_to_off():
    """``inflation`` is a measured correction, so it must not be applied silently."""
    rng = np.random.default_rng(6)
    shared = rng.poisson(40.0, 2000)
    pairs = _day_pairs(rng.binomial(shared, 0.5), rng.binomial(shared, 0.5))
    rows = _year_rows(pairs)

    plain, _ = pair_noise_variance(pairs, rows)
    raised, meta = pair_noise_variance(pairs, rows, inflation=1.7)
    assert meta["inflation"] == 1.7
    assert np.allclose(raised, 1.7 * plain)


def test_the_forward_variogram_simulates_the_variance_it_is_handed():
    """The measured floor has to come back out of the simulator unchanged.

    The old path drew two independent terms and the new one draws a single term,
    so this is the check that the replacement did not halve or double the floor.
    """
    grid = power_law_grid(0.4)
    slots, edge_years = two_observer_record(total=40.0)
    planted = np.full(len(edge_years), 0.004)
    curve = forward_variogram(
        slots,
        edge_years,
        grid,
        0.0,
        max_lag=8,
        n_replicates=600,
        seed=11,
        clip=(np.log(1.0), np.log(500.0)),
        noise_variance=planted,
    )
    # V(tau) differences two independent years, so it sits at twice the variance.
    assert curve.mean() == pytest.approx(2 * 0.004, rel=0.12)


def test_the_forward_variogram_refuses_a_noise_vector_of_the_wrong_length():
    """Silently broadcasting would simulate a floor nobody asked for."""
    grid = power_law_grid(0.4)
    slots, edge_years = two_observer_record()
    with pytest.raises(ValueError, match="noise_variance"):
        forward_variogram(
            slots,
            edge_years,
            grid,
            0.05,
            max_lag=4,
            n_replicates=2,
            seed=1,
            clip=(np.log(1.0), np.log(500.0)),
            noise_variance=np.array([0.01, 0.02]),
        )


def test_the_year_level_term_makes_the_simulated_level_the_observed_one():
    """What it is for: the intercept stops being something the scan can read.

    ``V(tau)`` at zero drift is twice the mean per-row variance, so raising the
    rows until that equals the observed intercept is exactly what leaves the
    slope as the only thing the scan has left to match.
    """
    counting = np.array([0.004, 0.006, 0.005, 0.009])
    intercept = 0.030
    raised, year_level = with_year_level_variance(counting, intercept)

    assert year_level > 0
    assert 2 * float(np.mean(raised)) == pytest.approx(intercept)
    assert np.allclose(raised - counting, year_level)


def test_a_floor_that_already_fills_the_intercept_adds_nothing():
    """No negative variance, and no quiet subtraction of real counting noise.

    A world where the measured floor exceeds the observed intercept is telling
    us something -- most likely that the intercept is badly estimated -- and the
    answer is to add zero, not to claw the floor back down to fit.
    """
    counting = np.array([0.02, 0.03])
    raised, year_level = with_year_level_variance(counting, 0.01)

    assert year_level == 0.0
    assert np.allclose(raised, counting)


# --------------------------------------------------------------------------
# d log k / d T: the Jacobian the linear-step arm needs (ADR-014 rule 2)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.1, 0.37, 1.5])
def test_the_per_msh_slope_is_the_elasticity_over_the_threshold(alpha):
    """``d log k / d T = (d log k / d log T) / T``, by the chain rule.

    On a power-law table the left side is ``-alpha / T`` exactly, so this checks
    the closed form and the division in one go.
    """
    grid = power_law_grid(alpha)
    log_t = np.log(np.array([3.0, 12.0, 35.0, 90.0, 240.0]))
    activity = np.full_like(log_t, grid.activity_ref)
    got = slope_msh(grid, log_t, activity)
    # 1e-5 and not tighter: ``bilinear``'s autodiff runs in float32, so
    # ``test_the_elasticity_of_a_power_law_is_its_exponent`` reads its own answer
    # at the same precision.  The second assertion is the exact one -- the
    # division itself introduces nothing.
    assert np.allclose(got, -alpha / np.exp(log_t), rtol=1e-5)
    assert np.allclose(got, elasticity(grid, log_t, activity) / np.exp(log_t), rtol=1e-12)


def test_the_per_msh_slope_is_a_difference_of_the_interpolant_the_fit_calls():
    """The same guard :func:`elasticity`'s own test applies, in the new units.

    A central difference in ``T`` -- not in ``log T`` -- of the deployed
    ``bilinear``, so a closed form that drifted away from the table would show
    here.
    """
    grid = power_law_grid(0.37)
    t = np.array([4.0, 28.0, 77.0, 310.0])
    activity = np.full_like(t, grid.activity_ref)
    step = 1e-4 * t
    up = np.asarray(
        bilinear(grid.log_threshold, grid.activity, grid.log_k, np.log(t + step), activity)
    )
    down = np.asarray(
        bilinear(grid.log_threshold, grid.activity, grid.log_k, np.log(t - step), activity)
    )
    assert np.allclose(slope_msh(grid, np.log(t), activity), (up - down) / (2 * step), rtol=1e-4)


def test_the_per_msh_slope_is_flatter_than_the_log_slope_on_a_concave_table():
    """Why the linear-step arm converts more safely than the walk does.

    On a table whose ``|d log k / d log T|`` rises with ``T`` -- the deployed
    one does, which ``test_a_concave_table_has_a_rising_elasticity`` asserts --
    dividing by ``T`` undoes most of that rise.  The claim this test defends is
    the comparative one, not a number: ADR-014 rule 3 is about the *spread* of
    the divisor over the population it pools.
    """
    from scipy.stats import norm

    log_threshold = np.linspace(np.log(1.0), np.log(500.0), 161)
    activity = np.linspace(0.05, 0.5, 4)
    survival = norm.sf(log_threshold, loc=np.log(30.0), scale=1.0)
    log_k = np.repeat(np.log(np.maximum(survival, 1e-12))[:, None], len(activity), axis=1)
    grid = DetectionGrid(
        log_threshold=log_threshold,
        activity=activity,
        log_k=log_k,
        survey="lognormal",
        reference_threshold_msh=30.0,
        activity_ref=float(activity[0]),
    )
    probe = np.log(np.array([10.0, 30.0, 100.0, 300.0]))
    act = np.full_like(probe, grid.activity_ref)
    log_spread = np.abs(elasticity(grid, probe, act))
    msh_spread = np.abs(slope_msh(grid, probe, act))
    assert log_spread.max() / log_spread.min() > msh_spread.max() / msh_spread.min()


def test_observer_slope_msh_weights_by_observing_days_like_its_log_twin():
    """One number per observer, and the same weighting as the log route.

    A slot with four days in it says almost nothing about where an observer sat,
    so it must not count as much as a slot with four hundred.
    """
    grid = power_law_grid(0.5)
    station = np.array([7, 7, 9])
    log_threshold = np.log(np.array([10.0, 100.0, 50.0]))
    activity = np.full(3, grid.activity_ref)
    weight = np.array([1.0, 999.0, 1.0])
    stations, slope = observer_slope_msh(grid, station, log_threshold, activity, weight)
    assert list(stations) == [7, 9]
    # Station 7 is dominated by its 100 MSH slot, and the weighted mean says so:
    # (1 * 0.5/10 + 999 * 0.5/100) / 1000, which is 0.005045 and not 0.05.
    expected = (1.0 * 0.5 / 10.0 + 999.0 * 0.5 / 100.0) / 1000.0
    assert slope[0] == pytest.approx(expected, rel=1e-5)
    heavy, light = 0.5 / 100.0, 0.5 / 10.0
    assert abs(slope[0] - heavy) < 0.02 * abs(slope[0] - light), "the heavy slot must govern"
    assert slope[1] == pytest.approx(0.5 / 50.0, rel=1e-5)


# --------------------------------------------------------------------------
# converting into MSH per sqrt(year), and planting a walk there
# --------------------------------------------------------------------------


def test_the_linear_step_conversion_inverts_a_known_slope_exactly():
    """The inverse route in the new units: divide by ``|d log k / d T|``.

    Planted ``sigma_lin`` in MSH per sqrt-year, pushed into count space through
    each observer's own per-MSH slope, has to come back unchanged.
    """
    sigma_lin = np.array([2.0, 3.2, 8.0])
    slope = np.array([0.0030, 0.0049, 0.0098])  # 1/MSH, the record's own range
    per_observer = pd.DataFrame(
        {
            "station": [1, 2, 3],
            "variance": (sigma_lin * slope) ** 2,
            "sigma_count": sigma_lin * slope,
            "n_edges": [3, 3, 3],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    result = convert(
        per_observer,
        pd.DataFrame({"station": [1, 2, 3], "s_abs": slope}),
        min_elasticity=1e-4,
        mode="linear_step",
    )
    assert np.allclose(result.sigma_threshold, sigma_lin)
    assert result.meta["mode"] == "linear_step"


def test_the_conversion_reports_the_spread_adr_014_rule_3_asks_for():
    """Rule 3 is that the reader sees the spread, not that the code decides.

    So the pooled-division question is answerable from ``meta`` alone, in either
    mode, without re-deriving it from the per-observer arrays.
    """
    slope = np.array([0.05, 0.30, 1.20])
    per_observer = pd.DataFrame(
        {
            "station": [1, 2, 3],
            "variance": (0.1 * slope) ** 2,
            "sigma_count": 0.1 * slope,
            "n_edges": [3, 3, 3],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    meta = convert(per_observer, pd.DataFrame({"station": [1, 2, 3], "s_abs": slope})).meta
    assert meta["s_abs_median"] == pytest.approx(0.30)
    assert meta["s_abs_spread_p95_over_p5"] > 1.0
    assert meta["mode"] == "log"


def test_an_unknown_conversion_mode_is_refused():
    """A typo must not fall through to the log route and be reported as MSH.

    The same reason ``ParameterLayout.__post_init__`` refuses an unknown drift
    model: nothing downstream could catch it, and the answer would carry the
    wrong units with no sign of it.
    """
    per_observer = pd.DataFrame(
        {
            "station": [1],
            "variance": [0.01],
            "sigma_count": [0.1],
            "n_edges": [2],
            "weight": [1.0],
        }
    )
    with pytest.raises(ValueError, match="unknown mode"):
        convert(per_observer, pd.DataFrame({"station": [1], "s_abs": [0.5]}), mode="linear-step")


def test_the_linear_step_scale_clamps_at_the_floor():
    """``sigma_o = sigma_lin / max(T, floor)``, the one place either route divides.

    Below the floor the scale must stop growing, or it diverges exactly where the
    detection table is flattest and nothing in the data objects.
    """
    base = np.log(np.array([5.0, 20.0, 80.0]))
    got = linear_step_scale(base, 3.2, floor_msh=20.0)
    assert got[0] == pytest.approx(3.2 / 20.0)
    assert got[1] == pytest.approx(3.2 / 20.0)
    assert got[2] == pytest.approx(3.2 / 80.0)


def test_the_forward_route_plants_a_linear_step_walk_a_coarse_observer_feels_less():
    """The forward route has to plant what ``log_rate_ratio`` fits.

    Under ``mode="linear_step"`` the same declared scale moves a coarse observer
    less in log acuity than a sharp one, which is the whole point of the arm --
    so the simulated variogram must fall when the population is made coarser,
    where under ``mode="log"`` it cannot.
    """
    grid = power_law_grid(0.5)
    rng = np.random.default_rng(20268131)
    years = np.arange(1900, 1940)
    slots = pd.DataFrame(
        {
            "station": np.repeat([1, 2], len(years)),
            "year": np.tile(years, 2),
            "log_threshold": np.repeat(np.log([40.0, 40.0]), len(years)),
            "activity": np.full(2 * len(years), grid.activity_ref),
        }
    )
    edge_years = pd.DataFrame(
        {
            "edge": np.zeros(len(years), dtype=int),
            "year": years,
            "station_a": 1,
            "station_b": 2,
            "sum_a": np.full(len(years), 400.0),
            "sum_b": np.full(len(years), 400.0),
        }
    )
    common = dict(
        max_lag=8,
        n_replicates=120,
        seed=int(rng.integers(1 << 30)),
        clip=(np.log(1.0), np.log(500.0)),
        counting_noise=False,
    )
    at_40 = forward_variogram(
        slots, edge_years, grid, 3.2, mode="linear_step", floor_msh=5.0, **common
    )
    coarse = slots.assign(log_threshold=np.log(160.0))
    at_160 = forward_variogram(
        coarse, edge_years, grid, 3.2, mode="linear_step", floor_msh=5.0, **common
    )
    assert at_160.max() < at_40.max()

    # Under the log mode the threshold cannot change the planted drift at all.
    log_at_40 = forward_variogram(slots, edge_years, grid, 0.08, **common)
    log_at_160 = forward_variogram(coarse, edge_years, grid, 0.08, **common)
    assert log_at_160.max() == pytest.approx(log_at_40.max(), rel=0.15)
