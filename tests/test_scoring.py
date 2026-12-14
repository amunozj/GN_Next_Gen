"""The scorer, on cases whose right answer is known by construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from gn_next_gen.baselines.base import CalibrationResult
from gn_next_gen.benchmark.scoring import (
    COVERAGE_LEVELS,
    DIAGNOSTIC_SCENARIOS,
    ERA_ORDER,
    ERAS,
    POOL_KINDS,
    POOLED_LABEL,
    POOLED_SCENARIOS,
    REALISM_PAIR,
    align,
    break_detection_skill,
    crps_gaussian,
    cycle_boundaries,
    cycle_errors,
    era_errors,
    era_of,
    headline_scores,
    maunder_level,
    pool_yearly,
    scale_errors,
    score,
    score_pools,
    summarise_case_studies,
    trend_errors,
    uncertainty_scores,
    yearly_errors,
)
from gn_next_gen.benchmark.truth import Truth

EPOCH = 700_000


def _truth_from(counts: np.ndarray, start: int = EPOCH, threshold: float = 10.0) -> Truth:
    """A truth whose reference counts are exactly ``counts``."""
    rows, meta = [], []
    for offset, n in enumerate(counts):
        for k in range(int(n)):
            gid = f"g{offset}_{k}"
            rows.append({"group_id": gid, "date_ord": start + offset, "area_msh": 100.0})
            meta.append(
                {
                    "group_id": gid,
                    "emergence_ord": start + offset,
                    "visible_span": 1,
                    "peak_area_msh": 100.0,
                    "donor_survey": "toy",
                    "donor_cycle": 0,
                }
            )
    return Truth(
        groups=pd.DataFrame(
            meta,
            columns=[
                "group_id",
                "emergence_ord",
                "visible_span",
                "peak_area_msh",
                "donor_survey",
                "donor_cycle",
            ],
        ),
        group_days=pd.DataFrame(rows, columns=["group_id", "date_ord", "area_msh"]),
        days=np.arange(start, start + len(counts)),
        reference_threshold_msh=threshold,
        anchoring="rgo_15_19",
    )


def _result(days, gn, sd, name="toy", *, sd_factor=None, sd_spread=None):
    series = pd.DataFrame({"date_ord": days, "gn": gn, "gn_sd": sd})
    if sd_factor is not None:
        series["gn_sd_factor"] = sd_factor
        series["gn_sd_spread"] = 0.0 if sd_spread is None else sd_spread
    return CalibrationResult(
        series=series,
        observers=pd.DataFrame(
            columns=["station", "factor", "factor_sd", "recovered_threshold_msh", "reached"]
        ),
        name=name,
    )


def test_a_perfect_reconstruction_scores_zero_error():
    counts = np.random.default_rng(0).poisson(4.0, size=3000)
    truth = _truth_from(counts)
    days = truth.days
    result = _result(days, counts.astype(float), np.full(len(days), 0.5))
    aligned = align(truth, result)
    errors = scale_errors(aligned)
    assert errors["bias_daily"] == pytest.approx(0.0, abs=1e-12)
    assert errors["crmse_daily"] == pytest.approx(0.0, abs=1e-12)
    assert errors["crmse_yearly"] == pytest.approx(0.0, abs=1e-12)


def test_a_constant_offset_is_recovered_exactly_as_bias_not_as_scatter():
    counts = np.random.default_rng(1).poisson(4.0, size=3000)
    truth = _truth_from(counts)
    result = _result(truth.days, counts + 1.5, np.full(len(counts), 0.5))
    errors = scale_errors(align(truth, result))
    assert errors["bias_daily"] == pytest.approx(1.5)
    assert errors["crmse_daily"] == pytest.approx(0.0, abs=1e-12)


def test_crps_of_a_point_forecast_is_the_absolute_error():
    """As sigma -> 0 the CRPS of a Gaussian collapses onto |y - mu|."""
    truth = np.array([3.0, 5.0])
    mean = np.array([2.0, 5.5])
    tiny = np.full(2, 1e-6)
    assert crps_gaussian(truth, mean, tiny) == pytest.approx(np.abs(truth - mean), abs=1e-5)


def test_a_correctly_specified_ensemble_has_nominal_coverage():
    """The test the whole coverage figure rests on."""
    rng = np.random.default_rng(3)
    n_years = 4000
    counts = np.repeat(rng.poisson(5.0, size=n_years), 1)
    truth = _truth_from(counts)
    # One day per year keeps the yearly aggregation a no-op, so the nominal
    # Gaussian is exactly the predictive the scorer is handed.
    days = truth.days
    sigma = 1.0
    estimate = counts + rng.normal(0.0, sigma, size=len(counts))
    aligned = align(truth, _result(days, estimate, np.full(len(days), sigma)))
    aligned["year"] = np.arange(len(aligned))  # one "year" per day
    scores = uncertainty_scores(aligned)
    for level in COVERAGE_LEVELS:
        assert scores[f"coverage_{int(level * 100)}"] == pytest.approx(level, abs=0.03)
    assert scores["pit_ks"] < 0.05


def test_an_overconfident_ensemble_fails_coverage():
    rng = np.random.default_rng(4)
    counts = rng.poisson(5.0, size=3000)
    truth = _truth_from(counts)
    estimate = counts + rng.normal(0.0, 1.0, size=len(counts))
    aligned = align(truth, _result(truth.days, estimate, np.full(len(counts), 0.2)))
    aligned["year"] = np.arange(len(aligned))
    scores = uncertainty_scores(aligned)
    assert scores["coverage_90"] < 0.5
    assert scores["pit_ks"] > 0.1


def test_coverage_is_reported_at_all_four_levels():
    assert set(COVERAGE_LEVELS) == {0.50, 0.68, 0.90, 0.95}


def test_cycle_boundaries_find_the_minima_of_a_sinusoid():
    years = np.arange(1900, 1990)
    series = pd.Series(5 + 4 * np.sin(2 * np.pi * (years - 1900) / 11.0), index=years)
    cycles = cycle_boundaries(series)
    assert 6 <= len(cycles) <= 9
    lengths = [end - start for start, end in cycles]
    assert 9 <= np.median(lengths) <= 13


def test_amplitude_slope_detects_a_method_that_amplifies_strong_cycles():
    """A157's headline: the linear scalings skew strong against weak cycles.

    The scorer has to be able to see that, so here it is fed exactly that
    behaviour and must report a positive slope.
    """
    rng = np.random.default_rng(5)
    years = np.arange(1900, 2000)
    amplitude = np.where((years // 11) % 2 == 0, 2.0, 8.0)
    truth_yearly = amplitude * (1 + 0.5 * np.sin(2 * np.pi * (years - 1900) / 11.0))
    skewed = truth_yearly * (0.8 + 0.06 * truth_yearly)

    aligned = pd.DataFrame(
        {
            "date_ord": np.arange(len(years)),
            "truth": truth_yearly,
            "estimate": skewed,
            "sd": 1.0,
            "year": years,
            "month": years * 12,
        }
    )
    del rng
    errors = cycle_errors(aligned)
    assert errors["n_cycles"] >= 3
    assert errors["amplitude_slope"] > 0

    faithful = aligned.assign(estimate=aligned["truth"])
    assert cycle_errors(faithful)["amplitude_slope"] == pytest.approx(0.0, abs=1e-6)


def test_trend_error_is_zero_for_a_faithful_reconstruction_and_signed_otherwise():
    years = np.arange(1700, 2000)
    truth_yearly = 3.0 + 0.002 * (years - 1700)
    aligned = pd.DataFrame(
        {
            "date_ord": np.arange(len(years)),
            "truth": truth_yearly,
            "estimate": truth_yearly,
            "sd": 1.0,
            "year": years,
            "month": years * 12,
        }
    )
    assert trend_errors(aligned)["trend_error_1700"] == pytest.approx(0.0, abs=1e-9)

    steeper = aligned.assign(estimate=3.0 + 0.004 * (years - 1700))
    assert trend_errors(steeper)["trend_error_1700"] == pytest.approx(0.2, abs=1e-6)


def test_maunder_level_reads_the_right_window():
    years = np.arange(1600, 1800)
    truth_yearly = np.where((years >= 1645) & (years <= 1715), 0.1, 4.0)
    aligned = pd.DataFrame(
        {
            "date_ord": np.arange(len(years)),
            "truth": truth_yearly,
            "estimate": truth_yearly * 2,
            "sd": 1.0,
            "year": years,
            "month": years * 12,
        }
    )
    level = maunder_level(aligned)
    assert level["maunder_truth"] == pytest.approx(0.1)
    assert level["maunder_error"] == pytest.approx(0.1)


def test_break_detection_is_nan_when_a_method_detects_nothing():
    """None of the seven ported baselines detects breaks, and that is the point."""
    truth_breaks = pd.DataFrame({"station": [1, 2], "date_ord": [EPOCH, EPOCH + 100]})
    skill = break_detection_skill(None, truth_breaks)
    assert all(np.isnan(v) for v in skill.values())


def test_break_detection_rewards_a_hit_and_penalises_a_false_alarm():
    truth_breaks = pd.DataFrame({"station": [1, 2], "date_ord": [EPOCH, EPOCH + 10_000]})
    detections = pd.DataFrame({"station": [1, 3], "date_ord": [EPOCH + 30, EPOCH + 50]})
    skill = break_detection_skill(detections, truth_breaks)
    assert skill["break_pod"] == pytest.approx(0.5)
    assert skill["break_far"] == pytest.approx(0.5)


def test_score_returns_one_flat_row_per_cell():
    counts = np.random.default_rng(6).poisson(4.0, size=4000)
    truth = _truth_from(counts)
    result = _result(truth.days, counts + 0.2, np.full(len(counts), 0.6), name="toy")
    parameters = pd.DataFrame(
        {"station": [1], "base_threshold_msh": [30.0], "kind": ["population"]}
    )
    row = score(truth, result, parameters, scenario="S1", seed=7)
    assert row["method"] == "toy"
    assert row["scenario"] == "S1"
    assert row["seed"] == 7
    assert row["anchoring"] == "rgo_15_19"
    assert row["bias_daily"] == pytest.approx(0.2)
    assert all(not isinstance(v, (list, dict, pd.DataFrame)) for v in row.values())


def test_scoring_an_empty_reconstruction_does_not_raise():
    truth = _truth_from(np.ones(100, dtype=int))
    empty = _result(np.array([], dtype=np.int64), np.array([]), np.array([]))
    row = score(truth, empty, pd.DataFrame(columns=["station", "base_threshold_msh", "kind"]))
    assert row["n_days_scored"] == 0


def test_the_gaussian_crps_matches_a_monte_carlo_estimate():
    rng = np.random.default_rng(8)
    mean, sd, observed = 3.0, 1.5, 4.2
    draws = rng.normal(mean, sd, size=400_000)
    empirical = np.mean(np.abs(draws - observed)) - 0.5 * np.mean(
        np.abs(draws[:200_000] - draws[200_000:])
    )
    analytic = float(crps_gaussian(np.array([observed]), np.array([mean]), np.array([sd]))[0])
    assert analytic == pytest.approx(empirical, rel=0.02)
    assert analytic == pytest.approx(
        sd
        * (
            (observed - mean) / sd * (2 * norm.cdf((observed - mean) / sd) - 1)
            + 2 * norm.pdf((observed - mean) / sd)
            - 1 / np.sqrt(np.pi)
        ),
        rel=1e-9,
    )


def _case_rows(kind, method, ratios, acuities, true_acuity=30.0):
    return pd.DataFrame(
        {
            "scenario": "S1",
            "seed": range(len(ratios)),
            "method": method,
            "station": 7,
            "kind": kind,
            "true_threshold_msh": true_acuity,
            "recovered_threshold_msh": acuities,
            "factor_ratio": ratios,
        }
    )


def test_the_case_study_summary_collapses_replicates_to_median_and_range():
    cases = _case_rows("copier", "UEA21", [1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0])
    row = summarise_case_studies(cases).iloc[0]

    assert row["kind"] == "copier" and row["method"] == "UEA21"
    assert row["true_threshold_msh"] == 30.0
    assert row["scale_n_replicates"] == 4 and row["scale_n_finite"] == 4
    assert row["scale_median"] == pytest.approx(2.5)
    assert (row["scale_q1"], row["scale_q3"]) == pytest.approx((1.75, 3.25))
    assert (row["scale_min"], row["scale_max"]) == pytest.approx((1.0, 4.0))
    assert row["acuity_median"] == pytest.approx(25.0)


def test_the_case_study_summary_counts_the_replicates_a_method_answered():
    """A method that answers rarely is a different failure from one that answers badly."""
    cases = _case_rows(
        "leaf-node",
        "CEA17",
        [np.nan, 0.0, -1.0, 2.0],
        [np.nan, np.nan, np.nan, 50.0],
    )
    row = summarise_case_studies(cases).iloc[0]

    # NaN, zero and negative scale factors are all "no usable answer".
    assert row["scale_n_finite"] == 1 and row["scale_n_replicates"] == 4
    assert row["scale_median"] == pytest.approx(2.0)
    assert row["acuity_n_finite"] == 1 and row["acuity_median"] == pytest.approx(50.0)


def test_the_case_study_summary_reports_off_by_in_whichever_direction_the_method_erred():
    """Half the truth and twice the truth are both 'off by 2x'; the worst case is the extreme."""
    cases = _case_rows("zero-omitter", "HoSc98", [0.5, 0.25, 4.0], [np.nan] * 3)
    row = summarise_case_studies(cases).iloc[0]

    assert row["scale_median"] == pytest.approx(0.5)
    assert row["scale_off_by_median"] == pytest.approx(2.0)
    assert row["scale_off_by_worst"] == pytest.approx(4.0)
    assert row["acuity_n_finite"] == 0 and np.isnan(row["acuity_median"])


def test_the_case_study_summary_keeps_the_ten_observers_in_their_published_order():
    cases = pd.concat(
        [
            _case_rows("blanket-statements", "GRP", [1.0], [1.0]),
            _case_rows("clean-modern", "GRP", [1.0], [1.0]),
            _case_rows("clean-modern", "CEA17", [1.0], [1.0]),
        ]
    )
    summary = summarise_case_studies(cases)

    assert list(summary["kind"]) == ["clean-modern", "clean-modern", "blanket-statements"]
    assert list(summary["method"]) == ["CEA17", "GRP", "GRP"]


# --- the yearly aggregation -------------------------------------------------
#
# The test above this comment keeps one day per "year" so the daily -> yearly step
# is a no-op.  That is exactly why it could not catch the bug these tests pin: with
# many days in a year, how the two parts of a method's uncertainty are pooled
# changes the interval by up to sqrt(n_days).


def _one_year(n_days: int, sigma: float, *, correlated: bool, seed: int):
    """``n_years`` years of ``n_days`` days, with a known error structure.

    ``correlated``: one offset per year, the same on every day of it -- a
    calibration factor.  Otherwise: independent per day.
    """
    rng = np.random.default_rng(seed)
    n_years = 400
    counts = rng.poisson(4.0, size=n_years * n_days)
    truth = _truth_from(counts)
    if correlated:
        offset = np.repeat(rng.normal(0.0, sigma, size=n_years), n_days)
        estimate = counts + offset
        result = _result(
            truth.days,
            estimate,
            np.full(len(counts), sigma),
            sd_factor=np.full(len(counts), sigma),
            sd_spread=0.0,
        )
    else:
        estimate = counts + rng.normal(0.0, sigma, size=len(counts))
        result = _result(
            truth.days,
            estimate,
            np.full(len(counts), sigma),
            sd_factor=0.0,
            sd_spread=np.full(len(counts), sigma),
        )
    aligned = align(truth, result)
    aligned["year"] = np.repeat(np.arange(n_years), n_days)
    return uncertainty_scores(aligned)


def test_a_correlated_error_keeps_nominal_coverage_over_a_long_year():
    """The bug this pins: a factor error does not average down over the year."""
    scores = _one_year(200, 1.0, correlated=True, seed=11)
    assert scores["sd_decomposed"] == 1
    for level in COVERAGE_LEVELS:
        assert scores[f"coverage_{int(level * 100)}"] == pytest.approx(level, abs=0.05)


def test_a_day_level_error_does_average_down_over_a_long_year():
    """And the other half: a genuinely independent error must still divide by sqrt(n)."""
    scores = _one_year(200, 1.0, correlated=False, seed=12)
    for level in COVERAGE_LEVELS:
        assert scores[f"coverage_{int(level * 100)}"] == pytest.approx(level, abs=0.05)


def test_pooling_a_correlated_error_as_independent_is_the_old_bug():
    """Without the decomposition the same series looks wildly overconfident.

    This is the measured size of the defect: the independent-days rule divides a
    200-day year's interval by ~14, and coverage collapses.
    """
    rng = np.random.default_rng(13)
    n_years, n_days, sigma = 400, 200, 1.0
    counts = rng.poisson(4.0, size=n_years * n_days)
    truth = _truth_from(counts)
    offset = np.repeat(rng.normal(0.0, sigma, size=n_years), n_days)
    # No components -> the scorer falls back to the old rule.
    result = _result(truth.days, counts + offset, np.full(len(counts), sigma))
    aligned = align(truth, result)
    aligned["year"] = np.repeat(np.arange(n_years), n_days)
    scores = uncertainty_scores(aligned)
    assert scores["sd_decomposed"] == 0
    assert scores["coverage_90"] < 0.2


def test_the_decomposition_reaches_the_scorer_through_align():
    counts = np.random.default_rng(14).poisson(4.0, size=500)
    truth = _truth_from(counts)
    result = _result(
        truth.days,
        counts.astype(float),
        np.full(len(counts), 1.0),
        sd_factor=np.full(len(counts), 0.8),
        sd_spread=np.full(len(counts), 0.6),
    )
    aligned = align(truth, result)
    assert {"sd", "sd_factor", "sd_spread"} <= set(aligned.columns)
    assert aligned["sd_factor"].iloc[0] == pytest.approx(0.8)


# --- the era partition ----------------------------------------------------


def test_the_eras_tile_the_record_without_a_gap_or_an_overlap():
    """A year must fall in exactly one era, or an era table double-counts it."""
    assert [label for label, _, _ in ERAS] == list(ERA_ORDER)
    assert len(set(ERA_ORDER)) == len(ERA_ORDER)
    assert ERAS[0][1] == 1610
    assert ERAS[-1][2] == 2026
    for (_, _, end), (_, start, _) in zip(ERAS, ERAS[1:], strict=False):
        assert start == end + 1, f"{end} -> {start} is a gap or an overlap"
    for label, first, last in ERAS:
        assert first <= last, label


def test_every_year_of_the_record_lands_in_an_era_and_the_edges_in_the_right_one():
    years = np.arange(1610, 2027)
    labels = era_of(years)
    assert "outside" not in set(labels)
    for label, first, last in ERAS:
        assert era_of(np.array([first]))[0] == label
        assert era_of(np.array([last]))[0] == label
    assert era_of(np.array([1609, 2027])).tolist() == ["outside", "outside"]
    # The anchor epoch is the one the whole era story turns on (ADR-009, RGO 15-19).
    assert era_of(np.array([1912, 1940, 1969])).tolist() == ["anchor-epoch"] * 3


# --- the per-year table ---------------------------------------------------


def test_yearly_errors_reports_the_error_of_each_year_separately():
    """A method wrong in one year only must show that year only."""
    n_days = 100
    counts = np.full(3 * n_days, 4.0)
    truth = _truth_from(counts)
    estimate = counts.copy()
    estimate[n_days : 2 * n_days] += 2.0  # the middle year, off by exactly two
    result = _result(truth.days, estimate, np.full(len(counts), 1.0))
    aligned = align(truth, result)
    aligned["year"] = np.repeat([1800, 1801, 1802], n_days)

    yearly = yearly_errors(aligned, scenario="S2", seed=7, method="toy")
    assert list(yearly["year"]) == [1800, 1801, 1802]
    assert yearly["error"].to_numpy() == pytest.approx([0.0, 2.0, 0.0])
    assert list(yearly["n_days"]) == [n_days] * 3
    assert set(yearly["era"]) == {"pre-modern"}
    assert list(yearly["scenario"]) == ["S2"] * 3 and list(yearly["method"]) == ["toy"] * 3


def test_a_years_interval_flags_agree_with_the_pooled_coverage():
    """The regression finding F5 lacked.

    The era table and the pooled coverage table were two code paths once, and the
    era-stratified numbers went on quoting pre-fix values after :func:`_yearly_sd`
    was corrected.  Both now read the same frame, so the per-year flags must average
    to exactly what ``uncertainty_scores`` reports.
    """
    rng = np.random.default_rng(29)
    n_years, n_days = 80, 120
    counts = rng.poisson(4.0, size=n_years * n_days).astype(float)
    truth = _truth_from(counts)
    offset = np.repeat(rng.normal(0.0, 1.0, size=n_years), n_days)
    result = _result(
        truth.days,
        counts + offset,
        np.full(len(counts), 1.0),
        sd_factor=np.full(len(counts), 1.0),
        sd_spread=np.zeros(len(counts)),
    )
    aligned = align(truth, result)
    aligned["year"] = np.repeat(np.arange(1900, 1900 + n_years), n_days)

    pooled = uncertainty_scores(aligned)
    yearly = yearly_errors(aligned, scenario="S2", seed=1, method="toy")
    for level in COVERAGE_LEVELS:
        key = int(level * 100)
        assert yearly[f"within_{key}"].mean() == pytest.approx(pooled[f"coverage_{key}"])


def test_a_method_that_reports_no_uncertainty_gets_no_interval_flags():
    counts = np.full(200, 3.0)
    truth = _truth_from(counts)
    result = _result(truth.days, counts, np.full(200, np.nan))
    aligned = align(truth, result)
    aligned["year"] = 1950
    yearly = yearly_errors(aligned, scenario="S2", seed=1, method="naive-median")
    assert yearly["within_50"].isna().all()
    assert yearly["error"].to_numpy() == pytest.approx([0.0])


# --- pooling --------------------------------------------------------------


def _yearly_rows(scenario, seeds, method, year, error):
    return pd.DataFrame(
        {
            "scenario": scenario,
            "seed": list(seeds),
            "method": method,
            "year": year,
            "era": era_of(np.array([year]))[0],
            "n_days": 300,
            "truth": 4.0,
            "estimate": 4.0 + error,
            "sd": 1.0,
            "error": error,
            "within_50": 1.0,
            "within_68": 1.0,
            "within_90": 1.0,
            "within_95": 1.0,
        }
    )


def test_a_scenario_with_more_worlds_does_not_outweigh_one_with_fewer():
    """S1 holds 20 of the 51 worlds; pooling rows would let it decide the answer."""
    yearly = pd.concat(
        [
            _yearly_rows("S2", range(20), "toy", 1900, 0.0),
            _yearly_rows("S3", [100], "toy", 1900, 2.0),
        ],
        ignore_index=True,
    )
    pooled = pool_yearly(yearly, scenarios=("S2", "S3"))
    row = pooled.iloc[0]
    # Equal weight per scenario: sqrt(mean(0^2, 2^2)) = sqrt(2), not sqrt(20*0+4)/21.
    assert row["rmse"] == pytest.approx(np.sqrt(2.0))
    assert row["bias"] == pytest.approx(1.0)
    assert row["n_scenarios"] == 2
    assert row["n_worlds"] == 21


def test_pooling_leaves_out_the_scenarios_it_is_not_given():
    yearly = pd.concat(
        [
            _yearly_rows("S2", [1], "toy", 1900, 1.0),
            _yearly_rows("S5", [2], "toy", 1900, 9.0),
        ],
        ignore_index=True,
    )
    pooled = pool_yearly(yearly, scenarios=("S2",))
    assert pooled["rmse"].to_numpy() == pytest.approx([1.0])


def test_a_year_a_method_never_reached_gets_no_row_rather_than_a_zero():
    """Absence has to stay absence: a zero would read as a perfect reconstruction."""
    yearly = pd.concat(
        [
            _yearly_rows("S2", [1], "reaches", 1700, 1.0),
            _yearly_rows("S2", [1], "reaches", 1900, 1.0),
            _yearly_rows("S2", [1], "stops-late", 1900, 1.0),
        ],
        ignore_index=True,
    )
    pooled = pool_yearly(yearly, scenarios=("S2",))
    late = pooled[pooled["method"] == "stops-late"]
    assert list(late["year"]) == [1900]
    assert 1700 not in set(late["year"])


def test_era_errors_reports_reach_and_keeps_every_scenario_beside_the_pooled_row():
    yearly = pd.concat(
        [
            _yearly_rows("S2", [1, 2], "toy", 1900, 1.0),
            # Only one of S3's two worlds reaches the era at all.
            _yearly_rows("S3", [3], "toy", 1900, 1.0),
            _yearly_rows("S3", [3, 4], "toy", 1950, 1.0),
        ],
        ignore_index=True,
    )
    by_era = era_errors(yearly, scenarios=("S2", "S3"))
    s3 = by_era[(by_era["scenario"] == "S3") & (by_era["era"] == "pre-anchor")].iloc[0]
    assert s3["reached"] == pytest.approx(0.5)
    assert set(by_era["scenario"]) == {"S2", "S3", "pooled"}
    pooled = by_era[(by_era["scenario"] == "pooled") & (by_era["era"] == "pre-anchor")].iloc[0]
    assert pooled["rmse"] == pytest.approx(1.0)
    assert pooled["coverage_50"] == pytest.approx(1.0)


# --- A21: break detection, and the two different reasons it can be NaN -------


def test_break_skill_is_nan_for_a_method_that_detects_nothing():
    """Seven of the thirteen methods never emit a detection, and NaN says so.

    Zero would be a skill score -- a claim that the method tried and failed. NaN
    is the claim that it did not try, which is the true one.
    """
    from gn_next_gen.benchmark.scoring import break_detection_skill

    truth = pd.DataFrame({"station": [1, 2], "date_ord": [700000, 700500]})
    skill = break_detection_skill(None, truth)
    assert set(skill) == {
        "break_pod",
        "break_far",
        "break_heidke",
        "break_pod_large",
        "break_n_truth",
        "break_n_detected",
    }
    assert all(np.isnan(value) for value in skill.values())


def test_break_skill_is_nan_when_the_world_carries_no_break_truth():
    """A world generated before sealed/observer_breaks.parquet existed.

    Scoring a detection against a missing truth would invent a false alarm for
    every detection, so the honest answer is NaN.

    **Corrected 2026-12-05:** this docstring used to say the 51 scored worlds
    were all of that vintage and that this was the path every cell took. They
    are not — all 51 carry break truth, regenerated 2026-11-26. The NaN came
    from the other argument: the detections never reached the scorer.
    """
    from gn_next_gen.benchmark.scoring import break_detection_skill

    detections = pd.DataFrame({"station": [1], "date_ord": [700000]})
    for truth in (None, pd.DataFrame(columns=["station", "date_ord"])):
        skill = break_detection_skill(detections, truth)
        assert all(np.isnan(value) for value in skill.values())


def test_break_skill_scores_a_hit_within_tolerance():
    from gn_next_gen.benchmark.scoring import break_detection_skill

    truth = pd.DataFrame({"station": [1, 2], "date_ord": [700000, 700500]})
    detections = pd.DataFrame({"station": [1], "date_ord": [700000 + 100]})
    skill = break_detection_skill(detections, truth, tolerance_days=365)
    assert skill["break_pod"] == pytest.approx(0.5)
    assert skill["break_far"] == pytest.approx(0.0)

    missed = break_detection_skill(
        pd.DataFrame({"station": [1], "date_ord": [700000 + 900]}), truth, tolerance_days=365
    )
    assert missed["break_pod"] == pytest.approx(0.0)
    assert missed["break_far"] == pytest.approx(1.0)


def test_every_score_row_carries_the_break_columns():
    """A21 is unreadable if the column is simply absent from scores.csv.

    The gap §9 recorded was exactly this: the function existed, nothing called
    it, and no column said so. A NaN column is a reported absence; a missing
    column is an invisible one.
    """
    import inspect

    from gn_next_gen.benchmark import scoring

    source = inspect.getsource(scoring.score)
    assert "break_detection_skill" in source, "score() must call it, not merely define it"
    assert "truth_breaks" in inspect.signature(scoring.score).parameters


# --- the pooling convention -----------------------------------------------


def _score_rows(scenario: str, seeds, method: str, crmse: float, bias: float = 0.0, **extra):
    """Minimal ``scores.csv`` rows: one per (scenario, seed, method)."""
    return pd.DataFrame(
        {
            "scenario": scenario,
            "seed": list(seeds),
            "method": method,
            "crmse_yearly": crmse,
            "bias_yearly": bias,
            **extra,
        }
    )


def test_the_pool_is_s2_s3_s4_and_the_diagnostics_are_not_in_it():
    """Decision 1 and 2 of the pooling plan, as an assertion rather than a comment."""
    assert POOLED_SCENARIOS == ("S2", "S3", "S4")
    assert not set(DIAGNOSTIC_SCENARIOS) & set(POOLED_SCENARIOS)
    assert POOL_KINDS["S1"] == POOL_KINDS["S5"] == "diagnostic"
    assert POOL_KINDS["S2"] == POOL_KINDS["S3"] == "realistic"
    assert POOL_KINDS["S4"] == "stress"


def test_the_paired_arm_is_reported_and_must_never_be_pooled():
    """``REALISM_PAIR`` used to be a subset of the pool, and S3p breaks that.

    Deliberately, and the reason is not bookkeeping: S3p's truth *is* S2's truth
    with a window thinned, so a pool containing both would count the same draw
    twice -- every world's post-1715 Sun would enter the pooled mean two times
    over, at half weight each, and the pooled number would silently become a
    weighted average of ten worlds pretending to be twenty.

    So the pair is the contrast and the pool is the skill measurement, and the two
    no longer share membership. S3 is what keeps the pool honest: independently
    seeded, in the pool, unchanged.
    """
    assert REALISM_PAIR == ("S2", "S3p")
    assert "S3p" not in POOLED_SCENARIOS
    assert "S3" in POOLED_SCENARIOS
    # Both are grand-minimum worlds and both read as realistic; only one is the
    # controlled contrast.
    assert POOL_KINDS["S3p"] == POOL_KINDS["S3"] == "realistic"


def test_score_pools_puts_the_pool_first_and_gives_every_scenario_its_own():
    pools = score_pools(["S5", "S2", "S1", "S3", "S4"])
    assert list(pools)[0] == POOLED_LABEL
    assert pools[POOLED_LABEL] == ("S2", "S3", "S4")
    assert pools["S1"] == ("S1",)
    assert set(pools) == {POOLED_LABEL, "S1", "S2", "S3", "S4", "S5"}


def test_score_pools_shrinks_the_pool_to_what_actually_ran():
    """A ``--quick`` grid of two scenarios must not pool a third that is absent."""
    pools = score_pools(["S2", "S1"])
    assert pools[POOLED_LABEL] == ("S2",)
    assert "S3" not in pools


def test_score_pools_drops_the_pooled_label_when_no_pooled_scenario_ran():
    pools = score_pools(["S1", "S5"])
    assert POOLED_LABEL not in pools
    assert set(pools) == {"S1", "S5"}


def test_the_headline_weights_scenarios_equally_not_worlds():
    """The defect this change exists to fix, in its smallest form.

    Twenty easy worlds in one scenario and one hard world in another: the row mean
    is 0.095, the scenario-balanced value is 1.0.
    """
    scores = pd.concat(
        [
            _score_rows("S2", range(20), "toy", 0.0),
            _score_rows("S3", [100], "toy", 2.0),
        ],
        ignore_index=True,
    )
    table = headline_scores(scores, scenarios=("S2", "S3"), metrics=("crmse_yearly",))
    pooled = table[table["pool"] == POOLED_LABEL].iloc[0]
    assert pooled["value"] == pytest.approx(1.0)
    assert pooled["value"] != pytest.approx(scores["crmse_yearly"].mean())
    assert pooled["n_worlds"] == 21
    assert pooled["n_scenarios"] == 2


def test_the_headline_keeps_the_diagnostics_as_their_own_pools():
    scores = pd.concat(
        [
            _score_rows("S2", [1], "toy", 0.4),
            _score_rows("S3", [2], "toy", 0.6),
            _score_rows("S4", [3], "toy", 0.8),
            _score_rows("S1", [4], "toy", 0.1),
            _score_rows("S5", [5], "toy", 0.0),
        ],
        ignore_index=True,
    )
    table = headline_scores(scores, metrics=("crmse_yearly",))
    value = table.set_index("pool")["value"]
    assert value[POOLED_LABEL] == pytest.approx(0.6)
    assert value["S1"] == pytest.approx(0.1)
    assert value["S5"] == pytest.approx(0.0)
    kinds = table.set_index("pool")["pool_kind"].to_dict()
    assert kinds["S2"] == kinds["S3"] == "realistic"
    assert kinds["S1"] == "diagnostic"


def test_the_realism_pair_is_reported_on_its_own_and_can_differ_from_the_pool():
    """S2 and S3 are two counterfactuals, so the pooled number can hide a gap."""
    scores = pd.concat(
        [
            _score_rows("S2", [1], "toy", 0.2),
            _score_rows("S3", [2], "toy", 1.0),
            _score_rows("S4", [3], "toy", 0.6),
        ],
        ignore_index=True,
    )
    table = headline_scores(scores, metrics=("crmse_yearly",)).set_index("pool")["value"]
    assert table[POOLED_LABEL] == pytest.approx(0.6)
    assert table["S2"] == pytest.approx(0.2)
    assert table["S3"] == pytest.approx(1.0)


def test_the_headline_counts_the_worlds_each_metric_actually_has():
    """``maunder_error`` is absent from S1 and from any world a method cannot reach.

    A wide table would give every metric the same apparent denominator; this is
    the regression that keeps ``n_worlds`` honest per metric.
    """
    scores = pd.concat(
        [
            _score_rows("S2", [1, 2], "toy", 0.4, maunder_error=np.nan),
            _score_rows("S3", [3], "toy", 0.4, maunder_error=0.5),
            _score_rows("S4", [4], "toy", 0.4, maunder_error=1.5),
        ],
        ignore_index=True,
    )
    table = headline_scores(scores, metrics=("crmse_yearly", "maunder_error"))
    pooled = table[table["pool"] == POOLED_LABEL].set_index("metric")
    assert pooled.at["crmse_yearly", "n_worlds"] == 4
    assert pooled.at["maunder_error", "n_worlds"] == 2
    assert pooled.at["maunder_error", "n_scenarios"] == 2
    # The two scenarios that scored it are weighted equally with each other, and
    # the scenario that did not score it is not silently counted as a zero.
    assert pooled.at["maunder_error", "value"] == pytest.approx(1.0)


def test_a_metric_no_pool_scored_keeps_its_row_with_a_nan():
    scores = _score_rows("S2", [1], "toy", 0.4, acuity_rmse=np.nan)
    table = headline_scores(scores, metrics=("acuity_rmse",))
    row = table[table["pool"] == POOLED_LABEL].iloc[0]
    assert np.isnan(row["value"])
    assert row["n_worlds"] == 0


def test_the_headline_ignores_the_structural_ensemble_rows():
    """S6 perturbs a method's free choices, not the world: it is not a pool."""
    scores = pd.concat(
        [
            _score_rows("S2", [1], "toy", 0.4, perturbation=""),
            _score_rows("S2", [1], "toy", 9.0, perturbation="day_tolerance=5"),
        ],
        ignore_index=True,
    )
    table = headline_scores(scores, metrics=("crmse_yearly",))
    assert table[table["pool"] == POOLED_LABEL]["value"].iloc[0] == pytest.approx(0.4)


def test_a_rescore_arm_pools_and_is_not_mistaken_for_a_perturbation():
    """The defect: every tagged arm's headline table came out empty.

    A structural-ensemble row perturbs a method's own free choice and must not
    pool.  A **re-score arm** is the opposite thing -- the whole grid refitted
    under a different code state -- and pools exactly like the released grid.
    ``score_benchmark.py --tag`` wrote the arm tag into ``perturbation`` until
    2026-12-14, so ``headline_scores`` dropped all of it and the emptiness was
    the only symptom.  Here the arm must survive and the perturbation must not.
    """
    scores = pd.concat(
        [
            _score_rows("S2", [1], "toy", 0.4, perturbation="", arm="corr-both"),
            _score_rows("S2", [2], "toy", 0.6, perturbation="", arm="corr-both"),
            _score_rows("S2", [3], "toy", 9.0, perturbation="day_tolerance=5", arm=""),
        ],
        ignore_index=True,
    )
    table = headline_scores(scores, metrics=("crmse_yearly",))
    pooled = table[table["pool"] == POOLED_LABEL].iloc[0]
    assert pooled["value"] == pytest.approx(0.5)
    assert pooled["n_worlds"] == 2


def test_an_arm_column_alone_never_empties_the_pool():
    """The shape the bug produced, asserted as the thing that must not happen."""
    scores = _score_rows("S2", [1, 2], "toy", 0.4, arm="covdrift")
    table = headline_scores(scores, metrics=("crmse_yearly",))
    assert not table.empty
    assert table[table["pool"] == POOLED_LABEL]["n_worlds"].iloc[0] == 2


def test_the_heidke_score_can_reach_one_now_that_it_has_a_sample_space():
    """The defect this closes: a *perfect* detector used to score NaN.

    Correct rejections were hardcoded to zero, which makes
    ``HSS = -2 b c / [(a+b) b + (a+c) c]`` -- never positive, and NaN when
    ``b = c = 0`` empties the denominator. Measured on three breaks before the
    fix: a detector that found all three and raised no false alarm scored **NaN**,
    and one that found a third with one false alarm scored **-0.5**. Criterion A21
    asks for a finite number, so the only way to satisfy it was to be wrong.

    ``n_opportunities`` -- the observer-years the detector examined -- is what
    defines ``d``, and the method now reports it beside its detections.
    """
    from gn_next_gen.benchmark.scoring import break_detection_skill

    truth = pd.DataFrame(
        {"station": [1, 2, 3], "date_ord": [700000, 701000, 702000], "jump": [0.4, 0.4, 0.4]}
    )
    perfect = pd.DataFrame({"station": [1, 2, 3], "date_ord": [700000, 701000, 702000]})

    scored = break_detection_skill(perfect, truth, n_opportunities=500)
    assert scored["break_heidke"] == pytest.approx(1.0)

    partial = break_detection_skill(
        pd.DataFrame({"station": [1, 9], "date_ord": [700000, 750000]}),
        truth,
        n_opportunities=500,
    )
    assert 0.0 < partial["break_heidke"] < 1.0

    # Without a sample space the skill score is not computable, and NaN says so
    # rather than a number that looks like a measurement.
    assert np.isnan(break_detection_skill(perfect, truth)["break_heidke"])


def test_pod_is_reported_twice_because_some_breaks_are_undetectable():
    """Jumps are drawn ``N(0, 0.35)`` in log, so some are arbitrarily small.

    Pooling a 0.01 break with a 0.5 break bounds POD below for a reason that
    belongs to the generator and not to the method. Both numbers are reported with
    the counts behind them, so neither can be quoted alone.
    """
    from gn_next_gen.benchmark.scoring import DETECTABLE_JUMP, break_detection_skill

    truth = pd.DataFrame(
        {
            "station": [1, 2],
            "date_ord": [700000, 701000],
            "jump": [0.5, 0.5 * DETECTABLE_JUMP],
        }
    )
    found_the_big_one = pd.DataFrame({"station": [1], "date_ord": [700000]})
    skill = break_detection_skill(found_the_big_one, truth, n_opportunities=100)
    assert skill["break_pod"] == pytest.approx(0.5)
    assert skill["break_pod_large"] == pytest.approx(1.0)
    assert skill["break_n_truth"] == 2
    assert skill["break_n_detected"] == 1


# --- the connectivity periods: the card's second cut -------------------------


def _periods(scenario, seed, years, state):
    return pd.DataFrame({"scenario": scenario, "seed": seed, "year": list(years), "state": state})


def test_period_errors_scores_each_period_on_its_own_years():
    """The whole point: one regime's error must not be averaged into the other's."""
    from gn_next_gen.benchmark.scoring import period_errors

    yearly = pd.concat(
        [
            _yearly_rows("S2", [1], "toy", 1700, 3.0),
            _yearly_rows("S2", [1], "toy", 1701, -3.0),
            _yearly_rows("S2", [1], "toy", 1900, 0.5),
            _yearly_rows("S2", [1], "toy", 1901, -0.5),
        ],
        ignore_index=True,
    )
    periods = pd.concat(
        [
            _periods("S2", 1, [1700, 1701], "disconnected-early"),
            _periods("S2", 1, [1900, 1901], "connected"),
        ],
        ignore_index=True,
    )
    out = period_errors(yearly, periods).set_index("period")
    assert out.loc["disconnected-early", "crmse_yearly"] == pytest.approx(3.0)
    assert out.loc["connected", "crmse_yearly"] == pytest.approx(0.5)
    # Pooling the four would have given 2.1 -- a number true of neither regime.
    assert out.loc["connected", "bias_yearly"] == pytest.approx(0.0)


def test_period_error_is_centred_not_the_era_tables_rmse():
    """`era_errors` reports an un-centred RMSE; the card's point error is centred.

    A method with a pure 4-group offset and no scatter has cRMSE 0 and RMSE 4.
    Borrowing the era column would quietly redefine the criterion.
    """
    from gn_next_gen.benchmark.scoring import period_errors

    yearly = pd.concat(
        [
            _yearly_rows("S2", [1], "offset", 1900, 4.0),
            _yearly_rows("S2", [1], "offset", 1901, 4.0),
        ],
        ignore_index=True,
    )
    periods = _periods("S2", 1, [1900, 1901], "connected")
    row = period_errors(yearly, periods).iloc[0]
    assert row["crmse_yearly"] == pytest.approx(0.0)
    assert row["bias_yearly"] == pytest.approx(4.0)


def test_reach_is_measured_against_the_periods_observed_years():
    """Not against the years the method has rows for, which would always be 1."""
    from gn_next_gen.benchmark.scoring import period_errors

    yearly = _yearly_rows("S2", [1], "half", 1900, 0.0)
    periods = _periods("S2", 1, [1900, 1901, 1902, 1903], "connected")
    row = period_errors(yearly, periods).iloc[0]
    assert row["n_years"] == 1
    assert row["n_years_observed"] == 4
    assert row["reach"] == pytest.approx(0.25)


def test_a_year_outside_the_connectivity_table_is_flagged_not_dropped():
    """World year axes differ; a silent drop would shrink a denominator unseen."""
    from gn_next_gen.benchmark.scoring import UNMATCHED_PERIOD, period_errors

    yearly = pd.concat(
        [
            _yearly_rows("S2", [1], "toy", 1900, 0.0),
            _yearly_rows("S2", [1], "toy", 2030, 0.0),
        ],
        ignore_index=True,
    )
    periods = _periods("S2", 1, [1900], "connected")
    out = period_errors(yearly, periods).set_index("period")
    assert UNMATCHED_PERIOD in out.index
    assert out.loc[UNMATCHED_PERIOD, "n_years"] == 1


def test_one_all_years_period_reproduces_the_pooled_cell_exactly():
    """The identity gate: the period scorer must not disagree with `score`.

    Run on the committed tables this reproduces all 663 cells of `scores.csv` to
    the bit on all seven metrics; here it is checked against `uncertainty_scores`
    and `scale_errors` on a synthetic cell so the suite stays fast.
    """
    from gn_next_gen.benchmark.scoring import period_errors

    rng = np.random.default_rng(11)
    years = np.arange(1900, 1940)
    truth = 5.0 + rng.normal(0.0, 1.0, len(years))
    estimate = truth + rng.normal(0.3, 0.7, len(years))
    sd = np.full(len(years), 0.7)
    yearly = pd.DataFrame(
        {
            "scenario": "S2",
            "seed": 1,
            "method": "toy",
            "year": years,
            "era": era_of(years),
            "n_days": 300,
            "truth": truth,
            "estimate": estimate,
            "sd": sd,
            "error": estimate - truth,
        }
    )
    for level in (50, 68, 90, 95):
        half = norm.ppf(0.5 + level / 200) * sd
        yearly[f"within_{level}"] = (np.abs(estimate - truth) <= half).astype(float)

    row = period_errors(yearly, _periods("S2", 1, years, "all-years")).iloc[0]
    bias = float((estimate - truth).mean())
    assert row["bias_yearly"] == pytest.approx(bias)
    assert row["crmse_yearly"] == pytest.approx(
        float(np.sqrt((((estimate - truth) - bias) ** 2).mean()))
    )
    assert row["interval_width_90"] == pytest.approx(float(np.mean(2 * norm.ppf(0.95) * sd)))
    assert row["coverage_90"] == pytest.approx(float(yearly["within_90"].mean()))
    assert row["reach"] == pytest.approx(1.0)
