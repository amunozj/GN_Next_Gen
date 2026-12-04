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

from gn_next_gen.graph.drift_variogram import (
    control_for_activity,
    simulate_pairs,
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
