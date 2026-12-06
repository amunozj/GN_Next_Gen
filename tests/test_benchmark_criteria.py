"""The acceptance card, on synthetic tables whose right answer is known by construction.

The card's job is to say which of five things a cell is -- pass, fail, a tautology,
a question the method cannot be asked, or a question it was asked and did not
answer -- and the whole point of the all-method scorecard is that those last three
are not the same. These tests pin that apart, and pin the thirteen bars f51 quotes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gn_next_gen.benchmark.criteria import (
    CHAINED_REFERENCE,
    CRITERIA,
    CRITERIA_BY_KEY,
    DEFINES_BAR,
    FAIL,
    FLOOR_METHODS,
    NO_ESTIMATE,
    NOT_APPLICABLE,
    PASS,
    PLAN_KEYS,
    RAW_FLOOR,
    SCORED_METHODS,
    SPEC_KEYS,
    TRANSFERABLE,
    Criterion,
    ScoreTables,
    score_criteria,
    tally,
)

METHODS = ("HoSc98", "CEA17", "UEA21", "Pathfinding", "NetCal", "naive-median")
LEVELS = (50, 68, 90, 95)


def _tables(
    *,
    crmse: dict[str, float] | None = None,
    width: dict[str, float] | None = None,
    coverage: dict[str, float] | None = None,
    wins: dict[str, float] | None = None,
    maunder: dict[str, float] | None = None,
    thresholds: dict[str, bool] | None = None,
    intervals: dict[str, bool] | None = None,
    reach: dict[str, float] | None = None,
) -> ScoreTables:
    """Score tables with one knob per criterion, defaulting to a comfortable pass."""
    crmse = crmse or dict.fromkeys(METHODS, 0.2)
    width = width or dict.fromkeys(METHODS, 2.0)
    coverage = coverage or dict.fromkeys(METHODS, 0.0)
    wins = wins or dict.fromkeys(METHODS, 28.0)
    maunder = maunder or dict.fromkeys(METHODS, 1.0)
    thresholds = thresholds or dict.fromkeys(METHODS, True)
    intervals = intervals or dict.fromkeys(METHODS, True)
    reach = reach or dict.fromkeys(METHODS, 0.99)

    headline = []
    for method in METHODS:
        headline.append(("pooled", "scenario", method, "crmse_yearly", crmse[method]))
        headline.append(
            (
                "pooled",
                "scenario",
                method,
                "interval_width_90",
                width[method] if intervals[method] else np.nan,
            )
        )
        for level in LEVELS:
            headline.append(
                (
                    "pooled",
                    "scenario",
                    method,
                    f"coverage_{level}",
                    (level / 100 + coverage[method]) if intervals[method] else np.nan,
                )
            )
    headline_frame = pd.DataFrame(
        headline, columns=["pool", "pool_kind", "method", "metric", "value"]
    )

    floors = pd.DataFrame(
        [
            ("pooled", method, RAW_FLOOR, "crmse_yearly", wins[method])
            for method in METHODS
            if method not in FLOOR_METHODS
        ],
        columns=["pool", "method", "floor", "metric", "n_wins"],
    )

    rows = []
    for scenario in ("S2", "S3", "S4"):
        for seed in (1, 2):
            for method in METHODS:
                rows.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "method": method,
                        "crmse_yearly": crmse[method],
                        "interval_width_90": width[method] if intervals[method] else np.nan,
                        "maunder_truth": 1.0,
                        "maunder_estimate": maunder[method],
                        "perturbation": "",
                    }
                )
    scores = pd.DataFrame(rows)

    cases = pd.DataFrame(
        [
            {
                "method": method,
                "station": station,
                "era_mean_truth": float(station),
                "recovered_threshold_msh": (float(station) if thresholds[method] else np.nan),
            }
            for method in METHODS
            for station in range(1, 21)
        ]
    )

    reach_frame = pd.DataFrame(
        [
            {
                "scenario": "S2",
                "seed": 1,
                "method": method,
                "earliest": 1660,
                "share": reach[method],
            }
            for method in METHODS
        ]
    )
    return ScoreTables(
        headline=headline_frame,
        floors=floors,
        scores=scores,
        cases=cases,
        reach=reach_frame,
        runtime={"mode": 21.0, "correction": 412.0},
    )


def _cell(card: pd.DataFrame, method: str, key: str) -> pd.Series:
    row = card[(card["method"] == method) & (card["key"] == key)]
    assert len(row) == 1, f"expected one {method}/{key} cell, got {len(row)}"
    return row.iloc[0]


# --- the card itself --------------------------------------------------------


def test_the_thirteen_bars_are_f51s_own_numbers():
    """f51's literals, now in one place.  A bar that moves here moves two reports."""
    assert len(CRITERIA) == 13
    expected = {
        "point_error": 0.335,
        "floor_win": 25.0,
        "width_90": 2.49,
        "coverage_50": 0.10,
        "coverage_68": 0.10,
        "coverage_90": 0.10,
        "coverage_95": 0.10,
        "a14_reach": 0.95,
        "a15_maunder": 3.0,
        "a16_confound": 0.25,
        "a18_vs_chained": 20.0,
        "runtime_mode": 600.0,
        "runtime_bootstrap": 3600.0,
    }
    assert {c.key: c.bar for c in CRITERIA} == expected
    assert [c.key for c in CRITERIA] == list(expected)


def test_the_two_runtime_rows_are_the_only_ones_that_do_not_transfer():
    assert {c.key for c in CRITERIA} - {c.key for c in TRANSFERABLE} == {
        "runtime_mode",
        "runtime_bootstrap",
    }
    assert set(SPEC_KEYS) | set(PLAN_KEYS) == {c.key for c in TRANSFERABLE}
    assert not set(SPEC_KEYS) & set(PLAN_KEYS)


def test_the_ratio_runs_the_same_way_whichever_direction_the_criterion_does():
    lower = Criterion(key="x", label="x", bar=0.5, lower_better=True)
    higher = Criterion(key="y", label="y", bar=20.0, lower_better=False)
    # Twice as bad is a ratio of 2 either way.
    assert lower.ratio(1.0) == pytest.approx(2.0)
    assert higher.ratio(10.0) == pytest.approx(2.0)
    # Twice as good is a ratio of 0.5 either way.
    assert lower.ratio(0.25) == pytest.approx(0.5)
    assert higher.ratio(40.0) == pytest.approx(0.5)
    # Winning nothing on a more-is-better criterion is infinitely bad, not a pass.
    assert higher.ratio(0.0) == np.inf
    assert np.isnan(lower.ratio(np.nan))


def test_a_measured_value_on_the_bar_passes_and_one_above_it_fails():
    card = score_criteria(
        METHODS,
        tables=_tables(crmse={**dict.fromkeys(METHODS, 0.2), "CEA17": 0.335, "UEA21": 0.336}),
    )
    assert _cell(card, "CEA17", "point_error")["status"] == PASS
    assert _cell(card, "UEA21", "point_error")["status"] == FAIL
    assert _cell(card, "UEA21", "point_error")["ratio"] > 1.0


def test_coverage_is_scored_as_the_distance_from_nominal_not_the_coverage():
    """Over-covering by 0.2 is as bad as under-covering by 0.2."""
    card = score_criteria(
        METHODS,
        tables=_tables(coverage={**dict.fromkeys(METHODS, 0.0), "UEA21": 0.2, "CEA17": -0.2}),
    )
    for method in ("UEA21", "CEA17"):
        cell = _cell(card, method, "coverage_90")
        assert cell["measured"] == pytest.approx(0.2)
        assert cell["status"] == FAIL


# --- the three statuses that are not pass or fail ---------------------------


def test_a_method_that_defines_a_bar_is_marked_not_passed():
    """HoSc98 scores 1.000 on its own point-error bar.  That is not a win."""
    card = score_criteria(METHODS, tables=_tables(crmse=dict.fromkeys(METHODS, 0.335)))
    hosc = _cell(card, "HoSc98", "point_error")
    assert hosc["status"] == DEFINES_BAR
    assert hosc["ratio"] == pytest.approx(1.0)
    assert hosc["passed"] is None
    # Every other method on the same criterion is scored normally.
    assert _cell(card, "UEA21", "point_error")["status"] == PASS
    # And HoSc98 defines only that one bar.
    assert _cell(card, "HoSc98", "width_90")["status"] in (PASS, FAIL)


def test_cea17_defines_the_width_bar_and_nothing_else():
    card = score_criteria(METHODS, tables=_tables())
    assert _cell(card, "CEA17", "width_90")["status"] == DEFINES_BAR
    assert _cell(card, "CEA17", "point_error")["status"] in (PASS, FAIL)
    assert CRITERIA_BY_KEY["width_90"].defined_by == "CEA17"
    assert CRITERIA_BY_KEY["point_error"].defined_by == "HoSc98"


def test_the_chained_reference_cannot_be_asked_to_beat_itself():
    card = score_criteria(METHODS, tables=_tables())
    cell = _cell(card, CHAINED_REFERENCE, "a18_vs_chained")
    assert cell["status"] == NOT_APPLICABLE
    assert "itself" in cell["note"]
    assert np.isnan(cell["ratio"])


def test_a_floor_is_not_ranked_against_the_floors():
    card = score_criteria(METHODS, tables=_tables())
    cell = _cell(card, RAW_FLOOR, "floor_win")
    assert cell["status"] == NOT_APPLICABLE
    assert "itself" in cell["note"]


def test_a_method_with_no_interval_is_not_asked_about_coverage_or_width():
    """The naive floors return a point estimate; coverage is not a question they fail."""
    card = score_criteria(
        METHODS, tables=_tables(intervals={**dict.fromkeys(METHODS, True), RAW_FLOOR: False})
    )
    for key in ("width_90", "coverage_50", "coverage_90"):
        cell = _cell(card, RAW_FLOOR, key)
        assert cell["status"] == NOT_APPLICABLE
        assert "no interval" in cell["note"]
    # A method that does return intervals is still scored.
    assert _cell(card, "NetCal", "coverage_90")["status"] in (PASS, FAIL)


def test_a_method_that_recovers_no_threshold_is_not_asked_about_the_confound():
    """A16 correlates a recovered threshold; a scale factor is not one."""
    card = score_criteria(
        METHODS, tables=_tables(thresholds={**dict.fromkeys(METHODS, True), "HoSc98": False})
    )
    cell = _cell(card, "HoSc98", "a16_confound")
    assert cell["status"] == NOT_APPLICABLE
    assert "scale factor" in cell["note"]
    assert _cell(card, "UEA21", "a16_confound")["status"] in (PASS, FAIL)


def test_a_method_that_never_reaches_the_window_has_no_estimate_not_a_failure():
    """The five chained methods produce nothing inside 1645-1715.  That is a result."""
    card = score_criteria(
        METHODS, tables=_tables(maunder={**dict.fromkeys(METHODS, 1.0), "HoSc98": np.nan})
    )
    cell = _cell(card, "HoSc98", "a15_maunder")
    assert cell["status"] == NO_ESTIMATE
    assert np.isnan(cell["measured"])
    assert cell["status"] != NOT_APPLICABLE


def test_only_netcal_is_timed():
    card = score_criteria(METHODS, tables=_tables())
    assert _cell(card, "NetCal", "runtime_mode")["status"] == PASS
    for method in METHODS:
        if method == "NetCal":
            continue
        cell = _cell(card, method, "runtime_mode")
        assert cell["status"] == NOT_APPLICABLE
        assert "timing" in cell["note"]


# --- shape, and the tally ---------------------------------------------------


def test_the_card_has_one_row_per_method_and_criterion():
    card = score_criteria(METHODS, tables=_tables())
    assert len(card) == len(METHODS) * len(CRITERIA)
    assert set(card["method"]) == set(METHODS)
    expected = {
        "method",
        "key",
        "label",
        "panel_label",
        "measured",
        "bar",
        "lower_better",
        "unit",
        "ratio",
        "passed",
        "status",
        "note",
    }
    assert expected <= set(card.columns)


def test_no_ratio_cell_is_ever_counted_as_a_pass():
    card = score_criteria(METHODS, tables=_tables())
    blank = card[card["status"].isin([DEFINES_BAR, NO_ESTIMATE, NOT_APPLICABLE])]
    assert blank["passed"].isna().all()
    scored = card[card["status"].isin([PASS, FAIL])]
    assert scored["ratio"].notna().all()
    assert (scored["passed"] == (scored["ratio"] <= 1.0)).all()


def test_the_tally_counts_only_the_cells_that_were_posed():
    card = score_criteria(METHODS, tables=_tables())
    counted = tally(card)
    assert (counted["posed"] == counted[PASS] + counted[FAIL]).all()
    assert (counted["pass_share"] <= 1.0).all()
    # Pathfinding is not asked A18, so it is posed one fewer cell than NetCal.
    assert counted.loc[CHAINED_REFERENCE, NOT_APPLICABLE] >= 1


def test_netcal_h_is_not_on_the_card():
    """It was fitted in a separate job and is not in headline.csv."""
    assert "NetCal-H" not in SCORED_METHODS
    assert len(SCORED_METHODS) == 13
