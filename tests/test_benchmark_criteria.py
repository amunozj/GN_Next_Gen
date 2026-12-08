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


def test_the_tagged_arms_are_not_on_the_card():
    """Each was fitted in its own tagged job and is not in headline.csv."""
    assert "NetCal-H" not in SCORED_METHODS
    assert "NetCal-D" not in SCORED_METHODS
    assert len(SCORED_METHODS) == 13


# --- the period card: frontier bars, and who is allowed to set one ----------


PERIODS = ("connected", "disconnected-early")


def _period_tables(crmse, width, reach, coverage90=None, cases=None):
    """A `PeriodTables` built from plain dicts keyed ``(period, method)``.

    Only the columns the frontier logic reads are filled, which is the point:
    a test that had to build a world would be testing the world.
    """
    from gn_next_gen.benchmark.criteria import PeriodTables

    coverage90 = coverage90 or {}
    rows, cells = [], []
    methods = sorted({m for _, m in crmse})
    for period in PERIODS:
        for method in methods:
            values = {
                "crmse_yearly": crmse.get((period, method), np.nan),
                "interval_width_90": width.get((period, method), np.nan),
                "reach": reach.get((period, method), np.nan),
                "coverage_90": coverage90.get((period, method), 0.90),
                "coverage_50": 0.50,
                "coverage_68": 0.68,
                "coverage_95": 0.95,
                "bias_yearly": 0.0,
            }
            for metric, value in values.items():
                rows.append(
                    {
                        "period": period,
                        "pool": "pooled",
                        "method": method,
                        "metric": metric,
                        "value": value,
                    }
                )
            cells.append(
                {
                    "scenario": "S2",
                    "seed": 1,
                    "method": method,
                    "period": period,
                    "crmse_yearly": values["crmse_yearly"],
                    "interval_width_90": values["interval_width_90"],
                    "reach": values["reach"],
                }
            )
    empty_cases = pd.DataFrame(
        columns=[
            "scenario",
            "seed",
            "method",
            "station",
            "period",
            "recovered_threshold_msh",
            "era_mean_truth",
        ]
    )
    return PeriodTables(
        cells=pd.DataFrame(cells),
        pooled=pd.DataFrame(rows),
        periods=pd.DataFrame(columns=["scenario", "seed", "year", "state"]),
        stations=pd.DataFrame(columns=["scenario", "seed", "station", "period"]),
        scores=pd.DataFrame(
            columns=["scenario", "seed", "method", "maunder_estimate", "maunder_truth"]
        ),
        cases=empty_cases if cases is None else cases,
    )


def _point_error_cells(tables, methods):
    from gn_next_gen.benchmark.criteria import CRITERIA_BY_KEY, score_card_by_period

    return score_card_by_period(
        methods,
        criteria=(CRITERIA_BY_KEY["point_error"],),
        periods=PERIODS,
        tables=tables,
    )


def test_the_frontier_bar_is_the_best_eligible_published_score():
    tables = _period_tables(
        crmse={
            ("connected", "HoSc98"): 0.4,
            ("connected", "CEA17"): 0.9,
            ("connected", "NetCal"): 0.5,
            ("disconnected-early", "HoSc98"): np.nan,
            ("disconnected-early", "CEA17"): 1.5,
            ("disconnected-early", "NetCal"): 0.6,
        },
        width={},
        reach={(p, m): 1.0 for p in PERIODS for m in ("HoSc98", "CEA17", "NetCal")},
    )
    card = _point_error_cells(tables, ["HoSc98", "CEA17", "NetCal"]).set_index(["period", "method"])
    # Connected: HoSc98 is best and so defines the bar; NetCal misses it.
    assert card.loc[("connected", "HoSc98"), "status"] == DEFINES_BAR
    assert card.loc[("connected", "HoSc98"), "bar"] == pytest.approx(0.4)
    assert card.loc[("connected", "NetCal"), "status"] == FAIL
    # Disconnected: HoSc98 is gone, so CEA17's 1.5 is the whole field -- and
    # NetCal clears a bar it would have missed by 50% on the connected side.
    assert card.loc[("disconnected-early", "NetCal"), "bar"] == pytest.approx(1.5)
    assert card.loc[("disconnected-early", "NetCal"), "status"] == PASS
    assert card.loc[("disconnected-early", "NetCal"), "bar_source"] == "CEA17"


def test_a_thin_method_is_scored_shown_and_never_the_bar():
    """Reaching 20% of a period and scoring well is a claim about those 20%."""
    from gn_next_gen.benchmark.criteria import THIN

    tables = _period_tables(
        crmse={
            ("connected", "HoSc98"): 0.1,
            ("connected", "CEA17"): 0.9,
            ("disconnected-early", "HoSc98"): 0.1,
            ("disconnected-early", "CEA17"): 0.9,
        },
        width={},
        reach={
            ("connected", "HoSc98"): 1.0,
            ("connected", "CEA17"): 1.0,
            # HoSc98 reaches a fifth of the disconnected period.
            ("disconnected-early", "HoSc98"): 0.2,
            ("disconnected-early", "CEA17"): 1.0,
        },
    )
    card = _point_error_cells(tables, ["HoSc98", "CEA17"]).set_index(["period", "method"])
    assert card.loc[("disconnected-early", "HoSc98"), "status"] == THIN
    assert np.isfinite(card.loc[("disconnected-early", "HoSc98"), "measured"])
    assert card.loc[("disconnected-early", "HoSc98"), "bar_source"] == "CEA17"
    assert not card.loc[("disconnected-early", "HoSc98"), "eligible"]
    # Its own score never became anyone's bar, though it is the best number shown.
    assert card.loc[("disconnected-early", "CEA17"), "status"] == DEFINES_BAR


def test_no_bar_when_no_published_method_reached_the_period():
    from gn_next_gen.benchmark.criteria import NO_BAR

    tables = _period_tables(
        crmse={
            ("connected", "HoSc98"): 0.4,
            ("connected", "NetCal"): 0.5,
            ("disconnected-early", "HoSc98"): np.nan,
            ("disconnected-early", "NetCal"): 0.5,
        },
        width={},
        reach={
            ("connected", "HoSc98"): 1.0,
            ("connected", "NetCal"): 1.0,
            ("disconnected-early", "HoSc98"): np.nan,
            ("disconnected-early", "NetCal"): 1.0,
        },
    )
    card = _point_error_cells(tables, ["HoSc98", "NetCal"]).set_index(["period", "method"])
    assert card.loc[("disconnected-early", "NetCal"), "status"] == NO_BAR
    assert not np.isfinite(card.loc[("disconnected-early", "NetCal"), "bar"])


def test_the_methods_under_judgement_never_set_their_own_bar():
    """NetCal setting NetCal's bar would make the card circular."""
    from gn_next_gen.benchmark.criteria import BAR_SETTERS

    assert "NetCal" not in BAR_SETTERS
    assert "NetCal-M" not in BAR_SETTERS
    assert not (set(BAR_SETTERS) & FLOOR_METHODS)

    tables = _period_tables(
        crmse={
            ("connected", "NetCal"): 0.1,
            ("connected", "CEA17"): 0.9,
            ("disconnected-early", "NetCal"): 0.1,
            ("disconnected-early", "CEA17"): 0.9,
        },
        width={},
        reach={(p, m): 1.0 for p in PERIODS for m in ("NetCal", "CEA17")},
    )
    card = _point_error_cells(tables, ["NetCal", "CEA17"]).set_index(["period", "method"])
    assert card.loc[("connected", "NetCal"), "bar_source"] == "CEA17"
    assert card.loc[("connected", "NetCal"), "status"] == PASS


def test_the_width_bar_refuses_an_overconfident_setter():
    """Narrowest-wins would hand the bar to the method that believes itself most.

    On the real tables it did: HoSc98's 0.61-group interval is the narrowest in
    the connected period and misses all four coverage bars.
    """
    from gn_next_gen.benchmark.criteria import CRITERIA_BY_KEY, score_card_by_period

    tables = _period_tables(
        crmse={(p, m): 0.5 for p in PERIODS for m in ("HoSc98", "CEA17", "NetCal")},
        width={
            ("connected", "HoSc98"): 0.6,
            ("connected", "CEA17"): 2.5,
            ("connected", "NetCal"): 3.5,
            ("disconnected-early", "HoSc98"): 0.6,
            ("disconnected-early", "CEA17"): 2.5,
            ("disconnected-early", "NetCal"): 3.5,
        },
        reach={(p, m): 1.0 for p in PERIODS for m in ("HoSc98", "CEA17", "NetCal")},
        # HoSc98's intervals are far too narrow to hold 90% of the truth.
        coverage90={(p, "HoSc98"): 0.55 for p in PERIODS},
    )
    card = score_card_by_period(
        ["HoSc98", "CEA17", "NetCal"],
        criteria=(CRITERIA_BY_KEY["width_90"],),
        periods=PERIODS,
        tables=tables,
    ).set_index(["period", "method"])
    assert card.loc[("connected", "NetCal"), "bar_source"] == "CEA17"
    assert card.loc[("connected", "NetCal"), "bar"] == pytest.approx(2.5)
    # HoSc98 still *passes* the width criterion -- a narrow interval is narrow.
    # What it may not do is make its overconfidence the standard everyone else
    # is measured against; the four coverage criteria are where it answers for it.
    assert card.loc[("connected", "HoSc98"), "status"] == PASS
    assert not card.loc[("connected", "HoSc98"), "eligible"] or (
        card.loc[("connected", "HoSc98"), "bar_source"] != "HoSc98"
    )


def test_the_absolute_bars_do_not_move_between_periods():
    """A miscalibrated interval is miscalibrated whoever else is worse."""
    from gn_next_gen.benchmark.criteria import ABSOLUTE, FRONTIER

    absolute = {c.key for c in TRANSFERABLE if c.bar_kind == ABSOLUTE}
    frontier = {c.key for c in TRANSFERABLE if c.bar_kind == FRONTIER}
    assert frontier == {"point_error", "width_90"}
    assert {"coverage_50", "coverage_68", "coverage_90", "coverage_95"} <= absolute
    assert {"a14_reach", "a15_maunder", "a16_confound", "a18_vs_chained"} <= absolute


def test_a15_is_posed_only_where_the_maunder_window_lies():
    """1645-1715 is before the wall in every world, so the connected cell is not a question."""
    assert CRITERIA_BY_KEY["a15_maunder"].period_scope == ("disconnected-early",)
    assert CRITERIA_BY_KEY["point_error"].period_scope is None
