"""The connected/disconnected partition, on cases whose answer is known by construction.

The partition decides which years each criterion is scored on, so an error here
moves every number on the period card. Three things are pinned: that a year with
no observer is never confused with a year that has observers and no path to the
anchor, that the early and late disconnected regions are told apart, and that the
cheap component route agrees with the Laplacian one it stands in for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gn_next_gen.benchmark.connectivity import (
    ABSENT,
    ARTIFACT_PERIODS,
    CONNECTED,
    DISCONNECTED,
    DISCONNECTED_EARLY,
    DISCONNECTED_LATE,
    GRAPH_DEFAULTS,
    SCORED_PERIODS,
    anchored_by_components,
    classify,
    first_connected_year,
    observed_days,
    split_disconnected,
    station_periods,
)
from gn_next_gen.graph.overlap import build_overlap_graph

ANCHOR = 9001


def _observations(careers: dict[int, tuple[int, int]], *, step: int = 1) -> pd.DataFrame:
    """Long-format observations: each station observes daily over its own span.

    Days are ordinals, so a station's span is given in days from an arbitrary
    origin. Counts cycle over four distinct values so that
    ``min_distinct_values`` is satisfied.
    """
    rows = []
    for station, (lo, hi) in careers.items():
        days = np.arange(lo, hi, step)
        rows.append(
            pd.DataFrame(
                {
                    "date_ord": days,
                    "station": station,
                    "groups": np.arange(len(days)) % 4 + 1,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# --- the three states -------------------------------------------------------


def test_a_year_with_no_observer_is_absent_not_disconnected():
    """The distinction the `anchored` column alone cannot make."""
    state = classify(np.array([0, 3, 3]), np.array([np.inf, np.inf, 0.5]))
    assert list(state) == [ABSENT, DISCONNECTED, CONNECTED]


def test_absence_is_decided_by_observer_days_not_by_careers():
    """A year inside a career that nobody observed is absent, not disconnected.

    On the 30 pooled worlds the two readings differ on 454 year-rows, and the
    career reading would put 448 unobservable years into reach's denominator.
    """
    state = classify(np.array([0, 0]), np.array([0.5, np.inf]))
    assert list(state) == [ABSENT, ABSENT]


def test_observed_days_counts_rows_per_calendar_year():
    """Raw rows, before the graph drops anyone: the denominator must not shrink."""
    jan_1900 = 693_596  # 1900-01-01
    observations = pd.DataFrame(
        {
            "date_ord": [jan_1900, jan_1900, jan_1900 + 1, jan_1900 + 400],
            "station": [1, 2, 1, 1],
            "groups": [1, 2, 3, 4],
        }
    )
    counts = observed_days(observations)
    assert counts.loc[1900] == 3
    assert counts.loc[1901] == 1


def test_a_finite_resistance_is_connected_however_large():
    """Connectivity is reachability, not a threshold on how well tied a year is."""
    state = classify(np.array([1, 1]), np.array([1e12, 1e-9]))
    assert list(state) == [CONNECTED, CONNECTED]


def test_absent_is_not_a_scored_period():
    assert ABSENT not in SCORED_PERIODS
    assert set(SCORED_PERIODS) == {CONNECTED, DISCONNECTED_EARLY, DISCONNECTED_LATE}


def test_the_late_region_is_flagged_as_an_artifact():
    """2011-2026 is severed by withholding KMAS, not by anything a method did."""
    assert DISCONNECTED_LATE in ARTIFACT_PERIODS
    assert DISCONNECTED_EARLY not in ARTIFACT_PERIODS
    assert CONNECTED not in ARTIFACT_PERIODS


# --- early against late -----------------------------------------------------


def test_disconnected_splits_at_the_worlds_own_connected_span():
    year = pd.Series([1700, 1750, 1800, 1850, 2015, 2020])
    state = pd.Series(
        [DISCONNECTED, DISCONNECTED, CONNECTED, CONNECTED, DISCONNECTED, DISCONNECTED]
    )
    out = split_disconnected(state, year)
    assert list(out) == [
        DISCONNECTED_EARLY,
        DISCONNECTED_EARLY,
        CONNECTED,
        CONNECTED,
        DISCONNECTED_LATE,
        DISCONNECTED_LATE,
    ]


def test_a_world_that_never_connects_is_all_early():
    """With no wall, there is no far side of it to be late on."""
    year = pd.Series([1700, 1800, 1900])
    state = pd.Series([DISCONNECTED] * 3)
    assert list(split_disconnected(state, year)) == [DISCONNECTED_EARLY] * 3


def test_a_gap_inside_the_connected_span_stays_early():
    """A brief severance between two connected runs is not the extension tail."""
    year = pd.Series([1700, 1750, 1760, 1800, 2020])
    state = pd.Series([CONNECTED, DISCONNECTED, DISCONNECTED, CONNECTED, DISCONNECTED])
    out = split_disconnected(state, year)
    assert list(out[1:3]) == [DISCONNECTED_EARLY, DISCONNECTED_EARLY]
    assert out.iloc[4] == DISCONNECTED_LATE


def test_absent_years_survive_the_split_unchanged():
    year = pd.Series([1600, 1700, 1800])
    state = pd.Series([ABSENT, DISCONNECTED, CONNECTED])
    assert list(split_disconnected(state, year)) == [ABSENT, DISCONNECTED_EARLY, CONNECTED]


# --- the two routes agree ---------------------------------------------------


def test_the_component_route_agrees_with_the_laplacian_one():
    """The fast boolean must match the one the production path derives.

    ``resistance_by_year`` solves a pseudo-inverse per year for the magnitude;
    ``anchored_by_components`` only asks whether the year shares a component
    with the anchor. They answer the same question and must never diverge.
    """
    from gn_next_gen.graph.diagnostics import resistance_by_year

    # Two chains: one reaching the anchor, one floating free beside it.
    careers = {
        ANCHOR: (0, 400),
        1: (200, 600),  # overlaps the anchor
        2: (500, 900),  # overlaps 1, so reaches the anchor through it
        7: (1200, 1600),  # overlaps nobody in the anchor's component
        8: (1400, 1800),
    }
    graph = build_overlap_graph(_observations(careers), **GRAPH_DEFAULTS)
    slow = resistance_by_year(graph, [ANCHOR])
    fast = anchored_by_components(graph, anchor=[ANCHOR], years=slow["year"].to_numpy())
    merged = slow.merge(fast, on="year", suffixes=("_slow", "_fast"))
    assert len(merged) == len(slow)
    assert (merged["anchored_slow"] == merged["anchored_fast"]).all()
    assert (merged["n_active_slow"] == merged["n_active_fast"]).all()
    # The test is only meaningful if both answers actually occur.
    assert merged["anchored_slow"].any() and not merged["anchored_slow"].all()


# --- the per-world summary --------------------------------------------------


def test_first_connected_year_reports_each_world_separately():
    periods = pd.DataFrame(
        {
            "scenario": ["S2"] * 4 + ["S3"] * 4,
            "seed": [1] * 4 + [2] * 4,
            "year": [1700, 1800, 1900, 2020] * 2,
            "n_active": [0, 2, 2, 1, 1, 2, 2, 1],
            "resistance": [np.inf, 0.1, 0.2, np.inf, np.inf, np.inf, 0.3, np.inf],
            "state": [
                ABSENT,
                CONNECTED,
                CONNECTED,
                DISCONNECTED_LATE,
                DISCONNECTED_EARLY,
                DISCONNECTED_EARLY,
                CONNECTED,
                DISCONNECTED_LATE,
            ],
        }
    )
    out = first_connected_year(periods).set_index("seed")
    assert out.loc[1, "first_connected"] == 1800
    assert out.loc[2, "first_connected"] == 1900
    assert out.loc[1, "n_absent"] == 1
    assert out.loc[2, "n_disconnected_early"] == 2
    assert (out["n_disconnected_late"] == 1).all()


def test_a_world_with_no_connected_year_reports_minus_one():
    periods = pd.DataFrame(
        {
            "scenario": ["S2", "S2"],
            "seed": [1, 1],
            "year": [1700, 1800],
            "n_active": [1, 1],
            "resistance": [np.inf, np.inf],
            "state": [DISCONNECTED_EARLY, DISCONNECTED_EARLY],
        }
    )
    out = first_connected_year(periods)
    assert out.loc[0, "first_connected"] == -1
    assert out.loc[0, "n_connected"] == 0


# --- observers, for A16 -----------------------------------------------------


def test_an_observer_is_placed_by_its_career_midpoint():
    careers = {ANCHOR: (0, 400), 1: (200, 600), 7: (1200, 1600)}
    graph = build_overlap_graph(_observations(careers), **GRAPH_DEFAULTS)
    years = np.arange(1500, 1520)
    periods = pd.DataFrame(
        {
            "year": years,
            "state": [CONNECTED] * 10 + [DISCONNECTED_EARLY] * 10,
        }
    )
    out = station_periods(graph, periods).set_index("station")
    assert set(out.columns) == {"first_year", "last_year", "midpoint_year", "period"}
    # Midpoints fall outside the supplied year table, so every station is ABSENT:
    # the function reports that rather than guessing a period.
    assert set(out["period"]) == {ABSENT}


def test_an_observer_whose_midpoint_lands_in_a_period_takes_it():
    careers = {ANCHOR: (0, 400), 1: (200, 600)}
    graph = build_overlap_graph(_observations(careers), **GRAPH_DEFAULTS)
    out = station_periods(graph, pd.DataFrame({"year": [], "state": []}))
    midpoints = out.set_index("station")["midpoint_year"]
    periods = pd.DataFrame(
        {
            "year": sorted(set(midpoints)),
            "state": [CONNECTED] * len(set(midpoints)),
        }
    )
    placed = station_periods(graph, periods).set_index("station")
    assert set(placed["period"]) == {CONNECTED}
    assert (placed["first_year"] <= placed["midpoint_year"]).all()
    assert (placed["midpoint_year"] <= placed["last_year"]).all()


@pytest.mark.parametrize("period", SCORED_PERIODS)
def test_every_scored_period_has_a_name_that_is_not_the_bare_prefix(period):
    """`disconnected` alone is the intermediate label, never a scored period."""
    assert period != DISCONNECTED


def test_both_world_tables_come_from_one_graph_build():
    """An observer placed by a second graph would be placed on a different wall."""
    from unittest.mock import patch

    import gn_next_gen.benchmark.connectivity as module

    careers = {ANCHOR: (0, 400), 1: (200, 600), 7: (1200, 1600)}
    observations = _observations(careers)
    with (
        patch.object(module, "read_observations", return_value=observations),
        patch.object(module, "build_overlap_graph", wraps=build_overlap_graph) as built,
    ):
        periods, stations = module.world_tables("S2", 1, anchor=(ANCHOR,))
    assert built.call_count == 1
    assert list(stations.columns[:2]) == ["scenario", "seed"]
    assert set(stations["station"]) == set(careers)
    assert "graph" not in periods.attrs
