"""Which years of a benchmark world are tied to the anchor, and which float free.

Every pooled number in the acceptance card averages over 1610-2026, and that mixes
two regimes the project treats as different problems: the years the overlap graph
carries the anchor's scale into, and the years it does not.  This module draws the
line, per world and per year, so the card can be read separately on each side.

**The line is measured from each world's own graph, never from the real record's.**
The real record's graph (``outputs/step3/graph/``) is a different population -- 509
stations against a world's ~420, both anchors present rather than one -- and
substituting it is the confusion the Step 3 verification records as finding T1.
``scripts/make_concurrent_vs_chained.py`` rebuilds per world for the same reason.

**The era labels are not this line.**  ``scoring.ERAS`` names two disconnection
eras, but they are the *real* record's zero-edge windows (1727-1745, 1777-1798)
padded out so the nine eras tile the record contiguously.  The graph's actual wall
is the earliest year with any path to an anchor -- 1774 on the real record, which
sits *inside* ``second-disconnection``.  An era split would call 1774-1798
disconnected when it is the reconnected tail.

**Three states, not two.**  ``resistance_by_year``'s ``anchored`` column is False
both for a year with no path to the anchor and for a year with no observer at all,
and those are not the same thing: a world whose earliest surviving station is 1660
has no observers before it.  :data:`ABSENT` separates them, and absent years are
excluded from scoring rather than counted as disconnected.

**Absent is measured on observer-days, not on careers.**  The two disagree on 454
of the 30 pooled worlds' 10 815 year-rows: 448 years sit inside some observer's
career with nobody actually observing, and 6 carry observations only from stations
the graph dropped for reporting too few distinct counts.  A year nobody observed
offers nothing to score and must not sit in reach's denominator, so the raw
observer-day count decides, and ``n_active`` is carried alongside as the career
view it is.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from gn_next_gen.benchmark.scenarios import REFERENCE_STATION
from gn_next_gen.benchmark.scoring import POOLED_SCENARIOS, UNIX_EPOCH_ORDINAL
from gn_next_gen.benchmark.store import read_observations
from gn_next_gen.graph.diagnostics import active_stations, resistance_by_year
from gn_next_gen.graph.overlap import (
    OverlapGraph,
    build_overlap_graph,
    components,
    decimal_year,
)
from gn_next_gen.paths import OUTPUTS

#: No observer is active at all: not a period, and never scored.
ABSENT = "absent"
#: The year is tied to the anchor through the overlap graph.
CONNECTED = "connected"
#: Observers exist with no path to the anchor, *before* the graph's wall: the
#: sparse early record, which holds the Maunder window and is what this project
#: exists to reconstruct.
DISCONNECTED_EARLY = "disconnected-early"
#: Observers exist with no path to the anchor, *after* the connected span ends.
#: In every benchmark world this is 2011-2026, and it is a **construction
#: artifact**: the v1.3 database stops at 2010, KMAS is withheld because it
#: serves as the reference areas (ADR-009), and the surviving SWPC extension
#: station therefore overlaps nothing at all.  On the real record the extension
#: *is* connected (resistance 5.10e-06 at 2026 against the RGO anchor, 1.81e-06
#: against Debrecen).  Scored and shown, never read as
#: evidence about a method's reach into the early record.
DISCONNECTED_LATE = "disconnected-late"

#: The intermediate label :func:`classify` emits before early and late are told
#: apart, and the prefix both carry.
DISCONNECTED = "disconnected"

#: The three states a criterion is scored on, in report order.
SCORED_PERIODS: tuple[str, ...] = (CONNECTED, DISCONNECTED_EARLY, DISCONNECTED_LATE)

#: The period whose numbers carry a construction artifact rather than a result.
ARTIFACT_PERIODS: frozenset[str] = frozenset({DISCONNECTED_LATE})

#: The graph the benchmark itself builds (``configs/step2_baselines.yaml``). Any
#: other setting measures a different graph and therefore a different line.
GRAPH_DEFAULTS: dict[str, int] = {
    "day_tolerance": 2,
    "min_overlap_days": 60,
    "min_distinct_values": 4,
}

#: Where :func:`period_table` caches its result; rebuilding costs ~1 s a world.
CACHE = OUTPUTS / "step2" / "scores" / "world_periods.parquet"

#: Where :func:`station_table` caches its result; built in the same pass.
STATION_CACHE = OUTPUTS / "step2" / "scores" / "world_station_periods.parquet"

BENCHMARK_ROOT = OUTPUTS / "benchmark"


def classify(n_observed: np.ndarray, resistance: np.ndarray) -> np.ndarray:
    """Absent, connected or disconnected, from a year's observer-days and resistance.

    ``n_observed`` is the year's observer-day count, not its active careers: see
    the module docstring on why the two differ and why this one decides.

    Disconnected is not yet split into early and late: that needs the whole
    world's year axis, which :func:`split_disconnected` has and this does not.
    """
    n_observed = np.asarray(n_observed)
    resistance = np.asarray(resistance, dtype=float)
    return np.where(
        n_observed <= 0,
        ABSENT,
        np.where(np.isfinite(resistance), CONNECTED, DISCONNECTED),
    )


def split_disconnected(state: pd.Series, year: pd.Series) -> pd.Series:
    """Tell the early disconnected region from the late one, within one world.

    Early is before the world's first connected year, late is after its last.
    A world with no connected year at all is all early, because there is no wall
    to be on the far side of.
    """
    state = pd.Series(np.asarray(state, dtype=object), index=year.index)
    connected = year[state == CONNECTED]
    if connected.empty:
        return state.where(state != DISCONNECTED, DISCONNECTED_EARLY)
    last = int(connected.max())
    is_disconnected = state == DISCONNECTED
    return state.mask(
        is_disconnected,
        np.where(year > last, DISCONNECTED_LATE, DISCONNECTED_EARLY),
    )


def observed_days(observations: pd.DataFrame) -> pd.Series:
    """Observer-days per calendar year, from the raw long-format table.

    The denominator of reach: a method cannot be faulted for a year nobody
    observed.  Taken before the graph's filters, so a station dropped for
    reporting too few distinct counts still counts as an observation that
    existed.
    """
    calendar = pd.to_datetime(
        pd.Series(np.asarray(observations["date_ord"], dtype="int64") - UNIX_EPOCH_ORDINAL),
        unit="D",
    )
    return calendar.dt.year.value_counts().sort_index()


def world_tables(
    scenario: str,
    seed: int,
    *,
    graph_kwargs: dict[str, int] | None = None,
    anchor: Sequence[int] = (REFERENCE_STATION,),
    root: pathlib.Path | str = BENCHMARK_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One world's year periods and its observers' periods, from one graph build.

    Both tables come from the same graph deliberately: an observer placed by a
    graph built with different settings would be placed on a different wall.
    Returns ``(periods, stations)``.
    """
    periods = world_periods(
        scenario, seed, graph_kwargs=graph_kwargs, anchor=anchor, root=root, _keep_graph=True
    )
    graph = periods.attrs.pop("graph")
    stations = station_periods(graph, periods)
    stations.insert(0, "seed", int(seed))
    stations.insert(0, "scenario", scenario)
    return periods, stations


def world_periods(
    scenario: str,
    seed: int,
    *,
    graph_kwargs: dict[str, int] | None = None,
    anchor: Sequence[int] = (REFERENCE_STATION,),
    root: pathlib.Path | str = BENCHMARK_ROOT,
    _keep_graph: bool = False,
) -> pd.DataFrame:
    """Per-year connectivity for one world.

    Returns ``scenario, seed, year, n_active, n_obs_days, resistance, state``.
    ``resistance`` is the effective resistance from the year -- all its active
    observers shorted to one node -- to the anchor set, and is infinite exactly
    when ``state`` is not :data:`CONNECTED`.

    ``n_active`` counts observers whose *career* spans the year, which is what
    the graph's connectivity is built from; ``n_obs_days`` counts the year's
    observer-days in the raw table, which is what a method could have been
    scored on.  They differ: a career can straddle a year an observer sat out.
    :data:`ABSENT` and reach's denominator both use the second.
    """
    observations = read_observations(scenario, seed, root=root)
    graph = build_overlap_graph(observations, **(graph_kwargs or GRAPH_DEFAULTS))
    days = observed_days(observations)
    # The year axis is every observed year, not the graph's span.  The graph drops
    # stations reporting too few distinct counts, so its span can start after the
    # record does; taking the span from the graph left 637 observed year-rows with
    # no period at all, and a method scored on them was scored nowhere.
    years = np.arange(int(days.index.min()), int(days.index.max()) + 1)
    frame = resistance_by_year(graph, list(anchor), years=years)
    frame["n_obs_days"] = frame["year"].map(days).fillna(0).astype(int)
    frame.insert(0, "seed", int(seed))
    frame.insert(0, "scenario", scenario)
    frame["state"] = split_disconnected(
        classify(frame["n_obs_days"], frame["resistance"]), frame["year"]
    )
    frame = frame.drop(columns=["anchored"])
    if _keep_graph:
        frame.attrs["graph"] = graph
    return frame


def anchored_by_components(
    graph: OverlapGraph,
    *,
    anchor: Sequence[int] = (REFERENCE_STATION,),
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """The same connected/not answer by component membership, ~100x faster.

    ``resistance_by_year`` solves a Laplacian pseudo-inverse per year to get the
    resistance *magnitude*; the boolean only needs to know whether any active
    station shares a component with the anchor.  This is the production path's
    cross-check, not a replacement: the magnitude is worth the 15 s, and
    ``tests/test_benchmark_connectivity.py`` asserts the two agree so that a
    change to either is caught.

    Returns ``year, n_active, anchored``.
    """
    labels = components(graph)
    rows = {int(s): i for i, s in enumerate(graph.stations)}
    anchor_labels = {int(labels[rows[int(a)]]) for a in anchor if int(a) in rows}
    if years is None:
        lo = int(np.floor(decimal_year(graph.first_day).min()))
        hi = int(np.ceil(decimal_year(graph.last_day).max()))
        years = range(lo, hi + 1)

    out = []
    for year in years:
        stations = active_stations(graph, int(year))
        if len(stations) == 0:
            out.append((int(year), 0, False))
            continue
        hit = any(int(labels[rows[int(s)]]) in anchor_labels for s in stations)
        out.append((int(year), len(stations), bool(hit)))
    return pd.DataFrame(out, columns=["year", "n_active", "anchored"])


def period_table(
    scenarios: Sequence[str] = POOLED_SCENARIOS,
    *,
    cache: pathlib.Path | str | None = CACHE,
    rebuild: bool = False,
    root: pathlib.Path | str = BENCHMARK_ROOT,
    graph_kwargs: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Per-year connectivity for every world of the given scenarios, cached.

    One row per ``(scenario, seed, year)``.  The year axis differs world to world
    -- a world's earliest surviving station sets it -- so callers must join on
    ``(scenario, seed, year)`` and handle years the join does not cover rather
    than assuming a shared axis.
    """
    return _cached(0, scenarios, cache=cache, rebuild=rebuild, root=root, graph_kwargs=graph_kwargs)


def station_table(
    scenarios: Sequence[str] = POOLED_SCENARIOS,
    *,
    cache: pathlib.Path | str | None = STATION_CACHE,
    rebuild: bool = False,
    root: pathlib.Path | str = BENCHMARK_ROOT,
    graph_kwargs: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Every pooled world's observers, each placed in a period by career midpoint.

    One row per ``(scenario, seed, station)``.  A16 asks whether a method's
    recovered acuity tracks how active the Sun was, and that question has a
    different answer on each side of the wall, so the observers have to be split
    before the correlation is taken.
    """
    return _cached(1, scenarios, cache=cache, rebuild=rebuild, root=root, graph_kwargs=graph_kwargs)


def _cached(
    which: int,
    scenarios: Sequence[str],
    *,
    cache: pathlib.Path | str | None,
    rebuild: bool,
    root: pathlib.Path | str,
    graph_kwargs: dict[str, int] | None,
) -> pd.DataFrame:
    """Serve table ``which`` of :func:`world_tables`, rebuilding both if needed.

    One graph build feeds both tables, so a rebuild writes both caches even when
    only one was asked for.  ``which`` is 0 for the year periods, 1 for the
    observers.
    """
    paths = [
        pathlib.Path(cache) if cache is not None else None,
        None,
    ]
    other = [CACHE, STATION_CACHE][1 - which]
    paths[1 - which] = pathlib.Path(other) if other is not None else None
    wanted = paths[which]
    if wanted is not None and wanted.is_file() and not rebuild:
        cached = pd.read_parquet(wanted)
        if set(cached["scenario"]).issuperset(set(scenarios)):
            return cached[cached["scenario"].isin(list(scenarios))].reset_index(drop=True)

    root = pathlib.Path(root)
    built: list[list[pd.DataFrame]] = [[], []]
    for scenario in scenarios:
        for cell in sorted((root / scenario).glob("seed-*")):
            seed = int(cell.name.split("-")[1])
            periods, stations = world_tables(scenario, seed, graph_kwargs=graph_kwargs, root=root)
            built[0].append(periods)
            built[1].append(stations)

    tables = [pd.concat(frames, ignore_index=True) for frames in built]
    for path, table in zip(paths, tables, strict=True):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
    return tables[which]


def first_connected_year(periods: pd.DataFrame) -> pd.DataFrame:
    """The wall, per world: the earliest year with a path to the anchor.

    Returns ``scenario, seed, first_connected, last_connected, n_connected,
    n_disconnected_early, n_disconnected_late, n_absent``.  The spread of
    ``first_connected`` across worlds is the thing to report; one world's wall is
    not the benchmark's.
    """
    rows = []
    for (scenario, seed), world in periods.groupby(["scenario", "seed"], sort=True):
        connected = world[world["state"] == CONNECTED]
        counts = world["state"].value_counts()
        rows.append(
            {
                "scenario": scenario,
                "seed": int(seed),
                "first_connected": int(connected["year"].min()) if not connected.empty else -1,
                "last_connected": int(connected["year"].max()) if not connected.empty else -1,
                "n_connected": int(counts.get(CONNECTED, 0)),
                "n_disconnected_early": int(counts.get(DISCONNECTED_EARLY, 0)),
                "n_disconnected_late": int(counts.get(DISCONNECTED_LATE, 0)),
                "n_absent": int(counts.get(ABSENT, 0)),
            }
        )
    return pd.DataFrame(rows)


def station_periods(
    graph: OverlapGraph,
    periods: pd.DataFrame,
) -> pd.DataFrame:
    """Assign each observer to a period by the midpoint of its career.

    A16 correlates a recovered threshold with the observer's era activity, and an
    observer is not a year; the midpoint is the one summary that needs no
    weighting choice.

    An observer whose midpoint lands on an absent year gets period :data:`ABSENT`
    rather than a guess.  This is not a defensive branch: 48 of the 30 pooled
    worlds' 12 842 observers land there, all in the sparse early record, where an
    observer can sit out the middle of its own career and have nobody else
    observing that year either.  They are counted and excluded, not reassigned.

    Returns ``station, first_year, last_year, midpoint_year, period``.
    """
    first = decimal_year(graph.first_day)
    last = decimal_year(graph.last_day)
    midpoint = np.floor((first + last) / 2).astype(int)
    state = periods.set_index("year")["state"]
    return pd.DataFrame(
        {
            "station": np.asarray(graph.stations, dtype=np.int64),
            "first_year": np.floor(first).astype(int),
            "last_year": np.floor(last).astype(int),
            "midpoint_year": midpoint,
            "period": [str(state.get(int(y), ABSENT)) for y in midpoint],
        }
    )
