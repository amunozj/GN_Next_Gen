"""The forward matcher's inputs, and what it reads on a world we planted.

Every other forward test in this repo runs on a constant-elasticity
``power_law_grid`` with a two-observer, one-edge, no-break, no-seeing record.
That is the gap these fill: a world made by :mod:`gn_next_gen.benchmark.observers`
itself -- logistic detection, lognormal seeing, splitting, merging, MNAR
omission, abrupt breaks and a real overlap graph -- written to a store and read
back through the same functions the ladder run uses.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gn_next_gen.benchmark import store
from gn_next_gen.benchmark.drift_forward import (
    activity_by_year,
    clipped_share,
    forward_inputs,
    world_detection_grid,
)
from gn_next_gen.benchmark.observers import ObservedNetwork, draw_population, observe
from gn_next_gen.benchmark.truth import Truth
from gn_next_gen.graph.drift_conversion import forward_indices, forward_variogram
from gn_next_gen.graph.drift_variogram import (
    MAX_LAG,
    MIN_PAIRED_DAYS,
    MIN_YEARS,
    control_for_activity,
    variogram,
    yearly_log_ratios,
)
from gn_next_gen.graph.overlap import build_overlap_graph, pair_table

FIRST_ORD = 700_000
N_YEARS = 45
N_STATIONS = 16
CLIP = (float(np.log(1.0)), float(np.log(500.0)))


# --- the pure half ----------------------------------------------------------


def test_activity_is_averaged_per_year_and_clipped_to_the_table():
    """One value per calendar year, and never outside the table's own axis.

    The clip is not cosmetic: ``bilinear`` extrapolates off the ends of the
    activity axis, and a year the catalogue never saw would be read there.
    """
    days = np.arange(FIRST_ORD, FIRST_ORD + 365 * 3)
    frame = pd.DataFrame(
        {
            "group_id": np.arange(len(days)),
            "date_ord": days,
            # A ramp, so the three years have plainly different means.
            "area_msh": np.linspace(10.0, 4000.0, len(days)),
        }
    )
    by_year = activity_by_year(frame, lo=0.05, hi=0.9)

    assert len(by_year) >= 3
    assert by_year.is_monotonic_increasing
    assert by_year.min() >= 0.05
    assert by_year.max() <= 0.9


# --- a world the generator made ---------------------------------------------


def _truth(seed: int) -> Truth:
    """A latent population with a cycle, built without the real survey tables."""
    rng = np.random.default_rng(seed)
    days = np.arange(FIRST_ORD, FIRST_ORD + 365 * N_YEARS)
    n_groups = 6000
    emergence = np.sort(rng.choice(days[:-20], size=n_groups))
    # An 11-year cycle in emergence density, so activity is not flat and the
    # detection table has more than one activity bin to speak about.
    phase = np.sin(2 * np.pi * (emergence - FIRST_ORD) / (11 * 365.25))
    keep = rng.random(n_groups) < 0.25 + 0.7 * (phase + 1) / 2
    emergence = emergence[keep]
    span = rng.integers(1, 13, size=len(emergence))
    peak = np.exp(rng.normal(np.log(60.0), 1.0, size=len(emergence)))

    group_id = np.array([f"g{i:06d}" for i in range(len(emergence))])
    rows = []
    for gid, start, length, area in zip(group_id, emergence, span, peak, strict=True):
        own = np.arange(start, start + length)
        shape = np.sin(np.pi * (np.arange(length) + 0.5) / length)
        rows.append(pd.DataFrame({"group_id": gid, "date_ord": own, "area_msh": area * shape}))
    group_days = pd.concat(rows, ignore_index=True).sort_values("date_ord").reset_index(drop=True)

    return Truth(
        groups=pd.DataFrame(
            {
                "group_id": group_id,
                "emergence_ord": emergence,
                "visible_span": span,
                "peak_area_msh": peak,
                "donor_survey": "rgo",
                "donor_cycle": 15,
            }
        ),
        group_days=group_days,
        days=days,
        reference_threshold_msh=30.0,
        anchoring="rgo_15_19",
        meta={"generator": "test"},
    )


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """A generator-made world on disk, in the store's own layout.

    Module-scoped: building it costs a few seconds and every test below reads
    the same one, which is also what makes their numbers comparable.
    """
    root = tmp_path_factory.mktemp("benchmark")
    truth = _truth(11)
    rng = np.random.default_rng(12)
    days = truth.days
    calendars = {
        9000 + i: np.sort(rng.choice(days, size=int(0.6 * len(days)), replace=False))
        for i in range(N_STATIONS)
    }
    population = draw_population(calendars, rng, copier_fraction=0.0, blanket_fraction=0.0)
    network = observe(truth, population, calendars, rng)
    # The anchor survey's catalogue covers only part of the record, exactly as
    # a real one does; the detection table is built from this and nothing else.
    window = truth.group_days["date_ord"] >= days[0] + 365 * 20
    network = ObservedNetwork(
        observations=network.observations,
        statements=network.statements,
        parameters=network.parameters,
        thresholds=network.thresholds,
        metadata=network.metadata,
        reference_areas=truth.group_days[window].reset_index(drop=True),
        breaks=network.breaks,
    )
    store.write_dataset("T1", 1, truth, network, {"anchoring": "rgo_15_19"}, root=root)
    return root


def _pipeline(planted):
    """Graph, pairs and the controlled edge-years -- the ladder run's own path."""
    observations = store.read_observations("T1", 1, root=planted)
    frame = observations[["date_ord", "station", "groups"]].copy()
    graph = build_overlap_graph(frame, day_tolerance=2, min_overlap_days=50)
    table = pair_table(frame, graph, collapse=True)
    pairs = pd.DataFrame(
        {
            "edge": table.edge,
            "year": table.year,
            "count_a": table.count_a,
            "count_b": table.count_b,
            "weight": table.weight,
        }
    )
    ratios = yearly_log_ratios(pairs, min_paired_days=MIN_PAIRED_DAYS)
    controlled = control_for_activity(ratios, None, min_years=MIN_YEARS)
    return controlled, table.edges


def test_the_store_round_trips_a_generator_made_world(planted):
    """The fixture is the real thing: breaks planted, drift planted, areas open."""
    config = json.loads((store.realization_dir("T1", 1, root=planted) / "config.json").read_text())
    parameters = store.read_sealed_parameters("T1", 1, root=planted)

    assert config["anchoring"] == "rgo_15_19"
    assert len(parameters) == N_STATIONS
    assert (parameters["drift_sigma"] > 0).all()
    assert parameters["n_breaks"].sum() > 0


def test_every_edge_year_keeps_both_its_slots(planted):
    """No silent attrition: a dropped edge-year is a dropped observation.

    The real worlds lose none, and a change that started losing them would
    shrink the simulated calendar without changing any number this reports.
    """
    controlled, edges = _pipeline(planted)
    inputs = forward_inputs("T1", 1, controlled, edges, root=planted)

    assert inputs.meta["n_edge_years"] == inputs.meta["n_edge_years_offered"] == len(controlled)
    assert inputs.meta["n_slots"] == inputs.meta["n_slots_offered"]
    assert set(inputs.slots.columns) >= {"station", "year", "log_threshold", "activity"}
    assert inputs.slots[["log_threshold", "activity"]].notna().all().all()


def test_the_slots_start_at_the_planted_base_threshold(planted):
    """The matcher is about to plant a walk, so it must start where the generator did.

    Not the *drifted* trajectory: that already carries the drift the scan is
    trying to measure, and starting there would plant it twice.
    """
    controlled, edges = _pipeline(planted)
    inputs = forward_inputs("T1", 1, controlled, edges, root=planted)
    base = store.read_sealed_parameters("T1", 1, root=planted).set_index("station")[
        "base_threshold_msh"
    ]

    for station, block in inputs.slots.groupby("station"):
        assert np.allclose(block["log_threshold"], np.log(base.loc[station]))


def test_an_observer_without_a_sealed_threshold_loses_its_slots(planted):
    """The one attrition path there is, and it is counted rather than silent."""
    controlled, edges = _pipeline(planted)
    full = forward_inputs("T1", 1, controlled, edges, root=planted)
    victim = int(full.slots["station"].iloc[0])

    original = store.read_sealed_parameters
    trimmed = original("T1", 1, root=planted)
    trimmed = trimmed[trimmed["station"] != victim]
    try:
        store.read_sealed_parameters = lambda *a, **k: trimmed
        thinned = forward_inputs("T1", 1, controlled, edges, root=planted)
    finally:
        store.read_sealed_parameters = original

    assert thinned.meta["n_slots"] < thinned.meta["n_slots_offered"]
    assert victim not in set(thinned.slots["station"])
    assert thinned.meta["n_edge_years"] < thinned.meta["n_edge_years_offered"]


def test_the_matchers_clip_does_not_cut_the_planted_walk(planted):
    """The generator does not clip and the matcher does; this says by how much.

    Zero here is what lets the comparison be read as one walk against another.
    On the ladder's own worlds it is zero on four of five and 0.86% on S9.
    """
    assert clipped_share("T1", 1, CLIP, root=planted) == pytest.approx(0.0, abs=0.02)


def test_the_simulated_noise_floor_overstates_a_generator_made_world(planted):
    """**The finding Part B turned on, pinned so it cannot regress silently.**

    ``forward_variogram`` adds counting noise as two independent Poisson draws,
    ``sd = 1/sqrt(total)`` each.  Two observers of the same Sun on the same days
    are not independent: they are two thinnings of one shared group population,
    so the shared fluctuation cancels in their log ratio and the real floor is
    well below the independent one.  The simulated zero-drift variogram
    therefore sits **above** the observed one, and on a planted world the gap is
    large enough to pin the scan at the grid's edge.
    """
    controlled, edges = _pipeline(planted)
    inputs = forward_inputs("T1", 1, controlled, edges, root=planted)
    observed = variogram(controlled, column="residual", max_lag=MAX_LAG)
    rows = forward_indices(inputs.slots, inputs.edge_years)
    zero = forward_variogram(
        inputs.slots,
        inputs.edge_years,
        inputs.grid,
        0.0,
        max_lag=MAX_LAG,
        n_replicates=20,
        seed=3,
        clip=CLIP,
        rows=rows,
    )

    assert float(np.mean(zero)) > float(np.mean(observed.value))
    # The analytic prediction and the simulation agree, which is what says the
    # overstatement is in the *premise* and not in the simulator.
    assert float(np.mean(zero)) == pytest.approx(observed.expected_white, rel=0.25)


def test_the_detection_grid_is_the_open_one(planted):
    """Built from ``reference_areas``, as the estimator builds it for this world.

    Only the activity *values* come from the sealed truth, because the open
    catalogue covers barely half the record and would leave the rest blank.
    """
    grid, threshold = world_detection_grid("T1", 1, root=planted)
    controlled, edges = _pipeline(planted)
    inputs = forward_inputs("T1", 1, controlled, edges, root=planted)

    assert threshold > 0
    assert inputs.meta["anchor_threshold_msh"] == threshold
    assert inputs.slots["activity"].min() >= float(np.min(grid.activity))
    assert inputs.slots["activity"].max() <= float(np.max(grid.activity))
    # The open catalogue starts 20 years in; the slots cover the whole record.
    assert inputs.slots["year"].nunique() > 30
