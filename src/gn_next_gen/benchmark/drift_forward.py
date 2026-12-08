r"""The forward drift matcher's inputs, for a world whose drift we planted.

:func:`~gn_next_gen.graph.drift_conversion.match_scale` is the route that set
``DRIFT_LOG_SIGMA_MEAN``, and until this module existed it had **never been run
on a world whose truth was planted**: every forward test ran on a
constant-elasticity grid with a two-observer, one-edge, no-break, no-seeing
record.  ADR-014 rule 4 was recorded as satisfied for the inverse route and open
for this one.

**A synthetic world is the easier case, not the harder one.**  On the real record
the matcher's two inputs have to be recovered from a fit: the base threshold from
``observers["recovered_threshold_msh"]``, and the per-year activity by inverting
the detection table against the fit's own ``log_r``.  Here both are read:

``log_threshold``
    ``base_threshold_msh`` from the sealed observer parameters -- the walk's own
    starting point, before any planted drift.  The matcher is about to plant a
    walk, so it must start where the generator did.
``activity``
    the **sealed truth's** own group-days, smoothed and averaged per year.  Not
    the open ``reference_areas``, which cover only the donor survey's window
    (about 57 of the world's 153 years) and would leave two thirds of the slots
    without an activity at all.

Neither reads a fit.  That is deliberate and is asserted by signature: a
function that cannot see an estimator cannot be tuned to one.

**The detection grid is the open one.**  It is built from ``reference_areas``
exactly as :mod:`gn_next_gen.baselines.netcal` builds it for the same world, so
the table the walk is pushed through is the table the estimator used.  Only the
*activity axis values* come from the truth.

**Three differences from the generator, recorded rather than worked around.**

1. The generator detects per group with a logistic plus lognormal seeing
   (:mod:`gn_next_gen.benchmark.observers`); the matcher pushes the walk through
   a tabulated survival ratio.  These are different laws.
2. The generator walks on each observer's **own observing days**; the matcher
   walks once per observer-year.  Increments scale as ``sqrt(elapsed years)`` in
   both, so the two agree in variance at yearly resolution -- but the
   within-year wander the generator has is averaged into the year's counts and
   the matcher has none.
3. The matcher clips ``log T`` to the model's acuity bounds and the generator
   does not.  On these worlds that clip is slack: the planted trajectories run
   1.01 to 332 MSH against a ``[1, 500]`` bound, so **no planted value is
   clipped** -- measured, not assumed; :func:`clipped_share` is what measures it.

Any residual gap between recovered and planted scale is reported as these
differences, and is not folded into the number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gn_next_gen.benchmark import store
from gn_next_gen.models import emissions as em
from gn_next_gen.models.emissions import DetectionGrid

__all__ = [
    "ForwardInputs",
    "activity_by_year",
    "clipped_share",
    "forward_inputs",
    "world_detection_grid",
]


@dataclass(frozen=True)
class ForwardInputs:
    """Everything :func:`match_scale` needs for one synthetic world."""

    #: ``station, year, log_threshold, activity`` -- one row per observer-year.
    slots: pd.DataFrame
    #: ``edge, year, station_a, station_b, sum_a, sum_b, n_days``.
    edge_years: pd.DataFrame
    grid: DetectionGrid
    meta: dict = field(default_factory=dict)


def activity_by_year(
    group_days: pd.DataFrame,
    *,
    lo: float,
    hi: float,
    area_column: str = "area_msh",
) -> pd.Series:
    """One activity level per calendar year, from a group-day table.

    The smoothing and the units are :func:`emissions.catalogue_from_areas`'s, so
    the values land on the same scale as the detection grid's activity axis; the
    clip to ``[lo, hi]`` is that axis's own range, because the table says nothing
    outside it.
    """
    from gn_next_gen.graph.overlap import decimal_year

    activity = em.catalogue_from_areas(group_days, area_column=area_column, name="truth").activity
    year = np.floor(decimal_year(activity.index.to_numpy())).astype(np.int64)
    by_year = pd.Series(activity.to_numpy(dtype=float), index=year).groupby(level=0).mean()
    return by_year.clip(float(lo), float(hi))


def world_detection_grid(
    scenario: str,
    seed: int,
    *,
    root=store.BENCHMARK_ROOT,
) -> tuple[DetectionGrid, float]:
    """This world's own detection table, built as the estimator builds it.

    Returns the grid and the anchor threshold it was referenced to.
    """
    import json

    from gn_next_gen.baselines import netcal
    from gn_next_gen.benchmark.truth import anchor_threshold

    config = json.loads(
        (store.realization_dir(scenario, seed, root=root) / "config.json").read_text()
    )
    threshold = float(anchor_threshold(config["anchoring"]))
    catalogue = em.catalogue_from_areas(
        store.read_reference_areas(scenario, seed, root=root), name="benchmark"
    )
    grid = em.build_detection_grid(
        "benchmark",
        catalogue=catalogue,
        law_survey=netcal.law_survey_for(threshold),
        reference_threshold_msh=threshold,
        thresholds=netcal.THRESHOLD_GRID,
        source="empirical",
    )
    return grid, threshold


def clipped_share(
    scenario: str, seed: int, clip: tuple[float, float], *, root=store.BENCHMARK_ROOT
) -> float:
    """What share of the **planted** acuity trajectory the matcher's clip would cut.

    The generator does not clip; the matcher does.  If this is not zero the two
    are simulating different walks and the comparison has to say so.
    """
    thresholds = store.read_sealed_thresholds(scenario, seed, root=root)
    log_t = np.log(thresholds["threshold_msh"].to_numpy(dtype=float))
    return float(((log_t < clip[0]) | (log_t > clip[1])).mean())


def forward_inputs(
    scenario: str,
    seed: int,
    controlled: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    root=store.BENCHMARK_ROOT,
) -> ForwardInputs:
    """Slots, edge-years and detection grid for one planted world.

    Parameters
    ----------
    scenario, seed
        The world.
    controlled
        :func:`drift_variogram.control_for_activity`'s output for that world --
        the very edge-years the count-space measurement kept, so the simulated
        variogram is built on the same calendar as the observed one.
    edges
        ``PairTable.edges``; ``controlled["edge"]`` is a positional index into
        it, which is why it has to travel with the pairs.

    Notes
    -----
    An edge-year is dropped only when one of its two observers has no slot --
    which here means no sealed base threshold or a year outside the truth's
    span.  The count is reported in ``meta`` rather than left silent.
    """
    grid, threshold = world_detection_grid(scenario, seed, root=root)
    by_year = activity_by_year(
        store.read_sealed_truth(scenario, seed, root=root).group_days,
        lo=float(np.min(grid.activity)),
        hi=float(np.max(grid.activity)),
    )
    base = store.read_sealed_parameters(scenario, seed, root=root).set_index("station")[
        "base_threshold_msh"
    ]

    edge_years = controlled[["edge", "year", "sum_a", "sum_b", "n_days"]].copy()
    edge_years["station_a"] = edges["station_a"].to_numpy()[edge_years["edge"].to_numpy()]
    edge_years["station_b"] = edges["station_b"].to_numpy()[edge_years["edge"].to_numpy()]

    slots = (
        pd.concat(
            [
                edge_years[["station_a", "year"]].rename(columns={"station_a": "station"}),
                edge_years[["station_b", "year"]].rename(columns={"station_b": "station"}),
            ]
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )
    slots["log_threshold"] = np.log(base.reindex(slots["station"]).to_numpy(dtype=float))
    slots["activity"] = by_year.reindex(slots["year"]).to_numpy()
    offered_slots = len(slots)
    slots = slots.dropna(subset=["log_threshold", "activity"]).reset_index(drop=True)

    known = set(zip(slots["station"], slots["year"], strict=True))
    offered_edge_years = len(edge_years)
    edge_years = edge_years[
        [
            (int(a), int(y)) in known and (int(b), int(y)) in known
            for a, b, y in zip(
                edge_years["station_a"], edge_years["station_b"], edge_years["year"], strict=True
            )
        ]
    ].reset_index(drop=True)

    return ForwardInputs(
        slots=slots,
        edge_years=edge_years,
        grid=grid,
        meta={
            "scenario": scenario,
            "seed": int(seed),
            "anchor_threshold_msh": threshold,
            "n_slots": int(len(slots)),
            "n_slots_offered": int(offered_slots),
            "n_edge_years": int(len(edge_years)),
            "n_edge_years_offered": int(offered_edge_years),
            "n_observers": int(slots["station"].nunique()),
            "n_edges": int(edge_years["edge"].nunique()),
            "activity_lo": float(by_year.min()),
            "activity_hi": float(by_year.max()),
        },
    )
