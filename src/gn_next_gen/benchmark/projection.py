"""Project a benchmark world's sealed truth into the model's parameter vector.

Every curvature diagnostic Step 3 has produced was taken **at a point nobody had
shown to be a mode**, and the argument about what to do next turned on whether a
line-search failure meant the optimizer or the model.  On a benchmark world that
argument is unnecessary: the truth is on disk, so the objective can simply be
evaluated there.  Nothing in the repo could do that -- ``initial_parameters`` is
the only constructor of a ``theta`` and it reads the priors, not the truth, and
truth reached a comparison only after being pushed through ``detection(...)``
into ``log r`` space.  This module is the missing projection.

**It is exactly invertible, because the fit's drift is a cumulative sum.**  With
``drift_t = sum_{y <= t} sigma_y zeta_y`` pinned to zero at each career's first
slot:

.. code-block:: text

    log_threshold_o = log T*  at the run-start slot        (drift == 0 there)
    drift_oy        = log T*_oy - log_threshold_o
    zeta_oy         = (drift_oy - drift_o,y-1) / sigma_oy

with ``sigma_oy = BREAK_SCALE`` at a documented break and
``DRIFT_SIGMA * sqrt(gap)`` otherwise -- the same two branches
``log_rate_ratio`` uses, read from the same ``static``, so the round trip is
arithmetic rather than agreement between two implementations.

**Three things it cannot represent, and it reports each rather than hiding it.**

1. *Within-year variation.*  The fit holds one threshold per station-year; the
   generator drifts on every observing day.  The projection targets the
   ``n_days``-weighted mean of log threshold inside each slot -- the same
   aggregation ``observer_table`` already does -- and reports the spread it threw
   away.  **That spread bounds how close a projected truth can get**, so a
   comparison is only readable when it is small against the gap being measured.
2. *The split.*  ``log_split`` is pinned at 0 by the model while the truth
   carries a per-observer ``p_split``; the mismatch is a declared modelling
   assumption, not something the projection can absorb.
3. *Anything outside the acuity clip*, which is why ``clipped`` is in the report:
   on a world whose drift leaves ``[THRESHOLD_LO_MSH, THRESHOLD_HI_MSH]`` the
   model has no vector that reaches the truth, and a number computed there would
   be measuring the clip.

**Firewall.**  This reads the *sealed* half, so it lives here, on the scoring
side, and must never be reachable from ``models``, ``inference``, ``baselines``
or ``graph``.  ``tests/test_benchmark_blindness.py`` enforces that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gn_next_gen.benchmark.store import BENCHMARK_ROOT, read_sealed_thresholds
from gn_next_gen.graph.overlap import decimal_year
from gn_next_gen.models import network as nw


@dataclass(frozen=True)
class Projection:
    """A truth-derived parameter vector, and everything that qualifies it."""

    theta: np.ndarray
    #: One row per slot: the target, what the vector actually reaches, the
    #: within-year spread discarded, and the flags below.
    slots: pd.DataFrame
    #: Stations in the fit that the truth could not place at all.
    unplaced: tuple[int, ...] = ()
    meta: dict = field(default_factory=dict)

    @property
    def readable(self) -> bool:
        """Whether a likelihood evaluated here answers about the truth.

        Not a tolerance on the fit -- a statement about the projection itself.
        A clipped slot, an out-of-bounds innovation or an unplaced station each
        mean the vector is *not* the truth at that slot, so a gap measured
        against it is partly the model's inability to hold the truth.
        """
        return (
            self.meta.get("n_clipped", 0) == 0
            and self.meta.get("n_zeta_out_of_bounds", 0) == 0
            and not self.unplaced
        )


def slot_targets(
    scenario: str,
    seed: int,
    inputs,
    *,
    root: Path | str = BENCHMARK_ROOT,
) -> pd.DataFrame:
    """The truth's log threshold per station-year, and the spread inside each.

    The mean is over the observer's own observing days in that year, which is the
    ``n_days`` weighting by construction: the sealed table carries one row per
    observer per observing day.
    """
    thresholds = read_sealed_thresholds(scenario, seed, root=root)
    years = np.floor(decimal_year(thresholds["date_ord"].to_numpy())).astype(np.int64)
    log_threshold = np.log(thresholds["threshold_msh"].to_numpy(dtype=float))
    frame = pd.DataFrame(
        {"station": thresholds["station"].to_numpy(), "year": years, "log_threshold": log_threshold}
    )
    grouped = frame.groupby(["station", "year"])["log_threshold"]
    return pd.DataFrame(
        {
            "target": grouped.mean(),
            # Population sd, because this is the spread of a finite set of days
            # and not an estimate of anything.  A single-day slot gets 0.
            "within_year_sd": grouped.std(ddof=0).fillna(0.0),
            "n_truth_days": grouped.size(),
        }
    ).reset_index()


def theta_from_truth(
    scenario: str,
    seed: int,
    inputs,
    layout,
    static,
    *,
    root: Path | str = BENCHMARK_ROOT,
) -> Projection:
    """Build the parameter vector that reproduces this world's sealed acuities.

    Parameters
    ----------
    scenario, seed
        Which benchmark world.
    inputs, layout, static
        From a ``NetworkFit`` of the *same* world -- the slot grid has to be the
        one the objective will be evaluated on, so this is deliberately not
        constructible from the truth alone.

    Returns
    -------
    Projection
        With ``theta`` ready to hand to ``composite_loglik``, and ``meta``
        carrying the round-trip error that proves the inversion.
    """
    targets = slot_targets(scenario, seed, inputs, root=root)
    lookup = {
        (int(s), int(y)): i
        for i, (s, y) in enumerate(
            zip(targets["station"].to_numpy(), targets["year"].to_numpy(), strict=True)
        )
    }

    slot_station = np.asarray(inputs.slot_station, dtype=np.int64)
    slot_year = np.asarray(inputs.slot_year, dtype=np.int64)
    rows = np.array(
        [lookup.get((int(s), int(y)), -1) for s, y in zip(slot_station, slot_year, strict=True)],
        dtype=np.int64,
    )
    found = rows >= 0
    target = np.full(len(slot_station), np.nan)
    within_year_sd = np.full(len(slot_station), np.nan)
    target[found] = targets["target"].to_numpy()[rows[found]]
    within_year_sd[found] = targets["within_year_sd"].to_numpy()[rows[found]]

    gap_sqrt = np.asarray(static["slot_gap_sqrt"], dtype=float)
    documented = np.asarray(static["documented"], dtype=bool)
    # ``static["drift_sigma"]`` and not the module constant, for the reason given
    # at ``log_rate_ratio``'s linear branch: a run may declare a scale other than
    # the default, and the round trip is only exact if both sides read the same
    # number.  ``static`` is what the fit reads, so it is what this reads.
    declared = float(static["drift_sigma"])
    if layout.drift_model == "ou":
        # The OU inversion needs two things the walk does not: the decay between
        # consecutive slots, and the exact OU innovation scale rather than
        # ``sigma * sqrt(gap)``.  Both come from ``static``, so the round trip
        # reads the same numbers the objective will.
        ell = float(static["drift_ell"])
        gap = np.asarray(static["slot_gap"], dtype=float)
        phi = np.exp(-gap / ell)
        sigma = np.where(
            documented,
            nw.BREAK_SCALE,
            declared * np.sqrt(0.5 * ell * -np.expm1(-2.0 * gap / ell)),
        )
    else:
        # ``phi = 1`` is the walk, and writing it out keeps one inversion below
        # instead of two: ``d_k - phi d_{k-1}`` is ``np.diff`` when phi is one.
        #
        # **This branch is also wrong for ``drift_model="linear"``, and was before
        # this change.**  That model carries a per-observer trend in the
        # ``log_drift_sigma`` slice and no ``zeta`` at all, so projecting a truth
        # into it yields a theta with zero drift.  Recorded here rather than
        # fixed: no caller projects into a linear layout today, and repairing it
        # is its own change with its own test.
        phi = np.ones_like(gap_sqrt)
        sigma = np.where(documented, nw.BREAK_SCALE, declared * gap_sqrt)

    theta = nw.initial_parameters(inputs, layout)
    slices = layout.slices()
    level = np.asarray(theta[slices["log_threshold"]], dtype=float).copy()
    zeta = np.zeros(layout.n_slots)

    unplaced: list[int] = []
    for index in range(inputs.n_stations):
        start = int(inputs.station_slot_start[index])
        count = int(inputs.station_n_slots[index])
        span = slice(start, start + count)
        if index == layout.anchor_row:
            # Pinned by ``_unpack`` to the reference threshold, and its slots carry
            # no innovation at all.  Writing a level here would be ignored; writing
            # a zeta here would be silently zeroed.  So it is left alone, and that
            # is correct rather than a gap.
            continue
        if not found[span].all():
            unplaced.append(int(inputs.stations[index]))
            continue
        own = target[span]
        # **Where the career's trajectory is anchored, which is the one thing the
        # two drift models disagree about.**  The walk measures drift from the
        # career's first slot, so the level *is* that first value; the centred
        # walk measures it from the career mean, so the level is that mean.  The
        # innovations below are the same either way -- ``np.diff`` is translation
        # invariant, and ``log_rate_ratio``'s global ``cumsum`` offset cancels in
        # the career mean -- so this line is the whole difference.  The round
        # trip at the end of this function is what proves it rather than this
        # comment.
        # ``ou`` anchors where the walk does -- its trajectory is zero at the
        # career's first slot by the same run-start subtraction -- so this line
        # needs no branch for it.
        anchor = float(own.mean()) if layout.drift_model == "centred" else float(own[0])
        level[index] = anchor
        drift = own - anchor
        # ``zeta_k = (d_k - phi_k d_{k-1}) / s_k``, which is ``np.diff`` under the
        # walk because ``phi`` is one there.
        previous = np.concatenate([drift[:1], drift[:-1]])
        innovation = drift - phi[span] * previous
        # ``innovation[0]`` is identically 0 and the run start carries none, so the
        # first slot's zeta is free and left at zero.
        zeta[span] = np.where(
            sigma[span] > 0.0, innovation / np.where(sigma[span] > 0, sigma[span], 1.0), 0.0
        )
        zeta[start] = 0.0

    theta[slices["log_threshold"]] = level
    theta[slices["zeta"]] = zeta

    lo, hi = np.log(nw.THRESHOLD_LO_MSH), np.log(nw.THRESHOLD_HI_MSH)
    clipped = found & ((target < lo) | (target > hi))
    zeta_lo, zeta_hi = nw.PARAMETER_BOUNDS["zeta"]
    out_of_bounds = (zeta < zeta_lo) | (zeta > zeta_hi)

    # The round trip, through the model's own function rather than a re-derivation:
    # if this does not reproduce the target, the inversion above is wrong.
    import jax.numpy as jnp

    _log_r, reached = nw.log_rate_ratio(jnp.asarray(theta), inputs, layout, static)
    reached = np.asarray(reached, dtype=float)
    comparable = found & ~clipped & ~out_of_bounds
    round_trip = (
        float(np.abs(reached[comparable] - target[comparable]).max())
        if comparable.any()
        else float("nan")
    )

    slots = pd.DataFrame(
        {
            "station": slot_station,
            "year": slot_year,
            "target": target,
            "reached": reached,
            "within_year_sd": within_year_sd,
            "placed": found,
            "clipped": clipped,
            "zeta_out_of_bounds": out_of_bounds,
        }
    )
    weight = np.where(found, 1.0, 0.0)
    meta = {
        "scenario": scenario,
        "seed": int(seed),
        "n_slots": int(len(slot_station)),
        "n_placed": int(found.sum()),
        "n_clipped": int(clipped.sum()),
        "n_zeta_out_of_bounds": int(out_of_bounds.sum()),
        "n_unplaced_stations": len(unplaced),
        "round_trip_max_abs": round_trip,
        # The two numbers that say whether a likelihood here is about the truth.
        "within_year_sd_mean": float(np.average(np.nan_to_num(within_year_sd), weights=weight)),
        "within_year_sd_max": float(np.nanmax(within_year_sd)) if found.any() else float("nan"),
        "drift_sigma_used": declared,
    }
    return Projection(theta=theta, slots=slots, unplaced=tuple(unplaced), meta=meta)


def profile_log_kappa0(objective, theta: np.ndarray, layout, *, grid: np.ndarray | None = None):
    """Set the one parameter the truth has no counterpart for, by maximization.

    Overdispersion is a property of the sampling, not of the observer population
    the sealed tables describe, so there is nothing to project it from.  Leaving
    it at the prior mean would hand the free fit a free parameter the projected
    truth does not have, and the comparison would be partly about that.  A 1-D
    profile over a coarse grid costs a few objective evaluations.
    """
    index = layout.slices()["log_kappa0"].start
    if grid is None:
        grid = np.linspace(-2.0, 8.0, 41)
    import jax.numpy as jnp

    best = (-np.inf, float(theta[index]))
    for value in grid:
        candidate = np.asarray(theta, dtype=float).copy()
        candidate[index] = float(value)
        score = float(objective(jnp.asarray(candidate)))
        if np.isfinite(score) and score > best[0]:
            best = (score, float(value))
    out = np.asarray(theta, dtype=float).copy()
    out[index] = best[1]
    return out, {"log_kappa0": best[1], "objective": best[0]}
