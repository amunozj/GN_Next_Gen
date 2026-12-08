"""Is the fitted mode better than the truth, on a world whose truth we hold?

Every convergence diagnostic Step 3 has produced was taken at a point nobody had
shown to be a mode, and the argument about what to do next -- optimizer or model
-- turned on reading curvature there.  On S7 that argument is unnecessary.  Its
``drift_scale`` is 0, so **every observer's acuity is fixed for life and the
truth's drift block is the zero vector**, and the objective can simply be
evaluated at it.

Three points per world, all on the same objective:

======  ==========================================================
free    the production configuration, drift free to move
pinned  ``freeze_drift=True`` -- the re-maximized null, and on S7
        also the truth's drift exactly
truth   the full projection, levels included, from the sealed
        per-day acuity table
======  ==========================================================

``pinned`` and ``truth`` differ only in the level block, so the gap between them
prices the level fit alone, and the gap between ``free`` and ``pinned`` is the
quantity the pre-committed rule reads.

**The activity map is re-estimated inside each fit**, so the two arms do not end
up maximizing quite the same function and a raw difference of their final
objectives is not a like-for-like comparison.  Two readings are therefore
reported and a conclusion is only claimed when they agree:

* *profiled* -- each theta under its own fit's activity map.  This is the honest
  profile-likelihood comparison, since each arm maximized over that nuisance.
* *common* -- every theta under the free arm's activity map, which is the
  like-for-like difference of one function evaluated at three points.

Usage::

    python scripts/run_benchmark_truth.py --scenario S7
    python scripts/run_benchmark_truth.py --scenario S7 --detach
    python scripts/run_benchmark_truth.py --report
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax.numpy as jnp  # noqa: E402

from gn_next_gen.baselines.netcal import fit_netcal  # noqa: E402
from gn_next_gen.benchmark import projection as proj  # noqa: E402
from gn_next_gen.benchmark.scenarios import REFERENCE_STATION  # noqa: E402
from gn_next_gen.benchmark.store import (  # noqa: E402
    read_observations,
    read_reference_areas,
)
from gn_next_gen.benchmark.truth import anchor_threshold  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "benchmark_truth"
SUMMARY = DOCS / "results" / "data" / "step3_benchmark_truth.csv"
#: The centred arm writes here and **never** to ``SUMMARY``.  The walk's table is
#: the baseline the centred arm is read against, so a run that overwrote it would
#: destroy its own comparison.
CENTRED_SUMMARY = DOCS / "results" / "data" / "step3_centred_arm.csv"
BENCHMARK = OUTPUTS / "benchmark"

#: Matched to the real-record refit, so a difference between this and the
#: headline cannot be a difference of budget.
MAXITER = 4000

#: The pre-committed decision rule, fixed before the measurement (the plan's
#: "Delta" table).  A drift block absorbing noise alone gains ``d_eff / 2`` nats
#: in expectation, so these are multiples of that expectation, not tuned numbers.
OPTIMIZER_CEILING = 10.0
MISSPECIFICATION_FLOOR = 100.0

#: The centred arm's **primary** rule, fixed before that arm was ever fitted
#: (plan ``docs/plans/step-3-11-the-ridge-at-scale.md``, "Decision rules").  It is read
#: on ``mode_grad_max``, on the S7 pair, as the factor by which the centred arm
#: falls below the walk's.
#:
#: The no-effect band is not a taste: the walk's own two S7 seeds sit at 22,242 and
#: 39,749, a 1.8x spread, so a movement inside 2x cannot be told apart from which
#: seed was drawn.  ``10x`` is the factor the same re-centring bought on the
#: 30-observer worlds' worst section (339 -> 31).
GRAD_MAX_BROKEN = 10.0
GRAD_MAX_NO_EFFECT = 2.0

#: The anti-trap veto, also pre-committed, applied to the centred arm's S9
#: recovery by ``analyse_drift_absorption.py``.  A centred arm that flattens
#: everything by making the drift block unable to express drift has fixed nothing
#: -- the trap ``drift_excess_fit``'s own docstring names -- so it is reported as
#: failing whatever it did to ``grad_max``.  The walk reads 0.322 and 0.347.
RECOVERY_VETO_PARTIAL_SPEARMAN = 0.25
RECOVERY_VETO_ATTENUATION = 0.25


def _arm_config(**overrides) -> dict:
    """The production configuration, in one place so the arms cannot drift apart."""
    config = dict(
        bounded=True,
        settle=True,
        ftol=0.0,
        correct=False,
        n_outer=3,
        maxiter=MAXITER,
    )
    config.update(overrides)
    return config


def _persist(fit, directory: Path) -> None:
    """Series, observers **and slots**, which the gate never kept.

    ``run_drift_calibration_gate.py`` saved a spectrum and threw the fit away, so
    the per-slot acuities -- the only place a world's recovered drift lives -- had
    to be refitted to be looked at.  On a null world that table is the whole
    point: the truth is flat, so every wiggle in it is error.
    """
    directory.mkdir(parents=True, exist_ok=True)
    fit.series.to_parquet(directory / "series.parquet", index=False)
    fit.observers.to_parquet(directory / "observers.parquet", index=False)
    log_r, log_threshold = nw.log_rate_ratio(
        jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static
    )
    pd.DataFrame(
        {
            "station": fit.inputs.slot_station,
            "year": fit.inputs.slot_year,
            "n_days": np.asarray(fit.static["slot_n_days"]),
            "log_r": np.asarray(log_r),
            "threshold_msh": np.exp(np.asarray(log_threshold)),
        }
    ).to_parquet(directory / "slots.parquet", index=False)
    np.save(directory / "theta.npy", np.asarray(fit.theta, dtype=float))
    (directory / "meta.json").write_text(
        json.dumps(
            {k: v for k, v in fit.meta.items() if not hasattr(v, "to_parquet")},
            indent=2,
            default=str,
        )
        + "\n"
    )


def _objectives(theta, inputs, layout, static) -> dict:
    """The objective at one point, decomposed, because the pieces answer differently.

    ``composite_loglik`` is ``pairwise + occupancy + smoothness + prior``.  Only
    the first two are a likelihood.  ``smoothness`` is a **data-dependent penalty
    on the fitted activity path** -- it reads the observations, so it is not a
    prior, but it is not evidence about an observer's acuity either, and a
    drifting fit can buy a smoother activity curve with it.  Rolling it into a
    "likelihood-only" number, which is what ``drift_excess_fit`` does, would price
    part of that penalty as explanation.

    So ``likelihood`` here is ``pairwise + occupancy`` and the other two travel
    beside it, letting the same comparison be read either way.
    """
    vector = jnp.asarray(np.asarray(theta, dtype=float))
    penalized = float(nw.composite_loglik(vector, inputs, layout, static))
    prior = float(nw.log_prior(vector, layout, static))
    log_r, _log_t = nw.log_rate_ratio(vector, inputs, layout, static)
    smoothness = float(nw.activity_spline_penalty(log_r, static))
    return {
        "penalized": penalized,
        "likelihood": penalized - prior - smoothness,
        "smoothness": smoothness,
        "prior": prior,
    }


def _same_grid(a, b) -> bool:
    """The two arms must share a slot grid or no objective is comparable."""
    return bool(
        np.array_equal(a.inputs.slot_station, b.inputs.slot_station)
        and np.array_equal(a.inputs.slot_year, b.inputs.slot_year)
        and np.array_equal(a.inputs.stations, b.inputs.stations)
    )


def _world_setup(scenario: str, seed: int, *, data_root: Path):
    """The observations and the keyword arguments every arm of a world shares.

    Extracted so the walk arm and the centred arm cannot drift apart in anything
    but the one keyword that distinguishes them -- the same reason
    :func:`_arm_config` exists.
    """
    observations = read_observations(scenario, seed, root=data_root)
    areas = read_reference_areas(scenario, seed, root=data_root)
    config = json.loads((Path(data_root) / scenario / f"seed-{seed}" / "config.json").read_text())
    return observations, dict(
        reference=REFERENCE_STATION,
        reference_areas=areas,
        reference_threshold_msh=float(anchor_threshold(config["anchoring"])),
        seed=seed,
    )


def run_world(scenario: str, seed: int, *, root: Path, data_root: Path) -> dict:
    directory = Path(root) / scenario / f"seed-{seed}"
    done = directory / "comparison.json"
    if done.is_file():
        print(f"  {scenario} {seed}: already on disk", flush=True)
        return json.loads(done.read_text())

    observations, shared = _world_setup(scenario, seed, data_root=data_root)

    print(f"  {scenario} {seed}: free arm", flush=True)
    free = fit_netcal(
        observations,
        **shared,
        **_arm_config(
            drift_spectrum=True,
            drift_settle=True,
            checkpoint_dir=str(directory / "free" / "checkpoint"),
        ),
    )
    _persist(free, directory / "free")

    print(f"  {scenario} {seed}: pinned arm", flush=True)
    pinned = fit_netcal(
        observations,
        **shared,
        **_arm_config(
            freeze_drift=True,
            checkpoint_dir=str(directory / "pinned" / "checkpoint"),
        ),
    )
    _persist(pinned, directory / "pinned")

    if not _same_grid(free, pinned):
        raise SystemExit("the two arms disagree about the slot grid; nothing is comparable")

    print(f"  {scenario} {seed}: projecting the truth", flush=True)
    projected = proj.theta_from_truth(
        scenario, seed, free.inputs, free.layout, free.static, root=data_root
    )
    # The one parameter the sealed tables have no counterpart for.  Profiled under
    # the free arm's activity map, which is the map the projection is compared on.
    theta_truth, kappa = proj.profile_log_kappa0(
        lambda v: nw.composite_loglik(v, free.inputs, free.layout, free.static),
        projected.theta,
        free.layout,
    )
    projected.slots.to_parquet(directory / "projection_slots.parquet", index=False)

    # Three thetas, two activity maps.  ``layout`` travels with its own theta --
    # evaluating the free arm's vector under the pinned layout would silently zero
    # its drift and report a different point than the one being asked about.
    points = {
        "free": (free.theta, free.layout),
        "pinned": (pinned.theta, pinned.layout),
        "truth": (theta_truth, free.layout),
    }
    statics = {"free": (free.inputs, free.static), "pinned": (pinned.inputs, pinned.static)}
    table = {}
    for point, (theta, layout) in points.items():
        for which, (inputs, static) in statics.items():
            table[f"{point}__under_{which}"] = _objectives(theta, inputs, layout, static)

    spectrum = dict(free.meta.get("drift_spectrum") or {})
    d_eff = float(spectrum.get("d_eff", float("nan")))
    profiled = table["free__under_free"]["likelihood"] - table["pinned__under_pinned"]["likelihood"]
    common = table["free__under_free"]["likelihood"] - table["pinned__under_free"]["likelihood"]
    # The same difference on the penalized objective, which is what each arm
    # actually maximized.  If the two disagree in sign or order of magnitude, the
    # smoothness penalty is doing the work and the plain reading is unsafe.
    penalized_common = (
        table["free__under_free"]["penalized"] - table["pinned__under_free"]["penalized"]
    )
    expected = 0.5 * d_eff

    result = {
        "scenario": scenario,
        "seed": seed,
        "d_eff": d_eff,
        "expected_gain": expected,
        "delta_profiled": profiled,
        "delta_common": common,
        "delta_penalized_common": penalized_common,
        "ratio_profiled": profiled / expected if expected > 0 else float("nan"),
        "ratio_common": common / expected if expected > 0 else float("nan"),
        "truth_minus_pinned_likelihood": (
            table["truth__under_free"]["likelihood"] - table["pinned__under_free"]["likelihood"]
        ),
        "log_kappa0_profiled": kappa["log_kappa0"],
        "free_clipped": int(free.meta.get("n_clipped_slots") or 0),
        "pinned_clipped": int(pinned.meta.get("n_clipped_slots") or 0),
        "free_n_nonpositive": spectrum.get("n_nonpositive"),
        "free_message": free.passes[-1].get("message") if free.passes else None,
        "pinned_message": pinned.passes[-1].get("message") if pinned.passes else None,
        "projection": projected.meta,
        "projection_readable": bool(projected.readable),
        "objectives": table,
    }
    directory.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(
        f"  {scenario} {seed}: delta {profiled:,.0f} nats against an expectation of "
        f"{expected:,.0f} ({result['ratio_profiled']:.0f}x)",
        flush=True,
    )
    return result


def _mode_diagnostics(meta: dict) -> dict:
    """How far from a mode a fit stopped, read from what it persisted.

    Every one of these is defined at a **non-stationary** point, which is the
    whole reason they are the instrument here: the canonical correlations, the
    Godambe expectation and the factorial's curvature identity all failed on these
    worlds for want of a stationary point, and none of these numbers needs one.
    """
    spectrum = dict(meta.get("drift_spectrum") or {})
    passes = list(meta.get("passes") or [])
    settle = next((p for p in passes if p.get("pass") == "drift_settle"), {})
    iterations = sum(int(p.get("n_iterations") or 0) for p in passes if "n_iterations" in p)
    return {
        "mode_grad_max": float(meta.get("mode_grad_max", float("nan"))),
        "drift_grad_max": spectrum.get("gradient_max"),
        "drift_settle_grad_before": settle.get("grad_max_before"),
        "drift_settle_grad_after": settle.get("grad_max_after"),
        "n_nonpositive": spectrum.get("n_nonpositive"),
        "n_prior_dominated": spectrum.get("n_prior_dominated"),
        "n_clipped_slots": int(meta.get("n_clipped_slots") or 0),
        "n_iterations": iterations,
        "total_seconds": meta.get("total_seconds"),
        "message": passes[-1].get("message") if passes else None,
    }


def _check_pinned_is_shared(theta, inputs, static) -> float:
    """The null arm is the **same function** under both drift models -- verified.

    ``_unpack`` zeroes ``zeta`` under ``freeze_drift``, so ``innovation`` is zero,
    ``cumsum`` is zero, and ``- cumsum[run_start]`` and ``- career_mean(cumsum)``
    both return zero.  That is what licenses reusing a world's persisted ``pinned``
    arm instead of refitting it for forty minutes, and it is checked **exactly**
    rather than to a tolerance: an approximate agreement would mean the two nulls
    were maximizing different functions and every Delta built on the reuse would be
    against the wrong one.  Pinned by
    ``test_a_frozen_drift_block_makes_the_two_models_the_same_function`` as well,
    so a build that broke it fails the fast suite before it reaches a world.
    """
    vector = jnp.asarray(np.asarray(theta, dtype=float))
    walk = nw.layout_for(inputs, freeze_drift=True, drift_model="walk")
    centred = nw.layout_for(inputs, freeze_drift=True, drift_model="centred")
    under_walk = float(nw.composite_loglik(vector, inputs, walk, static))
    under_centred = float(nw.composite_loglik(vector, inputs, centred, static))
    if under_walk != under_centred:
        raise SystemExit(
            "the frozen drift block is not the same function under the two drift "
            f"models ({under_walk!r} against {under_centred!r}); the pinned arm "
            "cannot be reused and nothing below would be against the right null"
        )
    return under_walk


def _check_same_grid_as_pinned(fit, directory: Path) -> None:
    """The reused null must sit on the centred arm's slot grid, or no objective is comparable.

    ``_same_grid`` compares two live fits; the pinned arm here is on disk, so the
    comparison goes through the slot table it persisted.  This is the on-disk
    twin of that check and not a weaker one: ``slots.parquet`` carries the station
    and year of every slot in order.
    """
    slots = pd.read_parquet(directory / "pinned" / "slots.parquet")
    same = np.array_equal(
        slots["station"].to_numpy(dtype=np.int64), np.asarray(fit.inputs.slot_station)
    ) and np.array_equal(slots["year"].to_numpy(dtype=np.int64), np.asarray(fit.inputs.slot_year))
    if not same:
        raise SystemExit(
            f"the persisted pinned arm in {directory} is on a different slot grid "
            "than the centred fit; nothing here is comparable"
        )


def run_world_centred(scenario: str, seed: int, *, root: Path, data_root: Path) -> dict:
    """The centred arm against the **walk's own** null, with nothing refitted twice.

    The walk arm answered one question -- is the drift block's gain real -- and
    could not answer the next one, because every curvature instrument needs a
    stationary point and these fits stop at ``grad_max`` in the tens of thousands.
    This arm asks instead whether **re-centring the walk on each career's mean**
    moves the fit toward a mode, which is a question a fit can answer and a
    Hessian cannot.

    Only the free arm is fitted.  The null is read off disk and its reuse is
    proved by :func:`_check_pinned_is_shared`, which saves ~40 minutes a world and,
    more usefully, guarantees the two arms are compared against *the same* null
    rather than two independently-converged ones.
    """
    directory = Path(root) / scenario / f"seed-{seed}"
    done = directory / "comparison_centred.json"
    if done.is_file():
        print(f"  {scenario} {seed}: centred arm already on disk", flush=True)
        return json.loads(done.read_text())

    walk_comparison = directory / "comparison.json"
    pinned_theta_path = directory / "pinned" / "theta.npy"
    for required in (walk_comparison, pinned_theta_path, directory / "pinned" / "slots.parquet"):
        if not required.is_file():
            raise SystemExit(
                f"{required} is missing; the centred arm is read against the walk "
                "arm's persisted null, so run this script without --drift-model first"
            )
    walk = json.loads(walk_comparison.read_text())

    observations, shared = _world_setup(scenario, seed, data_root=data_root)
    print(f"  {scenario} {seed}: centred arm", flush=True)
    centred = fit_netcal(
        observations,
        **shared,
        **_arm_config(
            drift_model="centred",
            drift_spectrum=True,
            drift_settle=True,
            checkpoint_dir=str(directory / "centred" / "checkpoint"),
        ),
    )
    _persist(centred, directory / "centred")

    _check_same_grid_as_pinned(centred, directory)
    theta_pinned = np.load(pinned_theta_path)
    if theta_pinned.shape != np.asarray(centred.theta).shape:
        raise SystemExit(
            f"the persisted pinned theta has {theta_pinned.shape} entries and the "
            f"centred fit wants {np.asarray(centred.theta).shape}; the grids disagree"
        )
    _check_pinned_is_shared(theta_pinned, centred.inputs, centred.static)

    print(f"  {scenario} {seed}: projecting the truth into centred coordinates", flush=True)
    projected = proj.theta_from_truth(
        scenario, seed, centred.inputs, centred.layout, centred.static, root=data_root
    )
    theta_truth, kappa = proj.profile_log_kappa0(
        lambda v: nw.composite_loglik(v, centred.inputs, centred.layout, centred.static),
        projected.theta,
        centred.layout,
    )
    projected.slots.to_parquet(directory / "projection_slots_centred.parquet", index=False)

    # Everything evaluated under the centred arm's own inputs and activity map.
    # ``layout`` travels with its own theta: the pinned vector is evaluated under a
    # *frozen* centred layout, which ``_check_pinned_is_shared`` has just shown is
    # the walk's frozen layout to the bit.
    frozen = nw.layout_for(centred.inputs, freeze_drift=True, drift_model="centred")
    table = {
        "centred__under_centred": _objectives(
            centred.theta, centred.inputs, centred.layout, centred.static
        ),
        "pinned__under_centred": _objectives(theta_pinned, centred.inputs, frozen, centred.static),
        "truth__under_centred": _objectives(
            theta_truth, centred.inputs, centred.layout, centred.static
        ),
    }
    # The null's likelihood under **its own** fit, which is what ``delta_profiled``
    # has always meant.  It is a number the walk run already computed and committed,
    # and it is layout-free by the check above, so reading it is not an
    # approximation of refitting -- it is the same quantity.
    pinned_own = float(walk["objectives"]["pinned__under_pinned"]["likelihood"])

    spectrum = dict(centred.meta.get("drift_spectrum") or {})
    d_eff = float(spectrum.get("d_eff", float("nan")))
    expected = 0.5 * d_eff
    profiled = table["centred__under_centred"]["likelihood"] - pinned_own
    common = (
        table["centred__under_centred"]["likelihood"] - table["pinned__under_centred"]["likelihood"]
    )
    penalized_common = (
        table["centred__under_centred"]["penalized"] - table["pinned__under_centred"]["penalized"]
    )

    walk_meta = json.loads((directory / "free" / "meta.json").read_text())
    result = {
        "scenario": scenario,
        "seed": seed,
        "arm": "centred",
        "d_eff": d_eff,
        "expected_gain": expected,
        "delta_profiled": profiled,
        "delta_common": common,
        "delta_penalized_common": penalized_common,
        "ratio_profiled": profiled / expected if expected > 0 else float("nan"),
        "ratio_common": common / expected if expected > 0 else float("nan"),
        "truth_minus_pinned_likelihood": (
            table["truth__under_centred"]["likelihood"]
            - table["pinned__under_centred"]["likelihood"]
        ),
        "log_kappa0_profiled": kappa["log_kappa0"],
        "projection_readable": bool(projected.readable),
        "projection": projected.meta,
        # The walk's numbers travel in the same row, so the comparison exists in
        # one place and no reader has to join two tables by hand.
        **{f"centred_{k}": v for k, v in _mode_diagnostics(centred.meta).items()},
        **{f"walk_{k}": v for k, v in _mode_diagnostics(walk_meta).items()},
        "walk_d_eff": walk.get("d_eff"),
        "walk_delta_profiled": walk.get("delta_profiled"),
        "walk_delta_common": walk.get("delta_common"),
        "walk_ratio_profiled": walk.get("ratio_profiled"),
        "walk_ratio_common": walk.get("ratio_common"),
        "objectives": table,
        "pinned_likelihood_under_pinned": pinned_own,
    }
    directory.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(result, indent=2, default=str) + "\n")
    walk_ratio = float(walk.get("ratio_profiled", float("nan")))
    print(
        f"  {scenario} {seed}: centred grad_max {result['centred_mode_grad_max']:,.0f} "
        f"against the walk's {result['walk_mode_grad_max']:,.0f}; ratio "
        f"{result['ratio_profiled']:,.0f}x against {walk_ratio:,.0f}x",
        flush=True,
    )
    return result


def _composite_multiplicity(directory: Path) -> dict:
    """How many times the composite objective reuses each observation.

    ``d_eff / 2`` is a Wilks-style expectation, and Wilks assumes a genuine
    likelihood.  This objective is a **pairwise composite** one: every observer-day
    enters once per co-observing partner, so a single datum is counted many times
    and the log-likelihood ratio is inflated accordingly.  The honest correction is
    the Godambe sandwich ``tr(H^-1 J)``, which needs the variability matrix ``J``
    and has not been computed.  The reuse count is the natural upper bound on that
    correction -- if every pair term carrying a given datum moved together, the
    inflation would be exactly this factor; if they were independent it would be
    1 -- so deflating by it is the most aggressive defensible discount, reported as
    a **post-hoc sensitivity** and never as part of the pre-committed rule.
    """
    meta = json.loads((directory / "free" / "meta.json").read_text())
    slots = pd.read_parquet(directory / "free" / "slots.parquet")
    observer_days = float(slots["n_days"].sum())
    pair_observations = float(meta.get("n_pair_observations") or 0.0)
    return {
        "n_observer_days": observer_days,
        "n_pair_observations": pair_observations,
        "pair_multiplicity": pair_observations / observer_days if observer_days else float("nan"),
    }


def _merge_summary(flat: pd.DataFrame, path: Path = SUMMARY) -> pd.DataFrame:
    """Fold this run's rows into the committed table instead of replacing it.

    ``SUMMARY`` is one fixed path and used to be written with only the rows from
    the current invocation, so ``--scenario S9`` would have destroyed the
    committed S7 table -- and with it the numbers the published report quotes.
    Rows are keyed on ``(scenario, seed)``: the ones this run produced replace
    their own previous values and leave every other scenario untouched, which is
    also what makes the paired S7/S9 table exist without a second file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = flat
    if path.is_file():
        previous = pd.read_csv(path)
        if {"scenario", "seed"} <= set(previous.columns):
            fresh = set(zip(flat["scenario"], flat["seed"].astype(int), strict=False))
            keep = [
                (s, int(d)) not in fresh
                for s, d in zip(previous["scenario"], previous["seed"], strict=False)
            ]
            merged = pd.concat([previous[keep], flat], ignore_index=True)
    merged = merged.sort_values(["scenario", "seed"]).reset_index(drop=True)
    merged.to_csv(path, index=False)
    return merged


def verdict(table: pd.DataFrame) -> dict:
    """The pre-committed rule, applied without choosing afterwards."""
    ratios = table[["ratio_profiled", "ratio_common"]].to_numpy(dtype=float)
    worst = float(np.nanmin(ratios))
    best = float(np.nanmax(ratios))
    if best <= OPTIMIZER_CEILING:
        reading = "optimizer"
    elif worst > MISSPECIFICATION_FLOOR:
        reading = "misspecification"
    else:
        reading = "between: report and re-plan"
    return {
        "ratio_min": worst,
        "ratio_max": best,
        "optimizer_ceiling": OPTIMIZER_CEILING,
        "misspecification_floor": MISSPECIFICATION_FLOOR,
        "reading": reading,
        "readings_agree": bool((ratios[:, 0] > MISSPECIFICATION_FLOOR).all())
        == bool((ratios[:, 1] > MISSPECIFICATION_FLOOR).all()),
    }


def centred_verdict(table: pd.DataFrame) -> dict:
    """The pre-committed primary rule, applied without choosing afterwards.

    Read on the **S7 pair only**, and the reason is stated here rather than
    discovered later: S7's truth has no drift at all, and its two walk seeds define
    the 22,242/39,749 plateau the question is about.  S9's walk values are 13,410
    and 619,287 -- a 46x spread -- so that pair cannot carry a rule phrased as a
    factor.

    The *minimum* factor across the pair is what the rule reads, which is how
    "both seeds" is enforced: one seed moving ten-fold and the other not moving is
    not the ridge having been the obstruction.
    """
    s7 = table[table["scenario"] == "S7"]
    if s7.empty:
        return {"reading": "not applicable: the rule is read on S7", "n_cells": 0}
    factors = s7["walk_mode_grad_max"].to_numpy(dtype=float) / s7["centred_mode_grad_max"].to_numpy(
        dtype=float
    )
    worst = float(np.nanmin(factors))
    if worst >= GRAD_MAX_BROKEN:
        reading = "the ridge was the obstruction at scale"
    elif worst >= GRAD_MAX_NO_EFFECT:
        reading = "partial: one obstruction among others -- report and re-plan"
    elif worst >= 1.0 / GRAD_MAX_NO_EFFECT:
        reading = "the ridge is not the obstruction at scale"
    else:
        reading = "worse: re-centring moved the fit further from a mode"
    return {
        "n_cells": int(len(s7)),
        "grad_max_factor_min": worst,
        "grad_max_factor_max": float(np.nanmax(factors)),
        "grad_max_factors": [float(f) for f in factors],
        "broken_threshold": GRAD_MAX_BROKEN,
        "no_effect_threshold": GRAD_MAX_NO_EFFECT,
        "reading": reading,
        # Confirmatory, and reported whatever the primary says.
        "ratio_profiled_walk": [float(v) for v in s7["walk_ratio_profiled"]],
        "ratio_profiled_centred": [float(v) for v in s7["ratio_profiled"]],
        "delta_profiled_walk": [float(v) for v in s7["walk_delta_profiled"]],
        "delta_profiled_centred": [float(v) for v in s7["delta_profiled"]],
        "d_eff_walk": [float(v) for v in s7["walk_d_eff"]],
        "d_eff_centred": [float(v) for v in s7["d_eff"]],
        # The honesty clause, in the output rather than only in the prose: the
        # ratio moves when either Delta or ``d_eff`` moves, and ``d_eff`` is not
        # invariant under re-centring -- it fell 4.30% on the 30-observer worlds.
        "note": (
            "d_eff is not invariant under re-centring; read Delta and d_eff "
            "separately, never the ratio alone"
        ),
        "anti_trap_thresholds": {
            "partial_spearman": RECOVERY_VETO_PARTIAL_SPEARMAN,
            "attenuation": RECOVERY_VETO_ATTENUATION,
            "read_by": "scripts/analyse_drift_absorption.py --arm centred --scenario S9",
        },
    }


def _detach(argv: list[str], scenario: str) -> int:
    """Re-launch detached, so a disconnected session does not kill the run.

    The log is **per scenario**: a single shared path meant an S9 run rotated the
    S7 log out from under a reader who was still following it.
    """
    log = Path(ROOT) / scenario / "run.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        log.replace(log.with_suffix(".log.previous"))
    command = [sys.executable, "-u", str(Path(__file__).resolve())] + [
        a for a in argv if a != "--detach"
    ]
    with open(log, "wb") as handle:
        process = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "JAX_PLATFORMS": "cpu"},
            cwd=str(Path(__file__).resolve().parents[1]),
        )
    print(f"detached as pid {process.pid}; log at {log}")
    return 0


def _run_centred(args, seeds: list[int]) -> int:
    """The centred arm's own pass, kept off the walk arm's code path on purpose.

    The walk's reporting block applies a rule about noise absorption and a
    composite-multiplicity sensitivity that belong to that arm's question.  This
    arm's question -- does re-centring move the fit toward a mode -- is read by
    :func:`centred_verdict`, and its table goes to ``CENTRED_SUMMARY`` so the
    baseline it is measured against cannot be overwritten by the measurement.
    """
    rows = []
    for seed in seeds:
        if args.report:
            done = Path(args.out) / args.scenario / f"seed-{seed}" / "comparison_centred.json"
            if done.is_file():
                rows.append(json.loads(done.read_text()))
            continue
        rows.append(run_world_centred(args.scenario, seed, root=args.out, data_root=args.data_root))
    if not rows:
        raise SystemExit("no centred arm on disk to report")

    table = pd.DataFrame(rows)
    # **Per-process by request, because the grid runs one cell per process.**  Four
    # fits writing one CSV is a silent race -- the same bug the ridge harness hit
    # when its directions and pricing tables were module constants.  Each fitting
    # process is given its own path and the committed table is written once, by a
    # single ``--report`` pass over the per-cell JSONs that are the real output.
    flat = _merge_summary(
        table.drop(columns=[c for c in ("objectives", "projection") if c in table]),
        path=Path(args.summary),
    )
    columns = [
        c
        for c in (
            "scenario",
            "seed",
            "walk_mode_grad_max",
            "centred_mode_grad_max",
            "walk_n_nonpositive",
            "centred_n_nonpositive",
            "walk_delta_profiled",
            "delta_profiled",
            "walk_d_eff",
            "d_eff",
            "walk_ratio_profiled",
            "ratio_profiled",
        )
        if c in flat
    ]
    print("\n" + flat[columns].to_string(index=False))
    reading = centred_verdict(flat)
    # The walk arm's own 10x/100x rule, applied to the centred ratios unchanged,
    # as the confirmatory reading.  On S9 it does not apply, for the reason the
    # walk path already states: a large ratio there is partly correct recovery.
    if args.scenario == "S7":
        reading["noise_absorption_rule"] = verdict(table)
    print("\nverdict:", json.dumps(reading, indent=2, default=str))
    print(f"\nwrote {args.summary}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="S7")
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--report", action="store_true", help="read what is on disk and stop")
    parser.add_argument(
        "--summary",
        type=Path,
        default=CENTRED_SUMMARY,
        help="where the centred arm's table goes; give each parallel process its own",
    )
    parser.add_argument(
        "--drift-model",
        choices=("walk", "centred"),
        default="walk",
        help=(
            "walk reproduces the committed baseline exactly; centred fits only the "
            "free arm and reads the null off the walk's persisted pinned fit"
        ),
    )
    args = parser.parse_args(argv)

    if args.detach:
        return _detach(argv, args.scenario)

    seeds = args.seeds
    if seeds is None:
        seeds = [
            int(cell.name.split("-")[1])
            for cell in sorted((args.data_root / args.scenario).glob("seed-*"))
        ]
    if not seeds:
        raise SystemExit(f"no {args.scenario} world on disk; run generate_benchmark.py first")

    if args.drift_model == "centred":
        return _run_centred(args, seeds)

    rows = []
    for seed in seeds:
        if args.report:
            done = Path(args.out) / args.scenario / f"seed-{seed}" / "comparison.json"
            if done.is_file():
                rows.append(json.loads(done.read_text()))
            continue
        rows.append(run_world(args.scenario, seed, root=args.out, data_root=args.data_root))

    if not rows:
        raise SystemExit("nothing on disk to report")
    for row in rows:
        cell = Path(args.out) / row["scenario"] / f"seed-{int(row['seed'])}"
        try:
            row.update(_composite_multiplicity(cell))
        except (OSError, KeyError, ValueError):
            continue
        for column in ("ratio_profiled", "ratio_common"):
            if row.get("pair_multiplicity"):
                row[f"{column}_deflated"] = row[column] / row["pair_multiplicity"]
    table = pd.DataFrame(rows)
    this_run = table.drop(columns=[c for c in ("objectives", "projection") if c in table])
    flat = _merge_summary(this_run)
    print(
        "\n"
        + flat[
            [
                c
                for c in (
                    "scenario",
                    "seed",
                    "d_eff",
                    "expected_gain",
                    "delta_profiled",
                    "delta_common",
                    "ratio_profiled",
                    "ratio_common",
                    "projection_readable",
                )
                if c in flat
            ]
        ].to_string(index=False)
    )
    # The verdict is read on **this run's scenario only**.  The pre-committed
    # 10x/100x rule prices a gain against what a drift block absorbing *noise
    # alone* would get, which is the right question only where the truth has no
    # drift.  On a world that really drifts, a large ratio is partly correct
    # recovery, so pooling scenarios here would produce a number that means
    # nothing.  ``flat`` is the merged table and is for the CSV, not the rule.
    reading = verdict(this_run)
    reading["scenario"] = args.scenario
    if args.scenario != "S7":
        reading["rule_applies"] = False
        reading["why"] = (
            "the noise-absorption rule prices a gain against a drift-free truth; "
            f"{args.scenario} has real drift, so read it with the recovery rule instead"
        )
    if "ratio_profiled_deflated" in this_run:
        # Deliberately outside ``verdict``: the rule was fixed before the
        # measurement and is applied to the raw ratios.  This is what the same
        # thresholds would say under the most aggressive defensible discount.
        deflated = this_run[["ratio_profiled_deflated", "ratio_common_deflated"]].to_numpy(
            dtype=float
        )
        reading["sensitivity_post_hoc"] = {
            "pair_multiplicity": float(np.nanmean(this_run["pair_multiplicity"])),
            "ratio_min": float(np.nanmin(deflated)),
            "ratio_max": float(np.nanmax(deflated)),
            "excludes_optimizer_reading": bool(np.nanmin(deflated) > OPTIMIZER_CEILING),
            "all_above_misspecification_floor": bool(np.nanmin(deflated) > MISSPECIFICATION_FLOOR),
        }
    print("\nverdict:", json.dumps(reading, indent=2))
    print(f"\nwrote {SUMMARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
