#!/usr/bin/env python
"""Does the drift estimator work on worlds whose drift we planted ourselves?

**The test report 15 should have run and did not.** It measured observer drift on
the real record at ``mu_sigma = -3.42`` and checked the estimator against
``simulate_pairs`` -- a toy that generates pair ratios directly.  That toy
bypasses almost everything the estimator actually runs through: detection,
splitting, MNAR omission, day matching, overlap-graph construction, the activity
control.  An estimator can be correct on the toy and wrong as deployed.

Two synthetic worlds already on disk exercise the whole pipeline, and their drift
is known exactly because the generator planted it:

``S7``
    ``drift_sigma = 0`` for all 374 observers and **zero breaks**.  The null.  A
    positive slope here means the real-record measurement is an artifact of the
    pipeline rather than a property of the record, and report 15 is withdrawn.
``S9``
    a known per-observer ``drift_sigma`` (rms **0.1640**, ``mu_sigma = -1.808``)
    **plus 54 breaks**, 28 of them undocumented.  Calibration, dynamic range, and
    -- because no gradual-drift estimator can separate a jump from drift -- the
    first measurement of how much undocumented jumps contaminate the number.

The estimator runs unchanged: a world's ``observations.parquet`` carries exactly
``station, date_ord, groups``, which is what ``build_overlap_graph`` and
``pair_table`` consume on the real record.  Only the activity covariates differ --
``areas`` is built from the real reference surveys and means nothing on a
synthetic Sun, so ``none`` and ``network`` are used and the omission is recorded.

**What it found, 2026-12-04.**  V1 passed on one S7 seed (0 of 200 bootstrap
draws finite) and reported sigma up to 0.0250 on the other, against the real
record's 0.0327 -- a false-positive floor worth about three quarters of the
signal.  V2 **failed in the direction nobody expected**: S9 came back at
0.31-0.44 of its planted truth rather than above it.  The cause is not the
estimator.  The model's ``sigma_o`` is the innovation sd of **log acuity
threshold** (``log_T = log_threshold + drift``, ``network.py``), while this
measures ``log(sum count_a) - log(sum count_b)`` -- **log count**.  The two
differ by ``d log k / d log T``, the elasticity of the detection table, which
report 15 never applied.  So every ``mu_sigma`` this script writes is a
**count-space** number and must be converted before it is compared to
``DRIFT_LOG_SIGMA_MEAN``.  See report 17.

**The forward route, added 2026-12-05 (``--forward``).**  Everything above is
the *inverse* route: count-space variogram, then a conversion factor.  The
constant the repo actually declares came from the **forward** route --
``match_scale`` plants a walk of a candidate scale, pushes it through the
detection table and matches the variogram -- and that route had never been run
on a world whose truth was planted.  ``--forward`` runs it on the same ladder,
against gates **G-F1** (recovery), **G-F2** (the resolvable floor, measured and
committed first) and **G-F3** (the null).  It writes its own files and does not
touch ``step3_drift_validation.csv``.

Usage::

    taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py
    # the forward route: the floor first, committed, then the rungs
    taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py \
        --forward --floor-only
    taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py \
        --forward
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_drift_conversion import MU_GRID, MU_GRID_LINEAR  # noqa: E402
from measure_observer_overlap_drift import MIN_STATION_DAYS, network_activity  # noqa: E402

from gn_next_gen.benchmark import store  # noqa: E402
from gn_next_gen.benchmark.drift_forward import clipped_share, forward_inputs  # noqa: E402
from gn_next_gen.config import load_run_config  # noqa: E402
from gn_next_gen.graph.drift_conversion import (  # noqa: E402
    ForwardMatch,
    forward_indices,
    forward_variogram,
    match_scale,
    pair_noise_variance,
    with_year_level_variance,
)
from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    COHORTS,
    MAX_LAG,
    MIN_PAIRED_DAYS,
    MIN_YEARS,
    bootstrap_sigma,
    control_for_activity,
    quadratic_share,
    variogram,
    yearly_log_ratios,
)
from gn_next_gen.graph.overlap import build_overlap_graph, pair_table  # noqa: E402
from gn_next_gen.models.network import (  # noqa: E402
    DRIFT_LINEAR_T_FLOOR_MSH,
    THRESHOLD_HI_MSH,
    THRESHOLD_LO_MSH,
)
from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"

#: The worlds, and what each is for.  Seeds are read from disk rather than listed,
#: so a world generated with a third seed is picked up without editing this.
WORLDS: tuple[str, ...] = ("S7", "S11", "S12", "S13", "S9")

#: The linear-step ladder, under ``--drift-model linear_step`` (ADR-016).  **S7 is
#: the null for both**: a world with no drift and no breaks has no acuity change
#: to attribute, whichever space the walk would have been taken in, so the two
#: ladders share a null rather than each having one.
LINEAR_WORLDS: tuple[str, ...] = ("S7", "L1", "L2", "L3", "L4")

#: Which ``mu`` grid and which planted truth each drift model reads.  ``mu`` is
#: ``log sigma`` in log-threshold units under ``walk`` and **log MSH per
#: sqrt-year** under ``linear_step``, and the two are not comparable -- which is
#: ADR-014 rule 1, enforced by never putting them in one column.
DRIFT_MODEL_GRID = {"walk": MU_GRID, "linear_step": MU_GRID_LINEAR}

#: What the real record reads **in count space**, for the dynamic-range check.
#: Not comparable to ``DRIFT_LOG_SIGMA_MEAN``; see the module docstring.
REAL_RECORD_MU = -3.420452

#: **G-C1, pre-committed.**  How far the recovered scale may sit from the planted
#: one, in ``mu``, after the ladder's own conversion factor is applied.
#:
#: Derived, not chosen: S9 is the one world with a non-zero truth and two seeds,
#: and its two readings are -2.9530 and -2.7608 -- a seed-to-seed spread of
#: **0.192** in ``mu`` (``step3_drift_validation.csv``, written 2026-12-04 before
#: any ladder rung existed).  The bar is that spread rounded to the resolution
#: the forward scan can express, which is 0.1; 0.2 is also exactly twice that
#: resolution, so the two derivations agree and neither was fitted to a result.
#: ADR-013 rules 1 and 2.
LADDER_TOLERANCE = 0.20

#: **G-C2, pre-committed.**  The ladder's recovered-against-planted regression
#: must have a slope significantly above zero -- otherwise the estimator is not
#: measuring the planted drift at all and no conversion factor exists to find.
LADDER_MIN_SLOPE = 0.0

#: **G-F1, pre-committed.**  The forward route's bar, on every rung that sits
#: above its own world's resolvable floor.  Deliberately the *same* number and
#: the same derivation as G-C1: the two routes answer the same question in the
#: same units, so a different bar for each would be a bar chosen per result.
#:
#: **It governs the linear-step ladder unchanged**, which is a choice with a
#: reason rather than an oversight.  ``mu`` is ``log scale`` in both spaces, so
#: 0.20 means "within 22%" in either, and the bar was derived from the log
#: ladder's seed-to-seed spread before any linear rung existed -- which is the
#: property ADR-013 rule 2 asks for.  Deriving a second bar from the linear
#: ladder's own spread would be fitting the bar to the result it has to judge.
#: That spread is reported after the run, as a check on the bar's size, never as
#: its source.
FORWARD_TOLERANCE = LADDER_TOLERANCE

#: **G-F1b, added 2026-12-13.**  The share of a ladder's rungs that must come
#: back *resolved* -- see :func:`score_ladder` for what that means -- before the
#: pass rate over the resolved ones says anything.
#:
#: Without it, separating "unresolved" from "wrong" is a loophole: a scan that
#: resolved nothing would have no failures and the gate would read as passed.
#: Half is the point at which a ladder resolves fewer rungs than it misses, and
#: a ladder that does that has not calibrated a conversion whatever its passing
#: subset looks like.
#:
#: **Set after the readings existed** (ADR-013 rule 2 disclosure).  What it
#: admits and rejects, over every arm on disk: the Poisson arm resolves 1 of 8
#: and is rejected, which is a sharper verdict on it than the 0-of-8 pass count
#: it had before; the two ``measured+white`` ladders resolve 6 of 8 and the
#: ``measured`` log ladder 8 of 8, and all three are admitted.
RESOLVED_MIN_SHARE = 0.5

#: Replicates per node of the forward scan.  The scan's own noise is measured
#: rather than assumed (``match_scale`` refits the best node with a fresh seed),
#: so this trades runtime against how narrow the profile interval can get.
N_REPLICATES = 200

#: One seed for every forward scan, so a rung's reading does not move with the
#: order the worlds happen to be visited in.
FORWARD_SEED = 20261205

#: Offset for the zero-drift reference curve, far enough from ``FORWARD_SEED``
#: and from the ``+ i`` the scan adds per node that no node shares its stream.
FLOOR_SEED_OFFSET = 777_000

#: The acuity clip the matcher imposes.  The **generator does not clip**, so
#: ``clipped_share`` is reported per world: if it is not zero the two are
#: simulating different walks and the gap is not the estimator's.
CLIP = (float(np.log(THRESHOLD_LO_MSH)), float(np.log(THRESHOLD_HI_MSH)))


def seeds_on_disk(scenario: str) -> list[int]:
    """Every complete realization of a scenario, read rather than listed."""
    directory = store.BENCHMARK_ROOT / scenario
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("seed-*")):
        seed = int(path.name.split("-")[1])
        if store.is_complete(scenario, seed):
            found.append(seed)
    return found


def known_truth(scenario: str, seed: int, drift_model: str = "walk") -> dict:
    """The planted drift, read from the sealed half, in the model's own space.

    Under ``walk``, ``drift_sigma`` is per observer and the estimator returns an
    rms over the pairs it kept, so the rms over observers is the comparable
    summary.  Breaks are counted because they are the one thing that can inflate
    the estimate without being drift, and S9 has 54 of them.

    Under ``linear_step`` the planted truth is a **single** scale in MSH per
    sqrt-year, and ``drift_sigma`` is that scale divided by each observer's own
    threshold.  So it is recovered by multiplying back -- ``sigma_o * max(T_o,
    floor)`` -- which has to come out the same for every drifting observer.  It
    is read rather than taken from the scenario table on purpose: that is a check
    that the world on disk carries the truth the scenario asked for, and it
    catches a floor mismatch, which would otherwise show up as a scale error in
    the recovery and be blamed on the estimator.

    The driftless anchor is excluded from that multiply-back; it is in the
    population (ADR-003 pins it) but it plants nothing.
    """
    parameters = store.read_sealed_parameters(scenario, seed)
    breaks = store.read_sealed_breaks(scenario, seed)
    if breaks is None:
        breaks = pd.DataFrame(columns=["station", "date_ord", "jump", "documented"])
    sigma = parameters["drift_sigma"].to_numpy(dtype=float)
    rms = float(np.sqrt(np.mean(sigma**2)))
    truth = {
        "n_observers": int(len(parameters)),
        "true_sigma_rms": rms,
        "true_mu_sigma": float(np.log(rms)) if rms > 0 else float("nan"),
        "true_sigma_max": float(sigma.max()),
        "n_breaks": int(len(breaks)),
        "n_breaks_undocumented": int((~breaks["documented"]).sum()) if len(breaks) else 0,
    }
    if drift_model != "linear_step":
        return truth

    threshold = parameters["base_threshold_msh"].to_numpy(dtype=float)
    drifting = sigma > 0
    scales = sigma[drifting] * np.maximum(threshold[drifting], DRIFT_LINEAR_T_FLOOR_MSH)
    distinct = np.unique(np.round(scales, 9))
    if len(distinct) > 1:
        raise ValueError(
            f"{scenario} seed {seed} plants {len(distinct)} distinct linear scales "
            f"({distinct.min():.4f}-{distinct.max():.4f} MSH per sqrt-year); the floor "
            f"the world was built with is not {DRIFT_LINEAR_T_FLOOR_MSH}"
        )
    sigma_lin = float(distinct[0]) if len(distinct) else 0.0
    truth["true_sigma_lin_msh"] = sigma_lin
    truth["true_mu_sigma"] = float(np.log(sigma_lin)) if sigma_lin > 0 else float("nan")
    return truth


def world_pairs(
    scenario: str, seed: int, graph_options: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The matched-pair table for a synthetic world, built exactly as the record's.

    No anchor rows are concatenated: a benchmark world is self-contained, and the
    estimator never reads an anchor anyway -- it works on ratios within an edge.

    ``table.edges`` travels with the pairs because ``pairs["edge"]`` is a
    positional index into it and not a pair of station ids.  Without it there is
    no way back from an edge-year to the two observers it belongs to, which is
    what the forward route needs and what this function used to throw away.
    """
    observations = store.read_observations(scenario, seed)
    network = observations[["date_ord", "station", "groups"]].copy()
    graph = build_overlap_graph(network, **graph_options)
    table = pair_table(network, graph, collapse=True)
    pairs = pd.DataFrame(
        {
            "edge": table.edge,
            "year": table.year,
            "count_a": table.count_a,
            "count_b": table.count_b,
            "weight": table.weight,
        }
    )
    return pairs, network, table.edges


def resolvable_floor(
    inputs,
    *,
    weights: np.ndarray,
    max_lag: int,
    n_replicates: int,
    seed: int,
    mu_grid: np.ndarray,
    noise_variance: np.ndarray | None = None,
    mode: str = "log",
    floor_msh: float | None = None,
) -> tuple[ForwardMatch, np.ndarray]:
    """**G-F2**: the smallest declared scale this world can tell from no drift.

    Measured with the instrument that is about to be read, not with a separate
    statistic: simulate the world's **own** zero-drift variogram, hand it to
    :func:`match_scale` as if it were an observation, and take the upper end of
    the interval the scan returns.  Every ``mu`` at or below that produced a
    curve the scan could not separate from no drift at all, so a rung planted
    there is unrecoverable *by this scan on this world* however good the
    estimator is.

    Returns the match and the zero-drift curve itself, because the second is the
    noise floor the observed curve has to be read against.

    Notes
    -----
    This depends on the world's calendar, its edge set, its year totals and its
    noise model -- not on anything observed -- so it is computable, and **is
    committed**, before any rung's own scan is run.  It is re-measured whenever
    the noise model moves, because a floor is a property of the instrument.  That
    ordering is the whole point: a floor measured afterwards could be moved until
    the rungs that missed fell below it.
    """
    rows = forward_indices(inputs.slots, inputs.edge_years)
    zero = forward_variogram(
        inputs.slots,
        inputs.edge_years,
        inputs.grid,
        0.0,
        max_lag=max_lag,
        n_replicates=n_replicates,
        seed=seed + FLOOR_SEED_OFFSET,
        clip=CLIP,
        noise_variance=noise_variance,
        rows=rows,
        mode=mode,
        floor_msh=floor_msh,
    )
    match = match_scale(
        inputs.slots,
        inputs.edge_years,
        inputs.grid,
        zero,
        mu_grid=mu_grid,
        max_lag=max_lag,
        n_replicates=n_replicates,
        seed=seed,
        clip=CLIP,
        weights=weights,
        noise_variance=noise_variance,
        mode=mode,
        floor_msh=floor_msh,
    )
    return match, zero


def score_ladder(frame: pd.DataFrame, tolerance: float = FORWARD_TOLERANCE) -> pd.DataFrame:
    """Sort a ladder's rungs into resolved-and-close, resolved-and-wrong, and silent.

    **Why this exists.**  G-F1 used to ask one question of every rung whose
    planted truth sat above the world's resolvable floor: is ``mu_hat`` within
    the bar?  That conflates two different outcomes.  A scan that returns a
    reading *at or below its own floor* has not measured the drift wrongly, it
    has reported that it cannot see any -- and scoring that as an error of 1.8
    reads as estimator bias when it is the estimator correctly declining.

    The distinction is not new here.  Report 18 already drew it, in these words,
    about the Poisson arm: seven of its eight rungs "read at or below their own
    floor: no measurement at all" (``check_step3_claims.py``).  What changes is
    that the gate now scores on it instead of noting it alongside.

    ``resolved`` is ``mu_lo > mu_floor``: the scan's own interval has to clear
    the floor.  Both quantities are interval endpoints -- ``mu_floor`` is the
    ``mu_hi`` of the scan fed the world's zero-drift curve -- so this compares
    like with like, where ``mu_hat > mu_floor`` compares a point estimate to one.
    A scan whose interval reaches down to the floor cannot tell its reading from
    no drift, whatever its point estimate does.

    **This was `mu_hat > mu_floor` for one commit, on 2026-12-13, and that was
    wrong.**  The point test was chosen as the stricter of the two, on the
    grounds that the interval test would flip a failing null to a pass.  That is
    a reason about how the result looks, not about which test is correct, and it
    had a cost that was not noticed at the time: the point test leaves one log
    ladder rung classed as resolved with an error of 1.533, and that rung was
    then the whole of a claim that the linear parameterization measures four
    times tighter than the log one.  Under this test the log ladder's worst
    resolved error is 0.336 against the linear ladder's 0.387 and the claim is
    withdrawn.  Picking a test for its optics costs accuracy in whichever
    direction the optics happen to point.

    Returns the frame with three columns added; it does **not** overwrite
    ``passes_gf1``, which keeps meaning what it meant when report 18's numbers
    were published.

    Parameters
    ----------
    frame
        Rungs, with ``mu_hat``, ``mu_floor``, ``abs_error`` and ``above_floor``.
    tolerance
        The bar on ``|error|``, over resolved rungs only.
    """
    scored = frame.copy()
    scored["resolved"] = scored["mu_lo"] > scored["mu_floor"]
    scored["outcome"] = np.where(
        ~scored["above_floor"],
        "not-scored",
        np.where(
            ~scored["resolved"],
            "unresolved",
            np.where(scored["abs_error"] <= tolerance, "pass", "fail"),
        ),
    )
    return scored


def ladder_verdict(scored: pd.DataFrame, tolerance: float = FORWARD_TOLERANCE) -> dict:
    """G-F1 as a dict: the pass rate, the resolved share, and whether both hold.

    Both halves are required.  The pass rate alone is the loophole
    :data:`RESOLVED_MIN_SHARE` exists to close -- a ladder that resolved one
    rung and got it right would read as 1 of 1.
    """
    rungs = scored[scored["above_floor"]]
    resolved = rungs[rungs["resolved"]]
    n_rungs, n_resolved = len(rungs), len(resolved)
    n_pass = int((resolved["outcome"] == "pass").sum())
    share = n_resolved / n_rungs if n_rungs else 0.0
    return {
        "n_rungs": n_rungs,
        "n_resolved": n_resolved,
        "n_unresolved": n_rungs - n_resolved,
        "n_pass": n_pass,
        "n_fail": n_resolved - n_pass,
        "resolved_share": share,
        "worst_resolved_error": (
            float(resolved["abs_error"].max()) if n_resolved else float("nan")
        ),
        "enough_resolved": bool(share >= RESOLVED_MIN_SHARE),
        "all_resolved_pass": bool(n_resolved > 0 and n_pass == n_resolved),
        "passes": bool(share >= RESOLVED_MIN_SHARE and n_resolved > 0 and n_pass == n_resolved),
        "tolerance": float(tolerance),
    }


def reading_of(args) -> str:
    """What to call this run's noise model, in one column."""
    return args.noise if args.white == "none" else f"{args.noise}+white"


def _write(path: Path, frame: pd.DataFrame, reading: str) -> None:
    """Replace this reading's rows and keep every other reading's.

    The gate moved twice because the model under it moved twice, so **all** the
    readings have to stay available (ADR-013 rule 5).  Keeping them in one file,
    told apart by the ``reading`` column, is what lets a claim check verify each
    of them rather than one and a pair of git revisions.
    """
    rows = frame
    if path.is_file():
        existing = pd.read_csv(path)
        if "reading" not in existing.columns:
            # The first two predate the column: poisson, then measured.
            existing["reading"] = existing.get("noise", "poisson")
        rows = pd.concat([existing[existing["reading"] != reading], frame], ignore_index=True)
    rows.to_csv(path, index=False, lineterminator="\n")


def run_forward(args, graph_options: dict, out: Path) -> int:
    """The forward route, on every rung -- **G-F1, G-F2, G-F3**.

    The inverse route is not re-run here and ``step3_drift_validation.csv`` is
    not rewritten: the two routes are separate measurements and mixing them into
    one pass would make a committed table move whenever this one is re-read.

    ``--noise measured`` (the default) builds the simulator's counting noise from
    :func:`pair_noise_variance` -- the floor measured on the days -- rather than
    from two independent Poisson draws.  ``--noise poisson`` reproduces the
    superseded reading of 2026-12-05, which is kept because the gate moved under
    the model and both readings have to survive (ADR-013 rule 5).  The two land
    in the same files, told apart by a ``noise`` column.

    One covariate, ``network``, and **no cohort axis at all.**  The plan that
    commissioned this named a cohort, and reading the code retired that: a
    cohort changes :class:`Variogram`'s *slope*, while ``match_scale`` matches
    its ``value`` curve, and ``"all"`` and ``"peredge"`` return the identical
    curve.  Running both would have been the same scan twice.
    """
    mu_grid = DRIFT_MODEL_GRID[args.drift_model]
    mode = "linear_step" if args.drift_model == "linear_step" else "log"
    floor_msh = DRIFT_LINEAR_T_FLOOR_MSH if mode == "linear_step" else None

    floors, rungs, curves, scans = [], [], [], []
    for scenario in args.worlds:
        for seed in seeds_on_disk(scenario):
            truth = known_truth(scenario, seed, args.drift_model)
            pairs, network, edges = world_pairs(scenario, seed, graph_options)
            ratios = yearly_log_ratios(pairs, min_paired_days=args.min_paired_days)
            controlled = control_for_activity(
                ratios,
                network_activity(network, min_station_days=args.min_station_days),
                min_years=args.min_years,
            )
            pooled = variogram(controlled, column="residual", max_lag=args.max_lag)
            inputs = forward_inputs(scenario, seed, controlled, edges)
            weights = pooled.n_pairs.astype(float)
            noise_variance, noise_meta = (None, {})
            year_level = float("nan")
            if args.noise == "measured":
                noise_variance, noise_meta = pair_noise_variance(
                    pairs, inputs.edge_years, inflation=args.inflation
                )
                if args.white == "intercept":
                    noise_variance, year_level = with_year_level_variance(
                        noise_variance, pooled.intercept
                    )
            print(
                f"\n{scenario} seed {seed}: {inputs.meta['n_edge_years']:,} of "
                f"{inputs.meta['n_edge_years_offered']:,} edge-years kept, "
                f"{inputs.meta['n_slots']:,} slots over "
                f"{inputs.meta['n_observers']} observers | truth sigma_rms="
                f"{truth['true_sigma_rms']:.4f} | noise {args.noise}"
                + (
                    f", {noise_meta['n_imputed']} rows imputed, measured/Poisson "
                    f"{noise_meta['pooled_measured_over_poisson']:.3f}"
                    if noise_meta
                    else ""
                )
                + (f", year-level term {year_level:.5f}" if np.isfinite(year_level) else ""),
                flush=True,
            )

            match, zero = resolvable_floor(
                inputs,
                weights=weights,
                max_lag=args.max_lag,
                n_replicates=args.n_replicates,
                seed=args.seed,
                mu_grid=mu_grid,
                noise_variance=noise_variance,
                mode=mode,
                floor_msh=floor_msh,
            )
            floor = float(match.mu_hi)
            # **The calibration check the floor cannot make.**  The floor above is
            # simulated-against-simulated, so it measures the scan's resolution and
            # nothing else.  This ratio is the other half: how far the simulator's
            # own counting-noise floor sits from the level the data actually show.
            # On a world with no planted drift the observed curve *is* the floor,
            # so a ratio far from 1 says the two are not the same instrument.
            sim_zero_level = float(np.mean(zero))
            observed_level = float(np.mean(pooled.value))
            share = clipped_share(scenario, seed, CLIP)
            print(
                f"  G-F2 floor {floor:+.3f} (scan on its own zero-drift curve "
                f"reads {match.mu_hat:+.3f}) | sim floor {sim_zero_level:.4f} vs "
                f"observed {observed_level:.4f} = {sim_zero_level / observed_level:.2f}x"
                f" | planted trajectory clipped {share:.2%}",
                flush=True,
            )
            floors.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "reading": reading_of(args),
                    "noise": args.noise,
                    "inflation": float(args.inflation),
                    "white": args.white,
                    "year_level_variance": year_level,
                    "n_noise_imputed": int(noise_meta.get("n_imputed", -1)),
                    "measured_over_poisson": float(
                        noise_meta.get("pooled_measured_over_poisson", np.nan)
                    ),
                    "mu_floor": floor,
                    "mu_floor_hat": float(match.mu_hat),
                    "mu_floor_lo": float(match.mu_lo),
                    "sim_zero_level": sim_zero_level,
                    "observed_level": observed_level,
                    "floor_ratio": sim_zero_level / observed_level,
                    "expected_white": float(pooled.expected_white),
                    "observed_intercept": float(pooled.intercept),
                    "clipped_share": share,
                    "sse_min": float(match.meta["sse_min"]),
                    "sse_noise": float(match.meta["sse_noise"]),
                    "n_replicates": int(args.n_replicates),
                    "mu_grid_lo": float(mu_grid.min()),
                    "mu_grid_hi": float(mu_grid.max()),
                    **{k: v for k, v in inputs.meta.items() if k not in ("scenario", "seed")},
                }
            )
            if args.floor_only:
                continue

            scan = match_scale(
                inputs.slots,
                inputs.edge_years,
                inputs.grid,
                pooled.value,
                mu_grid=mu_grid,
                max_lag=args.max_lag,
                n_replicates=args.n_replicates,
                seed=args.seed,
                clip=CLIP,
                weights=weights,
                noise_variance=noise_variance,
                mode=mode,
                floor_msh=floor_msh,
            )
            mu_true = truth["true_mu_sigma"]
            error = float(scan.mu_hat - mu_true) if np.isfinite(mu_true) else float("nan")
            above = bool(np.isfinite(mu_true) and mu_true > floor)
            print(
                f"  G-F1 mu_hat {scan.mu_hat:+.3f} [{scan.mu_lo:+.3f}, {scan.mu_hi:+.3f}] "
                f"vs mu_true {mu_true:+.3f}  error {error:+.3f}  "
                + (
                    "ABOVE floor"
                    if above
                    else (
                        "no planted drift -- G-F3, not G-F1"
                        if not np.isfinite(mu_true)
                        else "planted below the floor -- reported, not scored"
                    )
                ),
                flush=True,
            )
            curves.append(
                pd.DataFrame(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "reading": reading_of(args),
                        "noise": args.noise,
                        "lag": scan.lag,
                        "observed": np.asarray(pooled.value, dtype=float),
                        "simulated_zero": zero,
                        "simulated_at_hat": scan.simulated[int(np.argmin(scan.sse))],
                        "mu_hat": float(scan.mu_hat),
                        "n_pairs": pooled.n_pairs,
                    }
                )
            )
            scans.append(
                pd.DataFrame(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "reading": reading_of(args),
                        "noise": args.noise,
                        "mu": scan.mu_grid,
                        "sse": scan.sse,
                        "mu_true": mu_true,
                        "mu_floor": floor,
                    }
                )
            )
            rungs.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "reading": reading_of(args),
                    "noise": args.noise,
                    "drift_model": args.drift_model,
                    "mu_units": (
                        "log MSH per sqrt-year"
                        if mode == "linear_step"
                        else "log sigma, log-threshold"
                    ),
                    "inflation": float(args.inflation),
                    "white": args.white,
                    "year_level_variance": year_level,
                    "covariate": "network",
                    **truth,
                    "mu_true": mu_true,
                    "mu_hat": float(scan.mu_hat),
                    "mu_lo": float(scan.mu_lo),
                    "mu_hi": float(scan.mu_hi),
                    "mu_floor": floor,
                    "above_floor": above,
                    "error": error,
                    "abs_error": abs(error),
                    "passes_gf1": bool(above and abs(error) <= FORWARD_TOLERANCE),
                    "pinned_lo": bool(scan.mu_hat <= mu_grid.min() + 1e-9),
                    "pinned_hi": bool(scan.mu_hat >= mu_grid.max() - 1e-9),
                    "curvature_simulated": float(scan.curvature_at_hat),
                    "curvature_observed": float(scan.observed_curvature),
                    "sim_zero_level": sim_zero_level,
                    "observed_level": observed_level,
                    "floor_ratio": sim_zero_level / observed_level,
                    "sigma_count": float(pooled.sigma_rms),
                    "mu_count": float(pooled.mu_sigma),
                    "sse_min": float(scan.meta["sse_min"]),
                    "sse_noise": float(scan.meta["sse_noise"]),
                    "n_edges": int(inputs.meta["n_edges"]),
                    "n_observers": int(inputs.meta["n_observers"]),
                    "n_replicates": int(args.n_replicates),
                }
            )

    out.mkdir(parents=True, exist_ok=True)
    # A separate file per space, never a shared one told apart by a column: mu
    # means different things in the two and a reader averaging the column would
    # get a number with no units (ADR-014 rule 1).
    tag = "_linear" if mode == "linear_step" else ""
    floor_path = out / f"step3_forward_floor{tag}.csv"
    _write(floor_path, pd.DataFrame(floors), reading_of(args))
    print(f"\nwrote {floor_path}")
    if args.floor_only:
        return 0

    frame = score_ladder(pd.DataFrame(rungs))
    ladder_path = out / f"step3_forward_ladder{tag}.csv"
    _write(ladder_path, frame, reading_of(args))
    _write(
        out / f"step3_forward_curves{tag}.csv",
        pd.concat(curves, ignore_index=True),
        reading_of(args),
    )
    _write(
        out / f"step3_forward_scan{tag}.csv",
        pd.concat(scans, ignore_index=True),
        reading_of(args),
    )
    print(f"wrote {ladder_path} and its curves and scans")

    print("\n" + "=" * 72)
    null = frame[frame["true_sigma_rms"] == 0.0]
    scored = frame[frame["above_floor"]]
    if len(null):
        worst = null.loc[null["mu_hat"].idxmax()]
        verdict = "PASS" if (null["mu_hat"] <= null["mu_floor"] + 1e-9).all() else "FAIL"
        print(
            f"G-F3 null ({worst['scenario']}): largest mu_hat {float(worst['mu_hat']):+.3f} "
            f"against its own "
            f"floor {float(worst['mu_floor']):+.3f} -- {verdict}"
        )
    if len(scored):
        v = ladder_verdict(frame)
        print(
            f"G-F1: {v['n_pass']} of {v['n_resolved']} RESOLVED rungs within "
            f"{FORWARD_TOLERANCE:.2f}; |error| over those "
            f"{frame[frame['resolved'] & frame['above_floor']]['abs_error'].min():.3f}-"
            f"{v['worst_resolved_error']:.3f}"
        )
        print(
            f"G-F1b: {v['n_resolved']} of {v['n_rungs']} rungs resolved "
            f"({v['resolved_share']:.0%}, bar {RESOLVED_MIN_SHARE:.0%}) -- "
            f"{v['n_unresolved']} read at or below their own floor and measured nothing"
        )
        print(f"G-F1 overall: {'PASS' if v['passes'] else 'FAIL'}")
        # The pre-2026-12-13 scoring, kept so report 18's numbers stay checkable
        # against the gate as it stood when they were published.
        print(
            f"      (old scoring, every scored rung alike: "
            f"{int(scored['passes_gf1'].sum())} of {len(scored)})"
        )
        print(
            f"      {int(scored['pinned_lo'].sum())} of {len(scored)} pinned at the grid's "
            f"low edge ({mu_grid.min():+.1f}), where the scan expresses no measurement"
        )
    print(
        f"floor ratio (simulated zero-drift level / observed level): "
        f"{frame['floor_ratio'].min():.2f}-{frame['floor_ratio'].max():.2f}"
    )
    return 0


def run_rescore(path: Path) -> int:
    """Apply :func:`score_ladder` to a ladder already on disk, per reading.

    The scan's outputs -- ``mu_hat``, ``mu_floor``, ``abs_error`` -- are all the
    new scoring needs, so a stored ladder can be re-scored without re-running
    it.  That is the point: **the rule has to be applied to every ladder on
    disk, not only to the one it was written for.**  A scoring change tried out
    on one result and not on the others is fitted to that result, whatever its
    rationale says.

    Prints, and does not write: report 18's committed numbers stay as published,
    under the gate as it stood when they were published.
    """
    frame = pd.read_csv(path)
    print(f"{path}\n")
    for reading, group in frame.groupby("reading"):
        scored = score_ladder(group)
        v = ladder_verdict(scored)
        old = int(group[group["above_floor"]]["passes_gf1"].sum())
        print(
            f"  {reading:16s} resolved {v['n_resolved']}/{v['n_rungs']} "
            f"({v['resolved_share']:.0%})  within bar {v['n_pass']}/{v['n_resolved']}  "
            f"worst |err| over resolved {v['worst_resolved_error']:.3f}  "
            f"-> {'PASS' if v['passes'] else 'FAIL'}   (old scoring: {old}/{v['n_rungs']})"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step2_benchmark.yaml")
    parser.add_argument("--graph-config", default="configs/step3_network.yaml")
    parser.add_argument(
        "--drift-model",
        choices=["walk", "linear_step"],
        default="walk",
        help="which walk the scan plants, and so which space mu lives in. "
        "'walk' is the proportional one every released reading was taken under; "
        "'linear_step' plants a step constant in MSH (ADR-016) and reports mu in "
        "log MSH per sqrt-year. The two are not comparable and never share a file.",
    )
    parser.add_argument(
        "--worlds",
        nargs="+",
        default=None,
        help="default: the ladder matching --drift-model",
    )
    parser.add_argument("--min-years", type=int, default=MIN_YEARS)
    parser.add_argument("--min-paired-days", type=int, default=MIN_PAIRED_DAYS)
    parser.add_argument("--min-station-days", type=int, default=MIN_STATION_DAYS)
    parser.add_argument("--max-lag", type=int, default=MAX_LAG)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--out", default=str(DATA))
    parser.add_argument(
        "--forward",
        action="store_true",
        help="run the forward matcher instead of the inverse route; writes its own "
        "files and leaves step3_drift_validation.csv alone",
    )
    parser.add_argument(
        "--floor-only",
        action="store_true",
        help="with --forward: measure G-F2's resolvable floor and stop, so the floor "
        "is committed before any rung is scanned against it",
    )
    parser.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="re-score a ladder CSV already on disk under the current G-F1 and stop. "
        "Prints and writes nothing, so published numbers stay as published.",
    )
    parser.add_argument("--n-replicates", type=int, default=N_REPLICATES)
    parser.add_argument("--seed", type=int, default=FORWARD_SEED)
    parser.add_argument(
        "--noise",
        choices=["measured", "poisson"],
        default="measured",
        help="the simulator's counting-noise model. 'measured' reads the floor off "
        "the days; 'poisson' is the superseded independent-Poisson one, kept so the "
        "2026-12-05 reading can be reproduced.",
    )
    parser.add_argument(
        "--inflation",
        type=float,
        default=1.0,
        help="serial-correlation correction on the measured floor; "
        "scripts/measure_serial_inflation.py measures it.",
    )
    parser.add_argument(
        "--white",
        choices=["none", "intercept"],
        default="none",
        help="add the white year-level term, calibrated to the observed variogram's "
        "own intercept. It spends the intercept as evidence and makes the scan a "
        "slope matcher, so it is off unless asked for.",
    )
    args = parser.parse_args(argv)
    if args.rescore is not None:
        return run_rescore(args.rescore)
    if args.worlds is None:
        args.worlds = list(LINEAR_WORLDS if args.drift_model == "linear_step" else WORLDS)
    if args.drift_model == "linear_step" and not args.forward:
        parser.error(
            "--drift-model linear_step is a forward-route measurement; the inverse "
            "route's conversion is scripts/measure_drift_conversion.py --drift-model "
            "linear_step, and writing a linear mu into step3_drift_validation.csv "
            "would put two spaces in one column"
        )

    graph_options = dict(load_run_config(args.graph_config).params["graph"])
    if args.forward:
        return run_forward(args, graph_options, Path(args.out))
    rows = []
    for scenario in args.worlds:
        for seed in seeds_on_disk(scenario):
            truth = known_truth(scenario, seed)
            pairs, network, _edges = world_pairs(scenario, seed, graph_options)
            ratios = yearly_log_ratios(pairs, min_paired_days=args.min_paired_days)
            print(
                f"\n{scenario} seed {seed}: {pairs['edge'].nunique():,} edges, "
                f"{len(ratios):,} (edge, year) ratios | truth sigma_rms="
                f"{truth['true_sigma_rms']:.4f}, breaks={truth['n_breaks']}",
                flush=True,
            )
            covariates = {
                "none": None,
                "network": network_activity(network, min_station_days=args.min_station_days),
            }
            for name, series in covariates.items():
                controlled = control_for_activity(ratios, series, min_years=args.min_years)
                if controlled.empty or controlled["edge"].nunique() < 10:
                    print(f"  {name:8s} too few edges after the control; skipped", flush=True)
                    continue
                for cohort in COHORTS:
                    result = variogram(
                        controlled, column="residual", max_lag=args.max_lag, cohort=cohort
                    )
                    lo = hi = float("nan")
                    finite = np.empty(0)
                    if args.n_boot:
                        draws = bootstrap_sigma(
                            controlled,
                            column="residual",
                            max_lag=args.max_lag,
                            n_boot=args.n_boot,
                            cohort=cohort,
                        )
                        finite = draws[np.isfinite(draws)]
                        if len(finite):
                            lo, hi = (float(x) for x in np.percentile(finite, [2.5, 97.5]))
                    share = quadratic_share(
                        controlled, column="residual", max_lag=args.max_lag, cohort=cohort
                    )
                    rows.append(
                        {
                            "scenario": scenario,
                            "seed": seed,
                            "covariate": name,
                            "cohort": cohort,
                            **truth,
                            "n_edges_used": result.n_edges,
                            "n_edges_offered": result.meta["n_edges_offered"],
                            "slope": result.slope,
                            "intercept": result.intercept,
                            "expected_white": result.expected_white,
                            "sigma_rms": result.sigma_rms,
                            "mu_sigma": result.mu_sigma,
                            "sigma_lo": lo,
                            "sigma_hi": hi,
                            # The shape discriminant: >0 for a trend, ~0 for a walk.
                            "quadratic_share": share,
                            "n_boot": int(args.n_boot),
                            "n_boot_finite": int(len(finite)),
                        }
                    )
                    print(
                        f"  {name:8s} {cohort:8s} edges={result.n_edges:5d}  "
                        f"sigma={result.sigma_rms:.4f}  mu={result.mu_sigma:+.3f}  "
                        f"c-share={share:+.3f}  finite={len(finite)}/{args.n_boot}",
                        flush=True,
                    )

    frame = pd.DataFrame(rows)
    # The gates, evaluated here so the verdict travels with the data.
    frame["ratio_to_truth"] = frame["sigma_rms"] / frame["true_sigma_rms"].replace(0.0, np.nan)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "step3_drift_validation.csv", index=False)

    free = frame[frame["cohort"] != "all"]
    null = free[free["true_sigma_rms"] == 0.0]
    drift = free[free["true_sigma_rms"] > 0.0]

    print("\n" + "=" * 72)
    if len(null):
        worst = null.loc[null["sigma_rms"].idxmax()]
        print(
            f"V1 null (S7): largest composition-free sigma {float(worst['sigma_rms']):.5f} "
            f"on a world with none; slope {float(worst['slope']):+.3e}"
        )
    if len(drift):
        print(
            f"V2 calibration (S9): recovered/true ratio "
            f"{drift['ratio_to_truth'].min():.2f}-{drift['ratio_to_truth'].max():.2f} "
            f"(>1 is jump contamination, {int(drift['n_breaks'].iloc[0])} breaks planted)"
        )
        print(
            f"V3 dynamic range: S9 reads {drift['mu_sigma'].mean():+.2f} against the "
            f"real record's {REAL_RECORD_MU:+.2f} -- "
            f"{abs(drift['mu_sigma'].mean() - REAL_RECORD_MU):.2f} log-units apart"
        )
    print(f"\nwrote {out / 'step3_drift_validation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
