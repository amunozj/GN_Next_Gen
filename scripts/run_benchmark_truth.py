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
BENCHMARK = OUTPUTS / "benchmark"

#: Matched to the real-record refit, so a difference between this and the
#: headline cannot be a difference of budget.
MAXITER = 4000

#: The pre-committed decision rule, fixed before the measurement (the plan's
#: "Delta" table).  A drift block absorbing noise alone gains ``d_eff / 2`` nats
#: in expectation, so these are multiples of that expectation, not tuned numbers.
OPTIMIZER_CEILING = 10.0
MISSPECIFICATION_FLOOR = 100.0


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


def run_world(scenario: str, seed: int, *, root: Path, data_root: Path) -> dict:
    directory = Path(root) / scenario / f"seed-{seed}"
    done = directory / "comparison.json"
    if done.is_file():
        print(f"  {scenario} {seed}: already on disk", flush=True)
        return json.loads(done.read_text())

    observations = read_observations(scenario, seed, root=data_root)
    areas = read_reference_areas(scenario, seed, root=data_root)
    config = json.loads((Path(data_root) / scenario / f"seed-{seed}" / "config.json").read_text())
    shared = dict(
        reference=REFERENCE_STATION,
        reference_areas=areas,
        reference_threshold_msh=float(anchor_threshold(config["anchoring"])),
        seed=seed,
    )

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


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="S7")
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--report", action="store_true", help="read what is on disk and stop")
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
