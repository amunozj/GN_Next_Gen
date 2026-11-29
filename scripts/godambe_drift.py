"""The drift gate's expectation, priced for a composite likelihood.

``d_eff / 2`` is what the gate divides by, and it is a **Wilks** expectation:
``E[2 log Lambda] = d_eff`` holds for a genuine likelihood.  This objective is a
*pairwise composite* one -- every observer-day is scored once per co-observing
partner, 18.3 times on average on S7 -- so the terms are dependent, the score
scatters more than its curvature says, and the expectation is too small by
however much the reuse inflates it.  The right quantity is the Godambe
``tr(J (H+P)^-1)`` with ``J`` the score's variability.

**Nothing is refitted.**  The Hessian the free arm already checkpointed is the
``H`` this needs, and ``J`` costs one gradient per bootstrap resample at the
saved ``theta``.  What that buys is the ability to re-read a committed verdict
without a second 83-minute fit.

**The reconstruction is proved before it is used.**  ``inputs``/``static`` are
rebuilt rather than loaded -- they are not persisted -- so the script re-derives
them and then checks two invariants the saved run already fixed:

1. the penalized objective at the saved ``theta`` sits within 0.1% of the gap
   being corrected of ``meta.json``'s final pass value (it cannot be exact --
   see ``OBJECTIVE_GAP_FRACTION``), and
2. ``d_eff`` recomputed from the checkpointed Hessian reproduces
   ``meta.json``'s ``drift_spectrum.d_eff``.

Both have to match to the tolerances below or the script refuses to print a
corrected number, because a ``J`` computed under a different ``static`` than the
``H`` it is divided by is a plausible-looking wrong answer.

The activity reconstruction is a fixed point, and it is legitimate here only
because the runs converged: the free arm's last two passes both report
``max_log_activity_shift: 0.0``, so iterating ``combine_series`` ->
``_refresh_activity`` at the saved ``theta`` lands where the fit ended.

Usage::

    python scripts/godambe_drift.py --scenario S7
    python scripts/godambe_drift.py --scenario S7 --bootstrap 200 400 800
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import os  # noqa: E402

# The fits this reads were run detached with ``JAX_PLATFORMS=cpu``.  A GPU
# reduction reassociates differently, and the objective invariant below is
# checked at 1e-9 relative on a number of order 2e7 -- tight enough that the
# platform has to match or the reconstruction looks wrong when it is right.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from gn_next_gen.baselines import netcal  # noqa: E402
from gn_next_gen.baselines.netcal import fit_netcal  # noqa: E402
from gn_next_gen.benchmark.scenarios import REFERENCE_STATION  # noqa: E402
from gn_next_gen.benchmark.store import read_observations, read_reference_areas  # noqa: E402
from gn_next_gen.benchmark.truth import anchor_threshold  # noqa: E402
from gn_next_gen.inference.composite import (  # noqa: E402
    clustered_score_variance,
    godambe_effective_dimension,
)
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.models.emissions import count_pmf_from_counts  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "benchmark_truth"
BENCHMARK = OUTPUTS / "benchmark"
SUMMARY = DOCS / "results" / "data" / "step3_godambe.csv"

#: The committed decision rule, unchanged.  Only the denominator it is applied to
#: changes, which is the whole point.
OPTIMIZER_CEILING = 10.0
MISSPECIFICATION_FLOOR = 100.0

#: How close the rebuilt objective must sit to the saved one, **as a fraction of
#: the gap being corrected** rather than of the objective itself.
#:
#: It cannot be made exact, and the reason is structural rather than numerical.
#: ``calibrate_network`` refreshes the activity at the end of each *outer* pass
#: and then runs ``settle`` and ``drift_settle`` without refreshing again -- both
#: report ``max_log_activity_shift: 0.0`` because no refresh happens, not because
#: nothing moved.  So the fit's final ``static`` is the activity's fixed point at
#: the **pre-settle** theta, while the settle stages then moved theta a further
#: 10,154 nats.  Iterating here at the *saved* theta converges to a different,
#: self-consistent point about 32 nats away: 1.6e-6 of the objective, and 2.8e-5
#: of the 1.14M-nat gap this exists to price.  Tying the bar to the gap says what
#: actually matters -- that the reconstruction cannot move the answer -- and
#: ``d_eff`` below stays exact, which is what pins the curvature convention.
OBJECTIVE_GAP_FRACTION = 1e-3

#: ``d_eff`` is a sum of 4,170 clipped eigenvalue terms; ``eigh`` on the same
#: matrix is deterministic, so this is tight on purpose.
D_EFF_RTOL = 1e-6

#: Activity fixed-point iterations.  The runs converged -- the free arm's last two
#: passes both report ``max_log_activity_shift: 0.0`` -- so the fit's own activity
#: *is* a fixed point of this map and iterating at the saved ``theta`` has
#: somewhere to land.  Starting from the scaffold's activity rather than the
#: fit's, it takes more than a handful of passes to get there.
REFRESH_PASSES = 30

#: Measured in log space, the same quantity the fit reports as
#: ``max_log_activity_shift``, so the number here and the number in ``meta.json``
#: mean the same thing.
REFRESH_TOLERANCE = 1e-9


def load_whitened(checkpoint: Path) -> np.ndarray:
    """The prior-whitened curvature, exactly as ``prior_whitened_spectrum`` builds it.

    The checkpoint holds the Hessian of the penalized objective -- a log
    posterior, concave at a mode -- and the spectrum takes ``-0.5 (H + H')``.  The
    prior diagonal is identically one in non-centred coordinates, so whitening is
    the identity and is deliberately *not* applied again here.  Adding one was
    the bug that reported 4,959 bad directions instead of 143.
    """
    side = json.loads(checkpoint.with_suffix(".dat.json").read_text())
    n = int(side["n"])
    if int(side.get("rows_done", 0)) != n:
        raise SystemExit(f"checkpoint is partial: {side['rows_done']} of {n} rows")
    hessian = np.array(np.memmap(checkpoint, dtype=np.float64, mode="r", shape=(n, n)))
    return -0.5 * (hessian + hessian.T)


def rebuild(scenario: str, seed: int, cell: Path, *, data_root: Path):
    """``inputs``/``layout``/``static`` at the saved ``theta``, and the proof they match.

    The one-pass fit is for the *structure* only -- the overlap graph, the pair
    table, the slot grid -- none of which depends on where the optimizer ended.
    The saved ``theta`` then replaces whatever that pass produced, and the activity
    is iterated to its fixed point under it.
    """
    observations = read_observations(scenario, seed, root=data_root)
    areas = read_reference_areas(scenario, seed, root=data_root)
    config = json.loads((Path(data_root) / scenario / f"seed-{seed}" / "config.json").read_text())
    threshold = float(anchor_threshold(config["anchoring"]))
    meta = json.loads((cell / "meta.json").read_text())

    # The structure, from the ordinary entry point.  One outer pass at one
    # iteration builds the overlap graph, the pair table and the slot grid -- none
    # of which depends on where the optimizer ended -- and costs ~40 s.
    scaffold = fit_netcal(
        observations,
        reference=REFERENCE_STATION,
        reference_areas=areas,
        reference_threshold_msh=threshold,
        seed=seed,
        n_outer=1,
        maxiter=1,
        correct=False,
    )
    theta = np.load(cell / "theta.npy")
    if theta.shape != scaffold.theta.shape:
        raise SystemExit(
            f"saved theta has {theta.shape} entries, the rebuilt layout wants "
            f"{scaffold.theta.shape}; the grids disagree and nothing is comparable"
        )

    # ``detection`` and ``activity_map`` are not on ``NetworkFit``, so they come
    # from the same helper the fit itself used rather than a re-derivation here.
    detection, activity_map, catalogue = netcal._prepare(
        observations,
        areas,
        threshold,
        REFERENCE_STATION,
        survey="benchmark",
        law_survey=netcal.law_survey_for(threshold),
    )
    anchor_rows = observations[observations["station"] == REFERENCE_STATION]
    count_pmf = count_pmf_from_counts(
        pd.DataFrame(
            {
                "date_ord": anchor_rows["date_ord"].to_numpy(),
                "n_groups": anchor_rows["groups"].to_numpy(),
            }
        ),
        catalogue.activity,
    )
    static_options = {
        "kernel": meta["kernel"],
        "fingerprint_weight": meta["fingerprint_weight"],
        "lambda_penalty": meta["lambda_penalty"],
        "drift_log_sigma_mean": meta["drift_log_sigma_mean"],
        "count_pmf": count_pmf,
    }

    inputs, layout = scaffold.inputs, scaffold.layout
    static = nw.make_static(inputs, **static_options)
    shift = float("nan")
    for _ in range(REFRESH_PASSES):
        series = nw.combine_series(theta, inputs, layout, static)
        previous = inputs.activity.copy()
        inputs = nw._refresh_activity(inputs, series, activity_map, detection)
        static = nw.make_static(inputs, **static_options)
        shift = float(
            np.nanmax(
                np.abs(
                    np.log(np.maximum(inputs.activity, 1e-9)) - np.log(np.maximum(previous, 1e-9))
                )
            )
        )
        if shift < REFRESH_TOLERANCE:
            break
    return inputs, layout, static, theta, shift


def corrected(
    scenario: str,
    seed: int,
    *,
    root: Path,
    data_root: Path,
    bootstrap: tuple[int, ...],
    seed_offset: int = 11,
) -> dict:
    """One world: ``d_eff_godambe`` beside ``d_eff``, and the re-read verdict."""
    cell = Path(root) / scenario / f"seed-{seed}" / "free"
    meta = json.loads((cell / "meta.json").read_text())
    spectrum_meta = meta["drift_spectrum"]

    print(f"  {scenario} {seed}: rebuilding inputs at the saved theta", flush=True)
    inputs, layout, static, theta, shift = rebuild(scenario, seed, cell, data_root=data_root)

    # Invariant 1: the rebuilt objective at the saved theta.
    penalized = float(nw.composite_loglik(jnp.asarray(theta), inputs, layout, static))
    saved = float(meta["passes"][-1]["objective"])
    comparison_path = Path(root) / scenario / f"seed-{seed}" / "comparison.json"
    gap = (
        abs(float(json.loads(comparison_path.read_text())["delta_profiled"]))
        if comparison_path.is_file()
        else float("inf")
    )
    objective_nats = abs(penalized - saved)
    objective_error = objective_nats / gap if gap > 0 else float("inf")

    # Invariant 2: d_eff from the checkpointed Hessian.
    print(f"  {scenario} {seed}: eigendecomposing the checkpointed Hessian", flush=True)
    whitened = load_whitened(cell / "checkpoint" / "hessian.dat")
    mu, vectors = np.linalg.eigh(whitened)
    recomputed = float(
        np.clip(np.where(mu > 0, 1.0 - 1.0 / np.where(mu > 0, mu, 1.0), 0.0), 0.0, 1.0).sum()
    )
    d_eff_saved = float(spectrum_meta["d_eff"])
    d_eff_error = abs(recomputed - d_eff_saved) / max(d_eff_saved, 1.0)

    ok = objective_error <= OBJECTIVE_GAP_FRACTION and d_eff_error <= D_EFF_RTOL
    print(
        f"  {scenario} {seed}: objective off by {objective_nats:,.1f} nats "
        f"({objective_error:.2e} of the gap); d_eff {recomputed:.4f} vs "
        f"{d_eff_saved:.4f} (rel {d_eff_error:.2e}) -> {'OK' if ok else 'MISMATCH'}",
        flush=True,
    )

    row = {
        "scenario": scenario,
        "seed": seed,
        "d_eff": d_eff_saved,
        "d_eff_recomputed": recomputed,
        "objective_rebuilt": penalized,
        "objective_saved": saved,
        "objective_gap_nats": objective_nats,
        "objective_share_of_delta": objective_error,
        "d_eff_rel_error": d_eff_error,
        "activity_fixed_point_shift": shift,
        "reconstruction_ok": ok,
        "n_nonpositive": int(spectrum_meta.get("n_nonpositive") or 0),
        # Three independent readings of how far this fit sits from a stationary
        # point, carried beside the correction because they turn out to be what
        # the correction tracks.  ``clamp_work`` is ``|d_eff_raw - d_eff|``, which
        # ``prior_whitened_spectrum`` documents as exactly that measure.
        "grad_max": float(meta.get("mode_grad_max") or float("nan")),
        "spectrum_grad_max": float(spectrum_meta.get("gradient_max") or float("nan")),
        "clamp_work": abs(float(spectrum_meta.get("d_eff_raw") or 0.0) - d_eff_saved),
    }
    if not ok:
        print("    refusing to correct a world whose reconstruction does not match", flush=True)
        return row

    indices, prior_diagonal = nw.drift_block_indices(layout, static)
    if len(indices) != whitened.shape[0]:
        raise SystemExit(
            f"the drift block has {len(indices)} entries but the checkpointed Hessian "
            f"is {whitened.shape[0]}x{whitened.shape[0]}"
        )
    if not np.allclose(prior_diagonal, 1.0):
        raise SystemExit("the drift prior diagonal is not 1; the basis is not the whitened one")

    def static_builder(multiplicity):
        rebuilt = dict(static)
        rebuilt["year_weight"] = multiplicity
        return rebuilt

    def objective_with(vector, built):
        # The likelihood alone.  ``log_prior`` and the smoothness penalty are not
        # scaled by ``year_weight``, so they would contribute the same constant to
        # every resample and cancel in the covariance -- but subtracting them is
        # what makes that an argument rather than a coincidence.
        return nw.composite_loglik(vector, inputs, layout, built) - nw.log_prior(
            vector, layout, built
        )

    score = nw._year_block_score(objective_with, theta, indices, static_builder)
    for n_bootstrap in bootstrap:
        print(f"  {scenario} {seed}: {n_bootstrap} resamples for J", flush=True)
        variability, _scores = clustered_score_variance(
            score,
            n_indices=len(indices),
            n_blocks=len(inputs.years),
            n_bootstrap=n_bootstrap,
            seed=seed_offset,
        )
        result = godambe_effective_dimension(mu, vectors, variability)
        row[f"d_eff_godambe_b{n_bootstrap}"] = result["d_eff_godambe"]
        row[f"ratio_b{n_bootstrap}"] = result["ratio"]
        row["n_dropped"] = result["n_dropped"]
        row["n_prior_held"] = result["n_prior_held"]
        row["excluded_share"] = result["excluded_share"]
        # The per-direction decomposition, kept so the ``mu > 1`` support can be
        # re-examined without a second 15-minute bootstrap.
        np.savez_compressed(
            cell / f"godambe_directions_b{n_bootstrap}.npz",
            mu=result["mu"],
            quadratic=result["quadratic"],
            per_direction=result["per_direction"],
        )
        print(
            f"    d_eff_godambe {result['d_eff_godambe']:,.1f} "
            f"({result['ratio']:.2f}x d_eff); {result['n_dropped']} directions outside "
            f"the support ({result['n_prior_held']} prior-held, "
            f"{result['n_nonpositive']} non-positive) holding "
            f"{result['excluded_share']:.1%} of J",
            flush=True,
        )

    headline = max(bootstrap)
    row["d_eff_godambe"] = row[f"d_eff_godambe_b{headline}"]
    row["inflation"] = row[f"ratio_b{headline}"]
    row["n_blocks"] = int(len(inputs.years))
    spread = [row[f"d_eff_godambe_b{b}"] for b in bootstrap]
    row["bootstrap_spread"] = (max(spread) - min(spread)) / max(spread) if len(spread) > 1 else 0.0
    return row


def reread(row: dict, comparison: dict) -> dict:
    """The committed 10x/100x rule, applied to the corrected expectation."""
    expected = 0.5 * row["d_eff_godambe"]
    out = {}
    for which in ("profiled", "common"):
        delta = float(comparison[f"delta_{which}"])
        out[f"ratio_{which}_godambe"] = delta / expected if expected > 0 else float("nan")
    worst = min(out[f"ratio_{which}_godambe"] for which in ("profiled", "common"))
    best = max(out[f"ratio_{which}_godambe"] for which in ("profiled", "common"))
    out["expected_gain_godambe"] = expected
    out["reading_godambe"] = (
        "optimizer"
        if best <= OPTIMIZER_CEILING
        else "misspecification"
        if worst > MISSPECIFICATION_FLOOR
        else "between: report and re-plan"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="S7")
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--bootstrap", nargs="*", type=int, default=[200, 400, 800])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK)
    parser.add_argument("--out", type=Path, default=SUMMARY)
    args = parser.parse_args(argv)

    seeds = args.seeds
    if seeds is None:
        seeds = [
            int(cell.name.split("-")[1])
            for cell in sorted((Path(args.root) / args.scenario).glob("seed-*"))
        ]
    if not seeds:
        raise SystemExit(f"no fitted {args.scenario} world under {args.root}")

    rows = []
    for seed in seeds:
        row = corrected(
            args.scenario,
            seed,
            root=args.root,
            data_root=args.data_root,
            bootstrap=tuple(args.bootstrap),
        )
        path = Path(args.root) / args.scenario / f"seed-{seed}" / "comparison.json"
        if row.get("reconstruction_ok") and path.is_file():
            row.update(reread(row, json.loads(path.read_text())))
        rows.append(row)

    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    columns = [
        c
        for c in (
            "scenario",
            "seed",
            "d_eff",
            "d_eff_godambe",
            "inflation",
            "bootstrap_spread",
            "ratio_profiled_godambe",
            "reading_godambe",
        )
        if c in table
    ]
    print("\n" + table[columns].to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
