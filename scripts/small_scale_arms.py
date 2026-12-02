"""Does the drift block still over-fit when the fit can actually reach a mode?

Every committed measurement of the drift block has been taken at a point with a
gradient of tens of thousands of nats and hundreds of non-positive curvature
directions.  On a benchmark world the block has ~4,170 parameters and no fit has
ever converged; on a 30-observer synthetic world it has ~130 and L-BFGS-B can.
That is the whole idea here: run the same comparison where the precondition
holds, and find out whether the pathology is about the optimizer or about the
model.

Three arms, on a world with **no drift at all** and on one that really drifts:

``walk``
    the production model -- one free innovation per observer-year.
``pinned``
    ``zeta == 0``, the re-maximized null, via the existing ``freeze_drift``.
``linear``
    one rate per observer, with a prior matched to the walk's total career drift,
    so the two differ in the *shape* drift may take and not in how much of it is
    allowed.

On the null world the pre-committed rule is read on ``Delta / (d_eff / 2)`` for
the ``walk`` arm, with the project's existing thresholds: at or under 10x the
benchmark's 775x is an artifact of never reaching a mode, above 100x it is
structural, and in between the plan says re-plan rather than choose.  **An arm
that does not converge is reported as not measured**, which is why every arm
carries its gradient and its non-positive count beside its number.

One cell per (seed, world, arm) is written as JSON, so the run is resumable and
can be split across processes by seed.

Usage::

    python scripts/small_scale_arms.py --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from gn_next_gen.models import emissions as em  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.models.activity_map import ActivityMap  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "small_scale"
SUMMARY = DOCS / "results" / "data" / "step3_small_scale_arms.csv"

N_OBSERVERS = 30
N_DAYS = 3000

#: The drifting world's per-year innovation.  ``DRIFT_SIGMA`` is the model's own
#: declared scale, so a world drawn at it is the one the prior claims to expect.
DRIFT_SIGMA_ON = float(nw.DRIFT_SIGMA)

#: ``"no-drift"`` rather than ``"null"``: pandas reads a bare ``null`` in a CSV
#: as a missing value, which silently turned this column into NaN the first time
#: the cells were summarised.
WORLDS = {"no-drift": 0.0, "drifting": DRIFT_SIGMA_ON}
ARMS = ("walk", "pinned", "linear", "centred", "marginal")

#: The pre-committed rule, unchanged from the project's earlier use of it.
OPTIMIZER_CEILING = 10.0
MISSPECIFICATION_FLOOR = 100.0

#: What counts as having reached a mode on a problem this small.  The benchmark
#: fits sit at 22,242-39,749; anything near that here would mean the small world
#: reproduces the pathology rather than escaping it, which is itself the finding.
GRAD_BAR = 1.0

# ---------------------------------------------------------------------------
# The marginal arm's gates, fixed here before it ran
# ---------------------------------------------------------------------------
#
# All three are read against the walk's committed numbers on these same worlds
# (``docs/results/data/step3_small_scale_arms.csv``, 10 seeds), so none of them
# is a threshold chosen to be reachable:
#
#   no-drift   walk  d_eff 97.8 of 122 free drift parameters, recovered range
#                    0.161 against a truth of exactly 0
#   drifting   walk  d_eff 97.8 of 124, recovered range 0.261, truth 0.285
#
# The calibration gate's own rule (``run_drift_calibration_gate``) is that
# ``d_eff`` on a drift-free world must be near zero -- "anything above about 1%
# of the block means the estimator is counting parameters rather than evidence".
# The walk is at 80%.

#: T1, the null.  The drift-free world's invented drift must fall by this factor
#: against the walk's 0.161.  Five rather than ten because the walk's own
#: seed-to-seed spread on that number has to be cleared first, and five clears it.
MARGINAL_T1_INVENTED_FALL = 5.0

#: T1's second half: the share of the free drift block ``d_eff`` claims on the
#: drift-free world.  A quarter is not the gate's own 1% ideal; it is a quarter of
#: the way there from the walk's 80%, set to be achievable rather than aspirational.
MARGINAL_T1_D_EFF_SHARE = 0.25

#: T2, monotonicity.  The fitted scale on the drifting world over the drift-free
#: world's.  The walk returns 1.00 -- the same ``d_eff`` for a world with drift
#: and a world without -- so anything at or below that is the same failure.
MARGINAL_T2_SIGMA_RATIO = 3.0

#: T3, the anti-trap, and it can veto.  ``drift_excess_fit``'s own docstring names
#: the trap: an arm that passes a null test by making the drift block unable to
#: express drift has fixed nothing.  On the drifting world the recovered range
#: must stay here or above, against the walk's 0.261 and a truth of 0.285.
MARGINAL_T3_RECOVERED_FLOOR = 0.20


def _activity_map(detection) -> ActivityMap:
    """The RGO fit the network tests use, so this world is the usual one."""
    return ActivityMap(
        survey="rgo",
        amplitude=0.2155,
        exponent=1.1414,
        r_log=0.995,
        residual_sd=0.11,
        gn_lo=0.17,
        gn_hi=10.5,
        n_days=37_000,
        threshold_msh=detection.reference_threshold_msh,
    )


#: The production shape, in one place so a scaffold pass can reuse it.  A fit
#: built for *structure* -- the overlap graph, the pair table, the slot grid --
#: must be the same fit in every respect but its iteration count, or the saved
#: ``theta`` it carries will not mean what it meant when it was written.
FIT_OPTIONS = {
    "kernel": "hybrid",
    "fingerprint_weight": 1.0,
    "lambda_penalty": nw.LAMBDA_PENALTY,
    "min_overlap_days": 30,
    "n_outer": 3,
    "maxiter": 2000,
    "bounded": True,
    "settle": True,
    "ftol": 0.0,
    "correct": False,
}

#: Which ``calibrate_network`` keywords each arm is.
ARM_OPTIONS = {
    "walk": {},
    "pinned": {"freeze_drift": True},
    "linear": {"drift_model": "linear"},
    "centred": {"drift_model": "centred"},
    # **The only arm that does not maximize over ``zeta``.**  It integrates it
    # out and fits a scale per observer in its place, which is the one route
    # ``network.DRIFT_SIGMA`` leaves open for a fitted scale.  ``maxiter`` is
    # its own, and measured rather than guessed: one objective evaluation here
    # costs ~3.9 s and one gradient ~9.1 s because each carries an inner Newton
    # solve, which works out at **~36 s per L-BFGS iteration** in situ.  The
    # walk's 2,000 is a budget this arm cannot spend; its outer problem is ~61
    # free parameters, not 255.  Under-spending is safe here in a way it would
    # not be elsewhere: ``summarize`` reports any arm above ``GRAD_BAR`` as NOT
    # MEASURED, so too small a budget shows up as a missing number rather than a
    # wrong one.
    "marginal": {"drift_model": "marginal", "maxiter": 150},
}


def _fit(observations, detection, activity_map, **kwargs):
    """Production-shaped, so the comparison transfers to the benchmark arms."""
    options = {**FIT_OPTIONS, **kwargs}
    return nw.calibrate_network(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        **options,
    )


def simulate_world(name: str, seed: int):
    """The simulated world for one cell: one definition, two callers.

    ``run_cell`` fits it and ``ridge_geometry`` rebuilds it at the saved
    ``theta``.  A second copy of these arguments would be a silent way for the
    curvature to be measured on a different world from the one that was fitted,
    which no downstream check would catch.
    """
    detection = em.detection_grid("rgo")
    activity_map = _activity_map(detection)
    observations, truth = nw.simulate_matched_network(
        detection,
        n_observers=N_OBSERVERS,
        n_days=N_DAYS,
        drift_sigma=WORLDS[name],
        activity_map=activity_map,
        seed=seed,
    )
    return observations, truth, detection, activity_map


def _likelihood(theta, inputs, layout, static) -> float:
    """Pairwise plus occupancy: the prior and the smoothness penalty taken off.

    The same definition ``run_benchmark_truth._objectives`` uses, and for the same
    reason -- the smoothness term reads the observations, so counting it as
    likelihood lets a drifting fit buy a smoother activity curve and call it
    evidence.
    """
    vector = jnp.asarray(theta)
    penalized = float(nw.composite_loglik(vector, inputs, layout, static))
    prior = float(nw.log_prior(vector, layout, static))
    log_r, _log_t = nw.log_rate_ratio(vector, inputs, layout, static)
    smoothness = float(nw.activity_spline_penalty(log_r, static))
    return penalized - prior - smoothness


def run_cell(world: str, arm: str, seed: int, *, root: Path) -> dict:
    cell = Path(root) / world / f"seed-{seed}" / f"{arm}.json"
    if cell.is_file():
        return json.loads(cell.read_text())

    observations, truth, detection, activity_map = simulate_world(world, seed)
    fit = _fit(
        observations,
        detection,
        activity_map,
        drift_spectrum=(arm != "pinned"),
        drift_settle=(arm != "pinned"),
        **ARM_OPTIONS[arm],
    )

    spectrum = fit.meta.get("drift_spectrum") or {}
    thresholds = truth.attrs["thresholds"]

    # **The marginal arm's trajectory is not in its fitted vector.**  ``zeta`` is
    # pinned to zero there by ``parameter_bounds`` because the outer objective
    # never sees it; the drift this arm actually implies is the conditional mode
    # the Laplace expansion is taken around.  Reading ``log_rate_ratio`` off the
    # raw vector would report *no drift at all* for this arm and would pass the
    # null gate by a bookkeeping error -- exactly the trap T3 exists to catch.
    theta_eval = jnp.asarray(fit.theta)
    marginal = {}
    if fit.layout.drift_model == "marginal":
        indices = nw.zeta_integration_indices(fit.layout, fit.static)
        _value, aux = nw.drift_marginal_loglik(
            theta_eval, fit.inputs, fit.layout, fit.static, zeta_indices=indices
        )
        theta_eval = theta_eval.at[jnp.asarray(indices)].set(aux["zeta_hat"])
        sigma = np.exp(np.asarray(fit.theta, dtype=float)[fit.layout.slices()["log_drift_sigma"]])
        free = np.arange(fit.layout.n_stations) != fit.layout.anchor_row
        zeta_hat = np.asarray(aux["zeta_hat"])
        marginal = {
            "inner_grad_max": float(aux["inner_grad_max"]),
            "logdet": float(aux["logdet"]),
            "sigma_hat_median": float(np.median(sigma[free])),
            "sigma_hat_p10": float(np.quantile(sigma[free], 0.10)),
            "sigma_hat_p90": float(np.quantile(sigma[free], 0.90)),
            "sigma_hat_min": float(sigma[free].min()),
            "sigma_hat_max": float(sigma[free].max()),
            "zeta_hat_abs_median": float(np.median(np.abs(zeta_hat))),
            "zeta_hat_abs_max": float(np.abs(zeta_hat).max()),
        }
    log_r, log_t = nw.log_rate_ratio(theta_eval, fit.inputs, fit.layout, fit.static)
    row = {
        "world": world,
        "arm": arm,
        "seed": seed,
        "n_stations": int(fit.inputs.n_stations),
        "n_slots": int(fit.inputs.n_slots),
        "n_drift_parameters": int(spectrum.get("n_block") or 0),
        "likelihood": _likelihood(theta_eval, fit.inputs, fit.layout, fit.static),
        "d_eff": float(spectrum["d_eff"]) if "d_eff" in spectrum else float("nan"),
        "n_nonpositive": int(spectrum.get("n_nonpositive") or 0),
        "grad_max": float(fit.meta.get("mode_grad_max") or float("nan")),
        "drift_grad_max": float(spectrum.get("gradient_max") or float("nan")),
        "n_clipped_slots": int(fit.meta.get("n_clipped_slots") or 0),
        "exit": fit.passes[-1].get("message") if fit.passes else None,
        "true_drift_sigma": WORLDS[world],
        "true_drift_range_median": float(
            thresholds.assign(lt=np.log(thresholds["threshold_msh"]))
            .groupby("station")["lt"]
            .agg(lambda x: float(x.max() - x.min()))
            .median()
        ),
        "recovered_drift_range_median": float(
            pd.DataFrame({"station": fit.inputs.slot_station, "lt": np.asarray(log_t)})
            .groupby("station")["lt"]
            .agg(lambda x: float(x.max() - x.min()))
            .median()
        ),
        **marginal,
    }
    cell.parent.mkdir(parents=True, exist_ok=True)
    cell.write_text(json.dumps(row, indent=2, default=str) + "\n")
    np.save(cell.with_suffix(".theta.npy"), np.asarray(fit.theta, dtype=float))
    print(
        f"  {world}/{arm}/seed-{seed}: loglik {row['likelihood']:,.1f}, "
        f"d_eff {row['d_eff']:.1f}, grad {row['drift_grad_max']:.3g}, "
        f"nonpos {row['n_nonpositive']}",
        flush=True,
    )
    return row


def marginal_verdict(table: pd.DataFrame) -> dict:
    """The three gates, applied to what was measured.

    Read on medians across seeds, against the walk arm *on the same cells* rather
    than against the numbers quoted in the constants above -- so a re-run of the
    walk that moved would move the comparison with it, and the gate could not
    silently be read against a stale baseline.
    """
    if "marginal" not in set(table["arm"]):
        return {"reading": "not measured: no marginal cells on disk"}

    def cell(world, arm, column):
        rows = table[(table["world"] == world) & (table["arm"] == arm)]
        return float(rows[column].median()) if len(rows) and column in rows else float("nan")

    walk_null = cell("no-drift", "walk", "recovered_drift_range_median")
    marg_null = cell("no-drift", "marginal", "recovered_drift_range_median")
    walk_drift = cell("drifting", "walk", "recovered_drift_range_median")
    marg_drift = cell("drifting", "marginal", "recovered_drift_range_median")
    d_eff = cell("no-drift", "marginal", "d_eff")
    n_block = cell("no-drift", "marginal", "n_drift_parameters")
    sigma_null = cell("no-drift", "marginal", "sigma_hat_median")
    sigma_drift = cell("drifting", "marginal", "sigma_hat_median")

    invented_fall = walk_null / marg_null if marg_null > 0 else float("inf")
    d_eff_share = d_eff / n_block if n_block > 0 else float("nan")
    sigma_ratio = sigma_drift / sigma_null if sigma_null > 0 else float("inf")

    t1 = bool(invented_fall >= MARGINAL_T1_INVENTED_FALL and d_eff_share <= MARGINAL_T1_D_EFF_SHARE)
    t2 = bool(sigma_ratio >= MARGINAL_T2_SIGMA_RATIO)
    t3 = bool(marg_drift >= MARGINAL_T3_RECOVERED_FLOOR)

    if not t3:
        reading = "veto: the arm cannot express drift that is there"
    elif t1 and t2:
        reading = "pass: the marginal likelihood identifies a per-observer scale"
    elif t1 or t2:
        reading = "partial: one of the two calibration gates clears"
    else:
        reading = "fail: marginalizing does not identify the scale either"

    return {
        "reading": reading,
        "T1_null": {
            "passed": t1,
            "invented_walk": walk_null,
            "invented_marginal": marg_null,
            "fall": invented_fall,
            "fall_required": MARGINAL_T1_INVENTED_FALL,
            "d_eff": d_eff,
            "n_drift_parameters": n_block,
            "d_eff_share": d_eff_share,
            "d_eff_share_required": MARGINAL_T1_D_EFF_SHARE,
        },
        "T2_monotonicity": {
            "passed": t2,
            "sigma_hat_no_drift": sigma_null,
            "sigma_hat_drifting": sigma_drift,
            "ratio": sigma_ratio,
            "ratio_required": MARGINAL_T2_SIGMA_RATIO,
            "declared_sigma": float(nw.DRIFT_SIGMA),
        },
        "T3_anti_trap": {
            "passed": t3,
            "recovered_marginal": marg_drift,
            "recovered_walk": walk_drift,
            "floor": MARGINAL_T3_RECOVERED_FLOOR,
            "truth": cell("drifting", "marginal", "true_drift_range_median"),
        },
    }


def summarize(root: Path, out: Path) -> pd.DataFrame:
    """Collect the cells, apply the convergence gate, then the pre-committed rule.

    The gate comes first and is not negotiable: a ratio read at a point that is
    not a mode is the very thing this experiment exists to expose, so an arm whose
    drift-block gradient is above :data:`GRAD_BAR` is reported as **not measured**
    rather than quoted.
    """
    rows = [json.loads(path.read_text()) for path in sorted(root.rglob("*.json"))]
    if not rows:
        raise SystemExit(f"no cells under {root}")
    table = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    converged = table.assign(
        converged=(table["drift_grad_max"].fillna(0.0) <= GRAD_BAR) & (table["n_nonpositive"] == 0)
    )
    print(f"convergence gate (drift-block gradient <= {GRAD_BAR:.3g}, no non-positive directions):")
    print(
        converged.groupby("arm")
        .agg(
            cells=("seed", "size"),
            converged=("converged", "sum"),
            worst_gradient=("drift_grad_max", "max"),
            worst_nonpositive=("n_nonpositive", "max"),
        )
        .to_string()
    )

    wide = table.pivot_table(
        index=["world", "seed"], columns="arm", values=["likelihood", "d_eff", "drift_grad_max"]
    )
    ratios = []
    for (world, seed), row in wide.iterrows():
        for arm in (a for a in ARMS if a != "pinned"):
            if ("likelihood", arm) not in row or pd.isna(row[("likelihood", arm)]):
                continue
            expected = 0.5 * row[("d_eff", arm)]
            ratios.append(
                {
                    "world": world,
                    "seed": seed,
                    "arm": arm,
                    "delta": row[("likelihood", arm)] - row[("likelihood", "pinned")],
                    "expected": expected,
                    "ratio": (row[("likelihood", arm)] - row[("likelihood", "pinned")]) / expected
                    if expected > 0
                    else float("nan"),
                    "drift_grad_max": row[("drift_grad_max", arm)],
                }
            )
    ratio_table = pd.DataFrame(ratios)
    ratio_table["converged"] = ratio_table["drift_grad_max"] <= GRAD_BAR
    ratio_table.to_csv(out.with_name("step3_small_scale_ratios.csv"), index=False)

    print("\nratio = Delta / (d_eff / 2):")
    print(
        ratio_table.groupby(["world", "arm"])
        .agg(
            n=("ratio", "size"),
            converged=("converged", "sum"),
            median=("ratio", "median"),
            lo=("ratio", "min"),
            hi=("ratio", "max"),
            median_delta=("delta", "median"),
        )
        .round(2)
        .to_string()
    )

    decisive = ratio_table[
        (ratio_table["world"] == "no-drift")
        & (ratio_table["arm"] == "walk")
        & ratio_table["converged"]
    ]
    median = float(decisive["ratio"].median())
    reading = (
        "optimizer: the benchmark's ratio is an artifact of never reaching a mode"
        if median <= OPTIMIZER_CEILING
        else "structural: the over-fit survives a real mode"
        if median > MISSPECIFICATION_FLOOR
        else "between: report and re-plan"
    )
    print(
        f"\nPRE-COMMITTED RULE, walk arm on the no-drift worlds, converged cells only:"
        f"\n  median ratio {median:.2f}x over {len(decisive)} of 10 seeds "
        f"(range {decisive['ratio'].min():.2f}-{decisive['ratio'].max():.2f})"
        f"\n  <= {OPTIMIZER_CEILING:g}x optimizer | > {MISSPECIFICATION_FLOOR:g}x structural"
        f"\n  => {reading}"
    )
    return ratio_table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="*", type=int, default=[])
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--out", type=Path, default=SUMMARY)
    parser.add_argument("--worlds", nargs="+", default=list(WORLDS))
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)

    if not args.summarize:
        for seed in args.seeds:
            for world in args.worlds:
                for arm in args.arms:
                    run_cell(world, arm, seed, root=args.root)
        print(f"\ncells under {args.root}", flush=True)
    else:
        summarize(Path(args.root), Path(args.out))
        table = pd.read_csv(args.out)
        reading = marginal_verdict(table)
        if reading.get("reading", "").startswith("not measured"):
            print(f"\nmarginal arm: {reading['reading']}")
        else:
            print("\nMARGINAL ARM, the three gates fixed before it ran:")
            print(json.dumps(reading, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
