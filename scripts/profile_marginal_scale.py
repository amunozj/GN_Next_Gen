"""Profile the marginal likelihood in a shared drift scale, on a 1-D grid.

**Why a grid and not a fit.**  The per-observer marginal arm was fitted first and
every cell came back unconverged -- ``grad_max`` 10,446-330,626 against this
project's mode bar of 1.0, with ``sigma_o`` sitting on the ``(-60, 2)`` box edge
that ``parameter_bounds`` never narrowed for this arm.  A grid removes all three
of those failure modes at once: there is no L-BFGS, no stationary point to find,
and nothing can leave the grid.  What is left is a property of the objective.

**What is reported.**  The marginal *likelihood*, with ``log_prior`` at
``zeta = 0`` subtracted.  That subtraction is the whole point: across this sweep
the only term in ``prior_outside`` that moves is the ``N(-2, 1)`` on each free
``log_drift_sigma``, and with 30 free stations that parabola alone spans 240 nats
across this grid, centred exactly on the declared scale.  Profiling without removing it measures
the prior -- which is how a first pass on toy worlds produced a peak sitting
precisely at ``DRIFT_LOG_SIGMA_MEAN`` and briefly looked like truth recovery.

**Two base arms, deliberately.**  The sweep holds every non-drift parameter at a
fitted vector, so it is a slice and the levels could bias it.  ``walk`` levels
were fitted *with* drift free and invent a median 0.161 of drift range on a
drift-free world; ``pinned`` levels were fitted under a strictly no-drift model
and invent exactly 0.000.  The two are biased in opposite directions, so a
conclusion that holds from both does not rest on either.

Usage::

    python scripts/profile_marginal_scale.py                  # both base arms
    python scripts/profile_marginal_scale.py --base-arms walk

Run it pinned -- this machine is shared and JAX ignores ``OMP_NUM_THREADS``::

    JAX_PLATFORMS=cpu taskset -c 0-7 python scripts/profile_marginal_scale.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import small_scale_arms as arms  # noqa: E402

from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

CACHE = OUTPUTS / "step3" / "small_scale"
SUMMARY = DOCS / "results" / "data" / "step3_marginal_profile.csv"

#: The swept scales, in logs because the parameter is a log scale.  The top of
#: the grid is -1.2 rather than -1.0: the toy-world sweep measured the Laplace
#: expansion failing above about -1.0 (``H`` indefinite, no value at all), and a
#: grid point that returns NaN carries no information while still costing a full
#: inner solve.  The bottom reaches -6 to show where the curve turns over.
GRID = (-6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.2)

#: Seeds with a cached theta for every arm, so no cell needs re-fitting.
SEEDS = (3, 5, 7)

#: ``walk`` over-attributes drift, ``pinned`` cannot attribute any.  See the
#: module docstring: the pair is the control, not two attempts at the same thing.
BASE_ARMS = ("walk", "pinned")


def profile_cell(world: str, seed: int, base_arm: str) -> list[dict]:
    """One world, one seed, one base arm: the whole grid.

    The world is rebuilt by ``small_scale_arms.simulate_world`` rather than
    re-derived here, so the profile cannot land on a different world from the one
    whose ``theta`` it loads -- the failure that function's own docstring warns
    about.
    """
    tpath = CACHE / world / f"seed-{seed}" / f"{base_arm}.theta.npy"
    if not tpath.is_file():
        print(f"skip {world} s{seed} [{base_arm}]: no cached theta", flush=True)
        return []

    observations, _truth, detection, activity_map = arms.simulate_world(world, seed)
    inputs = nw.build_inputs(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        min_overlap_days=30,
    )
    layout = nw.layout_for(inputs, drift_model="marginal")
    static = nw.make_static(
        inputs, kernel="hybrid", fingerprint_weight=1.0, lambda_penalty=nw.LAMBDA_PENALTY
    )
    indices = nw.zeta_integration_indices(layout, static)
    idx = jnp.asarray(np.asarray(indices, dtype=np.int64))

    theta0 = np.load(tpath)
    # Every arm shares the vector width -- ``freeze_drift`` pins entries rather
    # than removing them -- so a base arm's theta drops into this layout as is.
    if theta0.shape[0] != layout.size:
        raise ValueError(f"{tpath} has width {theta0.shape[0]}, layout wants {layout.size}")
    base = jnp.asarray(theta0, dtype=jnp.float64).at[idx].set(0.0)
    span = layout.slices()["log_drift_sigma"]
    n_free = int(np.sum(np.arange(layout.n_stations) != layout.anchor_row))

    rows = []
    for log_sigma in GRID:
        theta = base.at[span.start : span.stop].set(float(log_sigma))
        # The anchor stays driftless under every arm (ADR-003); leaving it on the
        # swept value would give it a trajectory and break ``k_ref = 1``.
        theta = theta.at[span.start + layout.anchor_row].set(nw.DRIFT_LOG_SIGMA_MEAN)

        value, aux = nw.drift_marginal_loglik(theta, inputs, layout, static, zeta_indices=indices)
        zero_full = theta.at[idx].set(jnp.zeros((len(indices),), dtype=theta.dtype))
        prior_outside = float(nw.log_prior(zero_full, layout, static))
        rows.append(
            {
                "base_arm": base_arm,
                "world": world,
                "seed": seed,
                "log_sigma": log_sigma,
                "m_integrated": int(len(indices)),
                "n_free_stations": n_free,
                "laplace": float(value),
                "prior_outside": prior_outside,
                "marginal_loglik": float(value) - prior_outside,
                "inner_grad_max": float(aux["inner_grad_max"]),
                "logdet": float(aux["logdet"]),
                "min_eigenvalue": float(aux["min_eigenvalue"]),
                "n_nonpositive": int(aux["n_nonpositive"]),
                "true_drift_sigma": float(arms.WORLDS[world]),
            }
        )
        print(
            f"  {base_arm:7s} {world:9s} s{seed} log sigma {log_sigma:+.1f}  "
            f"like {rows[-1]['marginal_loglik']:14.3f}  "
            f"nonpos {rows[-1]['n_nonpositive']:3d}  "
            f"inner {rows[-1]['inner_grad_max']:8.2f}",
            flush=True,
        )
    return rows


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Peak location per cell, and T2's ratio per base arm.

    **Only positive-definite points are eligible.**  A point where ``H`` has a
    non-positive eigenvalue has no Gaussian integral to approximate, so its
    ``laplace`` value is not a likelihood and must not win an ``argmax``.
    """
    usable = table[table["n_nonpositive"] == 0]
    peaks = usable.loc[usable.groupby(["base_arm", "world", "seed"])["marginal_loglik"].idxmax()]
    out = []
    for base_arm, group in peaks.groupby("base_arm"):
        medians = group.groupby("world")["log_sigma"].median()
        drifting = float(medians.get("drifting", np.nan))
        null = float(medians.get("no-drift", np.nan))
        out.append(
            {
                "base_arm": base_arm,
                "median_peak_log_sigma_drifting": drifting,
                "median_peak_log_sigma_no_drift": null,
                "t2_sigma_ratio": float(np.exp(drifting - null)),
                "t2_gate": arms.MARGINAL_T2_SIGMA_RATIO,
                "t2_pass": bool(np.exp(drifting - null) >= arms.MARGINAL_T2_SIGMA_RATIO),
                "n_cells": int(len(group)),
                "points_usable": int((table["base_arm"] == base_arm).sum()),
            }
        )
    return pd.DataFrame(out), peaks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-arms", nargs="+", default=list(BASE_ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--out", default=str(SUMMARY))
    args = parser.parse_args(argv)

    rows: list[dict] = []
    for base_arm in args.base_arms:
        for world in arms.WORLDS:
            for seed in args.seeds:
                rows.extend(profile_cell(world, seed, base_arm))

    if not rows:
        print("no cells profiled")
        return 1

    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(table)} points)")

    verdict, peaks = summarize(table)
    peaks_path = out.with_name(out.stem + "_peaks.csv")
    peaks[["base_arm", "world", "seed", "log_sigma", "marginal_loglik"]].to_csv(
        peaks_path, index=False
    )
    print(f"wrote {peaks_path}")

    pd_ok = int((table["n_nonpositive"] == 0).sum())
    print(f"\npositive-definite points: {pd_ok} of {len(table)}")
    print("\n=== peaks ===")
    print(peaks[["base_arm", "world", "seed", "log_sigma"]].to_string(index=False))
    print("\n=== T2 ===")
    print(verdict.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
