"""Split the toy-world marginal into its prior and its likelihood.

**This exists because the split was missed once, and the miss looked like a
result.**  A first pass profiled ``log_marginal_quadrature`` directly and found
a sharp peak sitting exactly on the drifting world's true scale.  The peak was
the ``N(-2, 1)`` prior on ``log_drift_sigma``: ``log_marginal_quadrature`` adds
``prior_outside``, and with four free stations that parabola alone spans 32 nats
across this grid, against a likelihood that spans 1-4.  It peaked at the truth on
the *drift-free* world too, which is what gave it away.

So this script reports the two terms separately.  The quadrature is exact -- a
full tensor Gauss-Hermite grid, no Laplace expansion -- so nothing here depends
on the approximation the 30-observer profiles use, and it is defined on worlds
where that expansion is not.

The matched pairs are the point: ``toy-4`` and ``toy-4-drift`` differ only in
whether drift was generated, at the same seed and size.

Usage::

    JAX_PLATFORMS=cpu taskset -c 0-7 python scripts/profile_toy_marginal_decomposition.py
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
import validate_laplace_marginal as validate  # noqa: E402

from gn_next_gen.inference.composite import fit_mode  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402

SUMMARY = DOCS / "results" / "data" / "step3_marginal_toy_decomposition.csv"

#: Reaches further down than the 30-observer grid: on these worlds the likelihood
#: is monotone toward zero drift and the question is how far down it keeps going.
GRID = (-6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0)

#: Matched pairs: same seed, same size, differing only in generated drift.
PAIRS = (("toy-4", "toy-4-drift", 3), ("toy-4", "toy-4-drift", 4))

#: Nodes per integrated dimension.  41 matches the validation script's finer
#: grid, where 21 and 41 agreed to 0.016 nats on the world they overlap.
NODES = 41


def profile_world(spec: dict, seed: int) -> list[dict]:
    """Exact marginal, split into likelihood and prior, across the grid."""
    inputs, layout, static, _truth = validate.build_world(spec, seed)
    indices = nw.zeta_integration_indices(layout, static)
    idx = jnp.asarray(np.asarray(indices, dtype=np.int64))

    # The comparison point is a fitted vector, not the prior mean: at
    # ``initial_parameters`` the levels are unfitted, ``zeta`` absorbs their error
    # and runs to 7-9 prior standard deviations, and the expansion is undefined
    # there.  That is a statement about a point no fit visits.
    walk_layout = nw.layout_for(inputs, drift_model="walk")
    walk = fit_mode(
        nw.fit_objective(inputs, walk_layout, static),
        nw.initial_parameters(inputs, walk_layout),
        maxiter=2000,
        ftol=0.0,
        bounds=nw.parameter_bounds(walk_layout),
    )
    base = jnp.asarray(walk.theta).at[idx].set(0.0)
    span = layout.slices()["log_drift_sigma"]

    rows = []
    for log_sigma in GRID:
        theta = base.at[span.start : span.stop].set(float(log_sigma))
        theta = theta.at[span.start + layout.anchor_row].set(nw.DRIFT_LOG_SIGMA_MEAN)
        quadrature = validate.log_marginal_quadrature(
            theta, inputs, layout, static, indices, nodes=NODES
        )
        zero_full = theta.at[idx].set(jnp.zeros((len(indices),), dtype=theta.dtype))
        prior_outside = float(nw.log_prior(zero_full, layout, static))
        rows.append(
            {
                "world": spec["name"],
                "seed": seed,
                "log_sigma": log_sigma,
                "integration_dim": int(len(indices)),
                "n_stations": int(layout.n_stations),
                "quadrature": quadrature,
                "prior_outside": prior_outside,
                "marginal_loglik": quadrature - prior_outside,
                "true_drift_sigma": float(spec["drift_sigma"]),
            }
        )
        print(
            f"  {spec['name']:12s} s{seed} log sigma {log_sigma:+.1f}  "
            f"like {rows[-1]['marginal_loglik']:12.3f}  prior {prior_outside:10.3f}",
            flush=True,
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(SUMMARY))
    args = parser.parse_args(argv)

    specs = {s["name"]: s for s in validate.TOY_WORLDS}
    rows: list[dict] = []
    for null_name, drift_name, seed in PAIRS:
        for name in (null_name, drift_name):
            print(f"--- {name} seed {seed} ---", flush=True)
            rows.extend(profile_world(specs[name], seed))

    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(table)} points)\n")

    for (world, seed), group in table.groupby(["world", "seed"]):
        group = group.sort_values("log_sigma")
        peak = group.loc[group["marginal_loglik"].idxmax()]
        like_range = group["marginal_loglik"].max() - group["marginal_loglik"].min()
        prior_range = group["prior_outside"].max() - group["prior_outside"].min()
        edge = peak["log_sigma"] == group["log_sigma"].min()
        print(
            f"{world:12s} s{seed}: likelihood peaks at log sigma {peak['log_sigma']:+.1f} "
            f"{'(grid edge: prefers no drift)' if edge else '(interior)':30s} "
            f"likelihood range {like_range:7.3f} vs prior range {prior_range:7.3f} nats"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
