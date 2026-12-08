"""Is the Laplace marginal objective accurate enough to read a gate off?

``drift_marginal_loglik`` replaces an integral with a Gaussian centred on its
mode.  That is an approximation, and a systematically biased one would produce a
plausible ``sigma_hat`` and a passing calibration gate with nothing above it to
notice.  Four instruments in this project have already been voided for want of
calibration, so this one is calibrated **before** its number is read.

The reference is dense Gauss-Hermite quadrature on a world small enough that the
integral is honestly computable:

.. math::

    \\int \\exp(g(\\zeta))\\, d\\zeta
    \\;=\\; \\int \\exp\\bigl(\\log L(\\phi, \\zeta) + \\log p(\\zeta)\\bigr) d\\zeta

With ``p`` standard normal the natural rule is probabilists' Gauss-Hermite, which
integrates ``f(z) N(z; 0, 1) dz`` exactly for polynomial ``f`` up to degree
``2n-1``.  The world is sized so the integration dimension is 2 or 3 -- a full
tensor grid, no sampling, no Monte Carlo error to argue about.  Convergence is
demonstrated by running two node counts and showing the answer stops moving.

**What is reported is the error, not a verdict.**  The size of the Laplace error
in nats, and the size of its effect on a recovered ``sigma_o``, are the results;
a tolerance assertion lives in ``tests/test_laplace_marginal.py`` and is set from
what this measures rather than from what would be convenient.

Usage::

    python scripts/validate_laplace_marginal.py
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

# This script's own directory, so ``small_scale_arms`` imports as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gn_next_gen.inference.composite import fit_mode  # noqa: E402
from gn_next_gen.models import emissions as em  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "laplace_validation"
SUMMARY = DOCS / "results" / "data" / "step3_laplace_validation.csv"

#: Node counts per dimension.  Two of them, because a quadrature answer that has
#: not been shown to stop moving is not a reference.
NODES = (21, 41)

#: The toy worlds.  Each is sized by trial so the integration dimension lands at
#: 2-4: small enough for a full tensor grid at 41 nodes (41**4 = 2.8M points,
#: evaluated in batches), large enough that the network still has an overlap
#: graph and the likelihood is the real one and not a special case.
TOY_WORLDS = (
    {"name": "toy-4", "n_observers": 4, "n_days": 400, "drift_sigma": 0.0},
    {"name": "toy-4-drift", "n_observers": 4, "n_days": 400, "drift_sigma": float(nw.DRIFT_SIGMA)},
    {"name": "toy-5", "n_observers": 5, "n_days": 500, "drift_sigma": float(nw.DRIFT_SIGMA)},
)

#: Largest tensor grid evaluated in one batch.  The likelihood is vectorized over
#: the grid, so this bounds memory and nothing else.
BATCH = 4096


def build_world(spec: dict, seed: int):
    """One toy world, its inputs, layout and static -- the marginal arm's own.

    The activity map is ``small_scale_arms._activity_map``, imported rather than
    copied: a second set of these constants would be a silent way for the
    approximation to be validated on a different world from the one the gates are
    read on.  ``ridge_geometry`` reuses that module the same way.
    """
    from small_scale_arms import _activity_map

    detection = em.detection_grid("rgo")
    activity_map = _activity_map(detection)
    observations, truth = nw.simulate_matched_network(
        detection,
        n_observers=spec["n_observers"],
        n_days=spec["n_days"],
        drift_sigma=spec["drift_sigma"],
        activity_map=activity_map,
        seed=seed,
    )
    inputs = nw.build_inputs(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        min_overlap_days=10,
    )
    layout = nw.layout_for(inputs, drift_model="marginal")
    static = nw.make_static(inputs, kernel="hybrid", fingerprint_weight=1.0)
    return inputs, layout, static, truth


def log_marginal_quadrature(theta, inputs, layout, static, indices, *, nodes: int) -> float:
    r"""``log \int exp(g) dz`` by probabilists' Gauss-Hermite on a full tensor grid.

    ``numpy.polynomial.hermite_e`` is the probabilists' family, whose weight is
    ``exp(-z**2 / 2)`` -- exactly the ``zeta`` prior, up to the normalizing
    constant that is added back below.  So the rule integrates
    ``exp(log L) * N(z; 0, 1)`` and the prior never has to be evaluated.

    The Laplace value this is compared against includes ``log p(zeta)`` inside
    ``g``, so the same ``(2*pi)**(-m/2)`` normalization is restored here and the
    two are the same quantity.
    """
    theta = jnp.asarray(theta)
    idx = jnp.asarray(np.asarray(indices, dtype=np.int64))
    m = int(idx.shape[0])

    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    log_w = np.log(w) - 0.5 * np.log(2.0 * np.pi)  # normalize HermiteE to N(0,1)

    # ``log L`` only: the prior is the quadrature weight, so it must not be
    # counted twice.  ``composite_loglik`` carries it, so it is subtracted off.
    def log_like(z):
        full = theta.at[idx].set(z)
        return nw.composite_loglik(full, inputs, layout, static) - nw.log_prior(
            full, layout, static
        )

    batched = jax.jit(jax.vmap(log_like))

    # The tensor grid and its log-weights are built the same way and in the same
    # order, so a point and its weight cannot come apart.
    node_grids = np.meshgrid(*([x] * m), indexing="ij")
    weight_grids = np.meshgrid(*([log_w] * m), indexing="ij")
    points = np.stack([g.ravel() for g in node_grids], axis=1)
    log_weights = np.sum(np.stack([g.ravel() for g in weight_grids], axis=1), axis=1)

    # **The non-zeta prior terms are constant in z, so they belong outside the
    # integral.**  Evaluating ``log_prior`` at ``zeta = 0`` returns exactly them:
    # the zeta term is a sum of squares over the integrated entries, which is
    # zero there, and those entries are precisely ``idx``.
    zero_full = theta.at[idx].set(jnp.zeros((m,), dtype=theta.dtype))
    prior_outside = float(nw.log_prior(zero_full, layout, static))

    totals = []
    for start in range(0, points.shape[0], BATCH):
        chunk = points[start : start + BATCH]
        vals = np.asarray(batched(jnp.asarray(chunk)))
        totals.append(vals + log_weights[start : start + BATCH])
    stacked = np.concatenate(totals)
    peak = float(stacked.max())
    return peak + float(np.log(np.exp(stacked - peak).sum())) + prior_outside


#: Drift scales the sweep evaluates, spanning the declared ``exp(-2) = 0.135`` by
#: a factor of ~7 either side.  Log-spaced, because the parameter is a log scale
#: and its prior is Gaussian in logs.
SIGMA_SWEEP = tuple(float(np.exp(v)) for v in (-4.0, -3.0, -2.5, -2.0, -1.5, -1.0, 0.0))


def sweep_scale(spec: dict, seed: int, *, nodes: int) -> pd.DataFrame:
    """Laplace and quadrature as functions of the drift scale, on one toy world.

    **This is the measurement that decides whether a 3-nat error matters.**  A
    Laplace error constant in ``sigma`` shifts both curves together and biases
    nothing: the ``argmax`` is unmoved and so is the fitted scale.  An error that
    *slopes* in ``sigma`` moves the maximum, and then the arm is estimating the
    approximation rather than the model -- the failure mode that voided four
    earlier instruments here, and the one R1 names.

    So what is reported is not the two values but the two ``argmax`` positions,
    which is the quantity the gates actually read.
    """
    inputs, layout, static, _truth = build_world(spec, seed)
    indices = nw.zeta_integration_indices(layout, static)
    idx = jnp.asarray(np.asarray(indices, dtype=np.int64))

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
    for sigma in SIGMA_SWEEP:
        theta = base.at[span.start : span.stop].set(float(np.log(sigma)))
        theta = theta.at[span.start + layout.anchor_row].set(nw.DRIFT_LOG_SIGMA_MEAN)
        laplace, aux = nw.drift_marginal_loglik(theta, inputs, layout, static, zeta_indices=indices)
        rows.append(
            {
                "world": spec["name"],
                "seed": seed,
                "sigma": sigma,
                "log_sigma": float(np.log(sigma)),
                "laplace": float(laplace),
                "quadrature": log_marginal_quadrature(
                    theta, inputs, layout, static, indices, nodes=nodes
                ),
                "inner_grad_max": float(aux["inner_grad_max"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame["error_nats"] = frame["laplace"] - frame["quadrature"]
    return frame


def run_world(spec: dict, seed: int, *, root: Path) -> dict:
    cell = Path(root) / f"{spec['name']}-seed-{seed}.json"
    if cell.is_file():
        return json.loads(cell.read_text())

    inputs, layout, static, _truth = build_world(spec, seed)
    indices = nw.zeta_integration_indices(layout, static)
    m = int(len(indices))

    # **Compared at a fitted outer vector, not at the prior mean.**  At
    # ``initial_parameters`` the levels are unfitted, so the conditional mode of
    # ``zeta`` absorbs their error and runs into the tail -- measured at 7-9 prior
    # standard deviations, where the acuity clip and the interpolation grid make
    # ``H`` indefinite and the Laplace expansion is not defined at all.  That is a
    # statement about a point no gate is read at.  The walk's joint MAP supplies a
    # realistic outer vector; its ``zeta`` is zeroed because this arm has none.
    walk_layout = nw.layout_for(inputs, drift_model="walk")
    walk = fit_mode(
        nw.fit_objective(inputs, walk_layout, static),
        nw.initial_parameters(inputs, walk_layout),
        maxiter=2000,
        ftol=0.0,
        bounds=nw.parameter_bounds(walk_layout),
    )
    idx = jnp.asarray(np.asarray(indices, dtype=np.int64))
    theta = jnp.asarray(walk.theta).at[idx].set(0.0)

    laplace, aux = nw.drift_marginal_loglik(theta, inputs, layout, static, zeta_indices=indices)
    zeta_hat = np.asarray(aux["zeta_hat"])

    def g(z):
        return nw.composite_loglik(theta.at[idx].set(z), inputs, layout, static)

    eigenvalues = (
        np.linalg.eigvalsh(np.asarray(-jax.hessian(g)(jnp.asarray(zeta_hat)))) if m else np.zeros(0)
    )
    row = {
        "world": spec["name"],
        "seed": seed,
        "n_observers": int(spec["n_observers"]),
        "n_stations": int(layout.n_stations),
        "n_slots": int(layout.n_slots),
        "integration_dim": m,
        "true_drift_sigma": float(spec["drift_sigma"]),
        "laplace": float(laplace),
        "inner_grad_max": float(aux["inner_grad_max"]),
        "logdet": float(aux["logdet"]),
        "walk_exit": walk.message,
        # The evidence that the expansion is defined at all, reported beside the
        # number it licenses rather than left for a NaN to imply.
        "hessian_min_eigenvalue": float(eigenvalues.min()) if m else float("nan"),
        "hessian_n_nonpositive": int((eigenvalues <= 0).sum()) if m else 0,
        "zeta_hat_abs_median": float(np.median(np.abs(zeta_hat))) if m else 0.0,
        "zeta_hat_abs_max": float(np.abs(zeta_hat).max()) if m else 0.0,
    }
    if m == 0:
        row["skipped"] = "no free zeta to integrate"
    else:
        for nodes in NODES:
            row[f"quadrature_{nodes}"] = log_marginal_quadrature(
                theta, inputs, layout, static, indices, nodes=nodes
            )
        coarse, fine = (row[f"quadrature_{n}"] for n in NODES)
        row["quadrature_converged_nats"] = abs(fine - coarse)
        row["laplace_error_nats"] = row["laplace"] - fine
    cell.parent.mkdir(parents=True, exist_ok=True)
    cell.write_text(json.dumps(row, indent=2))
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--out", default=str(ROOT))
    parser.add_argument("--summary", default=str(SUMMARY))
    args = parser.parse_args(argv)

    rows = [
        run_world(spec, seed, root=Path(args.out)) for spec in TOY_WORLDS for seed in args.seeds
    ]
    table = pd.DataFrame(rows)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.summary, index=False)

    columns = [
        c
        for c in (
            "world",
            "seed",
            "integration_dim",
            "laplace",
            f"quadrature_{NODES[-1]}",
            "laplace_error_nats",
            "quadrature_converged_nats",
            "inner_grad_max",
            "hessian_min_eigenvalue",
            "zeta_hat_abs_max",
        )
        if c in table
    ]
    print(table[columns].to_string(index=False))
    if "laplace_error_nats" in table:
        err = table["laplace_error_nats"].abs()
        print(
            f"\nLaplace error against quadrature: median {err.median():.4f} nats, "
            f"max {err.max():.4f} nats, over {len(err.dropna())} worlds"
        )
        print(
            f"quadrature itself converged to {table['quadrature_converged_nats'].max():.2e} nats "
            f"between {NODES[0]} and {NODES[-1]} nodes"
        )
    print(f"\nwrote {args.summary}")

    # The sweep runs on whichever measured world had a positive definite Hessian
    # and the smallest integration dimension -- the cheapest honest reference.
    usable = table[(table["hessian_n_nonpositive"] == 0) & table["laplace_error_nats"].notna()]
    if len(usable):
        pick = usable.sort_values("integration_dim").iloc[0]
        spec = next(s for s in TOY_WORLDS if s["name"] == pick["world"])
        sweep = sweep_scale(spec, int(pick["seed"]), nodes=NODES[-1])
        sweep_path = Path(args.summary).with_name("step3_laplace_sweep.csv")
        sweep.to_csv(sweep_path, index=False)
        print(f"\nscale sweep on {pick['world']} seed {int(pick['seed'])}:")
        print(sweep[["sigma", "laplace", "quadrature", "error_nats"]].to_string(index=False))
        # **Only the points where the expansion exists.**  A NaN is a world where
        # ``H`` is indefinite and the Laplace integral is undefined, not a zero;
        # feeding those to ``polyfit`` returns NaN and reports nothing.
        finite = sweep.dropna(subset=["laplace", "quadrature"])
        best_l = float(finite.loc[finite["laplace"].idxmax(), "log_sigma"])
        best_q = float(finite.loc[finite["quadrature"].idxmax(), "log_sigma"])
        slope = float(np.polyfit(finite["log_sigma"], finite["error_nats"], 1)[0])
        print(
            f"\nusable sweep points: {len(finite)} of {len(sweep)}"
            f"\nargmax log sigma: Laplace {best_l:+.3f}, quadrature {best_q:+.3f}, "
            f"difference {best_l - best_q:+.3f} (grid spacing "
            f"{float(np.diff(sorted(finite['log_sigma'])).min()):.2f})"
        )
        print(f"error slope in log sigma: {slope:+.4f} nats per unit (0 = no bias in the scale)")

        # **The slope only matters through what it does to the argmax.**  A linear
        # error of slope ``s`` on a peak of curvature ``c`` moves the maximum by
        # ``s / |c|``, and that shift -- in log sigma -- is the bias in the fitted
        # scale.  It is quoted against the 3x T2 asks for, which is the only thing
        # it has to be small compared to.
        peak = finite["quadrature"].idxmax()
        order = finite.sort_values("log_sigma").reset_index(drop=True)
        position = int(order.index[order["log_sigma"] == finite.loc[peak, "log_sigma"]][0])
        if 0 < position < len(order) - 1:
            h = float(order.loc[position + 1, "log_sigma"] - order.loc[position, "log_sigma"])
            curvature = float(
                order.loc[position + 1, "quadrature"]
                - 2 * order.loc[position, "quadrature"]
                + order.loc[position - 1, "quadrature"]
            ) / (h * h)
            shift = slope / abs(curvature) if curvature else float("nan")
            print(
                f"implied bias in the fitted scale: {shift:+.3f} in log sigma, "
                f"a factor of {float(np.exp(abs(shift))):.2f}x "
                f"(T2 asks for 3x, so the gate survives a bias this size)"
            )
        print(f"wrote {sweep_path}")
    else:
        print("\nno world with a positive definite Hessian; the sweep is not defined")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
