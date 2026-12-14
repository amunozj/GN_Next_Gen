#!/usr/bin/env python
"""Why ``correction_prior_information_share`` reads 2.6e+303 on two ADR-016 arms.

``godambe_correction`` reports ``trace(H_prior) / max(trace(H), 1e-300)``.  The
clamp is a floor on a quantity that is only ever *expected* to be positive: at a
mode the penalized curvature has a positive trace.  When it is **negative** the
clamp does not guard anything, it fabricates -- ``2.6e3 / 1e-300`` is
``2.6e+303``, which is exactly what two arms wrote.  Nothing in the metadata says
so, because a share and a sentinel are both floats.

This measures the two traces directly, at each arm's own saved ``theta``, so the
inference above becomes a reading.  The trace is estimated by Hutchinson rather
than assembled: ``E[v' H v]`` over Rademacher ``v`` needs one Hessian-vector
product per probe, against one per *parameter* for the full matrix the
correction builds (6k-7k of them, 22 minutes).  The standard error is reported
beside every estimate -- the sign is the claim, and a sign needs an error bar.

**The estimate is close, not exact, and the sign does not depend on it.**  The
correction saw whatever activity its own four outer passes left behind -- the
last one still moved by 0.068 in log activity -- while this rebuild iterates to a
fixed point under the saved ``theta``.  Those are neighbouring objectives, not
the same one, and on the control arm the two traces differ by about a factor of
two.  So the point estimate is an order of magnitude; the *sign* is what the standard
error is for, and every reading below is several errors clear of zero.

The run's own share reconstructs its numerator -- with the clamp binding,
``trace(H_prior) = share * 1e-300``, which is 2598 and 3171 on the two arms
against the ~8800 measured here on every arm alike.  That factor of three is the
activity mismatch, not an inconsistency: it is the honest size of the rebuild's
error, and it is why the sign is taken from ``trace_curvature`` directly rather
than from the reconstruction.  ``share_in_meta`` is in the output, so the
reconstruction needs no column of its own.

Usage::

    python scripts/diagnose_curvature_trace.py --arms A-walk-500 A-linear-500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gn_next_gen.config import load_run_config  # noqa: E402
from gn_next_gen.graph import build_overlap_graph  # noqa: E402
from gn_next_gen.io import load_observations  # noqa: E402
from gn_next_gen.models import emissions as em  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.models.activity_map import fit_activity_map  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

RUNS = OUTPUTS / "step3" / "runs"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "step3_network.yaml"
#: Outer passes to re-settle the activity at the saved theta, as ``godambe_drift``.
REFRESH_PASSES = 6
REFRESH_TOLERANCE = 1e-3


def _spec(name: str) -> tuple[dict, object]:
    """The arm's own run spec, from the config that produced it.

    Read rather than reconstructed from ``meta.json``: the observation options
    (``kmas_role``, ``include_extension``, ``extension_post_v13_only``) are not in
    the run's metadata, their ``load_observations`` defaults all differ from what
    the config asks for, and a quietly different observation table would make
    every trace below a measurement of something else.
    """
    import importlib.util

    config = load_run_config(str(CONFIG))
    loader = importlib.util.spec_from_file_location(
        "_rnc", Path(__file__).resolve().parent / "run_network_calibration.py"
    )
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    for spec in module.run_plan(config):
        if spec["name"] == name:
            return spec, config
    raise SystemExit(f"{name} is not a run in {CONFIG.name}")


def rebuild(name: str):
    """``inputs``/``layout``/``static``/``theta`` for one record arm.

    The scaffold pass is for structure only -- the overlap graph, the pair table,
    the slot grid -- so it runs at one iteration and its own ``theta`` is thrown
    away.  The saved ``theta`` replaces it, and the activity is then iterated to
    its fixed point *under that theta*, because ``static`` carries the activity
    and a mismatched one would be a different objective.
    """
    cell = RUNS / name
    meta = json.loads((cell / "meta.json").read_text())
    spec, config = _spec(name)
    options = dict(config.params["observations"])

    anchor_rows, threshold = nw.anchor_observations(spec["anchoring"])
    observations = load_observations(
        release=config.release,
        duplicate_rule=config.duplicate_rule,
        kmas_role=config.kmas_role,
        include_extension=options.get("include_extension", True),
        extension_threshold=options.get("extension_threshold", "anchor"),
        extension_post_v13_only=options.get("extension_post_v13_only", False),
    )
    network = pd.concat(
        [
            observations[["date_ord", "station", "groups"]],
            anchor_rows[["date_ord", "station", "groups"]],
        ],
        ignore_index=True,
    )
    survey = nw.ANCHORINGS[spec["anchoring"]]["survey"]
    detection = em.build_detection_grid(
        survey,
        reference_threshold_msh=threshold,
        source=meta.get("detection_source", "empirical"),
    )
    activity_map = fit_activity_map(survey, threshold)
    graph = build_overlap_graph(network, **dict(config.params["graph"]))

    scaffold = nw.calibrate_network(
        network,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        name=f"{name}-scaffold",
        kernel=spec["kernel"],
        graph=graph,
        fingerprint_weight=spec["fingerprint_weight"],
        lambda_penalty=spec["lambda_penalty"],
        drift_log_sigma_mean=spec["drift_log_sigma_mean"],
        drift_model=spec["drift_model"],
        drift_ell=spec["drift_ell"],
        drift_linear_sigma_msh=spec["drift_linear_sigma_msh"],
        drift_linear_t_floor_msh=spec["drift_linear_t_floor_msh"],
        threshold_lo_msh=spec["threshold_lo_msh"],
        threshold_hi_msh=spec["threshold_hi_msh"],
        n_outer=1,
        maxiter=1,
        correct=False,
    )
    theta = np.load(cell / "theta.npy")
    if theta.shape != np.asarray(scaffold.theta).shape:
        raise SystemExit(
            f"{name}: saved theta has {theta.shape}, the rebuilt layout wants "
            f"{np.asarray(scaffold.theta).shape}; nothing below would be comparable"
        )

    static_options = {
        "kernel": spec["kernel"],
        "fingerprint_weight": spec["fingerprint_weight"],
        "lambda_penalty": spec["lambda_penalty"],
        "drift_log_sigma_mean": spec["drift_log_sigma_mean"],
        # ``drift_model`` is a *layout* field, not a static one, and the scaffold's
        # layout already carries it: passing it here is a TypeError, and silently
        # accepting it would be worse.
        "drift_ell": spec["drift_ell"],
        "drift_linear_sigma_msh": spec["drift_linear_sigma_msh"],
        "drift_linear_t_floor_msh": spec["drift_linear_t_floor_msh"],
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
    return inputs, layout, static, theta, shift, meta, spec


def hutchinson(fn, point: np.ndarray, *, n_probes: int, seed: int) -> tuple[float, float]:
    """``trace(-H)`` of ``fn`` at ``point``, and its standard error.

    Negated because the fit maximizes ``fn`` and the correction's ``curvature``
    is ``-H``: at a mode that is positive definite.  Rademacher probes, which
    give the lowest variance of the usual choices for this estimator.
    """
    grad = jax.grad(fn)

    def quadratic(vector):
        return jnp.vdot(vector, jax.jvp(grad, (point,), (vector,))[1])

    rng = np.random.default_rng(seed)
    draws = np.empty(n_probes)
    for i in range(n_probes):
        probe = jnp.asarray(rng.integers(0, 2, size=point.shape) * 2.0 - 1.0)
        draws[i] = -float(quadratic(probe))
    return float(draws.mean()), float(draws.std(ddof=1) / np.sqrt(n_probes))


def diagnose(name: str, *, n_probes: int, seed: int) -> dict:
    inputs, layout, static, theta, shift, meta, spec = rebuild(name)
    indices = nw.level_block_indices(layout)
    drift_indices, _ = nw.drift_block_indices(layout, static)
    indices = np.concatenate([indices, drift_indices])
    full = jnp.asarray(theta)
    objective = nw.fit_objective(inputs, layout, static)

    def reduced(sub):
        return objective(full.at[indices].set(sub))

    def reduced_prior(sub):
        vector = full.at[indices].set(sub)
        return nw.log_prior(vector, layout, static) + nw.activity_spline_penalty(
            nw.log_rate_ratio(vector, inputs, layout, static)[0], static
        )

    point = jnp.asarray(theta[indices])
    total, total_se = hutchinson(reduced, point, n_probes=n_probes, seed=seed)
    prior, prior_se = hutchinson(reduced_prior, point, n_probes=n_probes, seed=seed + 1)
    share = prior / total if total != 0 else float("nan")
    return {
        "arm": name,
        "drift_model": spec["drift_model"],
        "threshold_hi_msh": spec["threshold_hi_msh"],
        "drift_linear_sigma_msh": spec["drift_linear_sigma_msh"],
        "n_indices": int(len(indices)),
        "activity_shift": shift,
        "trace_curvature": total,
        "trace_curvature_se": total_se,
        "trace_prior_curvature": prior,
        "trace_prior_curvature_se": prior_se,
        "share_recomputed": share,
        "share_in_meta": meta.get("correction_prior_information_share"),
        "trace_sigmas_from_zero": total / total_se if total_se > 0 else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=["A-walk-500", "A-linear-500"])
    parser.add_argument("--probes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20268122)
    parser.add_argument("--out", default=str(DOCS / "results" / "data"))
    args = parser.parse_args(argv)

    rows = []
    for name in args.arms:
        if not (RUNS / name / "theta.npy").is_file():
            print(f"{name}: no theta on disk, skipped")
            continue
        row = diagnose(name, n_probes=args.probes, seed=args.seed)
        rows.append(row)
        print(
            f"{row['arm']:24s} trace(H) = {row['trace_curvature']:+.4g} "
            f"+- {row['trace_curvature_se']:.3g} "
            f"({row['trace_sigmas_from_zero']:+.1f} sigma from 0)   "
            f"trace(prior) = {row['trace_prior_curvature']:+.4g}   "
            f"share {row['share_recomputed']:+.4g} vs meta {row['share_in_meta']:.4g}",
            flush=True,
        )
    if not rows:
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "step3_curvature_trace.csv", index=False, lineterminator="\n")
    print(f"\nwrote {out / 'step3_curvature_trace.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
