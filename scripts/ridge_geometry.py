r"""Which directions the level-drift ridge runs along, and what would flatten it.

The 2x2 factorial priced the ridge and could not locate it.  On all four
benchmark worlds neither block gains anything alone -- ``levels_only`` -445,040,
``drift_only`` -2,048,411 -- and the whole 1,146,669-nat gain is interaction,
+3,640,120.  In the quadratic approximation that interaction is exactly
:math:`-\gamma a^* b^*`, the cross-block curvature times how far out along the
flat direction the joint fit sits, so it says a ridge is there and how much it
costs.  It cannot say **whose careers it runs through**, and it cannot be
inverted into curvatures, because anchoring the identity needs a stationary point
and the benchmark fits sit at ``grad_max`` 22k-40k.

This measures the geometry directly.  Over ``level union drift`` it takes the
canonical correlations (``inference.confounding``), reports what the leading
directions are made of, and prices one candidate fix that has no implementation
to test.

**Two beds, and the difference is the point.**  The small worlds are at a genuine
mode -- drift-block gradient <= 0.54, zero non-positive directions, 20/20 cells --
so the number means what it says.  The benchmark is not, so its reading is
descriptive of a point and is labelled that way everywhere it appears.

**Route 1 is measured, not priced.**  An earlier form of this script priced
re-centring analytically as a map ``T`` on the drift block.  No such map exists:
``drift = cumsum - career_mean`` and ``drift = cumsum - cumsum[run_start]``
differ by a per-career constant, which is an observer's ``log_threshold`` -- so
re-centring is a *joint unit-triangular shear*, not a drift-block
reparameterization.  ``test_the_centred_walk_is_the_walk_sheared_into_the_levels``
pins the identity (the likelihood difference is exactly zero).  Since
``drift_model="centred"`` is implemented, its curvature is measured directly and
nothing is left resting on the algebra.

**Route 2 is priced**, because a spectral prior is a continuous family with no
implementation.  There the algebra is clean and needs no level-side term: the
drift prior is exactly the identity in non-centred coordinates, so
``B_data = B - I`` is arithmetic.

Usage::

    python scripts/ridge_geometry.py --bed small --arms walk centred
    python scripts/ridge_geometry.py --bed benchmark --scenario S7 S9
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import small_scale_arms as ssa  # noqa: E402
from godambe_drift import BENCHMARK, REFRESH_PASSES, REFRESH_TOLERANCE, load_whitened  # noqa: E402
from godambe_drift import ROOT as BENCH_FITS  # noqa: E402
from godambe_drift import rebuild as rebuild_benchmark  # noqa: E402
from scipy.fft import dct  # noqa: E402

from gn_next_gen.inference.composite import prior_whitened_spectrum  # noqa: E402
from gn_next_gen.inference.confounding import canonical_correlations, rewhitened  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

CURVATURE = OUTPUTS / "step3" / "ridge"
#: Default for ``--out``.  The directions and pricing tables are derived from it
#: rather than fixed, so running the grid one cell per process cannot have ten
#: writers racing on one file.
SUMMARY = DOCS / "results" / "data" / "step3_ridge_geometry.csv"

#: Floors swept on every cell.  A ``rho_max`` that moves across these is noise
#: from a near-null direction rather than confounding, and the sweep is the only
#: thing that can say which it is.  The Godambe correction in this project read
#: 107x and 278,891x on twin seeds for exactly that reason -- the pre-support-fix
#: pair, kept because it is the one that shows the unboundedness; the published
#: pair is 75x and 201,510x.
FLOOR_SWEEP = (1e-4, 1e-6, 1e-8)

#: Leading direction pairs kept and described.  The ill-conditioning mass is
#: concentrated by construction, so this is generous rather than binding.
N_DIRECTIONS = 12

#: Spectral-prior tilts priced for route 2.  ``0`` reproduces the walk's own
#: unit prior and is the control: if it does not return the measured ``rho``,
#: the pricing is wrong and says so before any conclusion rests on it.
TILTS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)


# ---------------------------------------------------------------------------
# rebuilding a fit


def rebuild_small(world: str, arm: str, seed: int, *, root: Path):
    """``inputs``/``layout``/``static`` at a small world's saved ``theta``.

    The same recipe ``godambe_drift.rebuild`` uses on the benchmark: one
    structure-only pass, the saved vector substituted in, then the activity
    iterated to its fixed point under *that* vector rather than the scaffold's.
    The world itself comes from ``small_scale_arms.simulate_world`` so there is
    no second copy of the simulation arguments to drift out of step.
    """
    cell = Path(root) / world / f"seed-{seed}" / f"{arm}.json"
    if not cell.is_file():
        raise SystemExit(f"no fitted cell at {cell}")
    saved = json.loads(cell.read_text())
    theta = np.load(cell.with_suffix(".theta.npy"))

    observations, _truth, detection, activity_map = ssa.simulate_world(world, seed)
    scaffold = ssa._fit(
        observations,
        detection,
        activity_map,
        n_outer=1,
        maxiter=1,
        drift_spectrum=False,
        drift_settle=False,
        **ssa.ARM_OPTIONS[arm],
    )
    if scaffold.theta.shape != theta.shape:
        raise SystemExit(
            f"saved theta has {theta.shape} entries, the rebuilt layout wants "
            f"{scaffold.theta.shape}; the grids disagree and nothing is comparable"
        )
    inputs, layout = scaffold.inputs, scaffold.layout
    static = scaffold.static
    shift = float("nan")
    for _ in range(REFRESH_PASSES):
        series = nw.combine_series(theta, inputs, layout, static)
        previous = inputs.activity.copy()
        inputs = nw._refresh_activity(inputs, series, activity_map, detection)
        static = nw.make_static(inputs, **_static_options(scaffold))
        shift = float(
            np.nanmax(
                np.abs(
                    np.log(np.maximum(inputs.activity, 1e-9)) - np.log(np.maximum(previous, 1e-9))
                )
            )
        )
        if shift < REFRESH_TOLERANCE:
            break

    # **The invariant that says the world was rebuilt as it was fitted.**  Not a
    # formality: a scaffold built with different options would produce a
    # plausible curvature on a different objective, and nothing downstream could
    # notice.
    rebuilt = ssa._likelihood(theta, inputs, layout, static)
    if not np.isclose(rebuilt, saved["likelihood"], rtol=1e-6, atol=1e-6):
        raise SystemExit(
            f"rebuild does not reproduce the fit: likelihood {rebuilt:,.6f} against the "
            f"saved {saved['likelihood']:,.6f}"
        )
    return inputs, layout, static, theta, shift, saved


def _static_options(fit) -> dict:
    """The ``make_static`` keywords the fit used, read off its own meta."""
    meta = fit.meta
    return {
        "kernel": meta["kernel"],
        "fingerprint_weight": meta["fingerprint_weight"],
        "lambda_penalty": meta["lambda_penalty"],
        "drift_log_sigma_mean": meta["drift_log_sigma_mean"],
    }


# ---------------------------------------------------------------------------
# the joint curvature


def joint_curvature(theta, inputs, layout, static, *, checkpoint: Path):
    """The whitened curvature over ``drift union levels``, drift leading.

    Built through ``prior_whitened_spectrum`` rather than beside it, so the
    matrix measured here is the same object the drift spectrum is taken over --
    same index set from ``_marginal_drift_block``, same checkpoint format, same
    sign convention -- and is read back with ``godambe_drift.load_whitened``.
    Whitening is the identity on both blocks: the drift prior is exactly one in
    non-centred coordinates, and ``_marginal_drift_block`` sets the levels' to one
    because a diagonal whitening commutes with the Schur complement it was built
    for.
    """
    drift_indices, drift_prior = nw.drift_block_indices(layout, static)
    indices, prior, _block = nw._marginal_drift_block(layout, static, drift_indices, drift_prior)

    def final_objective(vector):
        return nw.composite_loglik(vector, inputs, layout, static)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    spectrum = prior_whitened_spectrum(
        final_objective,
        theta,
        indices=indices,
        prior_diagonal=prior,
        block=None,
        checkpoint=checkpoint,
        progress=False,
    )
    return load_whitened(checkpoint), int(len(drift_indices)), indices, spectrum


# ---------------------------------------------------------------------------
# what a direction is made of


def _trajectories(vectors, theta, inputs, layout, static, drift_indices):
    """Acuity trajectories implied by each drift-side direction, per slot.

    Taken as a directional derivative of ``log_rate_ratio``'s ``log_T`` through
    the model itself rather than reconstructed from ``cumsum`` here.  That keeps
    one definition of what a drift trajectory is, and it makes the acuity clip
    behave the way the curvature already sees it -- a clipped slot has zero
    gradient, so it contributes nothing, which is correct and not an omission.
    """
    base = jnp.asarray(theta)

    def log_threshold(vector):
        return nw.log_rate_ratio(vector, inputs, layout, static)[1]

    out = []
    for k in range(vectors.shape[1]):
        tangent = np.zeros(layout.size)
        tangent[drift_indices] = vectors[:, k]
        _, derivative = jax.jvp(log_threshold, (base,), (jnp.asarray(tangent),))
        out.append(np.asarray(derivative))
    return np.array(out)


def _ramp_and_concentration(trajectory, station_row, elapsed, n_stations):
    """Per-career linear share of a trajectory, and where its weight sits.

    ``ramp_fraction`` is a pooled R-squared of ``t ~ a_c + b_c * elapsed`` within
    each career.  The per-career intercept is in the model deliberately: a
    constant offset *is* that observer's ``log_threshold``, so leaving it free is
    what makes the number measure shape rather than level.
    """
    total = 0.0
    residual = 0.0
    per_station = np.zeros(n_stations)
    for station in range(n_stations):
        rows = station_row == station
        if rows.sum() < 2:
            continue
        values = trajectory[rows]
        years = elapsed[rows]
        centred = values - values.mean()
        per_station[station] = float(centred @ centred)
        total += per_station[station]
        span = years - years.mean()
        denominator = float(span @ span)
        slope = float(span @ centred) / denominator if denominator > 0 else 0.0
        error = centred - slope * span
        residual += float(error @ error)
    if total <= 0.0:
        return float("nan"), float("nan"), []
    weight = per_station / total
    order = np.argsort(weight)[::-1]
    return (
        1.0 - residual / total,
        float(weight[order[:3]].sum()),
        [(int(s), float(weight[s])) for s in order[:3]],
    )


def _level_content(vector, layout):
    """What the partner level direction is: one observer, or many.

    ``level_block_indices`` is thresholds (anchor dropped) then ``log_kappa0``,
    so the split is positional.  ``participation`` is the inverse participation
    ratio -- the effective number of thresholds carrying the direction.  A
    many-observer mode is the signature of the latent-activity channel, which no
    reparameterization of the drift block can reach.
    """
    weight = vector**2
    total = float(weight.sum())
    if total <= 0.0:
        return float("nan"), float("nan"), float("nan")
    weight = weight / total
    thresholds = weight[: layout.n_stations - 1]
    kappa = float(weight[layout.n_stations - 1 :].sum())
    participation = float(1.0 / np.sum(thresholds**2)) if thresholds.sum() > 0 else float("nan")
    return kappa, float(thresholds.max()), participation


# ---------------------------------------------------------------------------
# route 2: pricing a spectral prior


def spectral_basis(layout, static, drift_indices) -> np.ndarray:
    """Block-diagonal per-career DCT over the drift block.

    The walk's innovations are what ``zeta`` holds, so a DCT *of the
    innovations* has the component ``k = 0`` equal to a constant innovation --
    which is a **linear ramp** in the accumulated trajectory.  That is exactly
    the shape the ridge is suspected of running along, so it sits at one end of
    the basis and a tilt across the basis is a prior that prices ramps
    differently from wiggle.
    """
    slices = layout.slices()
    slot = np.asarray(drift_indices, dtype=np.int64) - slices["zeta"].start
    station = np.asarray(static["slot_station_row"])[slot]
    year = np.asarray(static["slot_elapsed_years"])[slot]

    basis = np.zeros((len(slot), len(slot)))
    frequency = np.zeros(len(slot), dtype=int)
    for one in np.unique(station):
        rows = np.flatnonzero(station == one)
        rows = rows[np.argsort(year[rows], kind="stable")]
        block = dct(np.eye(len(rows)), type=2, norm="ortho", axis=0)
        basis[np.ix_(rows, rows)] = block.T
        frequency[rows] = np.arange(len(rows))
    return basis, frequency, station


def spectral_prior(frequency, station, tilt: float) -> np.ndarray:
    r"""Prior curvature ``(1 + k)^-tilt``, geometric-mean normalized per career.

    **The normalization is what makes a tilt comparable to no tilt.**  A prior
    that is uniformly tighter would shrink every canonical correlation for a
    reason that has nothing to do with shape, and would read as a fix.  Fixing
    the geometric mean at one fixes :math:`\sum_k \log d_k`, which is the prior's
    contribution to a log determinant -- so the total prior information is held
    and only its distribution across frequencies moves.

    ``tilt = 0`` is the walk's own unit prior and is the control.
    """
    curvature = (1.0 + frequency).astype(float) ** (-float(tilt))
    for one in np.unique(station):
        rows = station == one
        curvature[rows] /= float(np.exp(np.mean(np.log(curvature[rows]))))
    return curvature


# ---------------------------------------------------------------------------
# one cell


def measure(label: dict, theta, inputs, layout, static, *, checkpoint: Path) -> dict:
    """Canonical correlations, direction diagnostics and route-2 pricing, one fit."""
    curvature, n_drift, indices, spectrum = joint_curvature(
        theta, inputs, layout, static, checkpoint=checkpoint
    )
    drift_indices = indices[:n_drift]

    swept = {}
    for floor in FLOOR_SWEEP:
        swept[floor] = canonical_correlations(
            curvature, n_drift, relative_floor=floor, n_vectors=N_DIRECTIONS
        )
    result = swept[nw_default_floor()]

    station_row = np.asarray(static["slot_station_row"])
    elapsed = np.asarray(static["slot_elapsed_years"])
    trajectories = _trajectories(result.first_vectors, theta, inputs, layout, static, drift_indices)

    rows = []
    for k in range(result.first_vectors.shape[1]):
        ramp, top3, top = _ramp_and_concentration(
            trajectories[k], station_row, elapsed, layout.n_stations
        )
        kappa, top_threshold, participation = _level_content(result.second_vectors[:, k], layout)
        rows.append(
            {
                **label,
                "rank": k,
                "rho": float(result.rho[k]),
                "condition": float(result.condition[k]),
                "mass_share": float(result.mass[k] / np.nansum(result.mass))
                if np.all(np.isfinite(result.mass))
                else float("nan"),
                "ramp_fraction": ramp,
                "top3_observer_share": top3,
                "top_stations": ";".join(f"{s}:{w:.3f}" for s, w in top),
                "level_kappa_share": kappa,
                "level_top_threshold_share": top_threshold,
                "level_participation": participation,
            }
        )
    directions = pd.DataFrame(rows)

    # Mass-weighted aggregate over the directions carrying half the mass: one
    # number per cell for the decision rule, rather than a per-direction table
    # that would need a reader to pick a row.
    lead = max(result.leading(0.5), 1)
    head = directions.head(lead)
    weight = head["mass_share"].to_numpy()
    weight = weight / weight.sum() if np.isfinite(weight).all() and weight.sum() > 0 else None

    def pooled(column):
        values = head[column].to_numpy()
        if weight is None or not np.isfinite(values).all():
            return float(np.nanmedian(values))
        return float(values @ weight)

    basis, frequency, station = spectral_basis(layout, static, drift_indices)
    pricing = []
    for tilt in TILTS:
        priced = canonical_correlations(
            rewhitened(curvature, n_drift, basis, spectral_prior(frequency, station, tilt)),
            n_drift,
            n_vectors=N_DIRECTIONS,
        )
        pricing.append(
            {**label, "tilt": tilt, "rho_max": float(priced.rho[0]), "rho_1": float(priced.rho[1])}
        )

    summary = {
        **label,
        "n_drift": int(n_drift),
        "n_level": int(len(indices) - n_drift),
        "d_eff_joint": float(spectrum.d_eff),
        "gradient_max": float(spectrum.gradient_max),
        "rho_max": float(result.rho[0]),
        "condition_max": float(result.condition[0]),
        "n_leading_half_mass": int(lead),
        "ramp_fraction": pooled("ramp_fraction"),
        "top3_observer_share": pooled("top3_observer_share"),
        "level_participation": pooled("level_participation"),
        "level_kappa_share": pooled("level_kappa_share"),
        "drift_trace_excluded": float(result.first_trace_excluded),
        "level_trace_excluded": float(result.second_trace_excluded),
        "n_drift_prior_dominated": int(result.n_first_prior_dominated),
        **{f"rho_max_floor_{f:.0e}": float(swept[f].rho[0]) for f in FLOOR_SWEEP},
    }
    summary["rho_max_floor_spread"] = float(
        max(swept[f].rho[0] for f in FLOOR_SWEEP) - min(swept[f].rho[0] for f in FLOOR_SWEEP)
    )
    return summary, directions, pd.DataFrame(pricing)


def nw_default_floor() -> float:
    """The floor the headline numbers are read at; the sweep reports the others."""
    return 1e-6


# ---------------------------------------------------------------------------


def collate(parts: Path, out: Path) -> int:
    """Gather the per-cell part files the grid wrote into three committed tables.

    The grid runs one cell per process so ten writers never share a file, which
    leaves the tables to be assembled afterwards.  ``bed`` is a column of every
    part, so the small worlds and the benchmark land in one table and a figure
    can put them on the same axes without a second join.
    """
    written = []
    for kind, stem in (("", "geometry"), ("_directions", "directions"), ("_pricing", "pricing")):
        files = sorted(
            f
            for f in Path(parts).glob(f"*{kind}.csv")
            if kind or ("_directions" not in f.name and "_pricing" not in f.name)
        )
        if not files:
            raise SystemExit(f"no {stem} parts under {parts}")
        table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        table = table.sort_values([c for c in ("bed", "world", "arm", "seed") if c in table])
        destination = out.with_name(f"step3_ridge_{stem}.csv")
        destination.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(destination, index=False)
        written.append((destination, len(table)))
        print(f"wrote {destination} ({len(table)} rows from {len(files)} parts)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed", choices=("small", "benchmark"), default="small")
    parser.add_argument("--arms", nargs="+", default=["walk", "centred"])
    parser.add_argument("--worlds", nargs="+", default=list(ssa.WORLDS))
    parser.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=None,
        help="small bed: which seeds to fit (default 1-10); benchmark: which to filter to",
    )
    parser.add_argument("--scenario", nargs="+", default=["S7", "S9"])
    parser.add_argument("--small-root", type=Path, default=ssa.ROOT)
    parser.add_argument("--bench-root", type=Path, default=BENCH_FITS)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK)
    parser.add_argument("--curvature", type=Path, default=CURVATURE)
    parser.add_argument("--out", type=Path, default=SUMMARY)
    parser.add_argument(
        "--collate",
        type=Path,
        default=None,
        help="gather per-cell part files from this directory into the committed tables",
    )
    args = parser.parse_args(argv)

    if args.collate is not None:
        return collate(args.collate, args.out)

    summaries, directions, pricing = [], [], []

    if args.bed == "small":
        for world in args.worlds:
            for arm in args.arms:
                for seed in args.seeds if args.seeds else range(1, 11):
                    label = {"bed": "small", "world": world, "arm": arm, "seed": seed}
                    print(f"  {world}/{arm}/seed-{seed}", flush=True)
                    pieces = rebuild_small(world, arm, seed, root=args.small_root)
                    inputs, layout, static, theta, _shift, _saved = pieces
                    cell = args.curvature / "small" / world / arm / f"seed-{seed}"
                    one, two, three = measure(
                        label, theta, inputs, layout, static, checkpoint=cell / "hessian.dat"
                    )
                    summaries.append(one)
                    directions.append(two)
                    pricing.append(three)
                    print(
                        f"    rho_max {one['rho_max']:.4f} (kappa {one['condition_max']:,.0f}), "
                        f"ramp {one['ramp_fraction']:.3f}, top3 {one['top3_observer_share']:.3f}",
                        flush=True,
                    )
    else:
        for scenario in args.scenario:
            # **``--seeds`` filters here too.**  It used to be read only on the
            # small bed, so ``--scenario S7 --seeds 20268122`` silently ran every
            # seed of S7 -- which, launched one cell per process, put two writers
            # on one ``hessian.dat`` checkpoint.
            folders = sorted((Path(args.bench_root) / scenario).glob("seed-*"))
            wanted = set(args.seeds or [])
            for folder in folders:
                seed = int(folder.name.split("-")[1])
                if wanted and seed not in wanted:
                    continue
                label = {"bed": "benchmark", "world": scenario, "arm": "walk", "seed": seed}
                print(f"  {scenario}/seed-{seed}: rebuilding", flush=True)
                inputs, layout, static, theta, _shift = rebuild_benchmark(
                    scenario, seed, folder / "free", data_root=args.data_root
                )
                cell = args.curvature / "benchmark" / scenario / f"seed-{seed}"
                print(f"  {scenario}/seed-{seed}: joint Hessian", flush=True)
                one, two, three = measure(
                    label, theta, inputs, layout, static, checkpoint=cell / "hessian.dat"
                )
                summaries.append(one)
                directions.append(two)
                pricing.append(three)
                print(
                    f"    rho_max {one['rho_max']:.4f} (kappa {one['condition_max']:,.0f}), "
                    f"ramp {one['ramp_fraction']:.3f}, top3 {one['top3_observer_share']:.3f}, "
                    f"excluded drift/level {one['drift_trace_excluded']:.3f}/"
                    f"{one['level_trace_excluded']:.3f}",
                    flush=True,
                )

    if not summaries:
        raise SystemExit("nothing measured")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # **Every output path is derived from ``--out``.**  The three tables used to
    # be module constants, which is safe serially and a silent race the moment
    # the grid is run one cell per process: ten writers, one file, last one wins.
    base = args.out.with_name(args.out.stem + ("" if args.bed == "small" else "_benchmark"))
    table = pd.DataFrame(summaries)
    table.to_csv(base.with_suffix(".csv"), index=False)
    pd.concat(directions).to_csv(base.with_name(base.stem + "_directions.csv"), index=False)
    pd.concat(pricing).to_csv(base.with_name(base.stem + "_pricing.csv"), index=False)

    shown = [
        c
        for c in (
            "world",
            "arm",
            "n_drift",
            "n_level",
            "rho_max",
            "condition_max",
            "ramp_fraction",
            "top3_observer_share",
            "level_participation",
            "rho_max_floor_spread",
            "drift_trace_excluded",
            "level_trace_excluded",
        )
        if c in table
    ]
    print("\nper cell:\n")
    print(table[shown].round(4).to_string(index=False))
    print("\nmedian by world and arm:\n")
    print(table.groupby(["world", "arm"])[shown[2:]].median().round(4).to_string())
    print(f"\nwrote {base.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
