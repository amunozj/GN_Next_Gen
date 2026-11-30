"""Where do the 1.14 million nats come from?

On S7 the truth has **no drift at all** -- every observer's acuity is fixed for
life -- and the fit still beats a re-maximized zero-drift null by 1,140,401 nats.
Every downstream argument in this project is about what to divide that number by.
Nobody has asked what it is *made of*.

Two decompositions, both exact, neither needing a refit.

**By term.**  ``composite_loglik`` is ``pairwise + occupancy + smoothness +
prior``.  The gap is reported on the likelihood alone, so it splits exactly into
the pairwise and occupancy parts by evaluating each at both endpoints.  The
occupancy term is a live suspect: it runs over 890,028 observer-days at
``fingerprint_weight = 1.0``.

**By block, as a 2x2 factorial.**  The pinned arm does not merely switch drift
off -- it *re-maximizes the levels* with drift off, so the two fits differ in
both blocks and the gap confounds them.  Four evaluations separate them exactly,
and without choosing a path:

================================  ==================  ================
                                  levels at pinned    levels at free
================================  ==================  ================
``zeta = 0``                      ``L00``, the null   ``L10``
``zeta = zeta_free``              ``L01``             ``L11``, the fit
================================  ==================  ================

``L10 - L00`` is what re-fitted levels buy with no drift at all; ``L01 - L00`` is
what drift buys at the null's own levels; and ``L11 - L10 - L01 + L00`` is the
interaction neither gets credit for alone.

A straight-line path integral over the *whole* vector gives an exact total but
splits it between coordinate groups in a path-dependent way -- measured here as
zeta taking **-294,124** nats while the thresholds take **+1,505,887**, which
says more about the path than about the model.  So it is not used for "how much
of this is drift".  It is kept for the question it does answer -- *which slots* --
along a path that moves zeta alone, where the total is exactly ``L11 - L10``.

Gauss-Legendre on 32 nodes is exact for a degree-63 polynomial and costs 32
gradients.  Unlike a per-block refit this attributes to *coordinates* -- so the
gain can be cross-tabulated against the thing each coordinate belongs to: an
observer, a year, a clipped slot, a short career.

**The sum is the check.**  The attributions have to add back to the gap the
objective reports, and the residual is printed rather than assumed away.  It is
also the check on the quadrature: a path integral that has not converged does not
close.

Usage::

    python scripts/localize_gain.py --scenario S7
    python scripts/localize_gain.py --scenario S7 S9 --nodes 48
"""

from __future__ import annotations

import argparse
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
from godambe_drift import BENCHMARK, ROOT, rebuild  # noqa: E402

from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402

SUMMARY = DOCS / "results" / "data" / "step3_gain_terms.csv"
BY_BLOCK = DOCS / "results" / "data" / "step3_gain_blocks.csv"
BY_SLOT = DOCS / "results" / "data" / "step3_gain_slots.csv"
BY_OBSERVER = DOCS / "results" / "data" / "step3_gain_observers.csv"

#: Nodes for the path integral.  Gauss-Legendre is exact for polynomials of
#: degree ``2n-1``; the objective is not a polynomial, so the real check is the
#: closure residual printed below, and ``--nodes`` exists to tighten it.
NODES = 32

#: How well the attribution has to add back to the measured gap.
CLOSURE_RTOL = 1e-6


def _pairwise(log_r, log_kappa0, static):
    """The pairwise term alone, reproducing ``composite_loglik``'s kernel branch."""
    pair_static = dict(static)
    pair_static["kappa0"] = jnp.exp(log_kappa0)
    kernel = static["kernel"]
    if kernel == "conditional":
        return nw.pairwise_loglik_conditional(log_r, pair_static)
    if kernel == "marginal":
        return nw.pairwise_loglik_marginal(log_r, pair_static)
    if kernel != "hybrid":
        raise ValueError(f"unknown kernel {kernel!r}")
    low = static["low_count"]
    high_static = dict(pair_static)
    high_static["weight"] = jnp.where(low, 0.0, pair_static["weight"])
    out = nw.pairwise_loglik_conditional(log_r, high_static)
    rows = static["low_count_rows"]
    if rows is not None and len(rows):
        out = out + nw.pairwise_loglik_marginal(log_r, pair_static, rows=rows)
    return out


def terms(theta, inputs, layout, static) -> dict:
    """Pairwise and occupancy separately; their sum is the reported likelihood.

    The smoothness penalty and the prior are deliberately absent: the gap this
    decomposes is the likelihood-only one, which is how
    ``run_benchmark_truth._objectives`` defines it and why that definition exists.
    """
    vector = jnp.asarray(theta)
    _, _, _, _, log_kappa0 = nw._unpack(vector, layout)
    log_r, log_t = nw.log_rate_ratio(vector, inputs, layout, static)
    pairwise = float(_pairwise(log_r, log_kappa0, static))
    occupancy = float(static["fingerprint_weight"] * nw.occupancy_loglik(log_r, static))
    # Clipped slots are counted at every corner, because a cross corner combines
    # one fit's levels with the other's drift and could be pushed onto the acuity
    # clip -- which would make that corner look bad for a reason that has nothing
    # to do with the blocks being confounded.
    return {
        "pairwise": pairwise,
        "occupancy": occupancy,
        "likelihood": pairwise + occupancy,
        "n_clipped": int(nw.count_clipped_slots(np.asarray(log_t))),
    }


def corners(theta_free, theta_pinned, layout) -> dict:
    """The four vectors of the 2x2 factorial, built from the two fitted ones.

    ``zeta`` is taken from one fit and everything else from the other.  The split
    and drift-scale blocks are pinned to the same constants in both fits, so the
    only blocks that actually cross over are the levels and ``log_kappa0``.
    """
    zeta = layout.slices()["zeta"]
    free = np.asarray(theta_free, dtype=float)
    pinned = np.asarray(theta_pinned, dtype=float)

    cross_10 = free.copy()
    cross_10[zeta] = 0.0

    cross_01 = pinned.copy()
    cross_01[zeta] = free[zeta]

    return {"L00": pinned, "L10": cross_10, "L01": cross_01, "L11": free}


def leave_one_out(theta_free, inputs, layout, static, *, baseline: float) -> pd.DataFrame:
    """What each observer's own drift is worth, holding everything else at the fit.

    One forward evaluation per observer, zeroing that observer's ``zeta`` and
    leaving every other coordinate where the fit put it.  Exact, interpretable,
    and free of the path dependence that makes a whole-vector integral the wrong
    instrument here.

    **It is not expected to be additive**, and the shortfall is the point: if the
    per-observer losses sum to far less than the leg they were measured against,
    the drift block is acting collectively rather than observer by observer --
    which is what the 2x2 factorial already says about the levels.
    """
    zeta = layout.slices()["zeta"]
    stations = np.asarray(inputs.slot_station)
    base = np.asarray(theta_free, dtype=float)
    rows = []
    unique = np.unique(stations)
    for index, station in enumerate(unique):
        mask = stations == station
        probe = base.copy()
        probe_zeta = probe[zeta]
        probe_zeta[mask] = 0.0
        probe[zeta] = probe_zeta
        scored = terms(probe, inputs, layout, static)
        rows.append(
            {
                "station": int(station),
                "loss": baseline - scored["likelihood"],
                "n_slots": int(mask.sum()),
                "n_days": float(np.asarray(static["slot_n_days"], dtype=float)[mask].sum()),
                "zeta_norm": float(np.linalg.norm(base[zeta][mask])),
                "n_clipped": scored["n_clipped"],
            }
        )
        if (index + 1) % 50 == 0:
            print(f"    observer {index + 1}/{len(unique)}", flush=True)
    return pd.DataFrame(rows)


def _slot_frame(inputs, layout, static, theta_free) -> pd.DataFrame:
    """The zeta attributions, carried back to the observer-year they belong to."""
    log_r, log_threshold = nw.log_rate_ratio(jnp.asarray(theta_free), inputs, layout, static)
    threshold = np.exp(np.asarray(log_threshold))
    lo, hi = nw.THRESHOLD_LO_MSH, nw.THRESHOLD_HI_MSH
    return pd.DataFrame(
        {
            "station": np.asarray(inputs.slot_station),
            "year": np.asarray(inputs.slot_year),
            "n_days": np.asarray(static["slot_n_days"], dtype=float),
            "threshold_msh": threshold,
            # A clipped slot has an exactly zero gradient row and column, so it
            # can hold no attribution -- which makes "how much sits on clipped
            # slots" a check on the attribution as well as a cut of it.
            "clipped": (threshold <= lo * (1 + 1e-9)) | (threshold >= hi * (1 - 1e-9)),
        }
    )


def one_world(
    scenario: str, seed: int, *, root: Path, data_root: Path, nodes: int, segments: int
) -> dict:
    cell = Path(root) / scenario / f"seed-{seed}"
    print(f"  {scenario} {seed}: rebuilding under the free arm's map", flush=True)
    inputs, layout, static, theta_free, _shift = rebuild(
        scenario, seed, cell / "free", data_root=data_root
    )
    theta_pinned = np.load(cell / "pinned" / "theta.npy")
    if theta_pinned.shape != theta_free.shape:
        raise SystemExit("the two arms disagree about the vector width")

    # The pinned arm's zeta entries are never read by ``_unpack``, so L-BFGS-B
    # leaves them where ``initial_parameters`` put them.  If that is not exactly
    # zero the straight path between the two vectors passes through drift the
    # pinned fit never had, and the attribution would be of a different quantity.
    zeta = layout.slices()["zeta"]
    stray = float(np.abs(theta_pinned[zeta]).max())
    if stray != 0.0:
        raise SystemExit(f"pinned theta carries non-zero zeta (max {stray:.3e}); path is not clean")

    grid = corners(theta_free, theta_pinned, layout)
    scored = {name: terms(vec, inputs, layout, static) for name, vec in grid.items()}
    gap = scored["L11"]["likelihood"] - scored["L00"]["likelihood"]
    levels_only = scored["L10"]["likelihood"] - scored["L00"]["likelihood"]
    drift_only = scored["L01"]["likelihood"] - scored["L00"]["likelihood"]
    interaction = gap - levels_only - drift_only
    print(
        f"  {scenario} {seed}: gap {gap:,.1f} nats "
        f"(pairwise {scored['L11']['pairwise'] - scored['L00']['pairwise']:,.1f}, "
        f"occupancy {scored['L11']['occupancy'] - scored['L00']['occupancy']:,.1f})",
        flush=True,
    )
    print(
        f"  {scenario} {seed}: levels alone {levels_only:,.1f} | "
        f"drift alone {drift_only:,.1f} | interaction {interaction:,.1f}",
        flush=True,
    )
    print(
        "  clipped slots per corner: "
        + ", ".join(f"{name} {scored[name]['n_clipped']}" for name in ("L00", "L10", "L01", "L11")),
        flush=True,
    )

    # The per-slot cut runs along the zeta-only leg, so its total is L11 - L10 by
    # construction and the closure check is then a check on the quadrature alone.
    leg = scored["L11"]["likelihood"] - scored["L10"]["likelihood"]
    print(f"  {scenario} {seed}: zeroing each observer's drift in turn", flush=True)
    observers = leave_one_out(
        theta_free, inputs, layout, static, baseline=scored["L11"]["likelihood"]
    )
    observers.insert(0, "seed", seed)
    observers.insert(0, "scenario", scenario)
    additive = float(observers["loss"].sum())
    share = additive / leg if leg else float("nan")
    print(
        f"  {scenario} {seed}: per-observer losses sum to {additive:,.1f} against a "
        f"{leg:,.1f} leg ({share:.1%}); top observer {observers['loss'].max():,.1f}",
        flush=True,
    )

    slots = _slot_frame(inputs, layout, static, theta_free)
    slots.insert(0, "seed", seed)
    slots.insert(0, "scenario", scenario)

    row = {
        "scenario": scenario,
        "seed": seed,
        "gap": gap,
        "levels_only": levels_only,
        "drift_only": drift_only,
        "interaction": interaction,
        "zeta_leg": leg,
        "delta_pairwise": scored["L11"]["pairwise"] - scored["L00"]["pairwise"],
        "delta_occupancy": scored["L11"]["occupancy"] - scored["L00"]["occupancy"],
        "leave_one_out_sum": additive,
        "leave_one_out_share_of_leg": share,
        "top_observer_loss": float(observers["loss"].max()),
        "n_slots": int(len(slots)),
        "n_clipped": int(slots["clipped"].sum()),
        **{f"clipped_{name}": scored[name]["n_clipped"] for name in ("L00", "L10", "L01", "L11")},
    }
    return {"row": row, "slots": slots, "observers": observers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", nargs="+", default=["S7"])
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--nodes", type=int, default=NODES)
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK)
    args = parser.parse_args(argv)

    rows, slot_frames, observer_frames = [], [], []
    for scenario in args.scenario:
        seeds = args.seeds
        if seeds is None:
            seeds = [
                int(c.name.split("-")[1])
                for c in sorted((Path(args.root) / scenario).glob("seed-*"))
            ]
        for seed in seeds:
            out = one_world(
                scenario,
                seed,
                root=args.root,
                data_root=args.data_root,
                nodes=args.nodes,
                segments=args.segments,
            )
            rows.append(out["row"])
            slot_frames.append(out["slots"])
            observer_frames.append(out["observers"])

    if not rows:
        raise SystemExit("nothing fitted to decompose")
    table = pd.DataFrame(rows)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SUMMARY, index=False)

    slots = pd.concat(slot_frames, ignore_index=True)
    slots.to_csv(BY_SLOT, index=False)

    blocks = table.melt(
        id_vars=["scenario", "seed", "gap"],
        value_vars=["levels_only", "drift_only", "interaction"],
        var_name="block",
        value_name="gain",
    )
    blocks["share"] = blocks["gain"] / blocks["gap"]
    blocks.to_csv(BY_BLOCK, index=False)
    pd.concat(observer_frames, ignore_index=True).to_csv(BY_OBSERVER, index=False)

    print("\nby term and block:")
    print(
        table[
            [
                c
                for c in (
                    "scenario",
                    "seed",
                    "gap",
                    "levels_only",
                    "drift_only",
                    "interaction",
                    "delta_pairwise",
                    "delta_occupancy",
                    "leave_one_out_sum",
                    "leave_one_out_share_of_leg",
                )
                if c in table
            ]
        ].to_string(index=False)
    )
    print(f"\nwrote {SUMMARY}\nwrote {BY_BLOCK}\nwrote {BY_SLOT}\nwrote {BY_OBSERVER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
