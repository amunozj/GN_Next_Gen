r"""A22 Phase 0: what the noise-free recovery bias is made of, before any null is run.

``test_the_estimator_recovers_a_noise_free_network_to_one_percent`` measures a
bias in ``log r`` of about -0.06 on a network with every sampling step replaced
by its expectation.  Phase 0 asks three questions that need **no model change
and no null**, and whose answers decide whether the rest of the investigation is
worth running.

**1. Does the bias actually fail to fall with information?**  The claim it does
is what makes this a specification defect rather than ordinary shrinkage, and it
rested on -0.067 -> -0.065 -> -0.062 on a single seed.  With per-slot scatter
0.033 over ~29 free stations the standard error is ~0.006, so those steps are
inside their own noise.  This runs the three ladder cells over several seeds with
**common random numbers** -- seed ``s`` builds the same world at every size -- and
reports *paired* differences, whose variance is far smaller than the levels'.

**2. Is the generator matched in the activity dimension?**  It labels each day
with ``activity = map(level)`` and then draws the latent count from the empirical
PMF conditioned on that activity.  Nothing forces ``E[count | a]`` to equal
``map^-1(a)``, and it does not: the latent mean runs about twice the level that
produced it.  The estimator re-derives activity from the anchor's counts, so it
lands about a log-unit above the activity the data were generated at.

**3. Where is the truth target evaluated?**  ``_true_log_r`` reads
``fit.inputs.activity`` -- an *output of the estimator*, refreshed every outer
pass.  So part of the measured bias is the test comparing two quantities that are
not the same quantity, which is the defect ADR-014 was written for.

The two decision statistics are ``bias`` and ``threshold_bias``.  ``log T`` is a
scalar per station and depends on no activity convention, so it cannot be moved
by re-pointing the target::

    threshold_bias ~ 0  while bias < 0   -> the defect is the activity convention
    threshold_bias ~ -bias / 0.253       -> the estimator is genuinely biased

0.253 is the detection table's median elasticity (``network.py:191-194``).

Usage::

    python scripts/diagnose_noise_free_bias.py --seeds 6
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gn_next_gen.models.emissions as em  # noqa: E402
import gn_next_gen.models.network as nw  # noqa: E402
from gn_next_gen.graph.overlap import decimal_year  # noqa: E402
from gn_next_gen.models.activity_map import ActivityMap, smooth_counts  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"

#: The three ladder cells.  30x3000 -> 30x9000 adds days to existing slots;
#: 30x9000 -> 60x9000 adds observers, and so partners per slot.  The model
#: carries one free ``zeta`` per observer-**year**, so only the second step adds
#: information *per slot* -- which is why a per-slot mechanism is flat in
#: ``n_days`` by construction and the first step proves nothing either way.
LADDER: tuple[tuple[int, int], ...] = ((30, 3000), (30, 9000), (60, 9000))

#: The detection table's median elasticity, used only to turn a threshold bias
#: into the ``log r`` bias it would imply.
ELASTICITY = 0.253


def activity_map() -> ActivityMap:
    """The fixture the recovery tests use, kept identical to them."""
    return ActivityMap(
        survey="rgo",
        amplitude=0.2155,
        exponent=1.1414,
        r_log=0.99,
        residual_sd=0.1,
        gn_lo=0.5,
        gn_hi=12.0,
        n_days=1000,
        threshold_msh=35.0,
    )


def fitted_style_activity(days: np.ndarray, latent: np.ndarray, amap, detection) -> np.ndarray:
    """What ``build_inputs`` derives from the anchor's counts, per day.

    The anchor reports the latent count exactly in a noise-free world, so this
    reproduces the estimator's activity without running the estimator:
    smooth, average within a calendar year, then push through the map.  Note the
    order -- ``map(mean)``, not ``mean(map)`` -- because the map is convex.
    """
    smoothed = smooth_counts(days, latent)
    year = np.floor(decimal_year(smoothed.index.to_numpy())).astype(np.int64)
    by_year = pd.DataFrame({"year": year, "gn": smoothed.to_numpy()}).groupby("year")["gn"].mean()
    per_year = np.clip(
        np.asarray(amap(by_year.to_numpy()), dtype=float),
        detection.activity.min(),
        detection.activity.max(),
    )
    day_year = np.floor(decimal_year(days)).astype(np.int64)
    return pd.Series(per_year, index=by_year.index).reindex(day_year).to_numpy()


def free_decomposition(observations, truth, detection, amap) -> dict:
    """The two harness terms, measured without fitting anything.

    ``truncation`` is what the integer cast in ``pair_table`` does to a
    ratio-of-sums; ``target_activity`` is how far the test's truth target sits
    from the quantity the data carry, which enters the bias with the opposite
    sign.
    """
    latent = truth.attrs["latent"]
    generating = truth.attrs["activity"].to_numpy()
    days = latent.index.to_numpy()
    fitted = fitted_style_activity(days, latent.to_numpy(), amap, detection)

    anchor = observations[observations.station == nw.ANCHOR_STATION].set_index("date_ord")["groups"]
    per_observer = []
    for _station, block in observations[observations.station != nw.ANCHOR_STATION].groupby(
        "station"
    ):
        reference = anchor.reindex(block["date_ord"]).to_numpy()
        counts = block["groups"].to_numpy()
        usable = np.isfinite(reference) & (reference > 0)
        if usable.sum() < 30:
            continue
        exact = np.log(counts[usable].sum() / reference[usable].sum())
        floored = np.log(
            max(np.floor(counts[usable]).sum(), 1e-9) / max(np.floor(reference[usable]).sum(), 1e-9)
        )
        per_observer.append(floored - exact)

    gaps = []
    for _station, block in truth.attrs["thresholds"].groupby("station"):
        thresholds = block["threshold_msh"].to_numpy()
        where = np.searchsorted(days, block["date_ord"].to_numpy())
        at_generating = np.asarray(detection(thresholds, generating[where]))
        at_fitted = np.asarray(detection(thresholds, fitted[where]))
        gaps.append(float(np.mean(at_fitted - at_generating)))

    counts = observations["groups"].to_numpy(dtype=float)
    return {
        "truncation": float(np.mean(per_observer)),
        "target_activity": -float(np.mean(gaps)),
        "share_non_integer": float(np.mean(counts != np.floor(counts))),
        "truncation_loss_per_row": float(np.mean(counts - np.floor(counts))),
        "share_above_pair_max": float(np.mean(counts > 41)),
        "log_activity_gap": float(np.nanmean(np.log(fitted) - np.log(generating))),
    }


def one_cell(n_observers: int, n_days: int, seed: int, detection, amap) -> dict:
    """One ladder cell: simulate, fit, and read both bias statistics off it."""
    started = time.time()
    observations, truth = nw.simulate_matched_network(
        detection,
        n_observers=n_observers,
        n_days=n_days,
        activity_map=amap,
        noise_free=True,
        seed=seed,
    )
    fit = nw.calibrate_network(
        observations,
        detection=detection,
        activity_map=amap,
        anchor_station=nw.ANCHOR_STATION,
        kernel="conditional",
        fingerprint_weight=0.0,
        lambda_penalty=0.0,
        n_outer=3,
        correct=False,
        maxiter=400,
        min_overlap_days=30,
    )
    log_r, log_threshold = nw.log_rate_ratio(
        jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static
    )
    index = {int(year): i for i, year in enumerate(fit.inputs.years)}
    slot_activity = fit.inputs.activity[[index[int(y)] for y in fit.inputs.slot_year]]
    true_threshold = truth.set_index("station")["true_threshold_msh"]
    target = np.asarray(
        detection(true_threshold.reindex(fit.inputs.slot_station).to_numpy(), slot_activity)
    )
    free = fit.inputs.slot_station != nw.ANCHOR_STATION

    # ``log T`` is activity-free, so this statistic cannot be moved by
    # re-pointing the truth target.  It is the decision point.
    station_bias = (
        pd.DataFrame(
            {
                "station": fit.inputs.slot_station[free],
                "error": np.asarray(log_threshold)[free]
                - np.log(true_threshold.reindex(fit.inputs.slot_station).to_numpy())[free],
            }
        )
        .groupby("station")["error"]
        .mean()
    )

    error = np.asarray(log_r)[free] - target[free]
    row = {
        "n_observers": n_observers,
        "n_days": n_days,
        "seed": seed,
        "bias": float(error.mean()),
        "scatter": float(error.std()),
        "n_free_slots": int(free.sum()),
        "n_free_stations": int(len(station_bias)),
        "threshold_bias": float(station_bias.mean()),
        "threshold_bias_sd": float(station_bias.std()),
        "seconds": round(time.time() - started, 1),
    }
    row |= free_decomposition(observations, truth, detection, amap)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--out", default=str(DATA / "step3_noise_free_bias.csv"))
    args = parser.parse_args(argv)

    detection = em.detection_grid("rgo")
    amap = activity_map()

    rows = []
    for n_observers, n_days in LADDER:
        for seed in range(1, args.seeds + 1):
            row = one_cell(n_observers, n_days, seed, detection, amap)
            rows.append(row)
            print(
                f"{n_observers:3d}x{n_days:<5d} seed {seed}: bias {row['bias']:+.4f}  "
                f"B_T {row['threshold_bias']:+.4f}  "
                f"trunc {row['truncation']:+.4f}  target {row['target_activity']:+.4f}  "
                f"({row['seconds']}s)",
                flush=True,
            )

    frame = pd.DataFrame(rows)
    out = Path(args.out)
    frame.to_csv(out, index=False, lineterminator="\n")
    print(f"\nwrote {out}  ({len(frame)} rows)\n")

    # --- the gate: paired differences along the ladder ---
    wide = frame.pivot_table(index="seed", columns=["n_observers", "n_days"], values="bias")
    print("the ladder, paired over seeds (common random numbers):")
    for cell in LADDER:
        column = wide[cell]
        print(
            f"  {cell[0]:3d}x{cell[1]:<5d}  mean {column.mean():+.4f}  "
            f"se {column.std(ddof=1) / np.sqrt(len(column)):.4f}"
        )
    for left, right in zip(LADDER[:-1], LADDER[1:], strict=False):
        difference = wide[right] - wide[left]
        se = difference.std(ddof=1) / np.sqrt(len(difference))
        verdict = "FALLS" if difference.mean() > 2 * se else "no resolvable change"
        print(
            f"  {left[0]}x{left[1]} -> {right[0]}x{right[1]}: "
            f"paired {difference.mean():+.4f} +/- {se:.4f}  -> {verdict}"
        )

    print("\nthe decision statistic (activity-free, cannot be re-pointed):")
    for cell in LADDER:
        block = frame[(frame.n_observers == cell[0]) & (frame.n_days == cell[1])]
        implied = -block["threshold_bias"].mean() * ELASTICITY
        print(
            f"  {cell[0]:3d}x{cell[1]:<5d}  B_T {block['threshold_bias'].mean():+.4f}  "
            f"-> implies {implied:+.4f} of the {block['bias'].mean():+.4f} bias "
            f"({abs(implied / block['bias'].mean()):.0%})"
        )

    print("\nthe two harness terms, measured without fitting:")
    for name in ("truncation", "target_activity"):
        column = frame[name]
        print(
            f"  {name:16s} {column.mean():+.4f} +/- {column.std(ddof=1) / np.sqrt(len(column)):.4f}"
        )
    total = frame["truncation"].mean() + frame["target_activity"].mean()
    print(f"  {'sum':16s} {total:+.4f}  against a measured bias of {frame['bias'].mean():+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
