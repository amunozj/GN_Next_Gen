"""Batch B of step-3-24: matched synthetic recovery under the 2x2, plus a null.

ADR-014 rule 4.  Batch A measures how far the real fit moves; this is the only
batch that can say whether the corrected likelihood recovers planted thresholds
*better*.  It is matched by construction, so it bounds the solver's own
contribution and is **not** evidence of accuracy -- Step 2's blind benchmark is.

**Every arm is matched to itself.**  ``simulate_matched_network`` and
``make_static`` both read the count prior, so an arm that corrects the estimator
and not the world is unmatched, and the mismatch shows up as a threshold bias
that belongs to neither.  Each arm therefore sets ``legacy_activity_weighting``
on both sides, which is why the simulator carries the flag at all.

**The null.**  One extra world where every observer is planted at the same
acuity.  Nothing is there to recover, so the spread the estimator invents is the
floor the other four arms have to beat before their recovery means anything.

Usage::

    python scripts/run_step3_correction_recovery.py            # ~30 min, 8 cores
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

CSV = DOCS / "results" / "data" / "step3_corr_recovery.csv"
NOISE_FREE_CSV = DOCS / "results" / "data" / "step3_corr_noisefree.csv"
CACHE = OUTPUTS / "step3" / "corrections" / "recovery"

#: Spelled out, not "null": ``pandas.read_csv`` turns a bare ``null`` into NaN,
#: and a row whose own label parses away is a trap for every later reader.
NULL = "N-equal-acuity"

#: arm -> (legacy_acf_index, legacy_activity_weighting)
ARMS: dict[str, tuple[bool, bool]] = {
    "A0-neither": (True, True),
    "A1-lag": (False, True),
    "A2-binning": (True, False),
    "A3-both": (False, False),
}

#: The commit at which the ``legacy_*`` flags this script drives still exist.
#: They were removed once report 24 shipped, because a bug-compatibility switch
#: that outlives its report becomes a trap: every later reader has to work out
#: whether a run took the corrected path.  The arms are therefore **not**
#: re-runnable at HEAD, and this script says so rather than failing on a
#: ``TypeError`` three frames down.
LEGACY_COMMIT = "58b2f43"

REFUSAL = (
    "the legacy_* flags were removed after report 24 shipped, so these arms "
    f"cannot be refitted at HEAD.  To reproduce them: git checkout {LEGACY_COMMIT}.  "
    "The fitted outputs and their CSVs are committed; see "
    "docs/results/step-3-24-the-two-corrections.md."
)

#: The ten-observer world report 01 is drawn on, so batch B and the explainer
#: describe the same network.
from make_step3_method_figures import FIT_OPTIONS, TOY_QUIET, _activity_map  # noqa: E402


def _recovery(
    tag: str, *, legacy_acf: bool, legacy_weighting: bool, world: dict, null: bool = False
) -> dict:
    import jax.numpy as jnp

    from gn_next_gen.models import emissions as em
    from gn_next_gen.models import network as nw

    detection = em.detection_grid("rgo")
    activity_map = _activity_map(detection)
    observations, truth = nw.simulate_matched_network(
        detection,
        drift_sigma=float(nw.DRIFT_SIGMA),
        activity_map=activity_map,
        legacy_activity_weighting=legacy_weighting,
        **world,
    )
    started = time.time()
    fit = nw.calibrate_network(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        kernel="hybrid",
        lambda_penalty=nw.LAMBDA_PENALTY,
        correct=False,
        seed=0,
        legacy_acf_index=legacy_acf,
        legacy_activity_weighting=legacy_weighting,
        **FIT_OPTIONS,
    )
    log_r, _log_threshold = nw.log_rate_ratio(
        jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static
    )
    log_r = np.asarray(log_r)
    tmap = truth.set_index("station")["true_threshold_msh"]
    index = {int(y): i for i, y in enumerate(fit.inputs.years)}
    slot_activity = fit.inputs.activity[[index[int(y)] for y in fit.inputs.slot_year]]
    true_log_r = np.asarray(
        detection(tmap.reindex(fit.inputs.slot_station).to_numpy(), slot_activity)
    )
    free = np.asarray(fit.inputs.slot_station) != nw.ANCHOR_STATION

    error = log_r[free] - true_log_r[free]
    spread = float(np.std(true_log_r[free]))
    row = {
        "arm": tag,
        "legacy_acf_index": legacy_acf,
        "legacy_activity_weighting": legacy_weighting,
        "n_slots_free": int(free.sum()),
        "mean_groups": float(observations["groups"].mean()),
        "spotless_share": float((observations["groups"] == 0).mean()),
        "bias_log_r": float(np.mean(error)),
        "rmse_log_r": float(np.sqrt(np.mean(error**2))),
        "true_spread_log_r": spread,
        "fitted_spread_log_r": float(np.std(log_r[free])),
        "objective": max((p["objective"] for p in fit.passes if p.get("accepted")), default=np.nan),
        "mode_grad_max": float(fit.meta.get("mode_grad_max", np.nan)),
        "seconds": time.time() - started,
    }
    # **The fair recovery score.**  The four arms do not fit the same world: the
    # count prior is read by the simulator too, so correcting it changes the data
    # (mean 5.18 -> 2.26 groups a day).  Raw RMSE across arms would compare two
    # difficulties; RMSE over each world's own planted spread does not.
    #
    # Both are left empty on the null, where there is no planted spread to divide
    # by and nothing for a correlation to track.  ``fitted_spread_log_r`` is the
    # number the null exists to give: what the estimator invents from nothing.
    row["rmse_over_spread"] = np.nan if null else float(row["rmse_log_r"] / spread)
    row["corr_log_r"] = np.nan if null else float(np.corrcoef(log_r[free], true_log_r[free])[0, 1])
    return row


def _noise_free(tag: str, *, legacy_acf: bool, legacy_weighting: bool) -> dict:
    """The SDSS test under one arm: sampling removed, what is left is the model.

    ``tests/test_network_model.py`` carried this as a **strict xfail** -- A22 not
    met, bias -0.067 against a 1% bar, attributed to the product degeneracy
    between the acuity and the split rate.  Correcting the count prior's activity
    scale made it pass, so the attribution was wrong, and the xfail did exactly
    what its own note asked it to do.  This is the measurement behind that.
    """
    import jax.numpy as jnp

    from gn_next_gen.models import emissions as em
    from gn_next_gen.models import network as nw

    detection = em.detection_grid("rgo")
    activity_map = _activity_map(detection)
    observations, truth = nw.simulate_matched_network(
        detection,
        n_observers=30,
        n_days=3000,
        activity_map=activity_map,
        noise_free=True,
        legacy_activity_weighting=legacy_weighting,
        seed=1,
    )
    fit = nw.calibrate_network(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        # **The test's own shape, not this script's.**  ``tests/test_network_model``
        # fits the noise-free world with Kernel A alone, no fingerprint term and no
        # smoothness penalty, so what the bias measures is the pair kernel and the
        # parameterization and nothing else.  Changing any of these changes the
        # number A22 is read against.
        kernel="conditional",
        fingerprint_weight=0.0,
        lambda_penalty=0.0,
        min_overlap_days=30,
        n_outer=3,
        maxiter=400,
        correct=False,
        seed=0,
        legacy_acf_index=legacy_acf,
        legacy_activity_weighting=legacy_weighting,
    )
    log_r, log_threshold = nw.log_rate_ratio(
        jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static
    )
    log_r = np.asarray(log_r)
    _lt, log_split, _lds, _zeta, log_kappa = nw._unpack(jnp.asarray(fit.theta), fit.layout)
    tmap = truth.set_index("station")["true_threshold_msh"]
    index = {int(y): i for i, y in enumerate(fit.inputs.years)}
    slot_activity = fit.inputs.activity[[index[int(y)] for y in fit.inputs.slot_year]]
    true_log_r = np.asarray(
        detection(tmap.reindex(fit.inputs.slot_station).to_numpy(), slot_activity)
    )
    free = np.asarray(fit.inputs.slot_station) != nw.ANCHOR_STATION
    split = np.asarray(jnp.log1p(jnp.exp(log_split)))[np.asarray(fit.static["slot_station_row"])]
    return {
        "arm": tag,
        "legacy_acf_index": legacy_acf,
        "legacy_activity_weighting": legacy_weighting,
        "bias_log_r": float(np.mean(log_r[free] - true_log_r[free])),
        "abs_bias": float(abs(np.mean(log_r[free] - true_log_r[free]))),
        "rmse_log_r": float(np.sqrt(np.mean((log_r[free] - true_log_r[free]) ** 2))),
        "max_split": float(np.max(np.abs(split))),
        "kappa": float(np.exp(log_kappa)),
        "passes_one_percent": bool(abs(np.mean(log_r[free] - true_log_r[free])) < 0.01),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument(
        "--noise-free", action="store_true", help="the A22 table instead of the recovery one"
    )
    args = parser.parse_args(argv)
    # Every arm here sets a flag on both the simulator and the estimator, so
    # unlike the batch A script there is no half of this that still runs.  The
    # body below is kept, unreachable, as the record of what was fitted: it is
    # what ``git checkout`` of the commit above gets you.
    parser.error(REFUSAL)

    CACHE.mkdir(parents=True, exist_ok=True)
    if args.noise_free:
        rows = [
            _noise_free(tag, legacy_acf=acf, legacy_weighting=weighting)
            for tag, (acf, weighting) in ARMS.items()
            if args.arms is None or tag in args.arms
        ]
        frame = pd.DataFrame(rows)
        NOISE_FREE_CSV.parent.mkdir(parents=True, exist_ok=True)
        frame.round(6).to_csv(NOISE_FREE_CSV, index=False)
        print(frame.to_string(index=False))
        print(f"\nwrote {NOISE_FREE_CSV}")
        return 0

    rows = []
    wanted = args.arms or [*ARMS, NULL]
    for tag in wanted:
        null = tag == NULL
        if null:
            # Same world, one acuity for everybody, under the corrected arm.
            world = {**TOY_QUIET, "threshold_lo": 30.0, "threshold_hi": 30.0}
            legacy_acf, legacy_weighting = False, False
        else:
            world = TOY_QUIET
            legacy_acf, legacy_weighting = ARMS[tag]
        print(f"=== {tag}", flush=True)
        row = _recovery(
            tag, legacy_acf=legacy_acf, legacy_weighting=legacy_weighting, world=world, null=null
        )
        print("    " + json.dumps({k: v for k, v in row.items() if k != "arm"}, default=float))
        rows.append(row)

    frame = pd.DataFrame(rows)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.round(6).to_csv(CSV, index=False)
    print(frame.to_string(index=False))
    print(f"\nwrote {CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
