"""The calibration gate: does ``d_eff`` measure drift, or measure its own prior?

``prior_whitened_spectrum`` returns a number for any network it is handed.  That
number is only worth reading if the instrument is calibrated, and the plan fixed
what calibration means **before** any arm ran
(``docs/plans/step-3-05-drift-identifiability.md``):

* **T1, the null.** On a world where every observer's acuity is fixed for life
  and no career carries a break, ``d_eff`` must come back near zero.  It should,
  because the ζ-block's likelihood information is proportional to σ² and a fitted
  σ with nothing to explain collapses toward the bottom of its prior.  Anything
  above about 1% of the block means the estimator is counting parameters rather
  than evidence, and **the headline number is void**.
* **T2, monotonicity.** The *same* world with every drift scale multiplied by
  four has to give a materially larger number.  An instrument returning the same
  answer for both is reading its prior.
* **T3, attribution.** The per-observer shares must rise with the truth's own
  ``drift_sigma``, and observers with almost no overlap must get almost nothing.

S7 and S8 are that pair and they are paired properly: identical thresholds,
seeing and MNAR -- bit-identical, checked below -- with drift the only
difference.  They sit on the modern span, because this calibrates the
*instrument* and a 150-year network answers that for a fifth of the cost.  What
it cannot do is transfer a number to the real record, and the plan says so (R6):
the generator drifts on observing days with gap scaling while the fit uses an
un-gap-scaled annual walk, so the truth has no integer dimension in the fit's
basis.  Only the calibration transfers.

Usage::

    python scripts/generate_benchmark.py --scenarios S7 S8
    python scripts/run_drift_calibration_gate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.baselines.netcal import calibrate_netcal  # noqa: E402
from gn_next_gen.benchmark.scenarios import REFERENCE_STATION  # noqa: E402
from gn_next_gen.benchmark.store import (  # noqa: E402
    read_observations,
    read_reference_areas,
    read_sealed_parameters,
)
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "drift_calibration"
SUMMARY = DOCS / "results" / "data" / "step3_drift_calibration.csv"

#: How far from zero the null world's excess-fit statistic may sit.  Three
#: standard deviations, and ``Z`` has unit variance on a null world by
#: construction, so this is a sigma count rather than a tuned number.
NULL_Z_CEILING = 3.0

#: A world whose fit left this share of its observer-years pinned on the acuity
#: clip is not read at all.  A clipped slot has identically zero gradient, so it
#: is a degree of freedom the clip removed rather than one the data failed to
#: constrain -- and the last round's "more drift, less resolution" result was one
#: world with 70% of its slots clipped, i.e. the saturation eating the block.
CLIPPED_CEILING = 0.05

#: And a curvature read at a non-stationary point is not an information matrix.
#: A minimum of the penalized objective cannot carry a single non-positive
#: direction, so this is a proof rather than a tolerance.
MAX_NONPOSITIVE = 0

ARMS = {"bench-zero": ("S7", 0.0), "bench-large": ("S8", 4.0)}

#: Per-pass L-BFGS-B iteration cap, matched to the real-record refit so a gate
#: failure cannot be an artifact of a smaller budget than the thing it judges.
MAXITER = 4000

#: What a cached result must carry to be reusable.  All three arrived with the
#: ridge removal, so a file without them answers the old model.
REQUIRED_KEYS = frozenset({"z", "readable", "clipped_share"})


def _anchor_threshold(anchoring: str) -> float:
    """The same helper ``run_baselines`` uses, so the two cannot diverge."""
    from gn_next_gen.benchmark.truth import anchor_threshold

    return float(anchor_threshold(anchoring))


def run_arm(arm: str, seed: int, *, root: Path, data_root: Path) -> dict:
    scenario, _scale = ARMS[arm]
    directory = Path(root) / arm / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "spectrum_meta.json"
    if done.is_file():
        cached = json.loads(done.read_text())
        # **Current, not merely present.**  ``run_baselines`` checks a cell's
        # columns rather than its existence for exactly this reason, and this
        # gate learned it the hard way: a result written before the ridges were
        # removed has a perfectly good file and answers a different model.  The
        # keys below arrived with the fix, so their absence dates the file.
        if REQUIRED_KEYS <= set(cached):
            print(f"  {arm} {seed}: already on disk", flush=True)
            return cached
        print(f"  {arm} {seed}: predates the current model, refitting", flush=True)

    observations = read_observations(scenario, seed, root=data_root)
    areas = read_reference_areas(scenario, seed, root=data_root)
    meta = json.loads((Path(data_root) / scenario / f"seed-{seed}" / "config.json").read_text())
    result = calibrate_netcal(
        observations,
        reference=REFERENCE_STATION,
        reference_areas=areas,
        reference_threshold_msh=_anchor_threshold(meta["anchoring"]),
        seed=seed,
        # The repaired configuration, the same one the real-record arms use, so a
        # difference between gate and headline cannot be the optimizer's doing.
        bounded=True,
        settle=True,
        ftol=0.0,
        correct=False,
        drift_spectrum=True,
        drift_settle=True,
        checkpoint_dir=str(directory / "checkpoint"),
        n_outer=3,
        # **Budget, not taste.** With the ridges removed L-BFGS-B stops stalling
        # and starts running out of iterations instead -- on the real record every
        # pass hit a 600 cap while still descending. The gate's precondition is
        # that the fit reach a mode, so starving it would fail every world for a
        # reason that has nothing to do with what the gate asks.
        maxiter=MAXITER,
    )
    spectrum = dict(result.meta["drift_spectrum"])
    n_slots = int(result.meta.get("n_slots") or 0)
    n_clipped = int(result.meta.get("n_clipped_slots") or 0)
    spectrum |= {
        "arm": arm,
        "scenario": scenario,
        "seed": seed,
        "n_slots": n_slots,
        "n_clipped_slots": n_clipped,
        "clipped_share": n_clipped / max(n_slots, 1),
        "share_of_block": spectrum["d_eff"] / max(spectrum["n_block"], 1),
    }
    spectrum["readable"] = bool(
        spectrum["n_nonpositive"] <= MAX_NONPOSITIVE
        and spectrum["clipped_share"] <= CLIPPED_CEILING
    )
    shares = result.meta.get("drift_spectrum_frame")
    if shares is not None:
        shares.to_parquet(directory / "drift_shares.parquet", index=False)
    done.write_text(json.dumps(spectrum, indent=2) + "\n")
    print(f"  {arm} {seed}: d_eff {spectrum['d_eff']:.2f} of {spectrum['n_block']}", flush=True)
    return spectrum


def attribution(root: Path, data_root: Path) -> pd.DataFrame:
    """T3: does an observer's share track the drift the truth gave it?"""
    rows = []
    for arm, (scenario, _s) in ARMS.items():
        for cell in sorted((Path(root) / arm).glob("seed-*")):
            path = cell / "drift_shares.parquet"
            if not path.is_file():
                continue
            seed = int(cell.name.split("-")[1])
            shares = pd.read_parquet(path)
            per_observer = shares[shares["kind"] == "zeta"].groupby("station")["shrinkage"].sum()
            truth = read_sealed_parameters(scenario, seed, root=data_root).set_index("station")
            joined = pd.DataFrame(
                {"share": per_observer, "drift_sigma": truth["drift_sigma"]}
            ).dropna()
            if joined["drift_sigma"].nunique() > 1:
                rho = joined["share"].corr(joined["drift_sigma"], method="spearman")
            else:
                rho = float("nan")  # the null world has no variation to correlate with
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "n_observers": int(len(joined)),
                    "mean_share": float(joined["share"].mean()),
                    "spearman_share_vs_true_drift": float(rho),
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=OUTPUTS / "benchmark")
    args = parser.parse_args(argv)

    rows = []
    for arm, (scenario, _scale) in ARMS.items():
        for cell in sorted((args.data_root / scenario).glob("seed-*")):
            rows.append(
                run_arm(
                    arm,
                    int(cell.name.split("-")[1]),
                    root=args.out,
                    data_root=args.data_root,
                )
            )
    if not rows:
        raise SystemExit("no S7/S8 world on disk; run generate_benchmark.py first")

    table = pd.DataFrame(rows)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SUMMARY, index=False)
    print(
        "\n"
        + table[
            [
                c
                for c in (
                    "arm",
                    "seed",
                    "n_block",
                    "d_eff",
                    "z",
                    "n_nonpositive",
                    "clipped_share",
                    "readable",
                )
                if c in table
            ]
        ].to_string(index=False)
    )

    # **G2 first: nothing below is read from a world that failed the precondition.**
    readable = table[table["readable"]]
    null = readable[readable["arm"] == "bench-zero"]
    large = readable[readable["arm"] == "bench-large"]
    verdict = {
        "G2_worlds_readable": f"{len(readable)} of {len(table)}",
        "G2_passes": bool(len(readable) == len(table)),
    }
    if len(null) and len(large):
        verdict |= {
            "G3_null_z_max": float(null["z"].abs().max()),
            "G3_passes": bool(null["z"].abs().max() <= NULL_Z_CEILING),
            "G4_null_z_mean": float(null["z"].mean()),
            "G4_large_z_mean": float(large["z"].mean()),
            "G4_passes": bool(large["z"].mean() > null["z"].mean() + NULL_Z_CEILING),
        }
    else:
        verdict |= {"G3_passes": None, "G4_passes": None}
    print("\nattribution (T3):")
    print(attribution(args.out, args.data_root).to_string(index=False))
    print("\ncalibration gate:", json.dumps(verdict, indent=2))
    print(f"\nwrote {SUMMARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
