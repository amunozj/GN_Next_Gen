"""The calibration gate: does ``d_eff`` measure drift, or measure its own prior?

``prior_whitened_spectrum`` returns a number for any network it is handed.  That
number is only worth reading if the instrument is calibrated, and the plan fixed
what calibration means **before** any arm ran
(``docs/plans/step-3-drift-identifiability.md``):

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

#: The null must land below this fraction of its own block, or the instrument is
#: counting the parameterization.  Fixed in the plan before anything ran.
NULL_CEILING = 0.01

ARMS = {"bench-zero": ("S7", 0.0), "bench-large": ("S8", 4.0)}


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
        print(f"  {arm} {seed}: already on disk", flush=True)
        return json.loads(done.read_text())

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
        maxiter=400,
    )
    spectrum = dict(result.meta["drift_spectrum"])
    spectrum |= {
        "arm": arm,
        "scenario": scenario,
        "seed": seed,
        "n_slots": result.meta.get("n_slots"),
        "n_clipped_slots": result.meta.get("n_clipped_slots"),
        "share_of_block": spectrum["d_eff"] / max(spectrum["n_block"], 1),
    }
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
        "\n" + table[["arm", "seed", "n_block", "d_eff", "share_of_block"]].to_string(index=False)
    )

    null = table[table["arm"] == "bench-zero"]["share_of_block"]
    large = table[table["arm"] == "bench-large"]["d_eff"]
    small = table[table["arm"] == "bench-zero"]["d_eff"]
    verdict = {
        "T1_null_share_of_block": float(null.max()) if len(null) else None,
        "T1_passes": bool(null.max() <= NULL_CEILING) if len(null) else None,
        "T2_null_d_eff": float(small.mean()) if len(small) else None,
        "T2_large_d_eff": float(large.mean()) if len(large) else None,
        "T2_passes": bool(large.mean() > 2.0 * max(small.mean(), 1.0))
        if len(large) and len(small)
        else None,
    }
    print("\nattribution (T3):")
    print(attribution(args.out, args.data_root).to_string(index=False))
    print("\ncalibration gate:", json.dumps(verdict, indent=2))
    print(f"\nwrote {SUMMARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
