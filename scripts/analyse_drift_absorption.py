"""On a world with no drift, what is the drift block absorbing?

S7's ``drift_scale`` is 0: every observer's acuity is fixed for life, the sealed
per-day threshold table has a per-station range of exactly 0.0000, and no career
carries a break.  **So every wiggle in a recovered acuity trajectory on S7 is
error, by construction** -- there is no signal for it to be partly right about.
That makes the question "what does the drift block soak up" answerable here in a
way it never is on the real record.

The candidates are the per-observer properties the fit does not carry.  The model
pins the split rate at zero and has no per-observer parameter at all for seeing,
softness or the MNAR tendency, while the generator draws all four
(``observer_parameters.parquet``).  If invented drift tracks one of them, that is
the misspecification the drift is standing in for.

Two controls matter and are reported beside the rest:

* **observing density.** A career with few observing days per year has a noisier
  acuity estimate, so some invented drift is ordinary sampling error rather than
  anything absorbed.  A predictor that only correlates because it correlates with
  density has not been shown to do anything.
* **the anchor**, excluded: its acuity is pinned by ``_unpack``, so it cannot
  invent drift and would sit at exactly zero.

Usage::

    python scripts/run_benchmark_truth.py --scenario S7
    python scripts/analyse_drift_absorption.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.scenarios import REFERENCE_STATION  # noqa: E402
from gn_next_gen.benchmark.store import read_sealed_parameters  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "benchmark_truth"
SUMMARY = DOCS / "results" / "data" / "step3_drift_absorption.csv"
SCORES = DOCS / "results" / "data" / "step3_drift_absorption_scores.csv"

#: What the generator gives an observer and the fit has no parameter for.  The
#: split is the one exception: the fit *has* ``log_split`` and pins it at zero, so
#: it is a declared assumption rather than an omission -- and therefore the first
#: candidate for something the drift has to absorb.
CANDIDATES = ("p_split", "mnar_omega", "seeing_sigma", "softness", "base_threshold_msh")

#: Controls, not candidates.  A predictor that merely tracks these explains nothing.
CONTROLS = ("mean_days_per_year", "n_years")


def invented_drift(slots: pd.DataFrame) -> pd.DataFrame:
    """Per-observer spread of the recovered acuity, which on S7 is all error.

    Measured on ``log(threshold_msh)`` rather than on ``log_r``: ``log_r`` carries
    the activity level as well, so it moves from year to year even when the
    observer's acuity does not, and a spread computed on it would be part solar
    cycle.
    """
    frame = slots.assign(log_threshold=np.log(slots["threshold_msh"].astype(float)))
    grouped = frame.groupby("station")
    return pd.DataFrame(
        {
            "drift_range": grouped["log_threshold"].agg(lambda x: float(x.max() - x.min())),
            "drift_sd": grouped["log_threshold"].std(ddof=0).fillna(0.0),
            "n_years": grouped.size(),
            "mean_days_per_year": grouped["n_days"].mean(),
        }
    ).reset_index()


def world_rows(scenario: str, seed: int, *, root: Path) -> pd.DataFrame | None:
    path = Path(root) / scenario / f"seed-{seed}" / "free" / "slots.parquet"
    if not path.is_file():
        return None
    recovered = invented_drift(pd.read_parquet(path))
    truth = read_sealed_parameters(scenario, seed)
    joined = recovered.merge(truth, on="station", how="inner")
    joined = joined[joined["station"] != REFERENCE_STATION]
    return joined.assign(scenario=scenario, seed=seed)


def scores(table: pd.DataFrame) -> pd.DataFrame:
    """Spearman of invented drift against each candidate, and against the controls.

    Rank correlation rather than OLS: none of these is expected to act linearly on
    a log range, and the question is "does it track", not "by how much per unit".
    """
    from scipy.stats import spearmanr

    rows = []
    for column in (*CANDIDATES, *CONTROLS):
        if column not in table:
            continue
        usable = table[["drift_range", column]].dropna()
        if usable[column].nunique() < 3 or len(usable) < 10:
            rows.append({"predictor": column, "n": int(len(usable)), "spearman": float("nan")})
            continue
        result = spearmanr(usable["drift_range"], usable[column])
        rows.append(
            {
                "predictor": column,
                "kind": "control" if column in CONTROLS else "candidate",
                "n": int(len(usable)),
                "spearman": float(result.statistic),
                "p_value": float(result.pvalue),
            }
        )
    return pd.DataFrame(rows).sort_values("spearman", key=abs, ascending=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="S7")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)

    frames = []
    for cell in sorted((Path(args.root) / args.scenario).glob("seed-*")):
        seed = int(cell.name.split("-")[1])
        rows = world_rows(args.scenario, seed, root=args.root)
        if rows is not None:
            frames.append(rows)
            print(f"  {args.scenario} {seed}: {len(rows)} observers", flush=True)
    if not frames:
        raise SystemExit(f"no persisted {args.scenario} fit; run run_benchmark_truth.py first")

    table = pd.concat(frames, ignore_index=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    keep = [
        c
        for c in (
            "scenario",
            "seed",
            "station",
            "kind",
            "drift_range",
            "drift_sd",
            *CONTROLS,
            *CANDIDATES,
            "blanket",
        )
        if c in table
    ]
    table[keep].to_csv(SUMMARY, index=False)
    ranking = scores(table)
    ranking.to_csv(SCORES, index=False)

    print(f"\ninvented drift on a world with none: {len(table)} observers")
    print(table["drift_range"].describe().to_string())
    print("\nwhat it tracks:")
    print(ranking.to_string(index=False))
    print(f"\nwrote {SUMMARY}\nwrote {SCORES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
