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
WALK = DOCS / "results" / "data" / "step3_drift_absorption_walk.csv"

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


def _partial_spearman(y: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    """Rank correlation of ``y`` and ``x`` with ``z`` regressed out of both.

    Career length is not just one more row in the table: it dominates, and it is
    itself correlated with observing density, so a raw correlation with any
    predictor is partly a correlation with how long the observer worked.  The
    partial is the number that answers the question actually being asked --
    *does this predictor explain anything career length does not*.
    """
    from scipy.stats import rankdata

    design = np.column_stack([np.ones(len(z)), rankdata(z)])
    residuals = []
    for column in (rankdata(y), rankdata(x)):
        beta, *_ = np.linalg.lstsq(design, column, rcond=None)
        residuals.append(column - design @ beta)
    if np.std(residuals[0]) == 0.0 or np.std(residuals[1]) == 0.0:
        return float("nan")
    return float(np.corrcoef(residuals[0], residuals[1])[0, 1])


def scores(table: pd.DataFrame) -> pd.DataFrame:
    """Spearman of invented drift against each candidate, raw and net of career length.

    Rank correlation rather than OLS: none of these is expected to act linearly on
    a log range, and the question is "does it track", not "by how much per unit".
    """
    from scipy.stats import spearmanr

    rows = []
    for column in (*CANDIDATES, *CONTROLS):
        if column not in table:
            continue
        # ``dict.fromkeys`` rather than a literal list: when ``column`` *is*
        # ``n_years`` a duplicated name turns every lookup below into a frame.
        wanted = list(dict.fromkeys(["drift_range", column, "n_years"]))
        usable = table[wanted].dropna()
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
                # ``n_years`` is the thing being controlled for, so its own partial
                # is not defined; every other predictor is reported net of it.
                "partial_spearman": float("nan")
                if column == "n_years"
                else _partial_spearman(
                    usable["drift_range"].to_numpy(dtype=float),
                    usable[column].to_numpy(dtype=float),
                    usable["n_years"].to_numpy(dtype=float),
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("spearman", key=abs, ascending=False)


def walk_signature(table: pd.DataFrame, *, min_years: int = 3) -> pd.DataFrame:
    """Does the invented drift grow like a random walk, or like per-year noise?

    A random walk's spread after ``n`` steps grows as ``sqrt(n)``, so a log-log
    slope of recovered acuity sd against career length near **0.5** says the drift
    block is wandering, while a slope near **0** says it is independent per-year
    error.  The distinction decides what to do next: wandering is a weakly
    identified random walk, and no extra per-observer parameter fixes that.
    """
    usable = table[(table["n_years"] >= min_years) & (table["drift_sd"] > 0.0)]
    slope, intercept = np.polyfit(
        np.log(usable["n_years"].to_numpy(dtype=float)),
        np.log(usable["drift_sd"].to_numpy(dtype=float)),
        1,
    )
    grouped = usable.groupby(pd.qcut(usable["n_years"], 5), observed=True)
    summary = grouped["drift_range"].agg(["median", "size"])
    # What the prior alone would permit over a career of this length, as a scale to
    # read the invented drift against.  A Gaussian random walk of ``n`` steps and
    # per-step sd ``sigma`` has expected range ``sqrt(8/pi) * sigma * sqrt(n)``
    # (the expected range of Brownian motion on the unit interval).  If the fit
    # used the whole allowance the ratio would be 1; if the data pinned the drift
    # down it would be near 0.  Anything in between says the likelihood is
    # *choosing* an amount rather than floating free.
    from gn_next_gen.models.network import DRIFT_SIGMA

    median_years = grouped["n_years"].median().to_numpy(dtype=float)
    permitted = np.sqrt(8.0 / np.pi) * DRIFT_SIGMA * np.sqrt(median_years)
    return pd.DataFrame(
        {
            "career_years": [str(band) for band in summary.index],
            "median_drift_range": summary["median"].to_numpy(dtype=float),
            "median_n_years": median_years,
            "prior_expected_range": permitted,
            "share_of_prior_allowance": summary["median"].to_numpy(dtype=float) / permitted,
            "drift_sigma": float(DRIFT_SIGMA),
            "n_observers": summary["size"].to_numpy(dtype=int),
            "loglog_slope": float(slope),
            "loglog_intercept": float(intercept),
            "random_walk_slope": 0.5,
            "white_noise_slope": 0.0,
            "n_used": int(len(usable)),
            "min_years": int(min_years),
        }
    )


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
    walk = walk_signature(table)
    walk.to_csv(WALK, index=False)

    print(f"\ninvented drift on a world with none: {len(table)} observers")
    print(table["drift_range"].describe().to_string())
    print("\nwhat it tracks:")
    print(ranking.to_string(index=False))
    print(
        f"\nhow it grows: log-log slope {walk['loglog_slope'].iloc[0]:.3f} "
        f"(0.5 = random walk, 0 = per-year noise), n = {int(walk['n_used'].iloc[0])}"
    )
    print(walk[["career_years", "median_drift_range", "n_observers"]].to_string(index=False))
    print(f"\nwrote {SUMMARY}\nwrote {SCORES}\nwrote {WALK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
