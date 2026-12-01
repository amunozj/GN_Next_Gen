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

from gn_next_gen.benchmark.projection import slot_targets  # noqa: E402
from gn_next_gen.benchmark.scenarios import REFERENCE_STATION  # noqa: E402
from gn_next_gen.benchmark.store import read_sealed_parameters  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "benchmark_truth"
SUMMARY = DOCS / "results" / "data" / "step3_drift_absorption.csv"
SCORES = DOCS / "results" / "data" / "step3_drift_absorption_scores.csv"
WALK = DOCS / "results" / "data" / "step3_drift_absorption_walk.csv"
RECOVERY = DOCS / "results" / "data" / "step3_drift_recovery.csv"

#: The pre-committed recovery rule (plan "The decision rules"), on the partial
#: Spearman of recovered against true per-observer drift, net of career length.
RECOVERY_SIGNAL = 0.40
RECOVERY_NONE = 0.10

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


def true_drift(scenario: str, seed: int) -> pd.DataFrame:
    """The drift the generator actually gave each observer, on the fit's own grid.

    Aggregated to **station-year means first**, through the same
    :func:`~gn_next_gen.benchmark.projection.slot_targets` the projection uses.
    Taking the range of the sealed *per-day* thresholds instead would be
    systematically larger than anything an annual grid could recover, and would
    score the fit against a target it was never asked to hit.

    On S7 every value is identically zero -- that is the null arm, and the
    recovery statistics below are undefined there by construction rather than by
    accident.
    """
    targets = slot_targets(scenario, seed, None)
    grouped = targets.groupby("station")["target"]
    return pd.DataFrame(
        {
            "true_drift_range": grouped.agg(lambda x: float(x.max() - x.min())),
            "true_drift_sd": grouped.std(ddof=0).fillna(0.0),
            "n_true_years": grouped.size(),
        }
    ).reset_index()


def world_rows(scenario: str, seed: int, *, root: Path, arm: str = "free") -> pd.DataFrame | None:
    """``arm`` names which persisted fit to read -- ``free`` is the walk.

    The walk arm's slots live in ``free/`` and the re-centred arm's in ``centred/``.
    Everything downstream of this line is identical, which is the point: the two
    arms are read by the same code on the same truth, so a difference between them
    is a difference between the models and not between two analyses.
    """
    path = Path(root) / scenario / f"seed-{seed}" / arm / "slots.parquet"
    if not path.is_file():
        return None
    recovered = invented_drift(pd.read_parquet(path))
    truth = read_sealed_parameters(scenario, seed)
    joined = recovered.merge(truth, on="station", how="inner")
    joined = joined.merge(true_drift(scenario, seed), on="station", how="left")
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


def recovery(table: pd.DataFrame) -> pd.DataFrame:
    """Does the recovered drift track the drift that is actually there?

    This is the plan's primary statistic, and the **partial** correlation is the
    discrimination itself rather than a refinement of it.  Recovered and true
    drift range both grow with career length -- the truth because it is a random
    walk, the fit because an unconstrained walk wanders further given more steps
    -- so a raw correlation is largely a shared trend with ``n_years``.  A block
    that invents drift at the right *average scale* but uncorrelated with the
    realized path scores about zero once that trend is removed; one that tracks
    the actual walk does not.

    ``attenuation`` is the slope of recovered on true: 1 would be unbiased
    recovery, 0 no recovery, and below 1 the usual shrinkage of a noisy estimate.
    ``invented_residual`` is what is left of the recovered range after the true
    range is regressed out -- the S9 analogue of S7's whole distribution.
    """
    from scipy.stats import spearmanr

    rows = []
    for scenario, group in table.groupby("scenario"):
        usable = group.dropna(subset=["drift_range", "true_drift_range", "n_years"])
        row = {"scenario": scenario, "n": int(len(usable))}
        # **Magnitude, not ``nunique``.**  S7's truth is flat, but ``slot_targets``
        # averages a few hundred identical logs per station-year and differences
        # them, so its "range" is float error of order 1e-15 -- hundreds of
        # *distinct* values, every one of them noise.  A distinctness guard let
        # S7 through and produced a correlation of 1e-15 against 1e-15 and an
        # attenuation of 1.8e14.  The bound is the same one
        # ``test_the_projection_of_a_flat_world_has_exactly_no_drift`` uses, and
        # is twelve orders of magnitude below the drift S9 actually carries.
        truth_varies = float(usable["true_drift_range"].max()) > 1e-9 and len(usable) >= 10
        row["true_drift_range_median"] = float(usable["true_drift_range"].median())
        row["drift_range_median"] = float(usable["drift_range"].median())
        if not truth_varies:
            # S7: the truth is identically flat, so "does it track the truth" has
            # no content there.  Recorded as undefined rather than as zero, which
            # would read as a measured absence of signal.
            row["spearman"] = float("nan")
            row["partial_spearman"] = float("nan")
            row["attenuation"] = float("nan")
            row["invented_residual_median"] = float(usable["drift_range"].median())
            row["reading"] = "undefined: the truth has no drift to recover"
            rows.append(row)
            continue
        recovered = usable["drift_range"].to_numpy(dtype=float)
        true = usable["true_drift_range"].to_numpy(dtype=float)
        years = usable["n_years"].to_numpy(dtype=float)
        row["spearman"] = float(spearmanr(recovered, true).statistic)
        row["partial_spearman"] = _partial_spearman(recovered, true, years)
        slope, intercept = np.polyfit(true, recovered, 1)
        row["attenuation"] = float(slope)
        row["intercept"] = float(intercept)
        residual = recovered - (slope * true + intercept)
        row["invented_residual_median"] = float(np.median(np.abs(residual)))
        partial = row["partial_spearman"]
        row["reading"] = (
            "signal: the block tracks the realized drift"
            if partial >= RECOVERY_SIGNAL
            else "none: no usable per-observer signal"
            if partial <= RECOVERY_NONE
            else "partial: report the attenuation and re-plan"
        )
        row["signal_threshold"] = RECOVERY_SIGNAL
        row["none_threshold"] = RECOVERY_NONE
        rows.append(row)
    return pd.DataFrame(rows)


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
    # Several scenarios in one pass, because the comparison is the point: S7's
    # recovered drift is meaningful only beside a world where there was drift to
    # recover.  Writing one scenario at a time to fixed paths would also have had
    # the second run delete the first's committed numbers.
    parser.add_argument("--scenario", nargs="+", default=["S7"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--arm",
        default="free",
        help=(
            "which persisted fit to read: 'free' is the walk and writes the "
            "committed tables; any other arm writes arm-suffixed ones, so the "
            "baseline cannot be overwritten by the thing measured against it"
        ),
    )
    args = parser.parse_args(argv)
    suffix = "" if args.arm == "free" else f"_{args.arm}"
    summary, scores_path, walk_path, recovery_path = (
        path.with_name(f"{path.stem}{suffix}{path.suffix}")
        for path in (SUMMARY, SCORES, WALK, RECOVERY)
    )

    frames = []
    for scenario in args.scenario:
        for cell in sorted((Path(args.root) / scenario).glob("seed-*")):
            seed = int(cell.name.split("-")[1])
            rows = world_rows(scenario, seed, root=args.root, arm=args.arm)
            if rows is not None:
                frames.append(rows)
                print(f"  {scenario} {seed}: {len(rows)} observers", flush=True)
    if not frames:
        raise SystemExit(
            f"no persisted {args.arm!r} arm for {', '.join(args.scenario)}; "
            "run run_benchmark_truth.py first"
        )

    table = pd.concat(frames, ignore_index=True)
    summary.parent.mkdir(parents=True, exist_ok=True)
    keep = [
        c
        for c in (
            "scenario",
            "seed",
            "station",
            "kind",
            "drift_range",
            "drift_sd",
            "true_drift_range",
            "true_drift_sd",
            "n_true_years",
            *CONTROLS,
            *CANDIDATES,
            "blanket",
        )
        if c in table
    ]
    table[keep].to_csv(summary, index=False)
    ranking = pd.concat(
        [scores(g).assign(scenario=s) for s, g in table.groupby("scenario")], ignore_index=True
    )
    ranking.to_csv(scores_path, index=False)
    walk = pd.concat(
        [walk_signature(g).assign(scenario=s) for s, g in table.groupby("scenario")],
        ignore_index=True,
    )
    walk.to_csv(walk_path, index=False)
    found = recovery(table)
    found.to_csv(recovery_path, index=False)

    print(f"\ninvented drift on a world with none: {len(table)} observers")
    print(table["drift_range"].describe().to_string())
    print("\nwhat it tracks:")
    print(ranking.to_string(index=False))
    print(
        f"\nhow it grows: log-log slope {walk['loglog_slope'].iloc[0]:.3f} "
        f"(0.5 = random walk, 0 = per-year noise), n = {int(walk['n_used'].iloc[0])}"
    )
    print(walk[["career_years", "median_drift_range", "n_observers"]].to_string(index=False))
    print("\nrecovered against the drift that is actually there:")
    print(
        found[
            [
                c
                for c in (
                    "scenario",
                    "n",
                    "true_drift_range_median",
                    "drift_range_median",
                    "spearman",
                    "partial_spearman",
                    "attenuation",
                    "reading",
                )
                if c in found
            ]
        ].to_string(index=False)
    )
    print(
        "\n"
        + "\n".join(f"wrote {path}" for path in (summary, scores_path, walk_path, recovery_path))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
