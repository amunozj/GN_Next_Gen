"""Score every baseline against the sealed truth, and write the tables.

Short (~10 minutes over the full grid) because the work was done upstream; it
reads the sealed half, which nothing under ``baselines`` may do.

Outputs, all under ``outputs/step2/scores/``:

``scores.csv``
    one row per (scenario, realization, method) -- the 42-cell table.
``coverage.csv``
    empirical against nominal coverage at 50/68/90/95%, per scenario and with
    ``scenario = "pooled"`` for the scenario-balanced average over S2-S4.
``headline.csv`` / ``headline_reported.csv``
    the pooled score table, long: one row per (pool, method, metric) with
    ``n_worlds`` and ``n_scenarios`` beside each value.  ``"pooled"`` is S2-S4 and
    every scenario also gets a pool of its own, so a pooled number can be
    decomposed by a reader who has only the CSV.  The ``_reported`` file is the
    subset the reports quote, and is the one committed under ``docs/results/data/``.
``case_study_observers.csv``
    the ten named observers, true against recovered acuity, per method.
``structural.csv``
    the S6 ensemble, when ``--structural`` outputs exist.
``yearly_errors.csv``
    one row per (scenario, realization, method, **year**) -- the residual with its
    era and its interval flags.  The pooled tables above cannot say *when* a method
    is wrong, and the era winner changes across the record, so the year axis is kept.
``yearly_pooled.csv``
    the scenario-balanced RMSE, bias and truth level per method and calendar year.
``era_scores.csv``
    the same per era, per scenario and pooled, with coverage and reach -- the
    era stratification acceptance criterion A5 asks for.

Usage
-----
    python scripts/score_benchmark.py --config configs/step2_benchmark.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.baselines.base import CalibrationResult  # noqa: E402
from gn_next_gen.benchmark.observers import CASE_STUDY_KINDS  # noqa: E402
from gn_next_gen.benchmark.progress import Progress  # noqa: E402
from gn_next_gen.benchmark.scoring import (  # noqa: E402
    COVERAGE_LEVELS,
    HEADLINE_METRICS,
    POOLED_LABEL,
    POOLED_SCENARIOS,
    REALISM_PAIR,
    align,
    era_errors,
    headline_scores,
    pool_yearly,
    score,
    score_pools,
    yearly_errors,
)
from gn_next_gen.benchmark.store import (  # noqa: E402
    BENCHMARK_ROOT,
    read_observations,
    read_sealed_breaks,
    read_sealed_parameters,
    read_sealed_truth,
)
from gn_next_gen.config import load_run_config, write_lineage  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

BASELINE_ROOT = OUTPUTS / "step2" / "baselines"
SCORE_ROOT = OUTPUTS / "step2" / "scores"


def _cells(
    baseline_root: Path, tagged: bool, tag_wanted: str | None = None
) -> list[tuple[str, int, str, str, Path]]:
    """Every scored cell under ``baseline_root``, split by the directory tag.

    A cell directory is ``seed-NNNN`` for the released grid and
    ``seed-NNNN__<tag>`` for a re-run arm, so the tag is what keeps a re-run from
    being counted as an extra realization of the released world.  ``tag_wanted``
    selects **one** arm by name -- without it ``tagged=True`` would sweep up every
    tagged arm on disk at once, which is how a covariance re-score and the
    structural ensemble would end up in one table.
    """
    found = []
    for scenario_dir in sorted(Path(baseline_root).glob("*")):
        if not scenario_dir.is_dir():
            continue
        for seed_dir in sorted(scenario_dir.glob("seed-*")):
            name = seed_dir.name
            tag = name.split("__", 1)[1] if "__" in name else ""
            if tag_wanted is not None:
                if tag != tag_wanted:
                    continue
            elif bool(tag) != tagged:
                continue
            seed = int(name.split("-")[1].split("__")[0])
            for series in sorted(seed_dir.glob("*_series.parquet")):
                method = series.name.removesuffix("_series.parquet")
                found.append((scenario_dir.name, seed, method, tag, seed_dir))
    return found


def _load(seed_dir: Path, method: str) -> CalibrationResult:
    """Rebuild a cell from disk, **including the meta the scorer reads**.

    ``break_detection_skill`` needs two things out of ``meta``: the detections
    frame, which the runner writes to its own parquet because JSON cannot hold
    it, and ``break_opportunities``, the Heidke sample space, which is a plain
    int in the JSON.  Loading only the series and observers leaves ``meta``
    empty and every break column NaN.
    """
    observers_path = seed_dir / f"{method}_observers.parquet"
    meta: dict = {}
    meta_path = seed_dir / f"{method}_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
    breaks_path = seed_dir / f"{method}_breaks.parquet"
    if breaks_path.is_file():
        meta["break_detections"] = pd.read_parquet(breaks_path)
    return CalibrationResult(
        series=pd.read_parquet(seed_dir / f"{method}_series.parquet"),
        observers=pd.read_parquet(observers_path) if observers_path.is_file() else pd.DataFrame(),
        name=method,
        meta=meta,
    )


def _observer_eras(truth, observations: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """How active the Sun truly was over each observer's own career window.

    The covariate f23 and f25 need, because without it the acuity methods' error
    looks like a property of the observer when it is mostly a property of the
    window.  UEA21 and GRP match an observer's statistic against a library built
    once over the anchor epoch, with no conditioning on activity or cycle phase, so
    an observer whose era is quieter than that epoch reads as having a high
    threshold whatever its acuity really was.
    """
    reference = truth.reference_counts()
    days = reference.index.to_numpy()
    counts = reference.to_numpy(dtype=float)
    out: dict[int, tuple[float, float]] = {}
    for station, block in observations.groupby("station"):
        own = block["date_ord"].to_numpy()
        first, last = int(own.min()), int(own.max())
        inside = (days >= first) & (days <= last)
        if not inside.any():
            continue
        window = counts[inside]
        out[int(station)] = (float(window.mean()), float((window == 0).mean()))
    return out


def _case_study_rows(
    result: CalibrationResult,
    parameters: pd.DataFrame,
    scenario,
    seed,
    true_factors: dict[int, float],
    eras: dict[int, tuple[float, float]] | None = None,
):
    """The ten named observers (f25/f26): acuity *and* scale, per method.

    Only UEA21 and GRP estimate an acuity, so acuity alone leaves most panels
    empty.  Every method produces a **scale factor** mapping an observer onto the
    reference, and the truth implies one too -- the ratio of what the reference
    observer would have counted on that observer's own days to what it reported.
    Recovered against implied is therefore comparable across all nine.
    """
    named = parameters[parameters["kind"].isin(CASE_STUDY_KINDS)]
    if named.empty or result.observers.empty:
        return []
    merged = named.merge(result.observers, on="station", how="left")
    rows = []
    for row in merged.itertuples():
        station = int(row.station)
        recovered = float(getattr(row, "factor", np.nan))
        implied = true_factors.get(station, np.nan)
        rows.append(
            {
                "scenario": scenario,
                "seed": seed,
                "method": result.name,
                "station": station,
                "kind": row.kind,
                "true_threshold_msh": float(row.base_threshold_msh),
                "recovered_threshold_msh": float(getattr(row, "recovered_threshold_msh", np.nan)),
                "factor": recovered,
                "true_factor": implied,
                "factor_ratio": recovered / implied if implied and implied == implied else np.nan,
                "reached": bool(getattr(row, "reached", False)),
                # The window the observer actually looked at, not the observer.
                "era_mean_truth": (eras or {}).get(station, (np.nan, np.nan))[0],
                "era_spotless_fraction": (eras or {}).get(station, (np.nan, np.nan))[1],
                "n_observing_days": int(row.n_observing_days)
                if hasattr(row, "n_observing_days")
                else -1,
            }
        )
    return rows


def _implied_factors(truth, observations: pd.DataFrame) -> dict[int, float]:
    """What each observer's counts must be multiplied by to reach the estimand."""
    reference = truth.reference_counts()
    joined = observations.assign(
        truth=reference.reindex(observations["date_ord"]).to_numpy()
    ).dropna(subset=["truth"])
    grouped = joined.groupby("station")[["truth", "groups"]].mean()
    return {
        int(station): float(row["truth"] / row["groups"]) if row["groups"] > 0 else np.nan
        for station, row in grouped.iterrows()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/step2_benchmark.yaml"))
    parser.add_argument("--data-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=SCORE_ROOT)
    parser.add_argument("--structural", action="store_true")
    parser.add_argument(
        "--tag",
        default=None,
        help=(
            "score one tagged arm only, e.g. --tag covdrift for the cells written by "
            "run_baselines.py --tag covdrift. The released untagged cells are left out, "
            "and so is every other tag; write the result to its own --out-dir. The tag "
            "lands in the 'arm' column, not 'perturbation', so the arm pools like the "
            "released grid -- unless --structural is also given, when it is a "
            "perturbation and is excluded from every pool."
        ),
    )
    args = parser.parse_args()

    config = load_run_config(args.config)
    cells = _cells(
        args.baseline_root, tagged=args.structural or args.tag is not None, tag_wanted=args.tag
    )
    if not cells:
        raise SystemExit(f"no baseline output under {args.baseline_root}; run the baselines first")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    label = "score-structural" if args.structural else "score"
    if args.tag:
        label = f"{label}-{args.tag}"
    progress = Progress(
        OUTPUTS / "step2" / "logs" / f"{label}_progress.json", total=len(cells), label=label
    )
    write_lineage(
        config,
        args.out_dir,
        extra={"script": "score_benchmark.py", "n_cells": len(cells), "mode": label},
        filename=f"lineage_{label}.json",
    )

    truths: dict[tuple[str, int], tuple] = {}
    rows, case_rows, yearly_rows = [], [], []
    for scenario, seed, method, tag, seed_dir in cells:
        key = (scenario, seed)
        if key not in truths:
            sealed = read_sealed_truth(scenario, seed, root=args.data_root)
            observations = read_observations(scenario, seed, root=args.data_root)
            truths[key] = (
                sealed,
                read_sealed_parameters(scenario, seed, root=args.data_root),
                _implied_factors(sealed, observations),
                _observer_eras(sealed, observations),
                read_sealed_breaks(scenario, seed, root=args.data_root),
            )
        truth, parameters, factors, eras, breaks = truths[key]
        try:
            result = _load(seed_dir, method)
            aligned = align(truth, result)
            row = score(
                truth,
                result,
                parameters,
                scenario=scenario,
                seed=seed,
                aligned=aligned,
                truth_breaks=breaks,
            )
            # **Two different things wore this column.**  ``perturbation`` means
            # a structural-ensemble row -- a method's own free graph choice
            # moved -- and ``headline_scores`` drops those from every pool,
            # correctly.  A re-score *arm* (``--tag corr-neither``) is not that:
            # it is the whole grid refitted under a different code state, and it
            # pools exactly like the released one.  Writing the arm tag here
            # emptied every tagged arm's headline table, silently, from the
            # first tagged re-score until 2026-12-14.
            row["perturbation"] = tag if args.structural else ""
            row["arm"] = "" if args.structural else tag
            rows.append(row)
            case_rows += _case_study_rows(result, parameters, scenario, seed, factors, eras)
            if not args.structural and not aligned.empty:
                # The structural ensemble is 495 more cells and asks a question about
                # a method's own free choices, not about the record's eras, so it gets
                # no per-year table.
                yearly_rows.append(
                    yearly_errors(aligned, scenario=scenario, seed=seed, method=method)
                )
        except Exception as error:  # noqa: BLE001
            progress.record(failure=f"{scenario}/{seed}/{method}: {error!r}")
            print(f"FAILED {scenario} {seed} {method}: {error!r}", flush=True)
        else:
            progress.record(done=1)

    scores = pd.DataFrame(rows)
    name = "structural.csv" if args.structural else "scores.csv"
    scores.to_csv(args.out_dir / name, index=False, lineterminator="\n")
    print(f"wrote {args.out_dir / name} ({len(scores)} cells)")

    if not args.structural:
        coverage = _coverage_table(scores)
        coverage.to_csv(args.out_dir / "coverage.csv", index=False, lineterminator="\n")
        print(f"wrote {args.out_dir / 'coverage.csv'}")

        floors = _floor_comparison(scores)
        floors.to_csv(args.out_dir / "floors.csv", index=False, lineterminator="\n")
        print(f"wrote {args.out_dir / 'floors.csv'}")

        # Two headline tables: every numeric metric for the record, and the
        # reports' subset, which is small enough to commit beside them.
        headline_scores(scores).to_csv(
            args.out_dir / "headline.csv", index=False, lineterminator="\n"
        )
        print(f"wrote {args.out_dir / 'headline.csv'}")
        headline_scores(scores, metrics=HEADLINE_METRICS).to_csv(
            args.out_dir / "headline_reported.csv", index=False, lineterminator="\n"
        )
        print(f"wrote {args.out_dir / 'headline_reported.csv'}")

        if yearly_rows:
            yearly = pd.concat(yearly_rows, ignore_index=True)
            yearly.to_csv(args.out_dir / "yearly_errors.csv", index=False, lineterminator="\n")
            print(f"wrote {args.out_dir / 'yearly_errors.csv'} ({len(yearly)} rows)")

            pooled = pool_yearly(yearly)
            pooled.to_csv(args.out_dir / "yearly_pooled.csv", index=False, lineterminator="\n")
            print(f"wrote {args.out_dir / 'yearly_pooled.csv'} ({len(pooled)} rows)")

            by_era = era_errors(yearly)
            by_era.to_csv(args.out_dir / "era_scores.csv", index=False, lineterminator="\n")
            print(f"wrote {args.out_dir / 'era_scores.csv'} ({len(by_era)} rows)")

        if case_rows:
            cases = pd.DataFrame(case_rows)
            cases.to_csv(
                args.out_dir / "case_study_observers.csv", index=False, lineterminator="\n"
            )
            print(f"wrote {args.out_dir / 'case_study_observers.csv'} ({len(cases)} rows)")

        print()
        print(_headline(scores).to_string(index=False))

    print(progress.summary())


def _coverage_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Empirical against nominal coverage, per scenario and pooled.

    The ``scenario = "pooled"`` rows carry the scenario-balanced average over
    :data:`POOLED_SCENARIOS`, so the number the report quotes is in the file
    rather than recomputed from it.  `coverage_figure` filters to the
    per-scenario rows and must not pick these up as a fourth scenario.
    """
    columns = [f"coverage_{int(level * 100)}" for level in COVERAGE_LEVELS]
    present = [c for c in columns if c in scores]
    grouped = scores.groupby(["scenario", "method"])[present].mean().reset_index()
    inside = grouped[grouped["scenario"].isin(POOLED_SCENARIOS)]
    pooled = inside.groupby("method")[present].mean().reset_index()
    pooled.insert(0, "scenario", POOLED_LABEL)
    melted = pd.concat([grouped, pooled], ignore_index=True).melt(
        id_vars=["scenario", "method"], var_name="level", value_name="empirical"
    )
    melted["nominal"] = melted["level"].str.removeprefix("coverage_").astype(float) / 100
    return melted[["scenario", "method", "nominal", "empirical"]].sort_values(
        ["scenario", "method", "nominal"], ignore_index=True
    )


#: The floors, in increasing hardness.  `naive-median` is the hard one: a method
#: that loses to it has made the series worse than not calibrating at all.
FLOORS = ("null-prior", "null-segmentation", "naive-mean", "naive-median")


def _floor_comparison(scores: pd.DataFrame, metric: str = "crmse_yearly") -> pd.DataFrame:
    """Per-world paired comparison of every method against every floor, per pool.

    Comparing two pooled means says which number is larger; it does not say whether
    a method beats a floor *on the same world*, which is the claim a score table
    makes when it writes "beats the null". So the comparison is paired: for each
    (scenario, seed) both must have scored, and the fraction of those worlds where
    the method wins is reported beside the median paired difference.

    Lower ``metric`` is better, so a method "wins" when its value is the smaller.

    Two things the earlier version got wrong, both fixed here:

    * it ran over all 51 worlds, so the win fractions mixed S1's short span with
      the full record.  There is now a ``pool`` column: ``"pooled"`` is S2-S4 and
      every scenario also gets its own rows;
    * **a tie scored as a loss.**  On S5 -- detection off -- HoSc98, Pathfinding,
      ``naive-mean`` and ``naive-median`` all score exactly 0.000, so
      ``method < floor`` is false for a world nobody can win.  ``n_ties`` is now
      reported, and the pooled rows exclude S5 anyway.
    """
    present = [f for f in FLOORS if f in set(scores["method"])]
    methods = [m for m in scores["method"].unique() if m not in FLOORS]
    key = ["scenario", "seed"]
    rows = []
    for pool, members in score_pools(scores["scenario"].unique()).items():
        block = scores[scores["scenario"].isin(members)]
        for floor in present:
            reference = block[block["method"] == floor].set_index(key)[metric]
            for method in methods:
                theirs = block[block["method"] == method].set_index(key)[metric]
                paired = pd.concat({"method": theirs, "floor": reference}, axis=1).dropna()
                if paired.empty:
                    rows.append(
                        {
                            "pool": pool,
                            "method": method,
                            "floor": floor,
                            "metric": metric,
                            "n_worlds": 0,
                            "win_fraction": np.nan,
                        }
                    )
                    continue
                difference = paired["method"] - paired["floor"]
                rows.append(
                    {
                        "pool": pool,
                        "method": method,
                        "floor": floor,
                        "metric": metric,
                        "n_worlds": int(len(paired)),
                        "n_wins": int((difference < 0).sum()),
                        "n_ties": int((difference == 0).sum()),
                        "win_fraction": float((difference < 0).mean()),
                        "median_difference": float(difference.median()),
                    }
                )
    return pd.DataFrame(rows)


def _headline(scores: pd.DataFrame) -> pd.DataFrame:
    """The pooled table and the realism pair, as the run's own last word.

    Printed wide for a human reading the log; ``headline.csv`` is the long form
    with ``n_worlds`` per metric.
    """
    keep = [
        "bias_yearly",
        "crmse_yearly",
        "amplitude_slope",
        "coverage_50",
        "coverage_90",
        "crps_yearly",
    ]
    table = headline_scores(scores, metrics=tuple(keep))
    shown = table[table["pool"].isin([POOLED_LABEL, *REALISM_PAIR])]
    wide = shown.pivot_table(
        index=["pool", "method"], columns="metric", values="value", observed=True
    )
    return wide.round(3).reset_index()


if __name__ == "__main__":
    main()
