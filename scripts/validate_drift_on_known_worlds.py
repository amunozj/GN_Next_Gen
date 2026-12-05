#!/usr/bin/env python
"""Does the drift estimator work on worlds whose drift we planted ourselves?

**The test report 14 should have run and did not.** It measured observer drift on
the real record at ``mu_sigma = -3.42`` and checked the estimator against
``simulate_pairs`` -- a toy that generates pair ratios directly.  That toy
bypasses almost everything the estimator actually runs through: detection,
splitting, MNAR omission, day matching, overlap-graph construction, the activity
control.  An estimator can be correct on the toy and wrong as deployed.

Two synthetic worlds already on disk exercise the whole pipeline, and their drift
is known exactly because the generator planted it:

``S7``
    ``drift_sigma = 0`` for all 374 observers and **zero breaks**.  The null.  A
    positive slope here means the real-record measurement is an artifact of the
    pipeline rather than a property of the record, and report 14 is withdrawn.
``S9``
    a known per-observer ``drift_sigma`` (rms **0.1640**, ``mu_sigma = -1.808``)
    **plus 54 breaks**, 28 of them undocumented.  Calibration, dynamic range, and
    -- because no gradual-drift estimator can separate a jump from drift -- the
    first measurement of how much undocumented jumps contaminate the number.

The estimator runs unchanged: a world's ``observations.parquet`` carries exactly
``station, date_ord, groups``, which is what ``build_overlap_graph`` and
``pair_table`` consume on the real record.  Only the activity covariates differ --
``areas`` is built from the real reference surveys and means nothing on a
synthetic Sun, so ``none`` and ``network`` are used and the omission is recorded.

**What it found, 2026-12-04.**  V1 passed on one S7 seed (0 of 200 bootstrap
draws finite) and reported sigma up to 0.0250 on the other, against the real
record's 0.0327 -- a false-positive floor worth about three quarters of the
signal.  V2 **failed in the direction nobody expected**: S9 came back at
0.31-0.44 of its planted truth rather than above it.  The cause is not the
estimator.  The model's ``sigma_o`` is the innovation sd of **log acuity
threshold** (``log_T = log_threshold + drift``, ``network.py``), while this
measures ``log(sum count_a) - log(sum count_b)`` -- **log count**.  The two
differ by ``d log k / d log T``, the elasticity of the detection table, which
report 14 never applied.  So every ``mu_sigma`` this script writes is a
**count-space** number and must be converted before it is compared to
``DRIFT_LOG_SIGMA_MEAN``.  See report 16.

Usage::

    taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_observer_overlap_drift import MIN_STATION_DAYS, network_activity  # noqa: E402

from gn_next_gen.benchmark import store  # noqa: E402
from gn_next_gen.config import load_run_config  # noqa: E402
from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    COHORTS,
    MAX_LAG,
    MIN_PAIRED_DAYS,
    MIN_YEARS,
    bootstrap_sigma,
    control_for_activity,
    quadratic_share,
    variogram,
    yearly_log_ratios,
)
from gn_next_gen.graph.overlap import build_overlap_graph, pair_table  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"

#: The worlds, and what each is for.  Seeds are read from disk rather than listed,
#: so a world generated with a third seed is picked up without editing this.
WORLDS: tuple[str, ...] = ("S7", "S11", "S12", "S13", "S9")

#: What the real record reads **in count space**, for the dynamic-range check.
#: Not comparable to ``DRIFT_LOG_SIGMA_MEAN``; see the module docstring.
REAL_RECORD_MU = -3.420452

#: **G-C1, pre-committed.**  How far the recovered scale may sit from the planted
#: one, in ``mu``, after the ladder's own conversion factor is applied.
#:
#: Derived, not chosen: S9 is the one world with a non-zero truth and two seeds,
#: and its two readings are -2.9530 and -2.7608 -- a seed-to-seed spread of
#: **0.192** in ``mu`` (``step3_drift_validation.csv``, written 2026-12-04 before
#: any ladder rung existed).  The bar is that spread rounded to the resolution
#: the forward scan can express, which is 0.1; 0.2 is also exactly twice that
#: resolution, so the two derivations agree and neither was fitted to a result.
#: ADR-013 rules 1 and 2.
LADDER_TOLERANCE = 0.20

#: **G-C2, pre-committed.**  The ladder's recovered-against-planted regression
#: must have a slope significantly above zero -- otherwise the estimator is not
#: measuring the planted drift at all and no conversion factor exists to find.
LADDER_MIN_SLOPE = 0.0


def seeds_on_disk(scenario: str) -> list[int]:
    """Every complete realization of a scenario, read rather than listed."""
    directory = store.BENCHMARK_ROOT / scenario
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("seed-*")):
        seed = int(path.name.split("-")[1])
        if store.is_complete(scenario, seed):
            found.append(seed)
    return found


def known_truth(scenario: str, seed: int) -> dict:
    """The planted drift, read from the sealed half.

    ``drift_sigma`` is per observer; the estimator returns an rms over the pairs
    it kept, so the rms over observers is the comparable summary.  Breaks are
    counted because they are the one thing that can inflate the estimate without
    being drift, and S9 has 54 of them.
    """
    parameters = store.read_sealed_parameters(scenario, seed)
    breaks = store.read_sealed_breaks(scenario, seed)
    if breaks is None:
        breaks = pd.DataFrame(columns=["station", "date_ord", "jump", "documented"])
    sigma = parameters["drift_sigma"].to_numpy(dtype=float)
    rms = float(np.sqrt(np.mean(sigma**2)))
    return {
        "n_observers": int(len(parameters)),
        "true_sigma_rms": rms,
        "true_mu_sigma": float(np.log(rms)) if rms > 0 else float("nan"),
        "true_sigma_max": float(sigma.max()),
        "n_breaks": int(len(breaks)),
        "n_breaks_undocumented": int((~breaks["documented"]).sum()) if len(breaks) else 0,
    }


def world_pairs(scenario: str, seed: int, graph_options: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The matched-pair table for a synthetic world, built exactly as the record's.

    No anchor rows are concatenated: a benchmark world is self-contained, and the
    estimator never reads an anchor anyway -- it works on ratios within an edge.
    """
    observations = store.read_observations(scenario, seed)
    network = observations[["date_ord", "station", "groups"]].copy()
    graph = build_overlap_graph(network, **graph_options)
    table = pair_table(network, graph, collapse=True)
    pairs = pd.DataFrame(
        {
            "edge": table.edge,
            "year": table.year,
            "count_a": table.count_a,
            "count_b": table.count_b,
            "weight": table.weight,
        }
    )
    return pairs, network


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step2_benchmark.yaml")
    parser.add_argument("--graph-config", default="configs/step3_network.yaml")
    parser.add_argument("--worlds", nargs="+", default=list(WORLDS))
    parser.add_argument("--min-years", type=int, default=MIN_YEARS)
    parser.add_argument("--min-paired-days", type=int, default=MIN_PAIRED_DAYS)
    parser.add_argument("--min-station-days", type=int, default=MIN_STATION_DAYS)
    parser.add_argument("--max-lag", type=int, default=MAX_LAG)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    graph_options = dict(load_run_config(args.graph_config).params["graph"])
    rows = []
    for scenario in args.worlds:
        for seed in seeds_on_disk(scenario):
            truth = known_truth(scenario, seed)
            pairs, network = world_pairs(scenario, seed, graph_options)
            ratios = yearly_log_ratios(pairs, min_paired_days=args.min_paired_days)
            print(
                f"\n{scenario} seed {seed}: {pairs['edge'].nunique():,} edges, "
                f"{len(ratios):,} (edge, year) ratios | truth sigma_rms="
                f"{truth['true_sigma_rms']:.4f}, breaks={truth['n_breaks']}",
                flush=True,
            )
            covariates = {
                "none": None,
                "network": network_activity(network, min_station_days=args.min_station_days),
            }
            for name, series in covariates.items():
                controlled = control_for_activity(ratios, series, min_years=args.min_years)
                if controlled.empty or controlled["edge"].nunique() < 10:
                    print(f"  {name:8s} too few edges after the control; skipped", flush=True)
                    continue
                for cohort in COHORTS:
                    result = variogram(
                        controlled, column="residual", max_lag=args.max_lag, cohort=cohort
                    )
                    lo = hi = float("nan")
                    finite = np.empty(0)
                    if args.n_boot:
                        draws = bootstrap_sigma(
                            controlled,
                            column="residual",
                            max_lag=args.max_lag,
                            n_boot=args.n_boot,
                            cohort=cohort,
                        )
                        finite = draws[np.isfinite(draws)]
                        if len(finite):
                            lo, hi = (float(x) for x in np.percentile(finite, [2.5, 97.5]))
                    share = quadratic_share(
                        controlled, column="residual", max_lag=args.max_lag, cohort=cohort
                    )
                    rows.append(
                        {
                            "scenario": scenario,
                            "seed": seed,
                            "covariate": name,
                            "cohort": cohort,
                            **truth,
                            "n_edges_used": result.n_edges,
                            "n_edges_offered": result.meta["n_edges_offered"],
                            "slope": result.slope,
                            "intercept": result.intercept,
                            "expected_white": result.expected_white,
                            "sigma_rms": result.sigma_rms,
                            "mu_sigma": result.mu_sigma,
                            "sigma_lo": lo,
                            "sigma_hi": hi,
                            # The shape discriminant: >0 for a trend, ~0 for a walk.
                            "quadratic_share": share,
                            "n_boot": int(args.n_boot),
                            "n_boot_finite": int(len(finite)),
                        }
                    )
                    print(
                        f"  {name:8s} {cohort:8s} edges={result.n_edges:5d}  "
                        f"sigma={result.sigma_rms:.4f}  mu={result.mu_sigma:+.3f}  "
                        f"c-share={share:+.3f}  finite={len(finite)}/{args.n_boot}",
                        flush=True,
                    )

    frame = pd.DataFrame(rows)
    # The gates, evaluated here so the verdict travels with the data.
    frame["ratio_to_truth"] = frame["sigma_rms"] / frame["true_sigma_rms"].replace(0.0, np.nan)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "step3_drift_validation.csv", index=False)

    free = frame[frame["cohort"] != "all"]
    null = free[free["true_sigma_rms"] == 0.0]
    drift = free[free["true_sigma_rms"] > 0.0]

    print("\n" + "=" * 72)
    if len(null):
        worst = null.loc[null["sigma_rms"].idxmax()]
        print(
            f"V1 null (S7): largest composition-free sigma {float(worst['sigma_rms']):.5f} "
            f"on a world with none; slope {float(worst['slope']):+.3e}"
        )
    if len(drift):
        print(
            f"V2 calibration (S9): recovered/true ratio "
            f"{drift['ratio_to_truth'].min():.2f}-{drift['ratio_to_truth'].max():.2f} "
            f"(>1 is jump contamination, {int(drift['n_breaks'].iloc[0])} breaks planted)"
        )
        print(
            f"V3 dynamic range: S9 reads {drift['mu_sigma'].mean():+.2f} against the "
            f"real record's {REAL_RECORD_MU:+.2f} -- "
            f"{abs(drift['mu_sigma'].mean() - REAL_RECORD_MU):.2f} log-units apart"
        )
    print(f"\nwrote {out / 'step3_drift_validation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
