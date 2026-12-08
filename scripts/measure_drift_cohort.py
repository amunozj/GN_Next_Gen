#!/usr/bin/env python
"""Is the measured drift real, or an artifact of which edges reach which lag?

**The question this answers, and why it had to be asked.** Report 14 measured a
drift scale from the slope of the pairwise log-ratio variogram and read it as
evidence that observers drift.  That reading has one confound, which report 14
flagged past lag 20 and **assumed away inside the fitted range**: ``V(tau)``
pools over ``(edge, year)`` pairs, and the pair count falls from 37,410 at lag 1
to 20,298 at lag 13.  The population of edges therefore changes with the lag, so
if long-lived pairs carry more ratio variance for any reason unrelated to drift,
``V`` rises and ``sqrt(slope / 2)`` reports drift for a record that has none.

``tests/test_drift_variogram.py`` plants exactly that artifact and shows the
pooled estimator is fooled by it, so the confound is real and not hypothetical.
This script runs the two composition-free estimators on the **actual record**:

``fixed``
    only edges that contribute at every lag, pooled with equal weight per edge,
    so neither the membership nor the weighting can move with the lag;
``peredge``
    a slope fitted **within** each edge and then pooled, so no two edges are
    ever compared.

They control for the same thing by different means.  The pooled estimator is run
beside them as the thing being checked, not as a third opinion.

Only the headline configuration is run -- ``min_years = 20``, ``max_lag = 15``,
all three activity covariates -- because the 48-cell cut-off sweep is already
committed and this asks a different question of the same cell.

Usage::

    taskset -c 40-55 env JAX_PLATFORMS=cpu python scripts/measure_drift_cohort.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_observer_overlap_drift import (  # noqa: E402
    AREA_SURVEYS,
    MIN_STATION_DAYS,
    area_activity,
    build_pairs,
    network_activity,
)

from gn_next_gen.config import load_run_config, write_lineage  # noqa: E402
from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    COHORTS,
    MAX_LAG,
    MIN_PAIRED_DAYS,
    MIN_YEARS,
    bootstrap_sigma,
    control_for_activity,
    variogram,
    yearly_log_ratios,
)
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

DATA = DOCS / "results" / "data"

#: The pooled reading this is checked against, from ``step3_overlap_drift.csv``.
POOLED_MU = -3.420452

#: How far the cohort estimate may sit from the pooled one before the pooled
#: number is called a composition artifact.
#:
#: **Derived, not chosen.** The 48 cut-off and covariate variants already
#: published span ``mu_sigma`` in [-3.83, -3.24]; half that range is 0.295.  A
#: cohort landing inside the spread we already report as our own uncertainty is
#: not a different answer (ADR-012 rule 2: a bar carries a tolerance taken from
#: the quantity's own spread, never a bare prior point estimate).
MU_TOLERANCE = 0.30


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step3_network.yaml")
    parser.add_argument("--min-years", type=int, default=MIN_YEARS)
    parser.add_argument("--min-paired-days", type=int, default=MIN_PAIRED_DAYS)
    parser.add_argument("--min-station-days", type=int, default=MIN_STATION_DAYS)
    parser.add_argument("--max-lag", type=int, default=MAX_LAG)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    config = load_run_config(args.config)
    pairs, network, meta = build_pairs(config, quick=args.quick)
    print(f"pair rows {len(pairs):,}, edges {pairs['edge'].nunique():,}", flush=True)

    ratios = yearly_log_ratios(pairs, min_paired_days=args.min_paired_days)
    print(f"usable (edge, year) ratios: {len(ratios):,}\n", flush=True)

    covariates = {
        "none": None,
        "network": network_activity(network, min_station_days=args.min_station_days),
        "areas": area_activity(),
    }

    # **Two cut-offs, not one.** At ``min_years = 20`` the kept edges are dense
    # enough that every one reaches every lag, so the confound has no room to act
    # and the cohorts cannot differ.  That is the answer, but on its own it is an
    # answer with nothing demonstrating it.  ``min_years = 10`` keeps 5,598
    # edges, many too short to reach lag 15, so there the cohort machinery
    # visibly drops edges -- and if the answer moves there, the published 10-year
    # row of the cut-off sweep is the one to distrust.
    rows = []
    for min_years in sorted({10, args.min_years}):
        for name, series in covariates.items():
            controlled = control_for_activity(ratios, series, min_years=min_years)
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
                rows.append(
                    {
                        "covariate": name,
                        "min_years": min_years,
                        "cohort": cohort,
                        "n_edges_used": result.n_edges,
                        "n_edges_offered": result.meta["n_edges_offered"],
                        "n_edge_slopes": result.meta["n_edge_slopes"],
                        "slope": result.slope,
                        "intercept": result.intercept,
                        "expected_white": result.expected_white,
                        "sigma_rms": result.sigma_rms,
                        "mu_sigma": result.mu_sigma,
                        "sigma_lo": lo,
                        "sigma_hi": hi,
                        "mu_lo": float(np.log(lo)) if np.isfinite(lo) else float("nan"),
                        "mu_hi": float(np.log(hi)) if np.isfinite(hi) else float("nan"),
                        # **How "the interval excludes zero" is actually
                        # evidenced.**  A draw whose slope is <= 0 yields no sigma
                        # at all, so it drops out of the percentile and would
                        # silently narrow the interval.  Recording the count makes
                        # the real statement available -- *n of N bootstrap draws
                        # produced a non-positive slope* -- which tests "no drift"
                        # directly instead of inferring it from an endpoint.
                        "n_boot": int(args.n_boot),
                        "n_boot_finite": int(len(finite)),
                    }
                )
                interval = (
                    f"  CI=[{np.log(lo):+.3f}, {np.log(hi):+.3f}]"
                    if np.isfinite(lo)
                    else "  CI=n/a"
                )
                print(
                    f"  min_years={min_years:3d}  {name:8s} {cohort:8s} "
                    f"edges={result.n_edges:5d}/{result.meta['n_edges_offered']:<5d} "
                    f"sigma={result.sigma_rms:.4f}  mu={result.mu_sigma:+.3f}"
                    f"{interval}  finite={len(finite)}/{args.n_boot}",
                    flush=True,
                )

    frame = pd.DataFrame(rows)
    # G0, evaluated here rather than in prose so the verdict travels with the data.
    frame["g0_excludes_zero"] = frame["mu_hi"].notna() & (frame["slope"] > 0)
    frame["g0_within_tolerance"] = (frame["mu_sigma"] - POOLED_MU).abs() <= MU_TOLERANCE
    frame["pooled_mu_reference"] = POOLED_MU
    frame["mu_tolerance"] = MU_TOLERANCE

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "step3_overlap_drift_cohort.csv", index=False)

    free = frame[frame["cohort"] != "all"]
    print("\nG0(a) drift exists -- every composition-free slope is positive:", flush=True)
    print(f"  {bool(free['g0_excludes_zero'].all())}", flush=True)
    short = int((free["n_boot"] - free["n_boot_finite"]).sum())
    print(
        f"  bootstrap draws with a non-positive slope: {short} of {int(free['n_boot'].sum())}",
        flush=True,
    )
    print(f"G0(b) within +/-{MU_TOLERANCE} of the pooled {POOLED_MU:+.3f}:", flush=True)
    print(f"  {bool(free['g0_within_tolerance'].all())}", flush=True)

    run_dir = OUTPUTS / "step3" / "overlap_drift"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_lineage(
        config,
        run_dir,
        extra={
            "script": "measure_drift_cohort.py",
            "kmas_role": "observer_counts",
            "area_surveys": list(AREA_SURVEYS),
            "settings": vars(args),
            **meta,
        },
        filename="lineage_drift_cohort.json",
    )
    (run_dir / "cohort_summary.json").write_text(
        json.dumps(frame.to_dict(orient="records"), indent=2, default=str) + "\n"
    )
    print(f"\nwrote {out / 'step3_overlap_drift_cohort.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
