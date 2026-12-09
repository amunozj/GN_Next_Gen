"""Does the record's own overlap variogram carry a finite correlation length?

Gate **G-OU-4** of ``docs/plans/step-3-21-ou-drift-prior.md``, and the only
reading of ``ell`` in this project that touches no fit, no model and no mode.
The three shapes the drift block can take differ in the *shape* of ``V(tau)``
alone -- a walk is a straight line, a per-observer trend curves upward, an OU
process curves downward and flattens -- so the pair curve tells them apart with
nothing fitted to any world.

The bar was pre-committed before this ran: the 95% bootstrap interval for
``ell_hat`` must **exclude ``ell <= 10`` years**.  That is a lower bound and it
is the only claim the curve supports.  The profile is nearly flat above 20
years, so the same run cannot bound ``ell`` from above, and nothing downstream
may read ``ell_hat`` as a measured value -- it is a *declared* constant with a
measured floor.  Reading it the other way is exactly how the -3.4 drift-scale
declaration went wrong (report 17, ADR-014).

Writes ``docs/results/data/step3_drift_correlation_length{,_profile}.csv``.

Usage::

    python scripts/measure_drift_correlation_length.py
    python scripts/measure_drift_correlation_length.py --quick --n-boot 20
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
    MIN_PAIRED_DAYS,
    MIN_STATION_DAYS,
    area_activity,
    build_pairs,
    network_activity,
)

from gn_next_gen.config import code_state, load_run_config  # noqa: E402
from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    MAX_LAG,
    MIN_YEARS,
    bootstrap_ell,
    control_for_activity,
    saturating_fit,
    yearly_log_ratios,
)
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

DATA = DOCS / "results" / "data"

#: The bar, fixed before the run.  See the module docstring.
ELL_FLOOR = 10.0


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
    pairs, network, _meta = build_pairs(config, quick=args.quick)
    ratios = yearly_log_ratios(pairs, min_paired_days=args.min_paired_days)
    print(f"pair rows {len(pairs):,}, usable ratios {len(ratios):,}", flush=True)

    covariates = {
        "none": None,
        "network": network_activity(network, min_station_days=args.min_station_days),
        "areas": area_activity(),
    }

    rows, profile_rows = [], []
    for name, series in covariates.items():
        controlled = control_for_activity(ratios, series, min_years=args.min_years)
        if controlled.empty or controlled["edge"].nunique() < 10:
            continue
        fit = saturating_fit(controlled, column="residual", max_lag=args.max_lag)
        lo = hi = float("nan")
        share_at_floor = float("nan")
        if args.n_boot:
            draws = bootstrap_ell(
                controlled, column="residual", max_lag=args.max_lag, n_boot=args.n_boot
            )
            finite = draws[np.isfinite(draws)]
            if len(finite):
                lo, hi = (float(x) for x in np.percentile(finite, [2.5, 97.5]))
                share_at_floor = float((finite <= ELL_FLOOR).mean())
        rows.append(
            {
                "covariate": name,
                "n_edges": int(controlled["edge"].nunique()),
                "max_lag": args.max_lag,
                "ell_hat": fit.ell_hat,
                "ell_lo": lo,
                "ell_hi": hi,
                # The gate reads this column and nothing else.
                "excludes_floor": bool(np.isfinite(lo) and lo > ELL_FLOOR),
                "share_at_or_below_floor": share_at_floor,
                "intercept": fit.intercept,
                "sill": fit.sill,
                # Both normalised so the OU minimum is 1.0: how much worse the
                # walk and the trend are at their own best coefficients.
                "rss_linear": fit.rss_linear,
                "rss_quadratic": fit.rss_quadratic,
                "n_lags": fit.meta["n_lags"],
            }
        )
        for ell, rss in zip(fit.ell, fit.rss, strict=True):
            profile_rows.append({"covariate": name, "ell": float(ell), "rss": float(rss)})
        print(
            f"  {name:8s} ell_hat={fit.ell_hat:6.1f}  95% [{lo:.0f}, {hi:.0f}]  "
            f"walk={fit.rss_linear:.3f}x  trend={fit.rss_quadratic:.3f}x",
            flush=True,
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "step3_drift_correlation_length.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(
        out / "step3_drift_correlation_length_profile.csv", index=False
    )

    run_dir = OUTPUTS / "step3" / "correlation_length"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "code_state": code_state(),
                "ell_floor": ELL_FLOOR,
                "n_boot": args.n_boot,
                "min_years": args.min_years,
                "max_lag": args.max_lag,
                "quick": args.quick,
            },
            indent=2,
        )
    )
    print(f"\nwrote {out / 'step3_drift_correlation_length.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
