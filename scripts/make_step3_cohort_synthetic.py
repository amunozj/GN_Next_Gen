#!/usr/bin/env python
"""The planted drift-free world that fools the pooled variogram, as a table.

**Why this is committed and not left in a test.** G0 asks whether the drift
measured on the real record survives controlling for edge composition. It does.
But an agreement is only evidence if the instruments could have disagreed, and
nothing on the real record demonstrates that -- at the headline cut-off every
edge already reaches every lag, so the cohort filter has nothing to remove.

This is the demonstration. ``simulate_composition_artifact`` builds a world with
**no drift anywhere**: every edge is stationary white noise whose level rises
with the edge's lifetime, so short edges are quiet and present only at short
lags while long edges are loud and are the only ones at long lags. The pooled
estimator reads a drift scale off it. Both composition-free estimators do not.

Seconds to run, no network data, no GPU::

    python scripts/make_step3_cohort_synthetic.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    COHORTS,
    simulate_composition_artifact,
    simulate_pairs,
    variogram,
)
from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"
MAX_LAG = 15

#: The sigma planted in the honest world, for the second half of the table.
TRUE_SIGMA = 0.05


def build() -> pd.DataFrame:
    """Both synthetic worlds under all three estimators, one row each.

    The artifact alone would only show the cohorts are *conservative*. The
    honest world beside it shows they are not merely conservative: an estimator
    that reported zero everywhere would pass the artifact and be useless.
    """
    artifact = simulate_composition_artifact()
    honest = simulate_pairs(sigma=TRUE_SIGMA, n_edges=300, n_years=40, seed=11)
    honest["residual"] = honest["log_ratio"] - honest.groupby("edge")["log_ratio"].transform("mean")

    rows = []
    for world, frame, truth in (
        ("composition-artifact", artifact, 0.0),
        ("true-drift", honest, TRUE_SIGMA),
    ):
        for cohort in COHORTS:
            result = variogram(frame, column="residual", max_lag=MAX_LAG, cohort=cohort)
            rows.append(
                {
                    "world": world,
                    "cohort": cohort,
                    "true_sigma": truth,
                    "slope": result.slope,
                    "sigma_rms": result.sigma_rms,
                    "mu_sigma": result.mu_sigma,
                    "n_edges_used": result.n_edges,
                    "n_edges_offered": result.meta["n_edges_offered"],
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DATA / "step3_drift_cohort_synthetic.csv"))
    args = parser.parse_args(argv)

    frame = build()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(frame.to_string(index=False))

    pooled = frame[(frame.world == "composition-artifact") & (frame.cohort == "all")]
    free = frame[(frame.world == "composition-artifact") & (frame.cohort != "all")]
    print(
        f"\nartifact: pooled reads sigma {float(pooled['sigma_rms'].iloc[0]):.4f} "
        f"from a world with none; composition-free reads at most "
        f"{float(free['sigma_rms'].max()):.4f}"
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
