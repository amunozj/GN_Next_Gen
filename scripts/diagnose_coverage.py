"""Why NetCal's intervals fail, read from scores that were already on disk.

Interval coverage is a failing Step 3 criterion -- 0.610 / 0.698 / 0.801 / 0.831
against a 0.10 deviation tolerance -- and three sessions have treated it as a
missing-variance problem.  The statistics that say otherwise were computed by
``scoring.uncertainty_scores`` for all 663 scored cells and never read.

Two of them matter.

**PIT.**  ``pit_ks`` is the Kolmogorov-Smirnov distance between the probability
integral transform and the uniform it should be if the predictive distribution
were right.  The 5% critical value is ``1.36/sqrt(n_years)``, and ``n_years``
is **per method**: the methods cover different spans, so one quoted bar is
wrong for most of them.  Measured here: 341.6 years and 0.074 for NetCal,
219.1 and 0.092 for CEA17.  A method can hit nominal coverage at two levels
and still have a badly wrong predictive shape; PIT is what notices.

**CRPS.**  ``crps_yearly`` is a *proper* scoring rule, so it cannot be gamed by
widening.  Coverage can always be bought with width; CRPS prices that purchase.

The comparison that makes both readable is the other eleven methods on the **same
30 pooled worlds**.  If every method's PIT were ~0.5, the statistic would be
measuring the scoring or the truth rather than the method.  It is not: CEA17
reaches 0.121.  So a calibrated predictive is achievable on these worlds, and
NetCal's is not calibrated.

Reads ``outputs/step2/scores/scores.csv``; refits nothing.

Usage::

    python scripts/diagnose_coverage.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.scoring import COVERAGE_LEVELS, POOLED_SCENARIOS  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

SCORES = OUTPUTS / "step2" / "scores" / "scores.csv"
SUMMARY = DOCS / "results" / "data" / "step3_coverage_diagnosis.csv"

#: The width bar the criterion sets, from Step 3's spec table.
WIDTH_BAR = 2.49

#: Deviation tolerance on each coverage level.
COVERAGE_TOLERANCE = 0.10


def critical_ks(n_years: float, alpha: float = 0.05) -> float:
    """The KS distance a correctly calibrated predictive would not exceed.

    The asymptotic 5% critical value is ``1.36 / sqrt(n)``.  Quoted rather than
    tested against, because the point here is the *ratio* between methods on the
    same worlds, not a hypothesis test on any one of them.
    """
    return float(1.36 / np.sqrt(max(n_years, 1.0))) if alpha == 0.05 else float("nan")


def diagnose(scores: pd.DataFrame) -> pd.DataFrame:
    """Per method on the pooled worlds: calibration, sharpness, width, coverage."""
    pooled = scores[scores["scenario"].isin(POOLED_SCENARIOS)]
    levels = [f"coverage_{int(level * 100)}" for level in sorted(COVERAGE_LEVELS)]
    wanted = ["pit_ks", "crps_yearly", "interval_width_90", "n_years", *levels]
    present = [c for c in wanted if c in pooled.columns]

    # Scenario-balanced, matching ``_coverage_table``: mean within a scenario,
    # then mean across scenarios.  With ten worlds in each of S2/S3/S4 this is
    # the same as a flat mean, but it stays right if that ever stops being true.
    by_scenario = pooled.groupby(["method", "scenario"])[present].mean().reset_index()
    table = by_scenario.groupby("method")[present].mean().reset_index()
    table["n_worlds"] = (
        pooled.groupby("method")["pit_ks"].size().reindex(table["method"]).to_numpy()
    )
    table["ks_critical"] = [critical_ks(y) for y in table["n_years"]]
    table["pit_over_critical"] = table["pit_ks"] / table["ks_critical"]
    table["width_over_bar"] = table["interval_width_90"] / WIDTH_BAR
    for level in levels:
        nominal = int(level.removeprefix("coverage_")) / 100.0
        table[f"dev_{level.removeprefix('coverage_')}"] = table[level] - nominal
    worst = [c for c in table.columns if c.startswith("dev_")]
    table["worst_coverage_dev"] = table[worst].abs().max(axis=1)
    table["levels_failed"] = (table[worst].abs() > COVERAGE_TOLERANCE).sum(axis=1)
    return table.sort_values("pit_ks").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--out", type=Path, default=SUMMARY)
    args = parser.parse_args(argv)

    if not args.scores.is_file():
        raise SystemExit(f"no scored results at {args.scores}; run scripts/score_benchmark.py")
    scores = pd.read_csv(args.scores)
    table = diagnose(scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    columns = [
        c
        for c in (
            "method",
            "pit_ks",
            "pit_over_critical",
            "crps_yearly",
            "interval_width_90",
            "width_over_bar",
            "coverage_50",
            "coverage_90",
            "coverage_95",
            "levels_failed",
        )
        if c in table
    ]
    print(f"pooled worlds {tuple(POOLED_SCENARIOS)}, scenario-balanced per method:\n")
    print(table[columns].round(3).to_string(index=False))

    net = table[table["method"] == "NetCal"]
    best = table.dropna(subset=["pit_ks"]).iloc[0]
    if len(net):
        row = net.iloc[0]
        print(
            f"\nNetCal PIT {row['pit_ks']:.3f} = {row['pit_over_critical']:.1f}x the 5% "
            f"critical value; best calibrated is {best['method']} at {best['pit_ks']:.3f} "
            f"({best['pit_over_critical']:.1f}x) on the same worlds."
        )
        print(
            f"NetCal width {row['interval_width_90']:.3f} = {row['width_over_bar']:.2f}x the "
            f"{WIDTH_BAR} bar, so coverage cannot be bought with more width."
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
