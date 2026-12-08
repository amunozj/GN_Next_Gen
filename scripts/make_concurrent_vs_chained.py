"""Criterion A18b: does concurrent calibration's advantage grow with distance?

This is the mechanistic half of Step 3's thesis and it had never been tested.
A18's first half -- does concurrent beat chained at all -- was measured and
failed, 9 of 30 pooled worlds.  The second half asks *why*, and it is the half
the whole effective-resistance apparatus exists for: chained variance should
accumulate like the effective resistance between an observer and the anchor, so
concurrent calibration should win by more the further away an observer sits.
If that slope is flat, resistance is not the mechanism and the step's
explanation is wrong even where its numbers are right.

``make_step3_figures.py`` has always read
``outputs/step3/concurrent_vs_chained.parquet`` for f30's right panel, and a
repo-wide grep finds that read, two prose mentions and **nothing that writes
it**.  So the panel was never awaiting a run -- no run would have filled it.
This is the producer.

**The unit is the observer, not the world.**  "Variance grows with resistance"
is a per-observer statement; a per-world scatter would have thirty points and
could not see it.  Every cell already persists per-observer estimates, so the
only things to rebuild are the per-world graph (the benchmark worlds' graphs are
built inside ``run_baselines`` and thrown away) and each observer's true factor.

**The per-world graph is rebuilt, never substituted.**  ``outputs/step3/graph/``
holds the *real record's* graph, which is a different population -- 509 stations
against a world's 422, different inputs, both anchors present rather than one.
Reading it here would be the same confusion the Step 3 verification records as
finding T1, and it would silently produce a plausible figure.

Usage::

    python scripts/make_concurrent_vs_chained.py
    python scripts/make_concurrent_vs_chained.py --scenarios S2 S3 S4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.scenarios import REFERENCE_STATION  # noqa: E402
from gn_next_gen.benchmark.scoring import POOLED_SCENARIOS  # noqa: E402
from gn_next_gen.benchmark.store import (  # noqa: E402
    read_observations,
    read_sealed_truth,
)
from gn_next_gen.graph.overlap import build_overlap_graph, resistance_to_set  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

BENCHMARK_ROOT = OUTPUTS / "benchmark"
BASELINE_ROOT = OUTPUTS / "step2" / "baselines"
DESTINATION = OUTPUTS / "step3" / "concurrent_vs_chained.parquet"

#: The pair the criterion names: Step 3's concurrent fit against Step 2's
#: shortest-path chaining, which is the method it set out to replace.
CONCURRENT = "NetCal"
CHAINED = "Pathfinding"

#: The graph knobs the grid used.  Hard-coded rather than read from a config
#: because they have to match the cells already on disk, and a mismatch here
#: would change which observers have a resistance at all.
GRAPH = {"day_tolerance": 2, "min_overlap_days": 60, "min_distinct_values": 4}


def _implied_factors(truth, observations: pd.DataFrame) -> pd.Series:
    """What each observer's counts must be multiplied by to reach the estimand.

    The same construction ``score_benchmark.py`` uses, so an error here is an
    error there too rather than a second opinion.
    """
    reference = truth.reference_counts()
    joined = observations.assign(
        truth=reference.reindex(observations["date_ord"]).to_numpy()
    ).dropna(subset=["truth"])
    grouped = joined.groupby("station")[["truth", "groups"]].mean()
    implied = grouped["truth"] / grouped["groups"].replace(0.0, np.nan)
    return implied.rename("true_factor")


def world_rows(scenario: str, seed: int, *, data_root: Path, baseline_root: Path):
    """One row per observer both methods estimated, with its distance to the anchor."""
    cell = Path(baseline_root) / scenario / f"seed-{seed}"
    paths = {m: cell / f"{m}_observers.parquet" for m in (CONCURRENT, CHAINED)}
    if not all(p.is_file() for p in paths.values()):
        return None

    observations = read_observations(scenario, seed, root=data_root)
    truth = read_sealed_truth(scenario, seed, root=data_root)
    factors = _implied_factors(truth, observations)

    graph = build_overlap_graph(observations, **GRAPH)
    resistance = resistance_to_set(graph, [REFERENCE_STATION]).set_index("station")["resistance"]

    frames = {}
    for method, path in paths.items():
        frame = pd.read_parquet(path)[["station", "factor", "reached"]]
        frames[method] = frame[frame["reached"].astype(bool)].set_index("station")["factor"]

    joined = pd.DataFrame(
        {
            "concurrent": frames[CONCURRENT],
            "chained": frames[CHAINED],
            "true_factor": factors,
            "resistance": resistance,
        }
    ).dropna()
    # An unreachable observer has infinite resistance and no place on a symlog
    # axis.  The figure does no filtering of its own, so it is done here and
    # counted, rather than left to produce an empty panel.
    joined = joined[np.isfinite(joined["resistance"]) & (joined["true_factor"] > 0)]
    if joined.empty:
        return None

    # Error in log, because a calibration factor is multiplicative: being 2x high
    # and 2x low are the same size of mistake and a ratio difference would not
    # say so.
    concurrent_error = np.abs(np.log(joined["concurrent"] / joined["true_factor"]))
    chained_error = np.abs(np.log(joined["chained"] / joined["true_factor"]))
    return pd.DataFrame(
        {
            "scenario": scenario,
            "seed": seed,
            "station": joined.index.to_numpy(),
            "resistance": joined["resistance"].to_numpy(),
            "concurrent_error": concurrent_error.to_numpy(),
            "chained_error": chained_error.to_numpy(),
            # The column f30 plots: positive means the concurrent fit wins.
            "advantage": (chained_error - concurrent_error).to_numpy(),
        }
    )


def slope(table: pd.DataFrame) -> dict:
    """Does the advantage grow with resistance?  The criterion, as one number.

    Ordinary least squares of ``advantage`` on ``log10(resistance)``, plus
    Spearman, which does not assume the relationship is linear in log.  Both are
    reported because the criterion says "grows", not "grows linearly".
    """
    from scipy.stats import spearmanr

    usable = table[(table["resistance"] > 0) & np.isfinite(table["advantage"])]
    if len(usable) < 10:
        return {"n": int(len(usable))}
    x = np.log10(usable["resistance"].to_numpy())
    y = usable["advantage"].to_numpy()
    fit = np.polyfit(x, y, 1)
    rho = spearmanr(x, y)
    return {
        "n": int(len(usable)),
        "ols_slope_per_decade": float(fit[0]),
        "spearman_rho": float(rho.statistic),
        "spearman_p": float(rho.pvalue),
        "mean_advantage": float(y.mean()),
        "win_fraction": float((y > 0).mean()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="*", default=list(POOLED_SCENARIOS))
    parser.add_argument("--data-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    args = parser.parse_args(argv)

    frames = []
    for scenario in args.scenarios:
        for cell in sorted((Path(args.baseline_root) / scenario).glob("seed-*")):
            tag = cell.name.split("-", 1)[1]
            if "__" in tag:  # a structural-ensemble perturbation, not a world
                continue
            rows = world_rows(
                scenario,
                int(tag),
                data_root=args.data_root,
                baseline_root=args.baseline_root,
            )
            if rows is not None:
                frames.append(rows)
                print(f"  {scenario} {tag}: {len(rows)} observers", flush=True)

    if not frames:
        raise SystemExit("no cell had both methods' observer tables")
    table = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)

    import json

    print(f"\nwrote {args.out}: {len(table)} observer-worlds")
    print("A18b:", json.dumps(slope(table), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
