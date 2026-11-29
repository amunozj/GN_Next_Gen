"""Does leaving the drift block out of the covariance explain the coverage miss?

Interval coverage is a **failing** Step 3 criterion -- 0.610 / 0.698 / 0.801 /
0.831 against a tolerance of 0.10 deviation, too wide at 50% and too narrow at
90% and 95%.  And ``calibrate_network`` builds its sandwich over
``level_block_indices(layout)`` alone, so all ~4,170 drift parameters sit
**outside** the covariance the released ensemble is drawn from.  An omitted block
cannot widen an interval, which makes it a concrete candidate for the tail miss.

This measures the same quantity the benchmark scores -- coverage of **yearly mean
GN** against the sealed truth, through ``scoring.align`` and
``scoring.uncertainty_scores``, so the number here and the number in the
criterion table are the same measurement -- under two covariances:

* ``levels``: ``level_block_indices``, exactly what production does today;
* ``levels+drift``: the same with the drift block concatenated in.

Everything else is held fixed: the same ``theta``, the same ``static``, the same
seed, the same draw count.  The only difference is which parameters are allowed
to carry uncertainty.

**This is a diagnosis on a few worlds, not a re-scoring of the benchmark.**  It
cannot say what the pooled criterion would become; it can say whether the omitted
block is big enough to matter.

Usage::

    python scripts/coverage_with_drift.py --scenario S7 S9 --seeds 20268122
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import os  # noqa: E402

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)


from godambe_drift import BENCHMARK, ROOT, rebuild  # noqa: E402

from gn_next_gen.benchmark import scoring  # noqa: E402
from gn_next_gen.benchmark.store import read_sealed_truth  # noqa: E402
from gn_next_gen.inference.composite import (  # noqa: E402
    draw_parameters,
    expand_covariance,
    godambe_correction,
)
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402

SUMMARY = DOCS / "results" / "data" / "step3_coverage_with_drift.csv"

#: Matched to the production default so the ``levels`` arm reproduces what the
#: released ensemble does rather than a cheaper approximation of it.
N_BOOTSTRAP = 200
N_DRAWS = 1000


class _Result:
    """The two fields ``scoring.align`` reads off a ``CalibrationResult``."""

    def __init__(self, series: pd.DataFrame):
        self.series = series


def _covariance(which: str, theta, inputs, layout, static, *, seed: int):
    """The sandwich over one index set, everything else held fixed."""
    levels = nw.level_block_indices(layout)
    if which == "levels":
        indices = levels
    else:
        drift, _prior = nw.drift_block_indices(layout, static)
        # Concatenated, not merged: the two blocks are disjoint by construction
        # (thresholds and log_kappa0 against zeta), and a duplicate index would
        # make the Hessian singular rather than simply wrong.
        indices = np.concatenate([levels, drift])
        if len(np.unique(indices)) != len(indices):
            raise SystemExit("level and drift blocks overlap; the covariance would be singular")

    def static_builder(multiplicity):
        rebuilt = dict(static)
        rebuilt["year_weight"] = multiplicity
        return rebuilt

    def objective_with(vector, built):
        return nw.composite_loglik(vector, inputs, layout, built)

    def final_objective(vector):
        return nw.composite_loglik(vector, inputs, layout, static)

    def deterministic(vector):
        return nw.log_prior(vector, layout, static) + nw.activity_spline_penalty(
            nw.log_rate_ratio(vector, inputs, layout, static)[0], static
        )

    correction = godambe_correction(
        final_objective,
        theta,
        indices=indices,
        deterministic_objective=deterministic,
        block_score=nw._year_block_score(objective_with, theta, indices, static_builder),
        n_bootstrap=N_BOOTSTRAP,
        n_blocks=len(inputs.years),
        seed=seed,
    )
    return correction, expand_covariance(correction, layout.size, which="corrected")


def one_world(scenario: str, seed: int, *, root: Path, data_root: Path) -> list[dict]:
    cell = Path(root) / scenario / f"seed-{seed}" / "free"
    print(f"  {scenario} {seed}: rebuilding", flush=True)
    inputs, layout, static, theta, _shift = rebuild(scenario, seed, cell, data_root=data_root)
    truth = read_sealed_truth(scenario, seed, root=data_root)

    rows = []
    for which in ("levels", "levels+drift"):
        print(f"  {scenario} {seed}: covariance over {which}", flush=True)
        correction, covariance = _covariance(which, theta, inputs, layout, static, seed=seed)
        draws = draw_parameters(theta, covariance, n_draws=N_DRAWS, seed=seed + 1)
        series = nw.combine_series(theta, inputs, layout, static, draws=draws)
        aligned = scoring.align(truth, _Result(series))
        scores = scoring.uncertainty_scores(aligned)
        row = {
            "scenario": scenario,
            "seed": seed,
            "block": which,
            "n_indices": int(len(correction.indices)),
            "median_inflation": float(correction.median_inflation),
            "n_weak_modes": int(correction.n_weak_modes),
            **{k: v for k, v in scores.items()},
        }
        rows.append(row)
        print(
            "    coverage "
            + " / ".join(
                f"{scores[f'coverage_{lvl}']:.3f}"
                for lvl in (50, 68, 90, 95)
                if f"coverage_{lvl}" in scores
            )
            + f"  width90 {scores.get('interval_width_90', float('nan')):.3f}",
            flush=True,
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", nargs="+", default=["S7", "S9"])
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK)
    parser.add_argument("--out", type=Path, default=SUMMARY)
    args = parser.parse_args(argv)

    rows = []
    for scenario in args.scenario:
        seeds = args.seeds
        if seeds is None:
            seeds = [
                int(c.name.split("-")[1])
                for c in sorted((Path(args.root) / scenario).glob("seed-*"))
            ]
        for seed in seeds:
            rows.extend(one_world(scenario, seed, root=args.root, data_root=args.data_root))

    if not rows:
        raise SystemExit("nothing fitted to measure")
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    columns = [
        c
        for c in (
            "scenario",
            "seed",
            "block",
            "n_indices",
            "coverage_50",
            "coverage_68",
            "coverage_90",
            "coverage_95",
            "interval_width_90",
            "median_inflation",
        )
        if c in table
    ]
    print("\n" + table[columns].to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
