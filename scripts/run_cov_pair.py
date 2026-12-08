"""Price the omitted drift block: the same grid, scored under both covariances.

**What this repairs.**  `01 §4 <../docs/results/step-3-01-results.md>`_ attributes a
coverage and width change to one flag -- "re-fitted with ``--covariance-drift`` and
nothing else changed ... same code otherwise".  Its *after* column is a GPU refit of
2026-12-02; its *before* column is the released cells of 2026-11-25, fitted on CPU
before commit ``aa83c6b`` removed three likelihood ridges.  Two things moved besides
the flag, and the arithmetic says so: ``covariance_drift`` is read only inside
``calibrate_network``'s ``if correct:`` block, after ``theta`` is final, and
``combine_series`` builds ``gn`` from ``theta`` alone -- so the flag **cannot** move a
point estimate.  It moves on 51 of 51 worlds, median \\|Delta cRMSE\\| 0.026.

This refits both arms together -- one tag, one code state, one card and core count
per shard -- which is what makes the contrast the one the report names (ADR-013
rule 3).  It is the same shape as ``run_netcal_h.py``, which took this precaution
for the Godambe arm a day after the covariance re-score did not.

**Why ``NetCal-D`` is a registered arm and not the flag.**  ``run_baselines.py
--covariance-drift`` applies to every method in the run, so one job cannot carry one
arm with it and one without.

**Why 30 worlds and not 51.**  Every number in 01 §4's table is pooled over S2-S4.
S1 and S5 are 42% of the released grid's cells and feed none of them.

**What it cannot buy.**  Not usable coverage: 41 of 51 released cells carry
non-positive curvature, and the standing "do not quote" holds while the mode is not
a mode.  A clean attribution of the change to the covariance block, and that only.

**The noise it has to clear, measured before it ran.**  In the ``netcalh`` job
``NetCal`` and ``NetCal-H`` are the same fit -- ``ensemble`` is read only at
``expand_covariance`` -- yet their point estimates differ on 51 of 51 worlds (median
\\|Delta cRMSE\\| 0.021, max 0.635) and agree to **0.001** pooled over S2-S4.  So read
the contrast pooled, or paired per world; never two pooled numbers differenced.

**The released grid is not touched.**  Cells land under ``seed-NNNN__covpair/``.
Score with ``scripts/score_benchmark.py --tag covpair --out-dir
outputs/step2/scores_covpair`` -- ``--out-dir`` is not optional, or this overwrites
the released scoring.

Usage::

    python scripts/run_cov_pair.py --gpus 1 2 3        # ~1.5 h, leaves card 0 free
    python scripts/run_cov_pair.py --status
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.sharded_refit import ShardedRefit, add_arguments  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

TAG = "covpair"
METHODS = ("NetCal", "NetCal-D")
#: The pooled scenarios, and only those: 01 §4's table is pooled S2-S4 throughout.
SCENARIOS = ("S2", "S3", "S4")
#: No ``--covariance-drift``: it would apply to both arms and collapse the contrast.
#: ``NetCal-D`` carries the wider sandwich itself.
EXTRA_ARGS: tuple[str, ...] = ()


def refit(root: Path) -> ShardedRefit:
    return ShardedRefit(
        tag=TAG, methods=METHODS, root=root, scenarios=SCENARIOS, extra_args=EXTRA_ARGS
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, default_root=OUTPUTS / "step2" / "covpair")
    args = parser.parse_args(argv)
    job = refit(Path(args.root))
    return job.status() if args.status else job.run(args.gpus)


if __name__ == "__main__":
    raise SystemExit(main())
