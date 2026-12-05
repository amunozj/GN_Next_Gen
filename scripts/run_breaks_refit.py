r"""Refit the NetCal arms so the break detections reach the scorer: criterion A21.

**The criterion this discharges.** A21 asks that break-detection skill be finite
for both NetCal methods. ``break_pod``, ``break_far`` and ``break_heidke`` have
been NaN in all 663 scored rows for all 13 methods, and the verification note
reads that as a plumbing gap rather than an absent capability
(``docs/results/step-3-04-verification.md``). It is the last unmeasured
criterion.

**Why a refit is needed at all.** The two links that dropped the detections are
fixed in ``run_baselines.py`` and ``score_benchmark.py``, but the released cells
were written **2026-11-25, hours before the detector landed**, and carry no
``break_*`` key at all. No amount of re-scoring recovers what was never written.
The two existing tagged arms (``__netcalh``, ``__covdrift``) carry the scalars
that survived the JSON filter but not the detections frame, so they need the same
refit.

**The released grid is not touched.** Cells land under ``seed-NNNN__breaks/``.
That is not only to protect a published artifact: a refit today runs at
``DRIFT_LOG_SIGMA_MEAN = -2.5`` while the released cells were fitted at -2.0, so
overwriting would silently mix two model states. A tagged arm is one code state
(ADR-013 rule 3), named with the value it was read at (rule 5).

**Both NetCal arms, not one.** A21's "both methods" is ``NetCal`` and
``NetCal-M`` (``docs/plans/step-3-02-plan.md``), and the skill is reported per
method, so both are refitted together under one tag.

Usage::

    python scripts/run_breaks_refit.py --gpus 1 2 3     # ~45 min, leaves card 0 free
    python scripts/run_breaks_refit.py --status
    python scripts/score_benchmark.py --tag breaks --out-dir outputs/step2/scores_breaks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.sharded_refit import ShardedRefit, add_arguments  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

TAG = "breaks"
METHODS: tuple[str, ...] = ("NetCal", "NetCal-M")

#: No ``--covariance-drift``: the released configuration is what A21 is a
#: criterion on, and the covariance has nothing to do with break detection.
EXTRA_ARGS: tuple[str, ...] = ()


def refit(root: Path) -> ShardedRefit:
    return ShardedRefit(tag=TAG, methods=METHODS, root=root, extra_args=EXTRA_ARGS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, default_root=OUTPUTS / "step2" / "breaks")
    args = parser.parse_args(argv)
    job = refit(Path(args.root))
    return job.status() if args.status else job.run(args.gpus)


if __name__ == "__main__":
    raise SystemExit(main())
