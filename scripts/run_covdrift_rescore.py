"""Re-score the NetCal arms with the drift block inside the Godambe sandwich.

**What this measures, and what it cannot.**  ``calibrate_network`` builds its
sandwich over ``level_block_indices`` alone, leaving ~4,170 drift parameters
outside the covariance the released ensemble draws from.  A block that is not in
the covariance cannot widen an interval, so this was a concrete candidate for the
failing tail coverage, and on two diagnosed worlds adding it moved 90% coverage
from 0.549 to 0.863 (S7) and 0.379 to 0.922 (S9).

This runs that fix across the whole grid, so the *change* can be read at grid
scale rather than on two worlds.  It is **not** a trustworthy coverage level for
NetCal: Step 3's verification says coverage cannot be judged until the mode is a
mode, and no fit here reaches one.  It is also not a repair of the underlying
defect, which is predictive **shape** -- CEA17 reaches a PIT KS of 0.136 against
NetCal's 0.324 at the same CRPS and 1.7x less width, and widening a Gaussian
draw does not change its shape.

**The eleven baselines are never touched.**  Cells are written under a tag, so
the released grid stays byte-identical on disk and the comparison stays fair.

**Why it shards by GPU.**  One cell is ~16x faster on an A100 than on 8 CPU
cores (4.5 min against 73.8).  JAX defaults every process to device 0 and tries
to preallocate 75% of it, so three workers started naively pile onto one card and
exhaust it while the others sit empty -- which is what happened on the first
attempt.  Each shard therefore gets its own card by ``CUDA_VISIBLE_DEVICES`` and
its own cores by ``taskset``, because this machine is shared and neither
``OMP_NUM_THREADS`` nor ``XLA_FLAGS`` binds JAX's CPU pool.

Usage::

    python scripts/run_covdrift_rescore.py --gpus 1 2 3        # leave card 0 free
    python scripts/run_covdrift_rescore.py --status
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.sharded_refit import ShardedRefit, add_arguments  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

TAG = "covdrift"
METHODS: tuple[str, ...] = ("NetCal", "NetCal-M")
EXTRA_ARGS: tuple[str, ...] = ("--covariance-drift",)


def refit(root: Path) -> ShardedRefit:
    return ShardedRefit(tag=TAG, methods=METHODS, root=root, extra_args=EXTRA_ARGS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, default_root=OUTPUTS / "step2" / "covdrift")
    args = parser.parse_args(argv)
    job = refit(Path(args.root))
    return job.status() if args.status else job.run(args.gpus)


if __name__ == "__main__":
    raise SystemExit(main())
