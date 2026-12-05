"""Price the Godambe correction: the same fit, scored under ``H^-1`` and under ``V``.

**The criterion this discharges.** Step 3's spec asks for coverage "under ``H^-1``
as well as under ``V``" and only the second was ever run, so *"the Godambe
correction was necessary"* has been an argument from a small-network measurement
rather than a benchmark result (``baselines/netcal.py``, ``calibrate_netcal_naive``).
It is one of the two remaining unmeasured acceptance criteria
(``docs/results/step-3-04-verification.md``).

Nothing here is new code.  Both covariances are computed on *every* fit --
``inference/composite.py`` builds ``naive = pinv(curvature)`` and the sandwich
beside it, and ``Correction`` carries both -- so ``NetCal-H`` is the registered
method that selects the first.  The scorer needs no change: it globs
``*_series.parquet`` and takes the method name from the filename.

**Why ``NetCal`` is refitted alongside, and why that doubles the job.** The
released ``NetCal`` cells were written 2026-11-25 and their meta carries **no
``ensemble`` key at all** -- they predate the parameter -- and
``run_step3_grid.sh`` records that they "were produced at a vector two of whose
four outer passes had failed".  They were also fitted on CPU, while this runs on
cards, and the same arm's mean moves **6.7%** between the two
(``step3_device_probe.csv``).  Scoring a fresh ``NetCal-H`` against them would
measure *"H^-1 now against V three weeks ago on another device"*.  Refitting both
arms together -- one code state, one device, one core count -- is what makes the
contrast the one the criterion names (ADR-013 rule 3).

**The released grid is not touched.**  Cells land under ``seed-NNNN__netcalh/``,
exactly as the covariance-drift re-score used its own tag, so the 2026-11-25
cells stay byte-identical on disk and both columns remain available to the
report.  Score with ``scripts/score_benchmark.py --tag netcalh``.

**Why it shards by card.**  One cell is ~16x faster on an A100 than on 8 CPU
cores.  JAX defaults every process to device 0 and preallocates most of it, so
workers started naively pile onto one card; each shard therefore gets its own
card by ``CUDA_VISIBLE_DEVICES`` and its own cores by ``taskset``, because this
machine is shared and neither ``OMP_NUM_THREADS`` nor ``XLA_FLAGS`` binds JAX's
CPU pool.

Usage::

    python scripts/run_netcal_h.py --gpus 1 2 3        # ~3.6 h, leaves card 0 free
    python scripts/run_netcal_h.py --status
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.sharded_refit import ShardedRefit, add_arguments  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

TAG = "netcalh"
METHODS = ("NetCal-H", "NetCal")
#: No ``--covariance-drift``: the released configuration builds the sandwich over
#: the level block alone, and that is the ``V`` the spec's question is about. The
#: ``H^-1`` x covariance-drift cell is a separate axis, deliberately not run here.
EXTRA_ARGS: tuple[str, ...] = ()


def refit(root: Path) -> ShardedRefit:
    return ShardedRefit(tag=TAG, methods=METHODS, root=root, extra_args=EXTRA_ARGS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, default_root=OUTPUTS / "step2" / "netcalh")
    args = parser.parse_args(argv)
    job = refit(Path(args.root))
    return job.status() if args.status else job.run(args.gpus)


if __name__ == "__main__":
    raise SystemExit(main())
