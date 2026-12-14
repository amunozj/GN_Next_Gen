"""Re-score the two NetCal methods under both states of the step-3-24 corrections.

Report 01 found two one-line defects inside the likelihood, and every Step 3
number on record was fitted through them.  ``docs/plans/step-3-24-two-corrections.md``
fixes both as the default and keeps each reachable behind a flag, so the before
and after run at **one** ``source_sha256``.  This runs the whole released
benchmark grid under both.

**Both arms are refitted, and the released cells are not the control.**
``sharded_refit``'s own docstring gives the reason: a tagged arm scored against
the released grid confounds the change with every code change since.  So
``corr-neither`` reproduces the pre-2026-12-12 likelihood under today's code, and
``corr-both`` is today's, and the pair is the measurement.

**NetCal and NetCal-M only.**  Nothing else reads ``pair_rho`` or
``slot_count_pmf``; the eleven published baselines are untouched, which is what
keeps the contrast fair.

Size: 51 released worlds x 2 methods x 2 arms = 204 cells.  On 8 CPU cores a cell
is 24.5 min (NetCal) and 59 min (NetCal-M); ``run_covdrift_rescore`` measured
~16x faster on an A100, so expect ~6-7 hours over four cards.  **The PI launches
it, not the session** -- ``run_baselines.py`` says so in its own docstring.

Then score each arm::

    python scripts/score_benchmark.py --tag corr-neither --out-dir outputs/step2/scores-corr-neither
    python scripts/score_benchmark.py --tag corr-both    --out-dir outputs/step2/scores-corr-both

Usage::

    python scripts/run_correction_rescore.py --gpus 0 1 2 3
    python scripts/run_correction_rescore.py --status
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.sharded_refit import ShardedRefit, add_arguments  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

METHODS: tuple[str, ...] = ("NetCal", "NetCal-M")

#: tag -> the flags that reproduce that arm.  ``corr-both`` is the default, so it
#: asks for nothing; naming it anyway would be a flag that does not exist.
ARMS: dict[str, tuple[str, ...]] = {
    "corr-neither": ("--legacy-acf-index", "--legacy-activity-weighting"),
    "corr-both": (),
}

#: The commit at which ``corr-neither``'s flags still exist.  They were removed
#: once report 24 shipped, because a bug-compatibility switch that outlives its
#: report becomes a trap: every later reader has to work out whether a run took
#: the corrected path.  ``--status`` still works -- it only reads manifests --
#: but a refit does not, and saying so here beats failing on 204 cells.
LEGACY_COMMIT = "58b2f43"

REFUSAL = (
    "the legacy_* flags corr-neither needs were removed after report 24 shipped, "
    f"so this batch cannot be refitted at HEAD.  To reproduce it: git checkout "
    f"{LEGACY_COMMIT}.  The 204 fitted cells and their scores are on disk; see "
    "docs/results/step-3-24-the-two-corrections.md.  --status still works."
)


def refits(root: Path) -> list[ShardedRefit]:
    return [
        ShardedRefit(tag=tag, methods=METHODS, root=root / tag, extra_args=args)
        for tag, args in ARMS.items()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, default_root=OUTPUTS / "step2" / "corrections")
    args = parser.parse_args(argv)
    jobs = refits(Path(args.root))
    if args.status:
        for job in jobs:
            print(f"{job.tag}: ", end="")
            job.status()
        return 0
    parser.error(REFUSAL)
    # Kept, unreachable, as the record of how the batch was run.  Sequential, not
    # interleaved: each arm takes every card, so a half-finished batch leaves one
    # arm whole rather than two arms half-measured.
    for job in jobs:
        print(f"\n=== {job.tag} ===", flush=True)
        if job.run(args.gpus) != 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
