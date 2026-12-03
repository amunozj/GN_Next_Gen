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
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parents[0] / "src"))

from gn_next_gen.paths import OUTPUTS  # noqa: E402

BASELINES = OUTPUTS / "step2" / "baselines"
METHODS = ("NetCal", "NetCal-M")
TAG = "covdrift"
SCENARIOS = ("S1", "S2", "S3", "S4", "S5")

#: Cores per shard.  Host-side work (graph build, parquet I/O, the bootstrap)
#: still runs on the CPU even when the fit is on a card, and a shard was measured
#: using about 1.4 of these.
CORES_PER_SHARD = 8


def worlds() -> list[tuple[str, int]]:
    """Every released world, as (scenario, seed), tagged cells excluded."""
    found: list[tuple[str, int]] = []
    for scenario in SCENARIOS:
        directory = BASELINES / scenario
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("seed-*")):
            if "__" in path.name:
                continue
            found.append((scenario, int(path.name.split("-")[1])))
    return found


def shard_of(index: int, n_shards: int) -> int:
    """Round-robin, so an unequal scenario mix does not land on one card."""
    return index % n_shards


def run_shard(shard: int, assigned: list[tuple[str, int]], gpu: int, root: Path) -> str:
    """One card's worth of work, grouped by scenario to amortize JAX startup."""
    by_scenario: dict[str, list[int]] = defaultdict(list)
    for scenario, seed in assigned:
        by_scenario[scenario].append(seed)

    low = shard * CORES_PER_SHARD
    cores = f"{low}-{low + CORES_PER_SHARD - 1}"
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # Without this each process grabs 75% of the card up front and the second
    # one on the same card dies; harmless here, and insurance if two ever share.
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    log = root / "logs" / f"shard-{shard}-gpu-{gpu}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(
        f"  shard {shard}: GPU {gpu}, cores {cores}, "
        f"{len(assigned)} worlds x {len(METHODS)} methods",
        flush=True,
    )
    with log.open("w") as handle:
        for scenario, seeds in sorted(by_scenario.items()):
            command = [
                "taskset",
                "-c",
                cores,
                sys.executable,
                "-u",
                str(SCRIPTS / "run_baselines.py"),
                "--methods",
                *METHODS,
                "--covariance-drift",
                "--tag",
                TAG,
                "--scenarios",
                scenario,
                "--seeds",
                *[str(s) for s in seeds],
                "--jobs",
                "1",
            ]
            handle.write(f"\n=== {scenario}: {len(seeds)} seeds ===\n")
            handle.flush()
            subprocess.run(command, check=True, env=environment, stdout=handle, stderr=handle)
    minutes = (time.time() - started) / 60
    print(f"  shard {shard}: done in {minutes:.1f} min", flush=True)
    return f"shard {shard}"


def status() -> int:
    """How many cells exist, against how many are wanted."""
    wanted = worlds()
    done = 0
    for scenario, seed in wanted:
        cell = BASELINES / scenario / f"seed-{seed:04d}__{TAG}"
        done += sum((cell / f"{m}_series.parquet").is_file() for m in METHODS)
    total = len(wanted) * len(METHODS)
    print(f"{done} of {total} re-scored cells on disk ({done / max(total, 1):.0%})")

    # The guarantee the comparison rests on: the released cells are untouched.
    stray = [p for p in BASELINES.rglob(f"seed-*__{TAG}") if not p.is_dir()]
    print(f"released cells are written under seed-NNNN__{TAG}/ only; {len(stray)} anomalies")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="which cards to use, one shard each. Default leaves card 0 free for "
        "other people on this shared machine.",
    )
    parser.add_argument("--root", default=str(OUTPUTS / "step2" / "covdrift"))
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)

    if args.status:
        return status()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    found = worlds()
    if not found:
        raise SystemExit(f"no released worlds under {BASELINES}; nothing to re-score")

    n_shards = len(args.gpus)
    shards = [
        [w for i, w in enumerate(found) if shard_of(i, n_shards) == s] for s in range(n_shards)
    ]
    print(
        f"{len(found)} worlds x {len(METHODS)} methods = {len(found) * len(METHODS)} cells, "
        f"over {n_shards} cards {args.gpus}\n",
        flush=True,
    )
    started = time.time()
    with ThreadPoolExecutor(max_workers=n_shards) as pool:
        futures = [
            pool.submit(run_shard, s, shards[s], args.gpus[s], root) for s in range(n_shards)
        ]
        for future in futures:
            future.result()
    print(f"\nall shards done in {(time.time() - started) / 60:.1f} min\n", flush=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "tag": TAG,
                "methods": list(METHODS),
                "n_worlds": len(found),
                "gpus": args.gpus,
                "minutes": (time.time() - started) / 60,
            },
            indent=2,
        )
        + "\n"
    )
    return status()


if __name__ == "__main__":
    raise SystemExit(main())
