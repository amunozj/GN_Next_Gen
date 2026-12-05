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
METHODS = ("NetCal-H", "NetCal")
TAG = "netcalh"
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
                # No ``--covariance-drift``: the released configuration builds the
                # sandwich over the level block alone, and that is the ``V`` the
                # spec's question is about.  The H^-1 x covariance-drift cell is a
                # separate axis and is deliberately not run here.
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
    parser.add_argument("--root", default=str(OUTPUTS / "step2" / "netcalh"))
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
