r"""Refit a slice of the benchmark grid onto its own tag, one shard per GPU.

Three re-measures now need the same machinery -- the Godambe comparison, the
covariance-drift re-score, and the break-detection refit -- and they differ only
in which methods they run, which tag they land on, and whether they pass
``--covariance-drift``.  This is that machinery once, so the next one is a
parameter rather than a fourth copy.

**The released grid is never touched.**  Cells land under ``seed-NNNN__<tag>/``,
so the released ``seed-NNNN/`` cells stay byte-identical and both arms remain
available to a report.  Score with ``score_benchmark.py --tag <tag> --out-dir ...``;
without ``--out-dir`` that would overwrite the released scoring.

**Why it shards by card.**  One cell is ~16-20x faster on an A100 than on 8 CPU
cores, but JAX defaults every process to device 0 and preallocates most of it, so
workers started naively pile onto one card.  Each shard therefore gets its own
card by ``CUDA_VISIBLE_DEVICES`` and its own cores by ``taskset`` -- neither
``OMP_NUM_THREADS`` nor ``XLA_FLAGS`` binds JAX's CPU pool, and this machine is
shared.

**Why both arms of a comparison are refitted together.**  A tagged arm scored
against the released cells would compare one code state, device and core count
against another; refitting both under one tag is what makes the contrast the one
the criterion names (ADR-013 rule 3).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from gn_next_gen.paths import OUTPUTS, SCRIPTS

BASELINES = OUTPUTS / "step2" / "baselines"

#: The scenarios the released grid covers.
SCENARIOS: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5")

#: Cores per shard.  Host-side work -- graph build, parquet I/O, the bootstrap --
#: still runs on the CPU even when the fit is on a card, and a shard was measured
#: using about 1.4 of these.
CORES_PER_SHARD = 8


@dataclass(frozen=True)
class ShardedRefit:
    """One re-measure: which methods, onto which tag, with which extra flags.

    ``extra_args`` is passed through to ``run_baselines.py`` verbatim. It is how
    the covariance-drift re-score asks for a wider sandwich without this module
    knowing what that means.
    """

    tag: str
    methods: tuple[str, ...]
    root: Path
    scenarios: tuple[str, ...] = SCENARIOS
    cores_per_shard: int = CORES_PER_SHARD
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    # --- what to run -----------------------------------------------------

    def worlds(self) -> list[tuple[str, int]]:
        """Every released world, as ``(scenario, seed)``; tagged cells excluded."""
        found: list[tuple[str, int]] = []
        for scenario in self.scenarios:
            directory = BASELINES / scenario
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("seed-*")):
                if "__" in path.name:
                    continue
                found.append((scenario, int(path.name.split("-")[1])))
        return found

    @staticmethod
    def shard_of(index: int, n_shards: int) -> int:
        """Round-robin, so an unequal scenario mix does not land on one card."""
        return index % n_shards

    def command(self, scenario: str, seeds: list[int], cores: str) -> list[str]:
        """The ``run_baselines.py`` invocation for one scenario on one shard."""
        return [
            "taskset",
            "-c",
            cores,
            sys.executable,
            "-u",
            str(SCRIPTS / "run_baselines.py"),
            "--methods",
            *self.methods,
            *self.extra_args,
            "--tag",
            self.tag,
            "--scenarios",
            scenario,
            "--seeds",
            *[str(seed) for seed in seeds],
            "--jobs",
            "1",
        ]

    # --- running ---------------------------------------------------------

    def run_shard(self, shard: int, assigned: list[tuple[str, int]], gpu: int) -> str:
        """One card's worth of work, grouped by scenario to amortize JAX startup."""
        by_scenario: dict[str, list[int]] = defaultdict(list)
        for scenario, seed in assigned:
            by_scenario[scenario].append(seed)

        low = shard * self.cores_per_shard
        cores = f"{low}-{low + self.cores_per_shard - 1}"
        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Without this each process grabs 75% of the card up front and a second
        # one on the same card dies; harmless here, and insurance if two share.
        environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

        log = self.root / "logs" / f"shard-{shard}-gpu-{gpu}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        print(
            f"  shard {shard}: GPU {gpu}, cores {cores}, "
            f"{len(assigned)} worlds x {len(self.methods)} methods",
            flush=True,
        )
        with log.open("w") as handle:
            for scenario, seeds in sorted(by_scenario.items()):
                handle.write(f"\n=== {scenario}: {len(seeds)} seeds ===\n")
                handle.flush()
                subprocess.run(
                    self.command(scenario, seeds, cores),
                    check=True,
                    env=environment,
                    stdout=handle,
                    stderr=handle,
                )
        print(f"  shard {shard}: done in {(time.time() - started) / 60:.1f} min", flush=True)
        return f"shard {shard}"

    def status(self) -> int:
        """How many cells exist, against how many are wanted."""
        wanted = self.worlds()
        done = 0
        for scenario, seed in wanted:
            cell = BASELINES / scenario / f"seed-{seed:04d}__{self.tag}"
            done += sum((cell / f"{m}_series.parquet").is_file() for m in self.methods)
        total = len(wanted) * len(self.methods)
        print(f"{done} of {total} re-scored cells on disk ({done / max(total, 1):.0%})")
        stray = [p for p in BASELINES.rglob(f"seed-*__{self.tag}") if not p.is_dir()]
        print(f"cells are written under seed-NNNN__{self.tag}/ only; {len(stray)} anomalies")
        return 0

    def run(self, gpus: list[int]) -> int:
        """Shard the grid over ``gpus`` and wait; writes ``manifest.json``."""
        self.root.mkdir(parents=True, exist_ok=True)
        found = self.worlds()
        if not found:
            raise SystemExit(f"no released worlds under {BASELINES}; nothing to re-score")

        n_shards = len(gpus)
        shards = [
            [w for i, w in enumerate(found) if self.shard_of(i, n_shards) == s]
            for s in range(n_shards)
        ]
        print(
            f"{len(found)} worlds x {len(self.methods)} methods = "
            f"{len(found) * len(self.methods)} cells, over {n_shards} cards {gpus}\n",
            flush=True,
        )
        started = time.time()
        with ThreadPoolExecutor(max_workers=n_shards) as pool:
            futures = [pool.submit(self.run_shard, s, shards[s], gpus[s]) for s in range(n_shards)]
            for future in futures:
                future.result()
        minutes = (time.time() - started) / 60
        print(f"\nall shards done in {minutes:.1f} min\n", flush=True)
        (self.root / "manifest.json").write_text(
            json.dumps(
                {
                    "tag": self.tag,
                    "methods": list(self.methods),
                    "n_worlds": len(found),
                    "gpus": gpus,
                    "minutes": minutes,
                },
                indent=2,
            )
            + "\n"
        )
        return self.status()


def add_arguments(parser, *, default_root: Path) -> None:
    """The three flags every one of these runners takes."""
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="which cards to use, one shard each. Default leaves card 0 free for "
        "other people on this shared machine.",
    )
    parser.add_argument("--root", default=str(default_root))
    parser.add_argument("--status", action="store_true")
