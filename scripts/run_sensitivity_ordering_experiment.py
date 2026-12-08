"""Put the fingerprint ablation on the same footing as the drift sweep.

**Superseded, and kept for the record.**  As of 2026-12-03 the six arms of this
comparison are fitted together by ``run_drift_spectrum_experiment.py``, whose
``--arms`` registry holds both families.  Use that.  This script still runs, and
its ``--status`` still reads a tree, but running the two families from two
scripts is the shape of the mistake below.

**The comparison this exists to make honest, and the way it failed anyway.**
Step 3 measures how much the released series moves when each modelling choice is
varied.  This script was written because the two axes were being compared across
different *flags*: a repaired drift sweep against an unrepaired ablation, which
measures the repair and not the axis.  So it pinned the flags as a literal, on
purpose, and documented why.

It pinned the one thing a copied list cannot pin: **the code**.  Commit
``aa83c6b`` removed three likelihood ridges between the drift arms (2026-11-27)
and the arms this script produced (2026-12-02), and the resulting 112x ordering
compared two different models.  Their own ``meta.json`` recorded it -- a
6,492-entry drift block against 5,439 -- and nothing read them for five days.
Refitting all six at one code state turned a 0.96% drift spread into **68%**, and
the 112x into **1.6x**: see ``docs/results/step-3-01-results.md`` section 3 and
A1 of the logical audit.  ``lineage.json`` now records a git SHA, a semantic
digest of the fit path and the device, and ADR-012 states the rule.

**What these arms are not.**  They do not reach a mode, and they are **not the
released configuration** -- no number from here is the series.

Usage::

    python scripts/run_sensitivity_ordering_experiment.py --status
    python scripts/run_sensitivity_ordering_experiment.py --detach   # survives logout
    python scripts/run_sensitivity_ordering_experiment.py          # all arms
    python scripts/run_sensitivity_ordering_experiment.py --arms w-0

This machine is shared.  Arms run pinned with ``taskset`` -- see ``CORES_PER_ARM``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parents[0] / "src"))

from gn_next_gen.detach import DETACH_HELP, relaunch_detached  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "sensitivity_ordering"
CONFIG = "configs/step3_network.yaml"

#: The repair flags.  Identical to ``run_drift_spectrum_experiment.REPAIRED`` --
#: duplicated as a literal rather than imported, because if that module's flags
#: ever change, these arms must *not* follow silently: they would stop matching
#: the mu arms already on disk, which is the whole point of the comparison.
REPAIRED = ["--bounded", "--settle", "--ftol", "0"]

#: Spectrum on, sandwich off.  The ordering is a question about ``gn_mean`` and
#: needs no interval, and the sandwich is roughly half the runtime (measured:
#: 4,715-7,004 s of 8,466-10,995 s on the mu arms).
SPECTRUM = ["--drift-spectrum", "--no-correct"]

#: Arm -> (run name in the config, flags).  The flags are byte-identical to the
#: ``mu-5`` / ``mu-0`` arms of the drift-spectrum experiment.
ARMS: dict[str, tuple[str, list[str]]] = {
    "w-0": (
        "S-fingerprint_ablation-fingerprint_weight=0.0",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
    "w-0.5": (
        "S-fingerprint_ablation-fingerprint_weight=0.5",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
    "w-2": (
        "S-fingerprint_ablation-fingerprint_weight=2.0",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
}

#: The tree the published ordering is now read from: all six arms, fitted
#: together at one code state on 2026-12-03.  It replaced
#: ``outputs/step3/drift_spectrum``, which held the drift family alone and whose
#: arms predate the ridge removal.
REFIT = OUTPUTS / "step3" / "sensitivity_ordering_refit"

#: The w = 1.0 point is not re-run here: it is the shared centre of both axes,
#: and it must be the *same fit* in both panels of f70 or the comparison has no
#: footing at all.
BASELINE = REFIT / "repaired-settled" / "R1"

#: The drift arms this ordering is compared against.  Same tree, same digest --
#: which is the property A1 cost a headline to establish.
DRIFT_ARMS = {
    "mu-5": REFIT / "mu-5",
    "mu-2": BASELINE,
    "mu-0": REFIT / "mu-0",
}

#: **Kernel-enforced, because nothing else is.**  JAX's CPU backend manages its
#: own pool and ignores ``OMP_NUM_THREADS`` and ``XLA_FLAGS`` -- one process was
#: measured at 311 threads with ``OMP_NUM_THREADS=16`` set, and twenty such
#: processes took this shared 64-core machine to a load average of 162.  Only
#: ``taskset`` affinity binds.
CORES_PER_ARM = 8
FIRST_CORE = 0


def arm_cores(index: int, first_core: int = FIRST_CORE) -> str:
    low = first_core + index * CORES_PER_ARM
    return f"{low}-{low + CORES_PER_ARM - 1}"


def run_arm(
    name: str,
    index: int,
    *,
    root: Path,
    config: str,
    maxiter: int | None,
    first_core: int = FIRST_CORE,
) -> str:
    """One fit into this arm's own directory, pinned to its own cores."""
    run_name, flags = ARMS[name]
    environment = dict(os.environ)
    environment.setdefault("JAX_PLATFORMS", "cpu")
    environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    command = [
        "taskset",
        "-c",
        arm_cores(index, first_core),
        sys.executable,
        "-u",
        str(SCRIPTS / "run_network_calibration.py"),
        "--config",
        config,
        "--runs",
        run_name,
        "--jobs",
        "1",
        "--force",
        "--out",
        str(Path(root) / name),
        "--checkpoint-dir",
        str(Path(root) / "checkpoints" / name),
        *flags,
    ]
    if maxiter is not None:
        command += ["--maxiter", str(maxiter)]
    log = Path(root) / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"  {name}: starting on cores {arm_cores(index, first_core)}", flush=True)
    with log.open("w") as handle:
        subprocess.run(command, check=True, env=environment, stdout=handle, stderr=handle)
    print(f"  {name}: done in {(time.time() - started) / 60:.1f} min", flush=True)
    return name


def _gn_mean(directory: Path) -> float | None:
    series = Path(directory) / "series.parquet"
    if not series.is_file():
        return None
    import pandas as pd

    return float(pd.read_parquet(series)["gn"].mean())


def status(root: Path = ROOT) -> int:
    """Where each arm has got to, as numbers rather than a log tail."""
    print(f"fingerprint arms under {root}\n")
    for name, (run_name, _flags) in ARMS.items():
        directory = Path(root) / name / run_name
        mean = _gn_mean(directory)
        if mean is None:
            print(f"  {name:6s} not finished")
            continue
        meta = json.loads((directory / "meta.json").read_text())
        print(
            f"  {name:6s} gn_mean {mean:7.4f}  "
            f"grad_max {meta.get('mode_grad_max', float('nan')):12.1f}  "
            f"{meta.get('seconds', 0) / 60:6.1f} min"
        )
    print("\nbaseline (w = 1.0, the shared centre of both axes):")
    mean = _gn_mean(BASELINE)
    print(f"  w-1    gn_mean {mean:7.4f}" if mean is not None else "  w-1    missing")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--maxiter", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=len(ARMS))
    parser.add_argument(
        "--first-core",
        type=int,
        default=FIRST_CORE,
        help="lowest core to pin to; raise it to step around other work on this shared machine",
    )
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--detach", action="store_true", help=DETACH_HELP)
    args = parser.parse_args(argv)

    root = Path(args.root)
    if args.status:
        return status(root)

    if args.detach:
        root.mkdir(parents=True, exist_ok=True)
        return relaunch_detached(Path(__file__), log=root / "logs" / "experiment.log")

    unknown = [a for a in args.arms if a not in ARMS]
    if unknown:
        parser.error(f"unknown arms: {unknown}; choose from {list(ARMS)}")

    if not BASELINE.is_file() and not (BASELINE / "series.parquet").is_file():
        print(
            f"warning: the w = 1.0 baseline is missing at {BASELINE}.\n"
            "The arms will still run, but the ordering needs that point."
        )

    root.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(args.arms)} arms, {CORES_PER_ARM} cores each from core "
        f"{args.first_core}, into {root}",
        flush=True,
    )
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [
            pool.submit(
                run_arm,
                name,
                index,
                root=root,
                config=args.config,
                maxiter=args.maxiter,
                first_core=args.first_core,
            )
            for index, name in enumerate(args.arms)
        ]
        for future in futures:
            future.result()
    print(f"\nall arms done in {(time.time() - started) / 60:.1f} min\n", flush=True)
    return status(root)


if __name__ == "__main__":
    raise SystemExit(main())
