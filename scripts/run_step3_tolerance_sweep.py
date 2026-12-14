"""Refit the day-tolerance sweep on the real record at the corrected likelihood.

Report 24 named this as follow-up.  Defect 1 -- the off-by-one in
``reference_autocorrelation`` -- is **tolerance-dependent**: at tolerance 0 there
are no lagged pairs and it cannot fire, and the wider the tolerance the more pair
rows read the correlation of the next lag up.  So a sweep *over* tolerance,
fitted through the defect, measures the defect and the tolerance together.

The three arms are R1 at tolerance 2, 5 and 10 and differ in nothing else; the
config's sensitivity table is what names the last two.  One code state for all
three, as ADR-013 rule 3 asks, and ``--measure`` refuses to report if the
``lineage.json`` digests disagree.

**The pre-fix sweep on disk is not a clean control.**  ``outputs/step3/runs/R1``
and its two ``S-day_tolerance-*`` siblings were fitted at
``drift_log_sigma_mean = -2.0``; today's config declares -2.5 (report 18).  So
the before/after carries two changes, and only the *shape* across tolerance --
each arm against its own tolerance-2 point -- is read as the defect's doing.
``--measure`` writes both and normalizes, rather than quoting a level difference
that two changes produced.

The Step 2 benchmark's own ``day_tolerance={0,1,2,3,5}`` cells are a different
object and are **not** re-run: they hold the eleven published baselines and no
NetCal cell, and ``netcal.py`` is the only baseline that reaches
``models.network``, where both defects lived.  Nothing there was fitted through
either one.

Usage::

    python scripts/run_step3_tolerance_sweep.py --run      # ~80 min, 3x8 cores
    python scripts/run_step3_tolerance_sweep.py --measure  # writes the CSV
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
ROOT = OUTPUTS / "step3" / "tolerance"
CSV = DOCS / "results" / "data" / "step3_tolerance_sweep.csv"

#: tolerance -> the config run that sets it.  R1 leaves ``day_tolerance`` unset
#: and takes the graph default of 2, which is why it is the tolerance-2 arm
#: rather than a fourth entry in the sensitivity table.
ARMS: dict[int, str] = {
    2: "R1",
    5: "S-day_tolerance-day_tolerance=5",
    10: "S-day_tolerance-day_tolerance=10",
}

#: The released sweep, fitted before 2026-12-12 and through both defects.
PRE_FIX: dict[int, str] = {
    2: "R1",
    5: "S-day_tolerance-day_tolerance=5",
    10: "S-day_tolerance-day_tolerance=10",
}
PRE_FIX_ROOT = OUTPUTS / "step3" / "runs"

SHARED: tuple[str, ...] = ("--bounded", "--settle", "--ftol", "0")

#: This machine is shared, and neither ``OMP_NUM_THREADS`` nor ``XLA_FLAGS``
#: binds JAX's CPU pool, so the budget has to be imposed from outside.  Three
#: disjoint sets, so the arms run together without competing for a core.
CORES: dict[int, str] = {2: "8-15", 5: "16-23", 10: "24-31"}


def command(tolerance: int) -> list[str]:
    return [
        "taskset",
        "-c",
        CORES[tolerance],
        sys.executable,
        "-u",
        str(SCRIPTS / "run_network_calibration.py"),
        "--runs",
        ARMS[tolerance],
        *SHARED,
        "--out",
        str(ROOT / f"tol-{tolerance}"),
        "--force",
    ]


def run(tolerances: list[int]) -> int:
    """Launch the arms together and wait for all of them.

    Together rather than in sequence because they take disjoint cores and the
    machine has them free; the failure of one still has to be seen, so the exit
    status is the worst of the three rather than the first.
    """
    jobs = []
    for tolerance in tolerances:
        directory = ROOT / f"tol-{tolerance}"
        directory.mkdir(parents=True, exist_ok=True)
        log = directory / "run.log"
        print(f"=== tolerance {tolerance} on cores {CORES[tolerance]} -> {log}", flush=True)
        handle = log.open("w")
        jobs.append(
            (tolerance, subprocess.Popen(command(tolerance), stdout=handle, stderr=handle), handle)
        )

    started = time.time()
    status = 0
    for tolerance, process, handle in jobs:
        code = process.wait()
        handle.close()
        print(f"    tolerance {tolerance} exited {code}", flush=True)
        status = max(status, abs(code))
    print(f"all three in {(time.time() - started) / 60:.1f} min", flush=True)
    return status


def _read(directory: Path, run_name: str) -> dict:
    meta = json.loads((directory / run_name / "meta.json").read_text())
    series = pd.read_parquet(directory / run_name / "series.parquet")
    slots = pd.read_parquet(directory / run_name / "slots.parquet")
    passes = meta.get("passes") or []
    acf = list(meta.get("acf") or [])
    return {
        "tolerance": meta.get("tolerance"),
        "drift_log_sigma_mean": meta.get("drift_log_sigma_mean"),
        # The defect in one column: under the off-by-one the top entry is the
        # 1.0 fill and acf[1] is the lag-2 value, so a correct array has
        # acf[1] > acf[2] and a last entry below 1.0.
        "acf_lag1": acf[1] if len(acf) > 1 else np.nan,
        "acf_top": acf[-1] if acf else np.nan,
        "n_pair_rows": meta.get("n_pair_rows"),
        "n_pair_observations": meta.get("n_pair_observations"),
        "objective": max((p["objective"] for p in passes if p.get("accepted")), default=np.nan),
        "mode_grad_max": meta.get("mode_grad_max"),
        "n_at_bound": meta.get("n_at_bound"),
        "n_clipped_slots": meta.get("n_clipped_slots"),
        "gn_mean": float(series["gn"].mean()),
        "gn_sd_mean": float(series["gn_sd"].mean()),
        "threshold_median_msh": float(slots["threshold_msh"].median()),
        "seconds": meta.get("total_seconds"),
    }


def measure() -> int:
    rows = []
    digests = {}
    for tolerance, run_name in ARMS.items():
        directory = ROOT / f"tol-{tolerance}"
        if not (directory / run_name / "meta.json").is_file():
            raise SystemExit(f"tolerance {tolerance} has no {run_name}/meta.json; run it first")
        lineage = json.loads((directory / run_name / "lineage.json").read_text())
        # ``source_sha256`` lives under ``code_state``, not at the top level.
        # Reading it from the top level returns None for every arm, and a set of
        # Nones has size 1, so the guard below passes without checking anything.
        # That is how it was written until 2026-12-14.
        digests[tolerance] = lineage.get("code_state", {}).get("source_sha256")
        rows.append({"state": "corrected", **_read(directory, run_name)})
    if len(set(digests.values())) != 1:
        raise SystemExit(f"arms ran at different code states: {digests}")

    for run_name in PRE_FIX.values():
        if (PRE_FIX_ROOT / run_name / "meta.json").is_file():
            rows.append({"state": "pre-fix", **_read(PRE_FIX_ROOT, run_name)})

    frame = pd.DataFrame(rows)
    # The shape, which is the only thing the two states can be compared on: each
    # arm against its own state's tolerance-2 point.  The levels differ for a
    # second reason (drift_log_sigma_mean moved -2.0 -> -2.5), so a raw
    # before/after on gn_mean would price two changes as one.
    for column in ("gn_mean", "threshold_median_msh", "n_pair_rows"):
        anchor = {
            state: float(group.loc[group["tolerance"] == 2, column].iloc[0])
            for state, group in frame.groupby("state")
            if (group["tolerance"] == 2).any()
        }
        frame[f"{column}_rel_tol2"] = [
            row[column] / anchor[row["state"]] if row["state"] in anchor else np.nan
            for _, row in frame.iterrows()
        ]
    frame = frame.sort_values(["state", "tolerance"], ascending=[False, True])
    CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CSV, index=False)
    print(frame.to_string(index=False))
    print(f"\nwrote {CSV}  (source_sha256 {next(iter(digests.values()))})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="fit the three arms")
    parser.add_argument("--measure", action="store_true", help="write the sweep table")
    parser.add_argument(
        "--tolerances", nargs="*", type=int, default=None, help="a subset, for a restart"
    )
    args = parser.parse_args(argv)
    if not (args.run or args.measure):
        parser.error("choose --run, --measure, or both")
    if args.run and run(args.tolerances or list(ARMS)) != 0:
        return 1
    return measure() if args.measure else 0


if __name__ == "__main__":
    raise SystemExit(main())
