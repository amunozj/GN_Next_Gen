"""Batch A of step-3-24: the real record under the 2x2 of the two corrections.

The two defects report 01 found touch **disjoint** terms of the objective --
``pair_rho`` reaches Kernel A only, ``slot_count_pmf`` reaches Kernel B and the
occupancy term only -- but they share one objective, one theta and one outer
fixed point.  So whether they interact is a number to measure, not a property to
assume, and this crosses them:

===========  ========  ============
arm          lag fix   binning fix
===========  ========  ============
A0-neither   --        --
A1-lag       yes       --
A2-binning   --        yes
A3-both      yes       yes
===========  ========  ============

The interaction on any reported quantity is ``A3 - (A1 + A2 - A0)``.

**One code state for all four** (ADR-013 rule 3): both fixes are the default and
each arm reaches the old behaviour through a flag, never through a checkout.
``--measure`` checks that the four ``lineage.json`` digests agree and refuses to
report if they do not.

The corrected ensemble runs on **A0 and A3 only** -- it is what the before/after
sd needs, and the other two arms exist to split the mode, which the sandwich does
not touch.  Budget: about 25 min each for A0 and A3, 4 min each for A1 and A2.

**Read ``gn_mean`` across the four arms, never against the released series.**
A0 reproduces the pre-2026-12-12 *likelihood*, not the released *fit*: it runs
today's code at today's defaults, and lands near 8.1.  The released R1's 3.818
is the unrepaired fit from before the bounds repair, which by itself took the
level to 6.888 and the ridge removal to 7.920 (report 07 §2).  Today's L-BFGS-B
control arms at these defaults sit at 7.98-8.30 in
``docs/results/data/step3_trust_region_objective.csv``, which is where A0 is.
The distance from 3.818 is accumulated repair, not an effect of this batch.

Usage::

    python scripts/run_step3_correction_arms.py --run          # ~1 hour, 8 cores
    python scripts/run_step3_correction_arms.py --measure      # writes the CSV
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

from gn_next_gen.paths import DOCS, OUTPUTS, SCRIPTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "corrections"
CSV = DOCS / "results" / "data" / "step3_corr_arms.csv"

#: arm -> (legacy flags it needs, whether it gets the corrected ensemble)
ARMS: dict[str, tuple[tuple[str, ...], bool]] = {
    "A0-neither": (("--legacy-acf-index", "--legacy-activity-weighting"), True),
    "A1-lag": (("--legacy-activity-weighting",), False),
    "A2-binning": (("--legacy-acf-index",), False),
    "A3-both": ((), True),
}

#: Identical for every arm, so the only difference between them is the two flags.
SHARED: tuple[str, ...] = ("--runs", "R1", "--bounded", "--settle", "--ftol", "0")

#: This machine is shared, and neither ``OMP_NUM_THREADS`` nor ``XLA_FLAGS``
#: binds JAX's CPU pool, so the budget has to be imposed from outside.
CORES = "0-7"


#: The commit at which the ``legacy_*`` flags this script drives still exist.
#: They were removed once report 24 shipped, because a bug-compatibility switch
#: that outlives its report becomes a trap: every later reader has to work out
#: whether a run took the corrected path.  The arms are therefore **not**
#: re-runnable at HEAD, and this script says so rather than failing on a
#: ``TypeError`` three frames down.
LEGACY_COMMIT = "58b2f43"

REFUSAL = (
    "the legacy_* flags were removed after report 24 shipped, so these arms "
    f"cannot be refitted at HEAD.  To reproduce them: git checkout {LEGACY_COMMIT}.  "
    "The fitted outputs and their CSVs are committed; see "
    "docs/results/step-3-24-the-two-corrections.md."
)


def command(arm: str, cores: str = CORES) -> list[str]:
    flags, ensemble = ARMS[arm]
    return [
        "taskset",
        "-c",
        cores,
        sys.executable,
        "-u",
        str(SCRIPTS / "run_network_calibration.py"),
        *SHARED,
        *flags,
        *(() if ensemble else ("--no-correct",)),
        "--out",
        str(ROOT / arm),
        "--force",
    ]


def run(arms: list[str], cores: str = CORES) -> int:
    for arm in arms:
        directory = ROOT / arm
        directory.mkdir(parents=True, exist_ok=True)
        log = directory / "run.log"
        started = time.time()
        print(f"=== {arm} -> {log}", flush=True)
        with log.open("w") as handle:
            subprocess.run(command(arm, cores), check=True, stdout=handle, stderr=handle)
        print(f"    done in {(time.time() - started) / 60:.1f} min", flush=True)
    return 0


def measure() -> int:
    """The per-arm table, plus the interaction row.

    The share of pair rows at each rho and the share of slots on the top prior
    row are **not** here: ``make_step3_method_figures.py --measure`` already
    writes both, against whatever code state it runs at, and duplicating them
    would give report 24 two sources for one number.
    """
    rows = []
    digests = {}
    for arm in ARMS:
        meta_path = ROOT / arm / "R1" / "meta.json"
        if not meta_path.is_file():
            raise SystemExit(f"{arm} has no R1/meta.json; run it first")
        meta = json.loads(meta_path.read_text())
        lineage = json.loads((ROOT / arm / "R1" / "lineage.json").read_text())
        # ``source_sha256`` lives under ``code_state``, not at the top level.
        # Reading it from the top level returns None for every arm, and a set of
        # Nones has size 1, so the guard below passes without checking anything.
        # That is how it was written until 2026-12-14.
        digests[arm] = lineage.get("code_state", {}).get("source_sha256")
        series = pd.read_parquet(ROOT / arm / "R1" / "series.parquet")
        slots = pd.read_parquet(ROOT / arm / "R1" / "slots.parquet")
        passes = meta.get("passes") or []
        rows.append(
            {
                "arm": arm,
                "legacy_acf_index": "--legacy-acf-index" in ARMS[arm][0],
                "legacy_activity_weighting": "--legacy-activity-weighting" in ARMS[arm][0],
                "objective": max(
                    (p["objective"] for p in passes if p.get("accepted")), default=np.nan
                ),
                "mode_grad_max": meta.get("mode_grad_max"),
                "n_passes_rejected": meta.get("n_passes_rejected"),
                "n_at_bound": meta.get("n_at_bound"),
                "n_clipped_slots": meta.get("n_clipped_slots"),
                "gn_mean": float(series["gn"].mean()),
                "gn_sd_mean": float(series["gn_sd"].mean()),
                "gn_sd_factor_mean": float(series["gn_sd_factor"].mean()),
                "gn_sd_spread_mean": float(series["gn_sd_spread"].mean()),
                "threshold_median_msh": float(slots["threshold_msh"].median()),
                "threshold_max_msh": float(slots["threshold_msh"].max()),
                "seconds": meta.get("total_seconds"),
            }
        )
    if len(set(digests.values())) != 1:
        raise SystemExit(f"arms ran at different code states: {digests}")

    frame = pd.DataFrame(rows).set_index("arm")
    numeric = frame.select_dtypes("number")
    interaction = numeric.loc["A3-both"] - (
        numeric.loc["A1-lag"] + numeric.loc["A2-binning"] - numeric.loc["A0-neither"]
    )
    frame = frame.reset_index()
    extra = {"arm": "interaction", **interaction.to_dict()}
    frame = pd.concat([frame, pd.DataFrame([extra])], ignore_index=True)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CSV, index=False)
    print(frame.to_string(index=False))
    print(f"\nwrote {CSV}  (source_sha256 {next(iter(digests.values()))})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="fit the four arms")
    parser.add_argument("--measure", action="store_true", help="write the arm table")
    parser.add_argument("--arms", nargs="*", default=None, help="a subset, for a restart")
    parser.add_argument("--cores", default=CORES, help="the taskset budget, e.g. 8-15")
    args = parser.parse_args(argv)
    if not (args.run or args.measure):
        parser.error("choose --run, --measure, or both")
    if args.run:
        # ``--measure`` still works: it reads the committed run outputs and needs
        # no flag.  Only refitting does.
        parser.error(REFUSAL)
    return measure() if args.measure else 0


if __name__ == "__main__":
    raise SystemExit(main())
