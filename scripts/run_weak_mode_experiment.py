"""Why a released series' ensemble is wider than the series, and what fixes it.

Step 3's R1 came back with a 2-sigma band after 1930 that is wider than the
series itself (f36), and §8 traces that to the Godambe sandwich rather than to
the Sun.  This script is the measurement behind that paragraph: the *same* fit,
repeated under each treatment of the curvature directions the likelihood does
not constrain, with nothing else changed.

The arms, and what each one isolates::

    keep-200        the committed configuration, on the CPU -- is it the GPU?
    keep-1000       five times the bootstrap -- is it resample noise?
    prior-200       weak modes projected out, restored from the prior
    dominated-200   the same, over every direction whose likelihood curvature
                    is negative rather than only those below 1e-8

A sixth measurement appears in the results note and not here: restoring the
prior *into* the bread rather than projecting out.  It was the first reading of
the SDSS recipe, it is strictly worse, and the code that produced it is gone --
so the note quotes it as history and this script cannot reproduce it.

Each arm is one R1 fit, about 12 minutes on the CPU.  Run them in parallel::

    python scripts/run_weak_mode_experiment.py --arms --jobs 5

Then, or against arms already on disk::

    python scripts/run_weak_mode_experiment.py --report

``--report`` writes ``docs/results/data/step3_weak_mode_arms.csv`` and f48, and
is what the results note cites.  Arms live under ``outputs/step3/weak_mode/``,
which is git-ignored; only the summary and the figure are committed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.graph.overlap import decimal_year  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS, SCRIPTS  # noqa: E402
from gn_next_gen.viz import network as viz  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

ROOT = OUTPUTS / "step3" / "weak_mode"
FIGURES = DOCS / "results" / "figures" / "step-3"
SUMMARY = DOCS / "results" / "data" / "step3_weak_mode_arms.csv"

#: Arm name -> the flags that distinguish it.  Order is the reading order of the
#: results note and of f48's legend: the committed configuration first, then one
#: hypothesis per arm.
#: How many of the most negative directions the probing arms walk.  40 of 271 is
#: enough to settle whether they are saddles without doubling the arm's cost.
PROBE = ["--probe-negative", "40"]

ARMS: dict[str, list[str]] = {
    "keep-200": ["--weak-mode-policy", "keep", "--n-bootstrap", "200"],
    "keep-1000": ["--weak-mode-policy", "keep", "--n-bootstrap", "1000"],
    "prior-200": ["--weak-mode-policy", "prior", "--n-bootstrap", "200"],
    "dominated-200": ["--weak-mode-policy", "dominated", "--n-bootstrap", "200"],
    # The second round, which asks a different question.  The four arms above all
    # treat the non-positive curvature as a fact about the likelihood and differ
    # in how they cope with it.  These three ask whether it is a fact at all: the
    # curvature is taken of the *penalized* objective, and a principal submatrix
    # of a positive-definite matrix is positive definite, so a minimum cannot have
    # 271 non-positive directions.  Either theta is not a minimum of the function
    # being differentiated, or the Hessian is not what it claims.
    "probe-200": ["--weak-mode-policy", "keep", "--n-bootstrap", "200", *PROBE],
    # Hypothesis 1: L-BFGS-B stopped early.  ``ftol`` is relative and the objective
    # is of order 1e7, so 1e-7 stops it while an iteration is still buying a nat.
    "tight-200": ["--weak-mode-policy", "keep", "--n-bootstrap", "200", "--ftol", "0", *PROBE],
    # Hypothesis 2: the mode and the Hessian belong to different objectives.  The
    # outer loop's last action is ``_refresh_activity``, not a fit.
    "settled-200": ["--weak-mode-policy", "keep", "--n-bootstrap", "200", "--settle", *PROBE],
    # The third round, which is no longer a hypothesis.  The arms above found the
    # cause: two of R1's four outer passes return ``objective = nan`` under
    # scipy's ABNORMAL termination, because three parameters are exponentiated and
    # an unbounded line search can step past exp's overflow.  These measure the
    # repair -- box constraints, then box constraints with everything else the
    # arms learned.
    "bounded-200": ["--weak-mode-policy", "keep", "--n-bootstrap", "200", "--bounded", *PROBE],
    # And the one that asks whether L-BFGS-B simply needs longer: the repaired
    # arm's first two passes used all 600 iterations.
    "patient-200": [
        "--weak-mode-policy",
        "keep",
        "--n-bootstrap",
        "200",
        "--bounded",
        "--settle",
        "--ftol",
        "0",
        "--maxiter",
        "3000",
        *PROBE,
    ],
    "repaired-200": [
        "--weak-mode-policy",
        "keep",
        "--n-bootstrap",
        "200",
        "--bounded",
        "--settle",
        "--ftol",
        "0",
        *PROBE,
    ],
}


def _increment_scatter(directory: Path) -> float:
    """Scatter of the fitted trajectory's year-to-year increments.

    Worth a column because it inverted an assumption: the *better*-converged arms
    have much rougher trajectories (sd 0.033 -> 0.129 from ``keep-200`` to
    ``repaired-200``), since an unconverged fit barely moves the drift innovations
    off their zero start.  Anything read off the trajectory -- the break detector
    above all -- is therefore downstream of the mode repair, and a detection rate
    measured on a broken fit says nothing about the detector.
    """
    path = directory / "slots.parquet"
    if not path.is_file():
        return float("nan")
    slots = pd.read_parquet(path).sort_values(["station", "year"])
    return float(slots.groupby("station")["log_r"].diff().dropna().std())


def _converged(meta: dict) -> object:
    """Scipy's own verdict on the last pass, or None for a run that predates it.

    ``passes`` has always been built; it was dropped before ``meta.json`` was
    written, so the four arms of the first round cannot answer this and report
    ``None`` rather than a guess.
    """
    passes = meta.get("passes")
    if not passes:
        return None
    return bool(passes[-1].get("success"))


#: The arms the ensemble panel draws: what was committed, and the repair.  Every
#: arm is still in the table and in the two diagnostic panels; this is only about
#: how many lines one axis can carry.
HIGHLIGHT: tuple[str, ...] = ("keep-200", "prior-200", "bounded-200", "repaired-200", "patient-200")


def arm_directory(name: str, *, root: Path = ROOT) -> Path:
    return Path(root) / name / "R1"


def run_arm(name: str, *, root: Path, config: str) -> str:
    """One R1 fit, into this arm's own directory."""
    environment = dict(os.environ)
    environment.setdefault("JAX_PLATFORMS", "cpu")
    environment.setdefault("OMP_NUM_THREADS", "8")
    command = [
        sys.executable,
        "-u",
        str(SCRIPTS / "run_network_calibration.py"),
        "--config",
        config,
        "--runs",
        "R1",
        "--jobs",
        "1",
        "--force",
        "--out",
        str(Path(root) / name),
        *ARMS[name],
    ]
    log = Path(root) / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        subprocess.run(command, check=True, env=environment, stdout=handle, stderr=handle)
    return name


def summarise(root: Path = ROOT) -> pd.DataFrame:
    """One row per arm on disk: the numbers the note quotes."""
    rows = []
    for name in ARMS:
        directory = arm_directory(name, root=root)
        if not (directory / "meta.json").is_file():
            print(f"  {name}: no fit on disk, skipped", flush=True)
            continue
        meta = json.loads((directory / "meta.json").read_text())
        series = pd.read_parquet(directory / "series.parquet")
        observers = pd.read_parquet(directory / "observers.parquet")
        year = np.floor(decimal_year(series["date_ord"].to_numpy(dtype=float)))
        modern = series[year >= 1950]
        historical = series[(year >= 1750) & (year < 1900)]
        rows.append(
            {
                "arm": name,
                "weak_mode_policy": meta.get("correction_weak_mode_policy"),
                "n_bootstrap": meta.get("n_bootstrap"),
                "gn_mean": float(series["gn"].mean()),
                "median_inflation": meta.get("median_inflation"),
                "max_inflation": meta.get("correction_max_inflation"),
                "n_weak_modes": meta.get("n_weak_modes"),
                "n_negative_curvature": meta.get("correction_n_negative_curvature"),
                "n_prior_dominated": meta.get("correction_n_prior_dominated"),
                "n_restored_from_prior": meta.get("correction_n_weak_restored_from_prior"),
                # Is theta a mode of the function whose curvature is inverted?
                "grad_max": meta.get("mode_grad_max"),
                "grad_max_at_fit": meta.get("mode_grad_max_at_fit"),
                "n_negative_probed": meta.get("correction_n_negative_probed"),
                "n_negative_improving": meta.get("correction_n_negative_improving"),
                "max_objective_gain": meta.get("correction_max_objective_gain"),
                "converged": _converged(meta),
                "n_passes_rejected": meta.get("n_passes_rejected"),
                "bounded": meta.get("bounded"),
                "n_at_bound": meta.get("n_at_bound"),
                # The convergence measure in the units of the answer: how many of
                # its own standard deviations the mode would move under one more
                # Newton step.  ``grad_max`` cannot be read without it.
                "newton_step_sd_max": meta.get("correction_newton_step_sd_max"),
                "newton_step_sd_median": meta.get("correction_newton_step_sd_median"),
                "n_break_detections": meta.get("n_break_detections"),
                "break_opportunities": meta.get("break_opportunities"),
                "increment_sd": _increment_scatter(directory),
                "rel_sd_1950_on": float(modern["gn_sd"].mean() / modern["gn"].mean()),
                "rel_sd_1750_1900": float(historical["gn_sd"].mean() / historical["gn"].mean()),
                "observers_sd_above_1": int((observers["factor_sd"] > 1).sum()),
                "max_observer_sd": float(observers["factor_sd"].max()),
                "seconds": meta.get("seconds"),
            }
        )
    return pd.DataFrame(rows)


def report(root: Path = ROOT) -> int:
    table = summarise(root)
    if table.empty:
        print("no arms on disk; run with --arms first", flush=True)
        return 1
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SUMMARY, index=False)
    print(f"wrote {SUMMARY} ({len(table)} arms)", flush=True)

    series, observers = {}, {}
    for name in table["arm"]:
        directory = arm_directory(name, root=root)
        series[name] = pd.read_parquet(directory / "series.parquet")
        observers[name] = pd.read_parquet(directory / "observers.parquet")
    FIGURES.mkdir(parents=True, exist_ok=True)
    # The right panel draws only the arms worth putting side by side: the
    # committed configuration and the repair.  Ten lines is not a figure.
    highlight = tuple(name for name in HIGHLIGHT if name in series)
    save_both_modes(
        lambda mode: viz.weak_mode_figure(
            series, observers, mode, arms=table, highlight=highlight
        ),
        FIGURES,
        "f48_weak_modes",
    )
    print(f"wrote {FIGURES}/f48_weak_modes_{{light,dark}}.png", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step3_network.yaml")
    parser.add_argument("--out", default=str(ROOT))
    parser.add_argument("--arms", action="store_true", help="fit the arms (about 12 min each)")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--report", action="store_true", help="write the CSV and f48")
    parser.add_argument("--only", nargs="*", default=None, help="a subset of arm names")
    args = parser.parse_args(argv)

    if not args.arms and not args.report:
        parser.error("nothing to do: pass --arms, --report, or both")

    root = Path(args.out)
    if args.arms:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        wanted = [name for name in ARMS if args.only is None or name in set(args.only)]
        print(f"{len(wanted)} arm(s): {', '.join(wanted)}", flush=True)
        failures = []
        with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = {
                pool.submit(run_arm, name, root=root, config=args.config): name for name in wanted
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    future.result()
                    print(f"  {name} ok", flush=True)
                except Exception as error:  # noqa: BLE001 -- report and carry on
                    failures.append(f"{name}: {error}")
                    print(f"  {name} FAILED: {error}", flush=True)
        if failures:
            print("\nFAILURES:\n  " + "\n  ".join(failures), flush=True)
            return 1

    return report(root) if args.report else 0


if __name__ == "__main__":
    raise SystemExit(main())
