"""How many drift degrees of freedom does the record actually constrain?

Step 3 failed verification, and every failure is downstream of a fit that never
converged.  The weak-mode note established the cause -- 5,985 ``zeta`` drift
innovations over 417 years leave the penalized objective nearly flat in a very
large subspace -- and left three ways out: a tighter prior, a coarser basis, or
frozen drift.  Choosing between them by judgement would make the knot spacing a
thing to defend in the methods paper.  This script measures it instead.

``d_eff = tr(H_data (H_data + H_prior)^-1)`` over the drift block, with the prior
supplied in closed form because the innovations are standardized.  There is no
threshold in it, it returns exactly zero when the data says nothing, and it is
invariant under every reparameterization that preserves the prior -- which is the
class the decision is choosing among.  See
``docs/plans/step-3-drift-identifiability.md``.

**The number is published only if both gates pass**, and the gates were fixed
before any arm ran:

* *stability* -- ``d_eff`` within 20% across the three theta points, and
  ``d_eff_raw`` close to ``d_eff`` with few non-positive directions;
* *calibration* -- the benchmark arms behave (a separate script builds those).

Either failing selects "freeze drift", which is a legitimate outcome rather than
a reason to retune anything.

Usage::

    python scripts/run_drift_spectrum_experiment.py --detach     # ~1.5 h, survives logout
    python scripts/run_drift_spectrum_experiment.py --status
    python scripts/run_drift_spectrum_experiment.py --report

Arms live under git-ignored ``outputs/step3/drift_spectrum/``; only the two
summary CSVs and f52 are committed.  Every stage checkpoints, so a crash costs
minutes: the mode fit saves theta every 50 iterations and the Hessian writes rows
into a memmap, advancing its finished-row count only after the flush returns.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS, SCRIPTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "drift_spectrum"
LOGS = ROOT / "logs"
FIGURES = DOCS / "results" / "figures" / "step-3"
SUMMARY = DOCS / "results" / "data" / "step3_drift_spectrum.csv"
BY_DECADE = DOCS / "results" / "data" / "step3_drift_resolution_by_decade.csv"

#: The repair the weak-mode experiment arrived at: box constraints, a settling
#: pass on the final objective, and ``ftol`` off so ``gtol`` is the only stopping
#: rule.  Every arm here starts from it, because a spectrum at a vector that is
#: not a mode is not an information matrix.
REPAIRED = ["--bounded", "--settle", "--ftol", "0"]

#: Common to every arm: measure the spectrum, skip the sandwich (this run does not
#: need an interval, and the sandwich is the expensive half of a fit).
SPECTRUM = ["--drift-spectrum", "--no-correct"]

#: Arm name -> (run name in the config, extra flags).  The run name matters: the
#: two ``mu`` arms are the drift-prior sensitivities the config already defines,
#: so they need no new configuration to exist.
ARMS: dict[str, tuple[str, list[str]]] = {
    # Is d_eff readable at the stalled point the repair leaves?
    "repaired": ("R1", [*REPAIRED, *SPECTRUM]),
    # The headline: the drift block fitted to its own mode first, so the curvature
    # is taken somewhere stationary for the function being differentiated.
    "repaired-settled": ("R1", [*REPAIRED, *SPECTRUM, "--drift-settle"]),
    # Is d_eff a property of the data or of wherever the optimizer stopped?  At
    # the prior mean every zeta is zero and no fitting has happened at all.
    "prior-mean": ("R1", [*SPECTRUM, "--maxiter", "1"]),
    # d_eff scales with sigma^2 and sigma is fitted, so the prior's location is
    # not a detail: A20's own range spans a factor of 22,000 in sigma^2.  If these
    # disagree with the headline the deliverable is a curve, not an integer.
    "mu-5": ("S-drift_prior-drift_log_sigma_mean=-5.0", [*REPAIRED, *SPECTRUM, "--drift-settle"]),
    "mu-0": ("S-drift_prior-drift_log_sigma_mean=0.0", [*REPAIRED, *SPECTRUM, "--drift-settle"]),
    # The activity smoothness penalty reads obs_counts, so the spectrum counts it
    # as data.  This arm prices how much of d_eff is the penalty's doing.
    "lambda-0": (
        "R1",
        [*REPAIRED, *SPECTRUM, "--drift-settle", "--lambda-penalty", "0"],
    ),
    # And the marginal reading, which does not hold the levels fixed.  Drift and
    # level are confounded -- a career-long drift is very nearly a level shift --
    # so the conditional number overstates and this one says by how much.
    "marginal": ("R1", [*REPAIRED, *SPECTRUM, "--drift-settle", "--drift-marginal"]),
}

#: The arm the decision rule reads, and the two it is compared against for the
#: stability gate.
HEADLINE = "repaired-settled"
STABILITY_ARMS: tuple[str, ...] = ("repaired", "repaired-settled", "prior-mean")
PRIOR_ARMS: tuple[str, ...] = ("mu-5", "repaired-settled", "mu-0")

#: The gate, fixed before any arm ran.
STABILITY_TOLERANCE = 0.20


def arm_directory(name: str, *, root: Path = ROOT) -> Path:
    return Path(root) / name / ARMS[name][0]


def checkpoint_directory(name: str, *, root: Path = ROOT) -> Path:
    return Path(root) / name / "checkpoint"


def arm_done(name: str, *, root: Path = ROOT) -> bool:
    """An arm counts as finished only if its metadata carries a spectrum.

    Existence is not enough and the distinction has bitten this project before:
    ``run_baselines`` checks a cell's *columns* rather than its presence for the
    same reason.  A run that completed before ``--drift-spectrum`` existed has a
    perfectly good ``meta.json`` and no answer in it.
    """
    path = arm_directory(name, root=root) / "meta.json"
    if not path.is_file():
        return False
    try:
        meta = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return isinstance(meta.get("drift_spectrum"), dict)


def run_arm(name: str, *, root: Path, config: str, maxiter: int | None) -> str:
    """One fit plus one spectrum, into this arm's own directory."""
    run_name, flags = ARMS[name]
    environment = dict(os.environ)
    environment.setdefault("JAX_PLATFORMS", "cpu")
    environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    environment.setdefault("OMP_NUM_THREADS", "8")
    command = [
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
        str(checkpoint_directory(name, root=root)),
        *flags,
    ]
    if maxiter is not None and "--maxiter" not in flags:
        command += ["--maxiter", str(maxiter)]
    log = Path(root) / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log.open("w") as handle:
        subprocess.run(command, check=True, env=environment, stdout=handle, stderr=handle)
    print(f"  {name}: done in {(time.time() - started) / 60:.1f} min", flush=True)
    return name


def status(root: Path = ROOT) -> int:
    """Where each arm has got to, as a number rather than a log tail."""
    print(f"drift-spectrum arms under {root}")
    for name in ARMS:
        directory = arm_directory(name, root=root)
        checkpoint = checkpoint_directory(name, root=root)
        if arm_done(name, root=root):
            meta = json.loads((directory / "meta.json").read_text())
            spectrum = meta["drift_spectrum"]
            print(
                f"  {name:18s} done    d_eff={spectrum['d_eff']:9.2f}"
                f"  of {spectrum['n_block']:5d}  grad_max={spectrum['gradient_max']:.3g}"
            )
            continue
        state = checkpoint / "hessian.dat.json"
        if state.is_file():
            payload = json.loads(state.read_text())
            share = payload["rows_done"] / max(payload["n"], 1)
            print(f"  {name:18s} hessian {payload['rows_done']}/{payload['n']} ({share:.0%})")
        elif (checkpoint / "theta_drift_settled.npy").is_file():
            print(f"  {name:18s} settling the drift block")
        elif (Path(root) / "logs" / f"{name}.log").is_file():
            print(f"  {name:18s} fitting")
        else:
            print(f"  {name:18s} not started")
    return 0


def summarise(root: Path = ROOT) -> pd.DataFrame:
    """One row per arm: everything the decision rule and its gates need."""
    rows = []
    for name in ARMS:
        if not arm_done(name, root=root):
            print(f"  {name}: no spectrum on disk, skipped", flush=True)
            continue
        directory = arm_directory(name, root=root)
        meta = json.loads((directory / "meta.json").read_text())
        spectrum = meta["drift_spectrum"]
        passes = meta.get("passes") or []
        settle = next((p for p in passes if p.get("pass") == "drift_settle"), {})
        rows.append(
            {
                "arm": name,
                "run": ARMS[name][0],
                "drift_log_sigma_mean": meta.get("drift_log_sigma_mean"),
                "lambda_penalty": meta.get("lambda_penalty"),
                "n_block": spectrum.get("n_block"),
                "n_slots": meta.get("n_slots"),
                "n_clipped_slots": meta.get("n_clipped_slots"),
                "d_eff": spectrum.get("d_eff"),
                "d_eff_raw": spectrum.get("d_eff_raw"),
                "n_nonpositive": spectrum.get("n_nonpositive"),
                "n_prior_dominated": spectrum.get("n_prior_dominated"),
                "eigen_min": spectrum.get("eigen_min"),
                "eigen_max": spectrum.get("eigen_max"),
                "marginalized": spectrum.get("marginalized"),
                # Is the vector the curvature was taken at a mode at all?  This is
                # the number that decides whether d_eff means anything.
                "gradient_max": spectrum.get("gradient_max"),
                "settle_grad_before": settle.get("grad_max_before"),
                "settle_grad_after": settle.get("grad_max_after"),
                "mode_grad_max": meta.get("mode_grad_max"),
                "n_passes_rejected": meta.get("n_passes_rejected"),
                "device": os.environ.get("JAX_PLATFORMS", "cpu"),
                "seconds": meta.get("seconds"),
            }
        )
        shares = directory / "drift_shares.parquet"
        if shares.is_file():
            rows[-1]["d_eff_sigma"] = float(
                pd.read_parquet(shares).query("kind == 'sigma'")["shrinkage"].sum()
            )
            rows[-1]["d_eff_zeta"] = float(
                pd.read_parquet(shares).query("kind == 'zeta'")["shrinkage"].sum()
            )
    return pd.DataFrame(rows)


def by_decade(root: Path = ROOT) -> pd.DataFrame:
    """``d_eff`` resolved in time -- the file the knot spacing is read from.

    A global integer selects a branch of the decision rule; it does not set a
    spacing.  "One degree of freedom per career before 1850 and six after 1950"
    does, and that is a groupby over the per-slot shares.
    """
    frames = []
    for name in ARMS:
        path = arm_directory(name, root=root) / "drift_shares.parquet"
        if not path.is_file():
            continue
        shares = pd.read_parquet(path)
        zeta = shares[shares["kind"] == "zeta"].copy()
        if zeta.empty:
            continue
        zeta["decade"] = (zeta["year"] // 10) * 10
        grouped = zeta.groupby("decade").agg(
            n_slots=("shrinkage", "size"),
            n_careers=("station", "nunique"),
            d_eff_share=("shrinkage", "sum"),
        )
        grouped["d_eff_per_career"] = grouped["d_eff_share"] / grouped["n_careers"]
        grouped.insert(0, "arm", name)
        frames.append(grouped.reset_index())
    if not frames:
        return pd.DataFrame(
            columns=["arm", "decade", "n_slots", "n_careers", "d_eff_share", "d_eff_per_career"]
        )
    return pd.concat(frames, ignore_index=True)


def gates(table: pd.DataFrame) -> dict:
    """The stability gate, all three conditions, as the plan wrote it down.

    The plan asked for agreement across the three theta points **and**
    ``d_eff_raw`` close to ``d_eff`` with ``n_nonpositive`` small.  A first
    version of this function scored only the first, which would have reported a
    pass on a measurement that fails the other two.

    Two of the conditions need no threshold at all, which is why they are the
    ones that decide:

    * **A mode cannot have a non-positive curvature direction.**  The curvature
      is of the *penalized* objective and a principal submatrix of a
      positive-definite matrix is positive definite, so ``n_nonpositive > 0`` is
      a proof that the vector is not a minimum -- not a judgement about how far
      from one it is.  This is the weak-mode experiment's own argument, reused.
    * **Three theta points have to be three points.**  If the drift settle does
      not move the vector, ``repaired`` and ``repaired-settled`` are the same
      measurement twice and the agreement between them means nothing.  Scoring
      their spread without checking that would pass the gate by accident.

    Only the 20% spread is a chosen number, and it was chosen before any arm ran.
    """
    present = table.set_index("arm")["d_eff"].to_dict()
    stability = [present[a] for a in STABILITY_ARMS if a in present]
    verdict: dict[str, object] = {
        "arms_present": sorted(present),
        "headline": present.get(HEADLINE),
    }

    spread_ok = None
    if len(stability) == len(STABILITY_ARMS) and max(stability) > 0:
        spread = (max(stability) - min(stability)) / max(stability)
        verdict["stability_spread"] = float(spread)
        spread_ok = bool(spread <= STABILITY_TOLERANCE)
    verdict["spread_within_tolerance"] = spread_ok

    # Are the three theta points actually distinct?  Relative, because d_eff is
    # of order thousands and a settle that moves nothing still perturbs it in the
    # tenth significant figure.
    distinct = None
    if len(stability) == len(STABILITY_ARMS):
        gaps = [
            abs(a - b) / max(abs(a), abs(b), 1.0)
            for i, a in enumerate(stability)
            for b in stability[i + 1 :]
        ]
        distinct = bool(min(gaps) > 1e-6)
        verdict["smallest_relative_gap"] = float(min(gaps))
    verdict["theta_points_distinct"] = distinct

    is_mode = None
    headline_row = table[table["arm"] == HEADLINE]
    if len(headline_row):
        row = headline_row.iloc[0]
        denominator = abs(row["d_eff"]) if row["d_eff"] else 1.0
        verdict["clamp_gap"] = float(abs(row["d_eff_raw"] - row["d_eff"]) / denominator)
        verdict["n_nonpositive"] = int(row["n_nonpositive"])
        verdict["gradient_max"] = float(row["gradient_max"])
        is_mode = bool(row["n_nonpositive"] == 0)
    verdict["headline_is_a_mode"] = is_mode

    conditions = [spread_ok, distinct, is_mode]
    verdict["stability_passes"] = (
        None if any(c is None for c in conditions) else bool(all(conditions))
    )

    prior = [present[a] for a in PRIOR_ARMS if a in present]
    if len(prior) == len(PRIOR_ARMS) and max(prior) > 0:
        verdict["prior_spread"] = float((max(prior) - min(prior)) / max(prior))
    return verdict


def report(root: Path = ROOT) -> int:
    table = summarise(root=root)
    if table.empty:
        print("no arm has a spectrum on disk yet", flush=True)
        return 1
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SUMMARY, index=False)
    decades = by_decade(root=root)
    decades.to_csv(BY_DECADE, index=False)
    print(table.to_string(index=False), flush=True)
    print("\ngates:", json.dumps(gates(table), indent=2), flush=True)

    from gn_next_gen.viz import network as viz
    from gn_next_gen.viz.style import save_both_modes

    spectra = {}
    for name in ARMS:
        path = arm_directory(name, root=root) / "spectrum.parquet"
        if path.is_file():
            spectra[name] = pd.read_parquet(path)
    if spectra:
        save_both_modes(
            lambda mode: viz.drift_spectrum_figure(spectra, decades, table, mode),
            FIGURES,
            "f52_drift_spectrum",
        )
        print(f"wrote {FIGURES / 'f52_drift_spectrum_light.png'}", flush=True)
    print(f"wrote {SUMMARY}\nwrote {BY_DECADE}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step3_network.yaml")
    parser.add_argument("--arms", nargs="*", default=None, help="default: all of them")
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--out", default=str(ROOT))
    parser.add_argument("--maxiter", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-run arms already on disk")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--detach",
        action="store_true",
        help="run in its own session with setsid, so it survives this shell, the "
        "terminal and the agent that launched it going away. nohup alone does "
        "not: it blocks SIGHUP but leaves the job in the launching session's "
        "process group, which is how an earlier Step 3 grid died eight minutes in.",
    )
    args = parser.parse_args(argv)
    root = Path(args.out)

    if args.status:
        return status(root=root)
    if args.report:
        return report(root=root)

    root.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    if args.detach:
        launcher = ["setsid"] if _has_setsid() else []
        if not launcher:
            print("note: setsid not found; the run may not survive this shell closing")
        log = LOGS / "experiment.log"
        if log.is_file() and log.stat().st_size:
            # Keep the old log.  A run that dies without a message is the one time
            # the previous log is the only evidence there is.
            log.rename(LOGS / f"experiment-{time.strftime('%Y%m%d-%H%M%S')}.log")
        forwarded = [a for a in sys.argv[1:] if a != "--detach"]
        command = [*launcher, "nohup", sys.executable, "-u", str(Path(__file__).resolve())]
        command += forwarded
        with open(log, "w") as handle:
            process = subprocess.Popen(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        print(f"launched: pid {process.pid}, log {log}")
        print(f"watch with: python {Path(__file__).name} --status")
        return 0

    names = list(args.arms) if args.arms else list(ARMS)
    unknown = sorted(set(names) - set(ARMS))
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}; known are {sorted(ARMS)}")
    pending = [n for n in names if args.force or not arm_done(n, root=root)]
    print(f"{len(pending)} of {len(names)} arms to run: {pending}", flush=True)

    failures: list[str] = []
    if args.jobs <= 1:
        for name in pending:
            try:
                run_arm(name, root=root, config=args.config, maxiter=args.maxiter)
            except subprocess.CalledProcessError:
                failures.append(name)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(
                    run_arm, name, root=root, config=args.config, maxiter=args.maxiter
                ): name
                for name in pending
            }
            for future, name in futures.items():
                try:
                    future.result()
                except subprocess.CalledProcessError:
                    failures.append(name)
    if failures:
        # Reported rather than raised: the other arms' results are still worth
        # having, and the stability gate will refuse to publish a number if the
        # arms it needs are missing.
        print(f"FAILED arms: {sorted(failures)}", flush=True)
    print("done; now run --report", flush=True)
    return 1 if failures else 0


def _has_setsid() -> bool:
    from shutil import which

    return which("setsid") is not None


if __name__ == "__main__":
    sys.exit(main())
