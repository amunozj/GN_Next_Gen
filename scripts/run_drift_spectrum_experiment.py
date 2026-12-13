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
``docs/plans/step-3-06-drift-identifiability.md``.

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
import datetime as dt
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.config import code_state  # noqa: E402
from gn_next_gen.detach import DETACH_HELP, relaunch_detached  # noqa: E402
from gn_next_gen.paths import DOCS, OUTPUTS, SCRIPTS  # noqa: E402

ROOT = OUTPUTS / "step3" / "drift_spectrum"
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

#: Gate G-TR-1's entire instrument: walk the forty most negative curvature
#: directions and ask whether the objective rises along any of them.  A mode is a
#: mode.  This was ``0`` -- disabled -- throughout the OU batch, which is why
#: those runs cannot answer the question and the trust-region arms must.
PROBE = ["--probe-negative", "40"]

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
    # The curve *inside* the range anyone would release, which no arm covered.
    # ``mu-5`` and ``mu-0`` are the two values Uto (2023) rejects -- "-5
    # over-shrinks real change and 0 is unstable" -- so the three-point sweep
    # measured the distance between two failure modes, and since the ridge
    # removal made the declared scale the model, that distance is the whole of
    # the 68%: the -5 -> -2 leg moves 4.01%, the -2 -> 0 leg 68.06%.  In career
    # terms the rejected top end is absurd -- at mu = 0 an observer's threshold
    # random-walks by a factor of 558 over forty years, against 2.4 at mu = -2.
    # These three bracket the default so the sensitivity that should drive the
    # declaration is a measurement rather than an extrapolation from -5.
    "mu-3": ("S-drift_prior-drift_log_sigma_mean=-3.0", [*REPAIRED, *SPECTRUM, "--drift-settle"]),
    "mu-2.5": (
        "S-drift_prior-drift_log_sigma_mean=-2.5",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
    "mu-1.5": (
        "S-drift_prior-drift_log_sigma_mean=-1.5",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
    # **The old default, now an arm in its own right.**  Until 2026-12-04 the
    # declared scale was -2, so ``repaired-settled`` *was* the -2 point of every
    # sweep below and no arm named -2 explicitly.  The declaration moved to -3.4
    # (measured; report 15), and any tuple that still names ``repaired-settled``
    # as its "-2 point" is now scoring a different value than it was written to
    # score -- the A1 defect in a new costume.  ``mu-2`` is where a comparison
    # that needs the old value by name gets it, and ``mu-3.5`` brackets the new
    # default from below.
    "mu-2": (
        "S-drift_prior-drift_log_sigma_mean=-2.0",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
    "mu-3.5": (
        "S-drift_prior-drift_log_sigma_mean=-3.5",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
    # **The point that says whether the declared scale is usable.**  ``d_eff``
    # falls 3,395 at -3 to 770 at -5, and until this arm existed the two-log-unit
    # gap between them held no measurement at all -- with the declared -3.4
    # sitting inside it.
    "mu-4": (
        "S-drift_prior-drift_log_sigma_mean=-4.0",
        [*REPAIRED, *SPECTRUM, "--drift-settle"],
    ),
    # **The directional hypothesis, fitted for the first time.**  ``linear`` is
    # one constant rate per observer rather than a walk, and across every
    # ``meta.json`` in ``outputs/`` it has never been run: 14 ``walk``, 4
    # ``centred``, 0 ``linear``.  It was unreachable from the production runner
    # until 2026-12-04 and, until the same day, a silent no-op under a
    # declared-scale sweep because it read the module constant.  The comparison
    # is controlled by construction: ``scale = sigma / sqrt(career)`` matches the
    # walk's total career drift, so the two arms differ only in *shape*.
    "linear-3.4": ("R1", [*REPAIRED, *SPECTRUM, "--drift-settle", "--drift-model", "linear"]),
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
    # ---------------------------------------------------------------------
    # The Ornstein-Uhlenbeck arms (plan step-3-21).  A walk's prior precision is
    # singular -- one flat direction per career -- and every arm above is
    # unconverged at mode_grad_max 1e4-1e5.  OU is the same walk with a finite
    # correlation length, so the walk is its ell -> infinity limit exactly and
    # ``ou-inf`` must reproduce ``ou-walk-control`` to the refit floor.
    #
    # The length is declared and swept, never measured: the overlap variogram
    # bounds it from BELOW (weighted RSS 1.85x its minimum at 10 years) and not
    # from above (only 1.26x at 100).  ``ou-10`` is deliberately below that
    # bound -- ADR-013 rule 1's nearest expressible fail.
    **{
        f"ou-{label}": (
            "R1",
            [*REPAIRED, *SPECTRUM, "--drift-settle", "--drift-model", "ou", "--drift-ell", value],
        )
        for label, value in (
            ("10", "10"),
            ("15", "15"),
            ("20", "20"),
            ("25", "25"),
            ("40", "40"),
            ("inf", "1e12"),
        )
    },
    # Shape at matched amount.  At ell = 20 the OU model carries 0.562x the
    # walk's slot-weighted career-end drift, so this arm raises sigma by 1.779x
    # (mu -2.5 -> -1.92) to match it.  Reading the ell sweep without this is
    # reading shape and amount together, which is the confound that made the
    # linear arm's 101% unreadable.
    "ou-20-matched": (
        "S-drift_prior-drift_log_sigma_mean=-1.92",
        [*REPAIRED, *SPECTRUM, "--drift-settle", "--drift-model", "ou"],
    ),
    # The co-fitted walk, and the same walk again.  ``repaired-settled`` is the
    # same configuration, but it is not necessarily in *this* batch at *this*
    # digest, and ADR-013 rule 3 compares only arms that are.  The pair also
    # supplies this batch's own refit floor, which rule 4 requires before any
    # spread here is read as a measurement -- and which
    # ``make_step3_drift_reproducibility`` cannot supply for an OU arm, because
    # it skips pairs whose ``drift_model`` differs.
    "ou-walk-control": ("R1", [*REPAIRED, *SPECTRUM, "--drift-settle"]),
    "ou-walk-refit": ("R1", [*REPAIRED, *SPECTRUM, "--drift-settle"]),
    "ou-20-refit": (
        "R1",
        [*REPAIRED, *SPECTRUM, "--drift-settle", "--drift-model", "ou", "--drift-ell", "20"],
    ),
    # ---------------------------------------------------------------------
    # The trust-region arms (plan step-3-22).  Six model-side routes have now
    # closed and the seventh changes the *search direction* instead.  Every arm
    # of the OU batch exited on the iteration cap, which looks like a budget
    # problem and is not one: report 04 tested maxiter 3000 and the gradient
    # rose, with three of five passes ending ABNORMAL -- L-BFGS-B's line search
    # failing to find a decrease.
    #
    # ``--probe-negative 40`` is on every arm and is the primary gate's whole
    # instrument.  It was 0 in the OU batch, so those runs cannot answer G-TR-1
    # and these have to.
    **{
        f"tr-{label}": ("R1", [*REPAIRED, *SPECTRUM, "--drift-settle", *extra, *PROBE])
        for label, extra in (
            # The incumbent, co-fitted, and the same again for the refit floor.
            ("control", []),
            ("control-refit", []),
            # **The confound control.**  Same optimizer, free subvector only.
            # Without it a gain is unattributable between the trust region and
            # the 1,016 null directions the optimizer was being handed.
            ("reduced", ["--search-free"]),
            # The cheapest possible disconfirmation of the whole plan: scipy's
            # L-BFGS-B memory is 10 pairs for ~6,494 free dimensions.
            ("maxcor", ["--search-free", "--maxcor", "80"]),
            # The candidate, and its own refit floor (ADR-013 rule 4).
            ("constr", ["--search-free", "--optimizer", "trust-constr"]),
            ("constr-refit", ["--search-free", "--optimizer", "trust-constr"]),
            # Rule 1's expressible fail: if the candidate is budget-limited too,
            # five times the budget says so.
            (
                "constr-long",
                ["--search-free", "--optimizer", "trust-constr", "--maxiter", "3000"],
            ),
            # Diagnostic: better negative-curvature handling, no bounds.  Ten
            # entries sit on the acuity ceiling, so this one may walk out of the
            # box -- that is reported, never silently clamped.
            ("krylov", ["--search-free", "--optimizer", "trust-krylov"]),
            # The second thing report 02 names, co-fitted so a failure of the
            # candidate on cost or on a CG stall does not need a second batch.
            (
                "precond",
                ["--search-free", "--optimizer", "trust-constr", "--precondition"],
            ),
        )
    },
}

#: The arms plan step-3-22 fits in one batch, in the order the report reads them.
TRUST_ARMS = (
    "tr-control",
    "tr-control-refit",
    "tr-reduced",
    "tr-maxcor",
    "tr-constr",
    "tr-constr-refit",
    "tr-constr-long",
    "tr-krylov",
    "tr-precond",
)

#: The arms plan step-3-21 fits in one batch, in the order the report reads them.
OU_ARMS = (
    "ou-walk-control",
    "ou-walk-refit",
    "ou-inf",
    "ou-10",
    "ou-15",
    "ou-20",
    "ou-20-refit",
    "ou-25",
    "ou-40",
    "ou-20-matched",
)

#: The fingerprint-weight arms, fitted here rather than in their own script.
#:
#: **Why they moved.**  They were fitted by
#: ``run_sensitivity_ordering_experiment.py``, which pinned its flags to a
#: literal copy of :data:`REPAIRED` so they could not drift from the ``mu`` arms
#: silently.  That protected the flags and nothing else: the ``mu`` arms were
#: fitted 2026-11-27 and these 2026-12-02, with the ridge removal in between, so
#: one family carries a 6,492-parameter drift block and the other 5,439.  The
#: 112x ordering read off the pair measured that commit as much as it measured
#: either axis.  Flag equality is not model equality when the model can change
#: without a flag.
#:
#: Living in one registry makes the six arms of the ordering one invocation, one
#: tree and one device, which is a property of the code rather than of whoever
#: remembers to re-run both scripts together.  ``w = 1.0`` is not here because it
#: is :data:`HEADLINE` -- the centre of both sweeps is the same fit.
ORDERING_ARMS: dict[str, tuple[str, list[str]]] = {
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

#: Every arm this script can fit.  :data:`ARMS` stays the drift-spectrum set on
#: its own, because ``summarise`` writes a committed CSV that report 06 reads and
#: the stability gate scores: the ordering arms are fitted here and read by
#: ``run_sensitivity_ordering_experiment.py``, not folded into that table.
ALL_ARMS: dict[str, tuple[str, list[str]]] = {**ARMS, **ORDERING_ARMS}

#: The six arms of the sensitivity ordering, which must share a code state and a
#: device to be set beside each other at all.
#: **Still ``repaired-settled``, after the default moved from -2 to -3.4.**
#: Pinning the drift sweep's centre to the literal -2 was tried and is wrong:
#: the fingerprint sweep's centre is the default fit, so freezing one sweep's
#: centre and not the other's would leave the two axes crossing at *different*
#: points, and the whole reason the six arms live in one registry is that they
#: share one centre fit.  A re-run therefore re-measures the ordering at the new
#: default -- drift -5 / -3.4 / 0 against fingerprint 0 / 0.5 / 1 / 2 -- which
#: is a new reading and does not touch the published one.  ``mu-2`` exists in
#: :data:`ARMS` for the comparisons that do need the old value by name.
SENSITIVITY_ORDERING: tuple[str, ...] = (
    "mu-5",
    "repaired-settled",
    "mu-0",
    "w-0",
    "w-0.5",
    "w-2",
)

#: The arm the decision rule reads, and the two it is compared against for the
#: stability gate.
HEADLINE = "repaired-settled"
STABILITY_ARMS: tuple[str, ...] = ("repaired", "repaired-settled", "prior-mean")
PRIOR_ARMS: tuple[str, ...] = ("mu-5", "repaired-settled", "mu-0")

#: The declared-scale curve across the range a release could defend, in order.
#:
#: Deliberately **not** folded into :data:`PRIOR_ARMS`, which a pre-committed
#: gate reads: ADR-012 forbids re-scoping an instrument after seeing what it
#: said, so the three-point sweep keeps scoring exactly what it always scored
#: and this is a separate, later reading with its own name.
#: **``mu-2``, not ``repaired-settled``.**  Unlike the ordering above, this tuple
#: names four *values* that were fitted and compared -- -3 / -2.5 / -2 / -1.5 --
#: and ``repaired-settled`` was the -2 one only while -2 was the default.  Here
#: the literal value is the thing, so it is named.  ``mu-3.5`` is listed because
#: it fills the -3 to -4 gap; it is fitted, and the "cliff" it was added to probe
#: turned out to be an unmeasured gap (report 16).
DEFENSIBLE_ARMS: tuple[str, ...] = ("mu-4", "mu-3.5", "mu-3", "mu-2.5", "mu-2", "mu-1.5")

#: The gate, fixed before any arm ran.
STABILITY_TOLERANCE = 0.20


def arm_directory(name: str, *, root: Path = ROOT) -> Path:
    return Path(root) / name / ALL_ARMS[name][0]


def checkpoint_directory(name: str, *, root: Path = ROOT) -> Path:
    return Path(root) / name / "checkpoint"


def arm_staleness(name: str, *, root: Path = ROOT) -> str | None:
    """Why this arm may not be reused, or ``None`` if it may.

    An arm counts as finished only if its metadata carries a spectrum.  Existence
    is not enough and the distinction has bitten this project before:
    ``run_baselines`` checks a cell's *columns* rather than its presence for the
    same reason.  A run that completed before ``--drift-spectrum`` existed has a
    perfectly good ``meta.json`` and no answer in it.

    **That test was one generalization short, and the gap cost a published
    number.**  A run that completed before the *ridge removal* also has a
    perfectly good spectrum dict -- answering a different model.  Three arms
    fitted 2026-11-27 (6,492-parameter drift block) were read beside three
    fitted 2026-12-02 (5,439) as though the pair were one experiment, and the
    112x ratio taken off them measured the commit between them as much as the
    axes.  The flags were byte-identical, which is exactly why nothing caught
    it: flag equality is not model equality when the model can change without a
    flag.  So an arm is reusable only if it was fitted at the commit now checked
    out, from a clean tree, and that is recorded rather than assumed.

    The comparison is ``source_sha256`` rather than the commit, so a dirty tree
    is pinned exactly instead of being refused: a working tree is the normal
    state while a result is being developed, and requiring a commit in order to
    measure would be a worse rule than the one it replaces.  Two arms are
    comparable when their digests match and not otherwise.  ``--allow-stale``
    is there for when the difference is known to be irrelevant, and says so.

    Returns
    -------
    str or None
        ``None`` when the arm may be reused, else a reason prefixed
        ``"incomplete: "`` (it never finished, so run it) or ``"stale: "`` (it
        finished, but answers a different model).  Only the second kind is
        forgivable, and only with ``--allow-stale``.
    """
    path = arm_directory(name, root=root) / "meta.json"
    if not path.is_file():
        return "incomplete: no meta.json"
    try:
        meta = json.loads(path.read_text())
    except json.JSONDecodeError:
        return "incomplete: meta.json is unreadable"
    if not isinstance(meta.get("drift_spectrum"), dict):
        return "incomplete: no spectrum in meta.json"

    current = code_state()
    lineage_path = arm_directory(name, root=root) / "lineage.json"
    if not lineage_path.is_file():
        return "stale: no lineage.json, so the code state is unrecorded"
    try:
        recorded = json.loads(lineage_path.read_text()).get("code_state") or {}
    except json.JSONDecodeError:
        return "stale: lineage.json is unreadable"
    if not recorded.get("commit"):
        return "stale: fitted before the code state was recorded"
    # The source digest, not the commit, is the comparison: it pins a dirty tree
    # too, and a dirty tree is the normal state while a result is being built.
    mine, theirs = current.get("source_sha256"), recorded.get("source_sha256")
    if mine and theirs:
        if mine != theirs:
            return f"stale: fitted at source {theirs[:9]}, now at {mine[:9]}"
        return None
    if recorded["commit"] != current.get("commit"):
        return f"stale: fitted at {recorded['commit'][:9]}, now at {str(current.get('commit'))[:9]}"
    if recorded.get("dirty") or current.get("dirty"):
        return "stale: fitted from a dirty tree, and no source digest to compare"
    return None


def arm_done(name: str, *, root: Path = ROOT, allow_stale: bool = False) -> bool:
    """Whether this arm's result on disk may stand in for running it again."""
    reason = arm_staleness(name, root=root)
    if reason is None:
        return True
    return allow_stale and reason.startswith("stale:")


def run_arm(
    name: str,
    *,
    root: Path,
    config: str,
    maxiter: int | None,
    gpu: int | None = None,
    cores: str | None = None,
) -> str:
    """One fit plus one spectrum, into this arm's own directory.

    ``gpu`` and ``cores`` are the shared-machine contract.  The card is handed
    over by ``CUDA_VISIBLE_DEVICES`` because JAX otherwise puts every process on
    device 0 and preallocates most of it, so workers meant for different cards
    pile onto one and exhaust it -- which is what happened the first time this
    project tried it.  The cores are handed over by ``taskset`` because neither
    ``OMP_NUM_THREADS`` nor ``XLA_FLAGS`` binds JAX's CPU pool: one process was
    measured at 311 threads with ``OMP_NUM_THREADS=16`` set, and 20 of them once
    drove this box's load average to 162.  Only kernel affinity is enforced, and
    the host still does the L-BFGS-B bookkeeping and the whole ``eigh`` even when
    the likelihood is on a card.
    """
    run_name, flags = ALL_ARMS[name]
    environment = dict(os.environ)
    if gpu is None:
        environment.setdefault("JAX_PLATFORMS", "cpu")
    else:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        environment.pop("JAX_PLATFORMS", None)
    environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    environment.setdefault("OMP_NUM_THREADS", "8")
    prefix = ["taskset", "-c", cores] if cores else []
    command = [
        *prefix,
        sys.executable,
        "-u",
        str(SCRIPTS / "run_network_calibration.py"),
        "--device",
        "cpu" if gpu is None else "gpu",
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
    where = "cpu" if gpu is None else f"gpu {gpu}"
    print(
        f"  {name}: done in {(time.time() - started) / 60:.1f} min on {where}"
        f"{'' if not cores else f', cores {cores}'}",
        flush=True,
    )
    return name


CORES_PER_SHARD = 16


def run_shard(
    shard: int,
    arms: list[str],
    gpu: int,
    *,
    root: Path,
    config: str,
    maxiter: int | None,
    cores_per_shard: int = CORES_PER_SHARD,
) -> list[str]:
    """One card's arms, sequentially, so two never share a card.

    Returns the names that failed rather than raising: the other cards' arms are
    still worth having, and the stability gate refuses to publish a number whose
    arms are missing.
    """
    low = shard * cores_per_shard
    cores = f"{low}-{low + cores_per_shard - 1}"
    print(f"  shard {shard}: GPU {gpu}, cores {cores}, arms {arms}", flush=True)
    failures: list[str] = []
    for name in arms:
        try:
            run_arm(name, root=root, config=config, maxiter=maxiter, gpu=gpu, cores=cores)
        except subprocess.CalledProcessError:
            failures.append(name)
    return failures


def write_completion(root: Path, *, arms: list[str], failures: list[str]) -> Path:
    """A terminal marker, so a later session can tell at a glance what landed.

    These runs are detached and may outlive both the shell and whoever launched
    them.  ``--status`` reconstructs progress from checkpoints, but it cannot say
    whether a run *ended* or was killed, and a log tail is not an answer.  This
    file is written once, last, and names the code state the arms were fitted at.
    """
    payload = {
        "status": "FAILED" if failures else "DONE",
        "finished_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "arms": arms,
        "failures": sorted(failures),
        "code_state": code_state(),
    }
    path = Path(root) / "completion.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{payload['status']}: wrote {path}", flush=True)
    return path


def status(root: Path = ROOT) -> int:
    """Where each arm has got to, as a number rather than a log tail."""
    print(f"drift-spectrum arms under {root}")
    for name in ALL_ARMS:
        directory = arm_directory(name, root=root)
        checkpoint = checkpoint_directory(name, root=root)
        reason = arm_staleness(name, root=root)
        if reason is not None and reason.startswith("stale:"):
            print(f"  {name:18s} stale   {reason.removeprefix('stale: ')}")
            continue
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
        reason = arm_staleness(name, root=root)
        if reason is not None:
            print(f"  {name}: {reason}, skipped", flush=True)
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
                # Without this two arms differing only in drift *shape* are
                # indistinguishable in the summary, and the walk/linear
                # comparison is read off arm names rather than off the model.
                "drift_model": meta.get("drift_model"),
                # The same reason ``drift_model`` is here: without it two arms
                # differing only in correlation length are indistinguishable in
                # the summary, and the ell sweep is read off arm names rather
                # than off the model that was fitted.
                "drift_ell": meta.get("drift_ell_years"),
                # The same reason ``drift_ell`` is here, for plan step-3-22: two
                # arms differing only in how the mode was searched for would
                # otherwise be indistinguishable in the table the gates read.
                "optimizer": meta.get("optimizer"),
                "maxcor": meta.get("maxcor"),
                "precondition": meta.get("precondition"),
                "search_free": meta.get("search_free"),
                "n_searched": meta.get("n_searched"),
                "grad_max_free": meta.get("mode_grad_max_free"),
                "n_negative_probed": spectrum.get("n_negative_probed"),
                "n_negative_improving": spectrum.get("n_negative_improving"),
                "max_objective_gain": spectrum.get("max_objective_gain"),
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
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="reuse an arm fitted at a different commit, or from a dirty tree. Off by "
        "default: three arms fitted before the ridge removal were once read beside "
        "three fitted after it, and the ratio taken off the pair measured the commit "
        "between them. Pass this only when the difference is known to be irrelevant.",
    )
    parser.add_argument(
        "--gpus",
        nargs="*",
        type=int,
        default=[],
        help="card indices to shard the arms over, one worker per card, e.g. "
        "--gpus 1 2 to leave cards 0 and 3 alone. Default empty: CPU, as before. "
        "The fit is ~20x faster on an A100 than on 16 CPU cores (measured on this "
        "shape: 209 s against 4,210 s), but the same arm's mean moves 6.7%% "
        "between the two, so every arm of one comparison must run on the same "
        "kind of device.",
    )
    parser.add_argument(
        "--cores-per-shard",
        type=int,
        default=CORES_PER_SHARD,
        help=f"cores pinned per card with taskset (default {CORES_PER_SHARD}). The "
        "host still runs L-BFGS-B and the whole eigh. This box is shared: check "
        "/proc/loadavg before raising it.",
    )
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--detach",
        action="store_true",
        help=DETACH_HELP,
    )
    args = parser.parse_args(argv)
    root = Path(args.out)

    if args.status:
        return status(root=root)
    if args.report:
        return report(root=root)

    root.mkdir(parents=True, exist_ok=True)
    # Beside the arms' own logs, not beside the module default: a run into a
    # separate tree must leave its launcher's log in that tree, or a later
    # session reading --out finds the arms and not the reason they stopped.
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    if args.detach:
        return relaunch_detached(Path(__file__), log=logs / "experiment.log")

    names = list(args.arms) if args.arms else list(ARMS)
    unknown = sorted(set(names) - set(ALL_ARMS))
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}; known are {sorted(ALL_ARMS)}")
    pending = [
        n for n in names if args.force or not arm_done(n, root=root, allow_stale=args.allow_stale)
    ]
    print(f"{len(pending)} of {len(names)} arms to run: {pending}", flush=True)

    failures: list[str] = []
    if args.gpus:
        # One worker per card, arms sequential within a card.  Deliberately not
        # one worker per arm: two JAX processes on one A100 is how the first
        # attempt at this exhausted a card.
        shards: list[list[str]] = [[] for _ in args.gpus]
        for index, name in enumerate(pending):
            shards[index % len(args.gpus)].append(name)
        print(
            f"sharding over {len(args.gpus)} cards {args.gpus}, {args.cores_per_shard} cores each",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [
                pool.submit(
                    run_shard,
                    index,
                    shards[index],
                    gpu,
                    root=root,
                    config=args.config,
                    maxiter=args.maxiter,
                    cores_per_shard=args.cores_per_shard,
                )
                for index, gpu in enumerate(args.gpus)
                if shards[index]
            ]
            for future in futures:
                failures.extend(future.result())
    elif args.jobs <= 1:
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
    write_completion(root, arms=pending, failures=failures)
    if failures:
        # Reported rather than raised: the other arms' results are still worth
        # having, and the stability gate will refuse to publish a number if the
        # arms it needs are missing.
        print(f"FAILED arms: {sorted(failures)}", flush=True)
    print("done; now run --report", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
