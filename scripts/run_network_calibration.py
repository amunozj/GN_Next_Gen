"""Step 3 on the real record: both released anchorings, and the sensitivities.

**The PI launches this, not a Claude Code session** (Step 2 decision 10, carried
forward): it is hours, and a session dies on a disconnect.  Resumable per run, so
an interrupted grid continues rather than restarting::

    nohup python scripts/run_network_calibration.py \\
          --config configs/step3_network.yaml --jobs 8 \\
          > outputs/step3/logs/network.log 2>&1 &

Usage
-----
    python scripts/run_network_calibration.py --config configs/step3_network.yaml
        [--runs R1 R2] [--jobs N] [--force] [--quick] [--list]
        [--n-bootstrap N] [--n-draws N]

``--quick`` fits one anchoring over a short modern window with a small bootstrap.
It is the smoke test a session may run; it is not a result.

``--n-bootstrap`` and ``--n-draws`` override the config for this invocation, so
the uncertainty can be re-measured without editing a YAML file that thirteen runs
on disk were produced from.  A run already on disk under a *different* bootstrap
size is then stale rather than done, because ``median_inflation`` is compared
across runs in the report and mixing sizes makes that column meaningless.  Both
values are recorded in each run's ``meta.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Pin the device **before** anything imports JAX.  JAX takes the GPU by default
# and preallocates most of its memory, so N parallel workers cannot share four
# A100s: every one dies with CUDA_ERROR_OUT_OF_MEMORY, which is how the first real
# grid lost 101 of 102 benchmark cells while the stage still reported "ok".  CPU
# is also the right default on merit -- Step 1 measured the GPU 4.8x slower at
# this shape and `check_a_dynamics.py` pins itself to the CPU for the same reason.
# `--device gpu` exists to be measured, not assumed.
if "--device" in sys.argv:
    _device = sys.argv[sys.argv.index("--device") + 1]
else:
    _device = os.environ.get("GN_DEVICE", "cpu")
if _device == "cpu":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark.progress import Progress  # noqa: E402
from gn_next_gen.config import load_run_config, write_lineage  # noqa: E402
from gn_next_gen.graph import (  # noqa: E402
    build_overlap_graph,
    observer_diagnostics,
    resistance_by_year,
)
from gn_next_gen.inference import composite  # noqa: E402
from gn_next_gen.io import load_observations  # noqa: E402
from gn_next_gen.models import emissions as em  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.models.activity_map import fit_activity_map  # noqa: E402
from gn_next_gen.paths import OUTPUTS  # noqa: E402

STEP3_ROOT = OUTPUTS / "step3"
RUN_ROOT = STEP3_ROOT / "runs"


def run_plan(config) -> list[dict]:
    """Every run this config asks for: the released series, then the sensitivities."""
    params = config.params
    model = dict(params["model"])
    runs: list[dict] = []
    for index, entry in enumerate(params["released"], start=1):
        runs.append(
            {
                "name": f"R{index}",
                "anchoring": entry["anchoring"],
                "label": entry["label"],
                "released": True,
                **model,
            }
        )
    base = runs[0]["anchoring"]
    sensitivities = params.get("sensitivities", {})

    if "anchor_extension" in sensitivities:
        entry = sensitivities["anchor_extension"]
        runs.append(
            {
                "name": "R3",
                "anchoring": entry["anchoring"],
                "label": f"sensitivity vs {entry['against']}",
                "released": False,
                **model,
            }
        )
    # **Arms: runs that set more than one key.**  The loop below varies exactly one
    # field against the base, which cannot express a 2x2 -- and a one-at-a-time
    # grid is the wrong instrument for two knobs suspected of interacting, which
    # the drift parameterization and the acuity ceiling are.
    #
    # It also fixes a sweep that could not work.  ``drift_linear_sigma_msh`` is
    # read only under ``drift_model: linear_step``, and the one-key loop varies it
    # against a base whose model is ``walk`` -- so those runs were three identical
    # copies of R1 wearing three different names.  A scale sweep has to carry the
    # model that reads it, which is what an arm is for.
    for entry in sensitivities.get("arms", []):
        overrides = dict(entry.get("model", {}))
        runs.append(
            {
                "name": entry["name"],
                "anchoring": entry.get("anchoring", base),
                "label": entry["label"],
                "released": False,
                **model,
                **overrides,
            }
        )
    for key, field in (
        ("drift_prior", "drift_log_sigma_mean"),
        ("drift_prior", "drift_ell"),
        ("clip_ceiling", "threshold_hi_msh"),
        ("optimizer", "optimizer"),
        ("fingerprint_ablation", "fingerprint_weight"),
        ("smoothness", "lambda_penalty"),
        ("day_tolerance", "day_tolerance"),
    ):
        for value in sensitivities.get(key, {}).get(field, []):
            runs.append(
                {
                    "name": f"S-{key}-{field}={value}",
                    "anchoring": base,
                    "label": f"{field} = {value}",
                    "released": False,
                    **model,
                    field: value,
                }
            )
    for value in sensitivities.get("activity_tilt", {}).get("exponent_scale", []):
        runs.append(
            {
                "name": f"S-tilt-{value}",
                "anchoring": base,
                "label": f"activity exponents x {value}",
                "released": False,
                "exponent_scale": value,
                **model,
            }
        )
    return runs


def run_directory(name: str, *, root: Path = RUN_ROOT) -> Path:
    return Path(root) / name.replace("/", "_")


#: Columns a *current* run's observer table carries.  "The file is there" is not
#: the same as "the file is what this code would write": a run finished before a
#: column existed has the files but not the information, and a resumable grid
#: would skip it forever.  Step 2 hit this exactly once and fixed it the same way
#: -- ``run_baselines.cell_done`` refuses a fit whose parquet lacks the
#: uncertainty-decomposition columns -- and checking the schema costs one footer
#: read with no version bookkeeping.
#:
#: Provenance, because it is the reason this exists: the first real grid completed
#: R1 and R2 before ``first_year`` was added to the table, so the two *released*
#: series would have been published from a stale schema.
#: Narrowed deliberately to the columns that are *results*.  ``first_year`` is a
#: graph diagnostic that costs 0.3 s to recompute and only decorates one panel of
#: f38; requiring it would have forced a 90-minute refit of thirteen valid runs,
#: including both released series.  A staleness guard exists to stop stale
#: *answers* being published, not to enforce cosmetic parity -- a guard that makes
#: people delete good results to satisfy it gets switched off.
REQUIRED_OBSERVER_COLUMNS = frozenset({"station", "factor", "factor_sd", "recovered_threshold_msh"})


def is_done(name: str, *, root: Path = RUN_ROOT, uncertainty: dict | None = None) -> bool:
    """Whether this run is on disk *and* carries what the figures and scorer read.

    Parameters
    ----------
    uncertainty
        The bootstrap settings this invocation asks for, when they were overridden
        on the command line.  A run fitted under a different ``n_bootstrap`` is
        then stale: §8 of the results doc reads ``median_inflation`` *across* runs,
        and a grid half at 200 resamples and half at 2000 makes that column a
        comparison of bootstrap sizes rather than of configurations.  Left at
        ``None`` -- the default, and what the grid script passes -- nothing about
        the bootstrap is checked and the behaviour is exactly as before.
    """
    directory = run_directory(name, root=root)
    if not (directory / "series.parquet").is_file():
        return False
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        return False
    observers = directory / "observers.parquet"
    if not observers.is_file():
        return False
    try:
        import pyarrow.parquet as pq

        columns = set(pq.read_schema(observers).names)
    except Exception:  # noqa: BLE001 -- an unreadable run is a run to redo
        return False
    if not REQUIRED_OBSERVER_COLUMNS <= columns:
        return False
    if uncertainty:
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:  # noqa: BLE001
            return False
        for key, wanted in uncertainty.items():
            # A run predating the key cannot be shown to match it, so redo it
            # rather than quietly keep a fit of unknown provenance.  The policy
            # is recorded by the correction under its own prefix.
            found = meta.get(key, meta.get(f"correction_{key}"))
            if found is None or str(found) != str(wanted):
                return False
    return True


def execute(
    spec: dict,
    config,
    *,
    root: Path,
    quick: bool = False,
    uncertainty_overrides: dict | None = None,
) -> str:
    """One calibration run, written to its own directory."""
    started = time.time()
    anchoring = spec["anchoring"]
    params = config.params
    observation_options = dict(params["observations"])
    graph_options = dict(params["graph"])
    if "day_tolerance" in spec:
        graph_options["day_tolerance"] = spec["day_tolerance"]
    uncertainty = {**params["uncertainty"], **(uncertainty_overrides or {})}

    anchor_rows, threshold = nw.anchor_observations(anchoring)
    observations = load_observations(
        release=config.release,
        duplicate_rule=config.duplicate_rule,
        kmas_role=config.kmas_role,
        include_extension=observation_options.get("include_extension", True),
        extension_threshold=observation_options.get("extension_threshold", "anchor"),
        extension_post_v13_only=observation_options.get("extension_post_v13_only", False),
    )
    if quick:
        cutoff = anchor_rows["date_ord"].min() - 365 * 20
        observations = observations[observations["date_ord"] >= cutoff]
    network = pd.concat(
        [
            observations[["date_ord", "station", "groups"]],
            anchor_rows[["date_ord", "station", "groups"]],
        ],
        ignore_index=True,
    )

    survey = nw.ANCHORINGS[anchoring]["survey"]
    exponents = None
    if "exponent_scale" in spec:
        exponents = {
            key: value * float(spec["exponent_scale"])
            for key, value in em.ACTIVITY_EXPONENTS.items()
        }
    detection = em.build_detection_grid(
        survey,
        reference_threshold_msh=threshold,
        exponents=exponents,
        source="empirical",
    )
    activity_map = fit_activity_map(survey, threshold)

    graph = build_overlap_graph(network, **graph_options)
    fit = nw.calibrate_network(
        network,
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        name=spec["name"],
        kernel=spec.get("kernel", "hybrid"),
        graph=graph,
        fingerprint_weight=float(spec.get("fingerprint_weight", 1.0)),
        lambda_penalty=float(spec.get("lambda_penalty", nw.LAMBDA_PENALTY)),
        drift_log_sigma_mean=float(spec.get("drift_log_sigma_mean", nw.DRIFT_LOG_SIGMA_MEAN)),
        drift_model=str(spec.get("drift_model", "walk")),
        drift_ell=float(spec.get("drift_ell", nw.DRIFT_ELL_YEARS)),
        drift_linear_sigma_msh=float(spec.get("drift_linear_sigma_msh", nw.DRIFT_LINEAR_SIGMA_MSH)),
        drift_linear_t_floor_msh=float(
            spec.get("drift_linear_t_floor_msh", nw.DRIFT_LINEAR_T_FLOOR_MSH)
        ),
        threshold_lo_msh=float(spec.get("threshold_lo_msh", nw.THRESHOLD_LO_MSH)),
        threshold_hi_msh=float(spec.get("threshold_hi_msh", nw.THRESHOLD_HI_MSH)),
        optimizer=str(spec.get("optimizer", "L-BFGS-B")),
        maxcor=(None if spec.get("maxcor") is None else int(spec["maxcor"])),
        precondition=bool(spec.get("precondition", False)),
        search_free=bool(spec.get("search_free", False)),
        freeze_drift=bool(spec.get("freeze_drift", False)),
        legacy_acf_index=bool(spec.get("legacy_acf_index", False)),
        legacy_activity_weighting=bool(spec.get("legacy_activity_weighting", False)),
        n_outer=int(spec.get("n_outer", 4)),
        n_bootstrap=20 if quick else int(uncertainty["n_bootstrap"]),
        n_draws=40 if quick else int(uncertainty["n_draws"]),
        weak_mode_policy=str(uncertainty.get("weak_mode_policy", "keep")),
        bounded=bool(uncertainty.get("bounded", False)),
        settle=bool(uncertainty.get("settle", False)),
        ftol=uncertainty.get("ftol"),
        gtol=uncertainty.get("gtol"),
        probe_negative=int(uncertainty.get("probe_negative", 0)),
        drift_spectrum=bool(uncertainty.get("drift_spectrum", False)),
        drift_settle=bool(uncertainty.get("drift_settle", False)),
        covariance_drift=bool(uncertainty.get("covariance_drift", False)),
        drift_marginal=bool(uncertainty.get("drift_marginal", False)),
        checkpoint_dir=uncertainty.get("checkpoint_dir"),
        correct=bool(uncertainty.get("correct", True)),
        maxiter=200 if quick else int(uncertainty.get("maxiter") or spec.get("maxiter", 600)),
        seed=config.seed,
    )

    directory = run_directory(spec["name"], root=root)
    directory.mkdir(parents=True, exist_ok=True)
    fit.series.to_parquet(directory / "series.parquet", index=False)
    fit.observers.to_parquet(directory / "observers.parquet", index=False)

    slots = pd.DataFrame(
        {
            "station": fit.inputs.slot_station,
            "year": fit.inputs.slot_year,
            "n_days": np.asarray(fit.static["slot_n_days"]),
        }
    )
    import jax.numpy as jnp

    log_r, log_threshold = nw.log_rate_ratio(
        jnp.asarray(fit.theta), fit.inputs, fit.layout, fit.static
    )
    slots["log_r"] = np.asarray(log_r)
    slots["threshold_msh"] = np.exp(np.asarray(log_threshold))
    slots.to_parquet(directory / "slots.parquet", index=False)

    # **The fitted vector itself, which no released run has ever carried.**
    # ``slots.parquet`` holds ``log_r`` per observer-year, but that is a *product*
    # of the fit, not the fit: ``log_split``, ``log_kappa0`` and the ``zeta``
    # innovations cannot be recovered from it, so a run written without this file
    # cannot be warm-started, re-diagnosed, or handed to Step 4 -- which its spec
    # asks for in as many words ("Initialize from Step 3").  The out-of-band
    # experiment trees have always written it (``run_benchmark_truth.py``,
    # ``small_scale_arms.py``); only the production runner did not.
    np.save(directory / "theta.npy", np.asarray(fit.theta))

    # Graph diagnostics, per anchoring and between them.
    anchors = {anchoring: [nw.ANCHOR_STATION]}
    diagnostics = observer_diagnostics(graph, anchors)
    diagnostics.to_parquet(directory / "diagnostics.parquet", index=False)
    resistance_by_year(graph, [nw.ANCHOR_STATION]).to_parquet(
        directory / "resistance_by_year.parquet", index=False
    )

    # Detections are a frame; they go to their own file, not into JSON.
    detections = fit.meta.get("break_detections")
    if detections is not None:
        detections.to_parquet(directory / "breaks.parquet", index=False)

    # The per-slot d_eff attribution, same reasoning: a frame, so its own file.
    # This is the one that sets a knot spacing -- the scalar in meta.json only
    # selects which branch of the decision rule applies.
    shares = fit.meta.get("drift_spectrum_frame")
    if shares is not None:
        shares.to_parquet(directory / "drift_shares.parquet", index=False)
    eigen = fit.meta.get("drift_spectrum_eigen")
    if eigen is not None:
        eigen.to_parquet(directory / "spectrum.parquet", index=False)

    meta = {
        **{k: v for k, v in fit.meta.items() if not hasattr(v, "to_parquet")},
        "run": spec["name"],
        "anchoring": anchoring,
        "label": spec["label"],
        "released": bool(spec["released"]),
        # **What ``theta.npy`` needs to be readable.**  ``ParameterLayout`` derives
        # every block boundary from these three, so without them the vector on
        # disk is an undifferentiated array of floats.  ``n_stations`` and
        # ``n_slots`` already arrive via ``inputs.meta``; ``anchor_row`` and
        # ``layout_size`` did not, and ``layout_size`` is the cheap check that a
        # vector and a layout belong together.
        "anchor_row": int(fit.layout.anchor_row),
        "layout_size": int(fit.layout.size),
        "threshold_msh": threshold,
        "graph": graph_options,
        "quick": bool(quick),
        "seconds": time.time() - started,
        "n_observations": int(len(network)),
        "exponent_scale": spec.get("exponent_scale"),
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    write_lineage(config, directory, extra={"run": spec["name"], "anchoring": anchoring})
    return "done"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/step3_network.yaml")
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--out", default=str(RUN_ROOT))
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=None,
        help="override the config's year-block resample count for this invocation. "
        "Note the ceiling it cannot cross: every resampled score is a weighted sum "
        "of the per-year block scores, so the Godambe meat has rank at most the "
        "number of years whatever this is set to.",
    )
    parser.add_argument(
        "--n-draws",
        type=int,
        default=None,
        help="override the config's parameter-draw count (the series ensemble)",
    )
    parser.add_argument(
        "--weak-mode-policy",
        choices=("keep", "prior", "dominated"),
        default=None,
        help="what the sandwich does with curvature directions the data does not "
        "constrain. 'keep' is what every committed result used. 'prior' projects "
        "out the modes the 1e-8 ratio test calls weak and restores them from the "
        "prior; 'dominated' does the same to every direction whose likelihood "
        "curvature is negative. Both are under evaluation -- see §8.",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=None,
        help="override the per-pass L-BFGS-B iteration cap. The default 600 binds "
        "once the line search is bounded and ftol is off: R1's first two passes "
        "used all of it.",
    )
    parser.add_argument(
        "--bounded",
        action="store_true",
        help="give L-BFGS-B box constraints. Three parameters are exponentiated "
        "inside the objective and exp overflows past ~709, so an unbounded line "
        "search can make the objective nan and lose the whole pass.",
    )
    parser.add_argument(
        "--settle",
        action="store_true",
        help="re-fit on the final objective after the last activity refresh, so "
        "the mode belongs to the function whose curvature the sandwich inverts. "
        "Without it the outer loop's last action is a refresh, not a fit.",
    )
    parser.add_argument(
        "--ftol",
        type=float,
        default=None,
        help="L-BFGS-B's relative function tolerance. The default 1e-7 is relative "
        "to an objective of order 1e7 here, so it stops when an iteration buys "
        "less than about a nat; pass 0 to leave gtol as the only stopping rule.",
    )
    parser.add_argument(
        "--probe-negative",
        type=int,
        default=0,
        help="walk this many of the most negative curvature directions and report "
        "whether the objective rises along them -- the test of whether a "
        "non-positive eigenvalue is a saddle or a ridge.",
    )
    parser.add_argument(
        "--drift-spectrum",
        action="store_true",
        help="measure the drift block's prior-whitened spectrum and report d_eff: "
        "how many drift degrees of freedom the record constrains beyond the prior. "
        "~23 min on the full network, and resumable with --checkpoint-dir.",
    )
    parser.add_argument(
        "--drift-settle",
        action="store_true",
        help="fit the drift block alone to its own mode before taking its "
        "curvature. A spectrum is a statement about a stationary point and no "
        "theta on disk is one -- every arm reports grad_max near 1e4.",
    )
    parser.add_argument(
        "--covariance-drift",
        action="store_true",
        help="include the drift block in the Godambe sandwich. Production builds "
        "it over the level block alone, leaving ~4,170 drift parameters outside "
        "the covariance the ensemble is drawn from -- and a block that is not in "
        "the covariance cannot widen an interval, which is a candidate for the "
        "failing tail coverage. Measured on two worlds: 90%% coverage 0.549 -> "
        "0.863 (S7) and 0.379 -> 0.922 (S9). Every released cell carries the off "
        "version, so runs differing in this are not comparable.",
    )
    parser.add_argument(
        "--drift-marginal",
        action="store_true",
        help="Schur-complement the level parameters away instead of holding them "
        "fixed. The conditional number overstates wherever drift and level are "
        "confounded, which a career-long drift very nearly is.",
    )
    parser.add_argument(
        "--no-correct",
        action="store_true",
        help="skip the Godambe sandwich. A spectrum run does not need the "
        "interval and the sandwich is the expensive half of the fit.",
    )
    parser.add_argument(
        "--lambda-penalty",
        type=float,
        default=None,
        help="override the activity smoothness weight for the selected runs. The "
        "penalty reads obs_counts, so a drift spectrum counts it as data; setting "
        "it to zero prices how much of d_eff is the penalty's doing.",
    )
    parser.add_argument(
        "--drift-model",
        default=None,
        # Read from the model rather than listed here, so a fifth drift model
        # cannot be added and left unreachable from this runner -- which is the
        # defect being fixed, one layer up.
        choices=nw.DRIFT_MODELS,
        help="the shape of an observer's acuity change: a random walk (default), "
        "a centred walk, a per-observer linear trend, a per-observer fitted "
        "scale, or an Ornstein-Uhlenbeck walk with the finite correlation length "
        "--drift-ell sets (the walk is its ell -> infinity limit). Only "
        "the walk had a route here until 2026-12-04, so three of the four were "
        "reachable from the experiment scripts and not from the production "
        "runner -- the asymmetry that let the linear arm's silent no-op survive.",
    )
    parser.add_argument(
        "--optimizer",
        default=None,
        choices=sorted(composite.FIT_METHODS),
        help="the search direction (default: %(default)s, i.e. the config's, "
        "which is L-BFGS-B). The trust methods take a Hessian-vector product, "
        "measured at 64.0 ms -- 2.02x a gradient -- on the real network. Only "
        "trust-constr takes bounds, and ten entries of the real vector rest on "
        "the log(500 MSH) acuity ceiling, so the other two are diagnostic arms "
        "that report any entry leaving the box (plan step-3-22).",
    )
    parser.add_argument(
        "--maxcor",
        type=int,
        default=None,
        help="L-BFGS-B's limited-memory history size (scipy's default is 10 "
        "pairs, for ~6,494 free dimensions). The cheapest test of whether the "
        "incumbent's trouble is the search direction at all.",
    )
    parser.add_argument(
        "--precondition",
        action="store_true",
        help="rescale the variables by |diag(H)|^-1/2, the diagonal estimated "
        "by Hutchinson. Needs a trust method; L-BFGS-B rescales its own steps.",
    )
    parser.add_argument(
        "--search-free",
        action="store_true",
        help="optimize only the entries that carry a gradient. On the real "
        "network 1,016 of 7,510 are pinned inside _unpack and carry exactly "
        "zero, giving the Hessian a null space of that dimension. Separate from "
        "--optimizer on purpose, so 'free vector, same optimizer' is an arm.",
    )
    parser.add_argument(
        "--drift-ell",
        type=float,
        default=None,
        help="the OU correlation length in years, read only under "
        "--drift-model ou (default: %(default)s, i.e. the declared "
        f"{nw.DRIFT_ELL_YEARS:g}). The record bounds it from below and not from "
        "above -- the overlap variogram's weighted RSS is 1.85x its minimum at "
        "10 years and only 1.26x at 100 -- so this is a declared sensitivity, "
        "never a measured value.",
    )
    parser.add_argument(
        "--drift-linear-sigma-msh",
        type=float,
        default=None,
        help="the drift step in MSH per sqrt(year), read only under "
        "--drift-model linear_step (default: %(default)s, i.e. the declared "
        f"{nw.DRIFT_LINEAR_SIGMA_MSH:g}). That default is PROVISIONAL -- it "
        "matches the log walk at R1's median observer and is not a measurement; "
        "the measurement is scripts/measure_drift_conversion.py "
        "--drift-model linear_step.",
    )
    parser.add_argument(
        "--threshold-hi-msh",
        type=float,
        default=None,
        help="the acuity ceiling in MSH (default: %(default)s, i.e. the "
        f"declared {nw.THRESHOLD_HI_MSH:g}). It was 500 before 2026-12-13. "
        "Lowering it costs representability on the benchmark -- 1.66%% of "
        "station-days plant a threshold above 200 against 0.144%% above 500 -- "
        "so an arm that moves it reports benchmark.scenarios.representability "
        "beside the fit.",
    )
    parser.add_argument(
        "--threshold-lo-msh",
        type=float,
        default=None,
        help="the acuity floor in MSH (default: %(default)s, i.e. the declared "
        f"{nw.THRESHOLD_LO_MSH:g}).",
    )
    parser.add_argument(
        "--freeze-drift",
        action="store_true",
        help="pin every observer's acuity to one number for life. This is the "
        "null the drift block is tested against, so it needs to be reachable "
        "from the same runner that fits the alternative.",
    )
    parser.add_argument(
        "--legacy-acf-index",
        action="store_true",
        help="reproduce the pre-2026-12-12 autocorrelation off-by-one, which gave "
        "every matched pair the correlation of the next lag up. For the step-3-24 "
        "correction arms only, so before and after run at one source_sha256.",
    )
    parser.add_argument(
        "--legacy-activity-weighting",
        action="store_true",
        help="build the count prior on the emergence activity scale, as the code "
        "did before 2026-12-12, while slot activity stays instantaneous. For the "
        "step-3-24 correction arms only.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="write resumable stage artifacts here (theta every 50 iterations, "
        "the Hessian into a memmap with its finished row count). A crash then "
        "costs minutes rather than the whole arm.",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("GN_DEVICE", "cpu"),
        choices=("cpu", "gpu"),
        help="cpu by default: the GPU is 4.8x slower at this shape (Step 1) and "
        "parallel workers cannot share it",
    )
    args = parser.parse_args(argv)

    config = load_run_config(args.config)
    plan = run_plan(config)
    if args.runs:
        plan = [spec for spec in plan if spec["name"] in set(args.runs)]
    if args.list:
        for spec in plan:
            print(f"{spec['name']:34s} {spec['anchoring']:16s} {spec['label']}")
        return 0

    overrides: dict[str, object] = {}
    if args.n_bootstrap is not None:
        overrides["n_bootstrap"] = int(args.n_bootstrap)
    if args.n_draws is not None:
        overrides["n_draws"] = int(args.n_draws)
    if args.weak_mode_policy is not None:
        overrides["weak_mode_policy"] = args.weak_mode_policy
    if args.maxiter is not None:
        overrides["maxiter"] = int(args.maxiter)
    if args.bounded:
        overrides["bounded"] = True
    if args.settle:
        overrides["settle"] = True
    if args.ftol is not None:
        overrides["ftol"] = float(args.ftol)
    if args.probe_negative:
        overrides["probe_negative"] = int(args.probe_negative)
    if args.drift_spectrum:
        overrides["drift_spectrum"] = True
    if args.drift_settle:
        overrides["drift_settle"] = True
    if args.drift_marginal:
        overrides["drift_marginal"] = True
    if args.covariance_drift:
        overrides["covariance_drift"] = True
    if args.no_correct:
        overrides["correct"] = False
    if args.checkpoint_dir is not None:
        overrides["checkpoint_dir"] = str(args.checkpoint_dir)
    if args.lambda_penalty is not None:
        # A spec value, not an uncertainty one, so it is applied to the plan.
        for spec in plan:
            spec["lambda_penalty"] = float(args.lambda_penalty)
        print(f"lambda_penalty overridden: {args.lambda_penalty}", flush=True)
    # Both are model shape rather than uncertainty settings, so they go onto the
    # plan beside lambda_penalty.  ``is_done`` keys on the uncertainty dict, so a
    # tree fitted under one drift model would otherwise be counted finished for
    # another: pass --force when changing either.
    if args.drift_model is not None:
        for spec in plan:
            spec["drift_model"] = str(args.drift_model)
        print(f"drift_model overridden: {args.drift_model}", flush=True)
    if args.drift_ell is not None:
        for spec in plan:
            spec["drift_ell"] = float(args.drift_ell)
        print(f"drift_ell overridden: {args.drift_ell}", flush=True)
    # The linear-step scale and the acuity clip, for the same reason and with the
    # same warning: ``is_done`` keys on the uncertainty dict, so a tree fitted
    # under one ceiling is counted finished under another.  Pass --force.
    for flag, field in (
        ("drift_linear_sigma_msh", "drift_linear_sigma_msh"),
        ("threshold_lo_msh", "threshold_lo_msh"),
        ("threshold_hi_msh", "threshold_hi_msh"),
    ):
        value = getattr(args, flag)
        if value is not None:
            for spec in plan:
                spec[field] = float(value)
            print(f"{field} overridden: {value}", flush=True)
    for flag, field in (
        ("optimizer", "optimizer"),
        ("maxcor", "maxcor"),
    ):
        value = getattr(args, flag)
        if value is not None:
            for spec in plan:
                spec[field] = value
            print(f"{field} overridden: {value}", flush=True)
    for flag, field in (
        ("precondition", "precondition"),
        ("search_free", "search_free"),
        ("legacy_acf_index", "legacy_acf_index"),
        ("legacy_activity_weighting", "legacy_activity_weighting"),
    ):
        if getattr(args, flag):
            for spec in plan:
                spec[field] = True
            print(f"{field} overridden: True", flush=True)
    if args.freeze_drift:
        for spec in plan:
            spec["freeze_drift"] = True
        print("freeze_drift overridden: True", flush=True)
    if overrides:
        print(f"uncertainty overridden: {overrides}", flush=True)

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    progress = Progress(path=root / "progress.json", total=len(plan), label="step3 runs")
    progress.write()

    pending = [
        spec
        for spec in plan
        if args.force or not is_done(spec["name"], root=root, uncertainty=overrides)
    ]
    for spec in plan:
        if spec not in pending:
            progress.record(skipped=1)
    print(f"{len(pending)} of {len(plan)} runs to do", flush=True)

    failures: list[str] = []
    if args.jobs <= 1:
        for spec in pending:
            try:
                execute(
                    spec,
                    config,
                    root=root,
                    quick=args.quick,
                    uncertainty_overrides=overrides,
                )
                progress.record(done=1)
            except Exception as error:  # noqa: BLE001 -- report and carry on
                failures.append(f"{spec['name']}: {error}")
                progress.record(failure=f"{spec['name']}: {error}")
            print(progress.summary(), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(
                    execute,
                    spec,
                    config,
                    root=root,
                    quick=args.quick,
                    uncertainty_overrides=overrides,
                ): spec
                for spec in pending
            }
            for future in as_completed(futures):
                spec = futures[future]
                try:
                    future.result()
                    progress.record(done=1)
                except Exception as error:  # noqa: BLE001
                    failures.append(f"{spec['name']}: {error}")
                    progress.record(failure=f"{spec['name']}: {error}")
                print(progress.summary(), flush=True)

    if failures:
        print("\nFAILURES:", flush=True)
        for line in failures:
            print(f"  {line}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
