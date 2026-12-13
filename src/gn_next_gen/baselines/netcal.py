"""Step 3's methods, in the one shape the Step 2 scorer already reads.

Two entries, sharing one likelihood and differing only in which pairwise kernel
they use:

``NetCal``
    Kernel A everywhere, Kernel B below the low-count threshold.  The step's
    product.
``NetCal-M``
    Kernel B everywhere.  The cross-check arm, kept because the equating section's
    standing advice is to "keep a Haberman-style linking of separately estimated
    pairwise calibrations as a diagnostic" and to "treat disagreement between the
    two as a misspecification signal".

**Everything is measured from the world under test, nothing from the frozen
reference.**  A benchmark realization has its own Sun: its own areas, its own
activity history, its own anchor calendar.  The detection grid and the activity
map are therefore built from that world's open ``reference_areas`` and its
anchor's own counts.  Borrowing the frozen RGO catalogue here would be reading an
answer off a different record, and would also be the exact mistake Step 2 measured
in UEA21 and GRP -- matching an observer against a library built over *another*
epoch, which is what makes their recovered acuity track era activity at
rho = -0.62 and -0.73.

This module reads only the open half of a realization.
``tests/test_benchmark_blindness.py`` fails if it so much as names the sealed one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gn_next_gen.baselines.base import CalibrationResult
from gn_next_gen.models import emissions as em
from gn_next_gen.models import network as nw
from gn_next_gen.models.activity_map import fit_activity_map_from_series

#: Threshold grid the detection table is tabulated on, in MSH.  Wider than the
#: published grids (A157 caps at 300 msd = 150 MSH) so that a pinned estimate is a
#: finding rather than an artifact of the cap -- Step 2 found both acuity methods
#: pinned at their ceiling for quiet-era observers.
#:
#: **Derived from the clip, and strictly wider than it.**  This used to be an
#: independent literal that happened to equal ``[THRESHOLD_LO_MSH,
#: THRESHOLD_HI_MSH]``, which made the agreement a coincidence maintained by
#: hand.  It also made the acuity clip look like the binding constraint when it
#: was not: ``emissions.bilinear`` clamps both its index and its interpolation
#: fraction, so outside the *grid* the gradient is identically zero no matter
#: what the clip does.  A fit could therefore have 70% of its observer-years on a
#: zero-gradient plateau -- measured, on one calibration world -- with the clip
#: counter reporting it and the grid silently causing it.
#:
#: Padding the grid past the clip makes the clip the only saturation in the
#: chain, so ``count_clipped_slots`` measures the thing it names.
THRESHOLD_GRID_PAD = 1.2

THRESHOLD_GRID = np.exp(
    np.linspace(
        np.log(nw.THRESHOLD_LO_MSH / THRESHOLD_GRID_PAD),
        np.log(nw.THRESHOLD_HI_MSH * THRESHOLD_GRID_PAD),
        120,
    )
)


def law_survey_for(threshold_msh: float) -> str:
    """Which frozen survey's law supplies the parametric extrapolation branch.

    Inferred from the anchor threshold rather than passed in, so the method runs
    through Step 2's existing ``run_baselines.py`` with no change to its signature:
    ``--methods NetCal NetCal-M`` is the whole integration.  The anchor threshold
    *is* a survey's own completeness floor (ADR-009), so it identifies the survey.
    """
    from gn_next_gen.io.reference import CORE_FIVE
    from gn_next_gen.reference.area_law import load_upstream_parameters

    best, distance = "rgo", np.inf
    for survey in CORE_FIVE:
        try:
            own = float(load_upstream_parameters(survey).threshold_msh)
        except KeyError:
            continue
        gap = abs(own - float(threshold_msh))
        if gap < distance:
            best, distance = survey, gap
    return best


def _prepare(
    observations: pd.DataFrame,
    reference_areas: pd.DataFrame,
    reference_threshold_msh: float,
    reference_station: int,
    *,
    area_column: str = "area_msh",
    survey: str = "benchmark",
    law_survey: str = "rgo",
):
    """Detection grid and activity map, both measured on this world's own data."""
    catalogue = em.catalogue_from_areas(reference_areas, area_column=area_column, name=survey)
    detection = em.build_detection_grid(
        survey,
        catalogue=catalogue,
        law_survey=law_survey,
        reference_threshold_msh=float(reference_threshold_msh),
        thresholds=THRESHOLD_GRID,
        source="empirical",
    )
    anchor = observations[observations["station"] == reference_station]
    counts = pd.DataFrame(
        {
            "date_ord": anchor["date_ord"].to_numpy(),
            "n_groups": anchor["groups"].to_numpy(),
        }
    )
    activity_map = fit_activity_map_from_series(
        counts,
        catalogue.activity,
        survey=survey,
        threshold_msh=float(reference_threshold_msh),
    )
    return detection, activity_map, catalogue


def calibrate_netcal(
    observations: pd.DataFrame,
    *,
    graph=None,
    reference: int = nw.ANCHOR_STATION,
    reference_areas: pd.DataFrame | None = None,
    reference_threshold_msh: float = 30.0,
    seed: int = 0,
    kernel: str = "hybrid",
    name: str = "NetCal",
    metadata: pd.DataFrame | None = None,
    fingerprint_weight: float = 1.0,
    lambda_penalty: float = nw.LAMBDA_PENALTY,
    drift_log_sigma_mean: float = nw.DRIFT_LOG_SIGMA_MEAN,
    n_outer: int = 3,
    n_bootstrap: int = 100,
    n_draws: int = 200,
    maxiter: int = 500,
    correct: bool = True,
    ensemble: str = "corrected",
    bounded: bool = False,
    settle: bool = False,
    ftol: float | None = None,
    probe_negative: int = 0,
    drift_spectrum: bool = False,
    drift_settle: bool = False,
    covariance_drift: bool = False,
    freeze_drift: bool = False,
    drift_model: str = "walk",
    drift_ell: float = nw.DRIFT_ELL_YEARS,
    optimizer: str = "L-BFGS-B",
    maxcor: int | None = None,
    precondition: bool = False,
    search_free: bool = False,
    checkpoint_dir: object | None = None,
    survey: str = "benchmark",
    law_survey: str | None = None,
    area_column: str = "area_msh",
    **_kwargs,
) -> CalibrationResult:
    """Run the concurrent network calibration and return the scorer's shape."""
    fit = fit_netcal(
        observations,
        graph=graph,
        reference=reference,
        reference_areas=reference_areas,
        reference_threshold_msh=reference_threshold_msh,
        seed=seed,
        kernel=kernel,
        name=name,
        metadata=metadata,
        fingerprint_weight=fingerprint_weight,
        lambda_penalty=lambda_penalty,
        drift_log_sigma_mean=drift_log_sigma_mean,
        n_outer=n_outer,
        n_bootstrap=n_bootstrap,
        n_draws=n_draws,
        maxiter=maxiter,
        correct=correct,
        ensemble=ensemble,
        bounded=bounded,
        settle=settle,
        ftol=ftol,
        probe_negative=probe_negative,
        drift_spectrum=drift_spectrum,
        drift_settle=drift_settle,
        covariance_drift=covariance_drift,
        freeze_drift=freeze_drift,
        drift_model=drift_model,
        drift_ell=drift_ell,
        optimizer=optimizer,
        maxcor=maxcor,
        precondition=precondition,
        search_free=search_free,
        checkpoint_dir=checkpoint_dir,
        survey=survey,
        law_survey=law_survey,
        area_column=area_column,
        **_kwargs,
    )
    observers = fit.observers.copy()
    for column in ("factor", "factor_sd", "recovered_threshold_msh", "n_hops", "reached"):
        if column not in observers.columns:
            observers[column] = np.nan
    return CalibrationResult(
        series=fit.series,
        observers=observers,
        name=name,
        meta={**fit.meta, "passes": fit.passes, "seed": seed},
    )


def fit_netcal(
    observations: pd.DataFrame,
    *,
    graph=None,
    reference: int = nw.ANCHOR_STATION,
    reference_areas: pd.DataFrame | None = None,
    reference_threshold_msh: float = 30.0,
    seed: int = 0,
    kernel: str = "hybrid",
    name: str = "NetCal",
    metadata: pd.DataFrame | None = None,
    fingerprint_weight: float = 1.0,
    lambda_penalty: float = nw.LAMBDA_PENALTY,
    drift_log_sigma_mean: float = nw.DRIFT_LOG_SIGMA_MEAN,
    n_outer: int = 3,
    n_bootstrap: int = 100,
    n_draws: int = 200,
    maxiter: int = 500,
    correct: bool = True,
    ensemble: str = "corrected",
    bounded: bool = False,
    settle: bool = False,
    ftol: float | None = None,
    probe_negative: int = 0,
    drift_spectrum: bool = False,
    drift_settle: bool = False,
    covariance_drift: bool = False,
    freeze_drift: bool = False,
    drift_model: str = "walk",
    drift_ell: float = nw.DRIFT_ELL_YEARS,
    optimizer: str = "L-BFGS-B",
    maxcor: int | None = None,
    precondition: bool = False,
    search_free: bool = False,
    checkpoint_dir: object | None = None,
    legacy_acf_index: bool = False,
    legacy_activity_weighting: bool = False,
    survey: str = "benchmark",
    law_survey: str | None = None,
    area_column: str = "area_msh",
    **_kwargs,
) -> nw.NetworkFit:
    """The same fit, returning the **whole** ``NetworkFit`` instead of the scorer's view.

    ``CalibrationResult`` carries ``series``, ``observers`` and ``meta`` and drops
    ``inputs``, ``theta``, ``layout`` and ``static``.  That is the right shape for
    scoring and the wrong one for anything that has to evaluate the objective
    again afterwards -- a per-slot acuity table, a Hessian, or a comparison
    against a parameter vector built from a world's sealed truth.  Those all
    needed the full object, and before this existed the only way to get one on a
    benchmark world was to re-implement ``_prepare`` at the call site.
    """
    if reference_areas is None or reference_areas.empty:
        raise ValueError(
            "the network calibration needs the anchor's area catalogue to measure "
            "detection from; it cannot borrow the frozen reference"
        )
    if law_survey is None:
        law_survey = law_survey_for(reference_threshold_msh)
    detection, activity_map, catalogue = _prepare(
        observations,
        reference_areas,
        reference_threshold_msh,
        reference,
        area_column=area_column,
        survey=survey,
        law_survey=law_survey,
    )
    fit = nw.calibrate_network(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=int(reference),
        name=name,
        kernel=kernel,
        metadata=metadata,
        graph=graph,
        catalogue=catalogue,
        fingerprint_weight=fingerprint_weight,
        lambda_penalty=lambda_penalty,
        drift_log_sigma_mean=drift_log_sigma_mean,
        n_outer=n_outer,
        n_bootstrap=n_bootstrap,
        n_draws=n_draws,
        maxiter=maxiter,
        correct=correct,
        ensemble=ensemble,
        bounded=bounded,
        settle=settle,
        ftol=ftol,
        probe_negative=probe_negative,
        drift_spectrum=drift_spectrum,
        drift_settle=drift_settle,
        covariance_drift=covariance_drift,
        # **Both halves, or it does nothing.**  This signature's ``**_kwargs``
        # swallows anything it does not name, so a keyword added here and not to
        # the call below would be accepted by every caller and silently ignored --
        # and a frozen-drift arm that quietly ran free would look like a result.
        freeze_drift=freeze_drift,
        drift_model=drift_model,
        drift_ell=drift_ell,
        optimizer=optimizer,
        maxcor=maxcor,
        precondition=precondition,
        search_free=search_free,
        checkpoint_dir=checkpoint_dir,
        # The two step-3-24 bug-compatibility switches.  Named here as well as in
        # the signature for the reason the comment above gives: ``**_kwargs`` would
        # otherwise accept them from every caller and drop them, and an arm that
        # quietly ran corrected would look like a null result.
        legacy_acf_index=legacy_acf_index,
        legacy_activity_weighting=legacy_activity_weighting,
        seed=seed,
        # The benchmark path hands in a prebuilt ``graph``, so ``calibrate_network``
        # ignores these three; they are forwarded for a direct caller that passes
        # knobs without one, which would otherwise have them silently swallowed by
        # ``**_kwargs``.  The structural ensemble does *not* rely on this -- it
        # perturbs the graph in ``run_baselines.run_cell`` before the method is
        # called at all.
        **{
            key: value
            for key, value in (
                ("day_tolerance", _kwargs.get("day_tolerance")),
                ("min_overlap_days", _kwargs.get("min_overlap_days")),
                ("min_distinct_values", _kwargs.get("min_distinct_values")),
            )
            if value is not None
        },
    )
    return fit


def calibrate_netcal_marginal(observations: pd.DataFrame, **kwargs) -> CalibrationResult:
    """``NetCal-M``: Kernel B everywhere, the misspecification cross-check."""
    kwargs.setdefault("name", "NetCal-M")
    kwargs["kernel"] = "marginal"
    return calibrate_netcal(observations, **kwargs)


def calibrate_netcal_naive(observations: pd.DataFrame, **kwargs) -> CalibrationResult:
    """``NetCal-H``: the same fit, with its ensemble drawn from ``H^-1``.

    Not a method anyone should use -- the uncorrected composite likelihood is 3.5x
    too narrow on a real network (§7) -- but the arm that *prices* the correction.
    The Step 3 spec asks for coverage "under ``H^-1`` and under ``V``" and only the
    second was ever run, so "the Godambe correction was necessary" has been an
    argument from a small-network measurement rather than a benchmark result.

    It re-fits rather than reusing the one fit's two covariances, which is
    wasteful: ``Correction`` carries both, so one job could emit two cells.  One
    cell per method is what makes the grid resumable and what keeps a cell's files
    attributable to a single registered name, and that is worth more here than the
    compute.
    """
    kwargs.setdefault("name", "NetCal-H")
    kwargs["ensemble"] = "naive"
    return calibrate_netcal(observations, **kwargs)


def calibrate_netcal_drift_cov(observations: pd.DataFrame, **kwargs) -> CalibrationResult:
    """``NetCal-D``: the same fit, with the drift block inside the sandwich.

    Production builds its covariance over ``level_block_indices`` alone, so the
    ~4,170 drift parameters sit outside the ensemble's covariance and cannot widen
    an interval.  This is the arm that prices putting them in.

    **Why a registered name rather than the flag.**  ``run_baselines.py
    --covariance-drift`` applies to every method in the run, so one job cannot
    carry one arm with it and one without -- and the 2026-12-02 re-score that used
    the flag compared its cells against released ones fitted three weeks earlier on
    another device, which is the comparison ADR-013 rule 3 exists to forbid.  With
    the arm registered, ``NetCal`` and ``NetCal-D`` refit together under one tag.

    Like ``NetCal-H`` it is an arm, not a method: it is fitted under its own tag,
    stays out of ``headline.csv`` and never joins the acceptance card.
    """
    kwargs.setdefault("name", "NetCal-D")
    kwargs["covariance_drift"] = True
    return calibrate_netcal(observations, **kwargs)
