"""Calibrate every observer at once, over the whole overlap graph.

This is Approach 2 of the assessment: replace backbone and shortest-path chaining
with **one concurrent fit** of all observer parameters.  The thing being replaced
is explicit in the code it replaces -- ``baselines.base.chain_from_reference`` runs
Dijkstra and carries the anchor's scale along a single cheapest path, which is
"precisely the chained-calibration limiting case the joint model generalises, and
precisely why its error grows with effective resistance".

Why concurrent wins, in one line of algebra that is the project's own derivation
rather than a quoted result: in log space each overlap is ``y_ij = a_i - a_j + e``,
the weighted least-squares covariance is the pseudo-inverse of the graph Laplacian,
so ``Var(a_i - a_j)`` is the effective resistance, parallel paths combine like
parallel resistors, and a global solution is therefore never worse than the best
single chain.  SDSS measured the practical size of this: ubercalibration roughly
halved the scatter of the chain it replaced, whose "errors were dominated by the
Photometric Telescope (PT) based calibration method".

The three terms
---------------
**Pairwise, Kernel A (``pair_conditional``).**  With ``y_o,t ~ Poisson(r_o(t) L_t)``,
conditioning on a matched pair's total eliminates the latent daily level exactly::

    y_a | (y_a + y_b) = n  ~  BetaBinom(n, r_a / (r_a + r_b), kappa(dt))

"a Bradley-Terry likelihood with ``L_t`` eliminated, so overlap days are literally
match results" (*derived*).  No prior on the latent count, no nuisance to profile,
and the Fisher information of the resulting system **is** the graph Laplacian, so
the resistance diagnostics describe the fit rather than merely accompanying it.

``kappa(dt)`` is the lifetime-based decorrelation the spec asks for, in place of the
+/-2-day "simultaneous" assumption that ``reuse_map.md`` puts on the Drop list.  It
comes from the reference's **own measured** autocorrelation (Step 1 f07, with its
13-day transit trough and 27-day recurrence bump): at ``dt = 0`` the kernel is a
plain binomial, and a lag is honestly overdispersed rather than silently equated.

**What Kernel A can and cannot identify.**  It constrains the *rate ratio*
``r_o = k_o * (1 + s_o)`` and not ``k_o`` and the split rate ``s_o`` separately,
because a Bradley-Terry likelihood sees only rates.  That is not a defect to hide:
splitting and coarse acuity genuinely produce the same mean, and only the *shape*
of the count distribution tells them apart.  Kernel B and the occupancy term are
what carry that shape, and the ``w``-ablation measures how much it is worth.

**Pairwise, Kernel B (``pair_marginal``).**  The exact marginalization,

::

    P(y_b | y_a, dt) = sum_N P(y_b | N, theta_b) P(N | y_a, dt, theta_a)

over the emission tables of :mod:`gn_next_gen.models.emissions`.  It exists because
the conditional-binomial reduction is documented to break "for nonlinear threshold
effects ... and **at low activity, where zeros dominate**" -- which is the Maunder
Minimum, the era this step has to reach.  Kernel A is the default, Kernel B takes
over below a stated count and runs everywhere in the ``NetCal-M`` arm, and the
disagreement between them is a reported deliverable: the equating section's advice
is to "treat disagreement between the two as a misspecification signal".

**The latent level, and what connects observers who never met.**  Kernel A
eliminates ``L_t``, so it says nothing about the absolute level; the level comes
from the anchor, where ``k_ref = 1`` exactly by construction (ADR-003).  For an
observer with no usable edge, nothing pairwise applies at all, and what identifies
it is the requirement that the activity level it implies be *continuous* with the
level implied by the observers around it -- a penalized spline in ``log L(t)``.
This is the satellite lesson in GN form: "A latent G(t) in a Bayesian model is the
radiative-transfer transfer standard, so exact overlaps become unnecessary wherever
the latent-process prior is credible across gaps."  The research notes attach the
matching warning, and it is carried into the results doc rather than buried:
"**Disconnected eras can each float independently unless a smoothness or physical
prior on G(t) ... ties them. That prior then becomes the dominant source of
information. It must be stated explicitly and tested in sensitivity runs.**"

**Drift.**  Uto (2023)'s Markov severity prior, with its measured hyperparameters:
``log T_{o,y} = log T_{o,y-1} + sigma_o z``, ``log sigma_o ~ N(mu_sigma, 1)`` and
``mu_sigma = -2`` recommended.  Uto measured RMSE gains in every simulated
condition, growing "as data per parameter shrank" -- which is the 17th century --
and measured the sensitivity this step must report: ``mu_sigma = -5`` over-shrinks
real change and ``mu_sigma = 0`` is unstable.  Careers are **not** cut at detected
breaks: "every cut ... raises effective resistance and lets real change leak away",
and a random segmentation already explains about half the break variance.
"""

from __future__ import annotations

import datetime as dt
import time
import warnings
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.special import gammaln, logsumexp

jax.config.update("jax_enable_x64", True)

from gn_next_gen.graph.overlap import (  # noqa: E402
    OverlapGraph,
    PairTable,
    build_overlap_graph,
    decimal_year,
    pair_table,
)
from gn_next_gen.models.activity_map import ActivityMap, smooth_counts  # noqa: E402
from gn_next_gen.models.emissions import (  # noqa: E402
    MAX_COUNT,
    DetectionGrid,
    bilinear,
)

#: Smallest and largest acuity threshold the fit will consider, in MSH.  Wider than
#: the published grids (A157 caps at 300 msd = 150 MSH) so a pinned estimate is a
#: finding rather than an artifact of the bound -- Step 2 found both acuity methods
#: pinned at their 300 MSH ceiling for quiet-era observers.
#:
#: **These are defaults, not the clip.**  The clip a fit applies lives on
#: :class:`ParameterLayout`, so a run can set it and ``meta.json`` can record it;
#: these two constants are only what a layout falls back to.  Before 2026-12-13
#: the ceiling *was* the clip, read straight out of ``log_rate_ratio``, and no run
#: could vary it or report it.
#:
#: **The ceiling moved 500 -> 200 on 2026-12-13.**  On the record it binds on
#: almost nothing -- R1 has one observer above 200 MSH, R2 four, R3 five -- so at
#: 500 it mostly gave the optimizer room to wander.  It is not free: across the 73
#: benchmark worlds **1.66%** of station-days plant a true threshold above 200
#: against **0.144%** above 500, so an 11x larger share of planted truth has no
#: parameter vector that reaches it.  :func:`~gn_next_gen.benchmark.scenarios.representability`
#: is what measures that, and ADR-016 is the decision.
THRESHOLD_LO_MSH = 1.0
THRESHOLD_HI_MSH = 200.0

#: The drift scale the pairs measure, **in log count**.
#:
#: The variogram of the pairwise log count-ratio against year lag separates drift
#: from sampling noise by shape -- noise sets the intercept, drift sets the slope
#: -- so this comes from no optimizer, no mode and no Hessian.  1,506 overlapping
#: pairs over 40,299 edge-years give ``-3.42`` (95% CI [-3.46, -3.38]); all 48
#: cut-off variants land in [-3.83, -3.24].
#:
#: **Not comparable to** :data:`DRIFT_LOG_SIGMA_MEAN`, which is in log acuity
#: *threshold*.  Converting needs ``d log k / d log T``
#: (:mod:`gn_next_gen.models.detection_elasticity`).  Report 15 declared this
#: value without it; ADR-014 is the rule that followed.
DRIFT_LOG_SIGMA_MEASURED = -3.42

#: The declared per-observer drift scale, ``log sigma_o``, in log acuity threshold.
#:
#: **-2.5 since 2026-12-04.** Two conversions of the pair measurement, run on
#: four fits, give five readings spanning -2.03 to -2.54; four of them sit within
#: 0.045 of -2.5, and the spread is the convergence problem arriving through the
#: thresholds, not the conversion's (report 18).
#: It was -2.0 before, from Uto (2023) on essay raters, and briefly -3.4 that
#: same day from the unconverted measurement.
#:
#: **Every Step 3 number on record was fitted at -2.0 or -3.4**; a run's
#: ``lineage.json`` carries the digest that tells them apart.
#:
#: The measurement is modern -- the interquartile range of its edge-years is
#: 1983-2000 and 2.3% fall before 1900 -- so declaring it for 1610-present is an
#: extrapolation, and ``drift_prior`` stays a released sensitivity.  Common-mode
#: drift cancels in a pair ratio and is not identified from sunspot data at all.
#:
#: The sd is used only by the ``marginal`` drift model, which fits
#: ``log sigma_o``; every other model pins the scale here.
DRIFT_LOG_SIGMA_MEAN = -2.5
DRIFT_LOG_SIGMA_SD = 1.0

#: The drift scale per sqrt(year), **declared rather than fitted**.
#:
#: Fitting it is not an option: joint MAP is exactly invariant under
#: ``(sigma, zeta) -> (c*sigma, zeta/c)``, and both marginal routes peak at the
#: declared value even on a world with no drift (report 13, T2 = 1.00x).  Fixing
#: it removes that ridge exactly -- there is no parameter left to slide along.
#: A centred parameterization was considered and rejected: its joint MAP sets
#: ``sigma_o = exp(mu - n_o)``, passing the null test by switching the drift
#: block off.
#:
#: What the choice is worth is measured: four arms spanning [-3, -1.5] move the
#: series 9.71%, against 9.28% for a plain refit, so inside that range it is a
#: bound and not a lever (``docs/results/data/step3_drift_scale_range.csv``).
DRIFT_SIGMA = float(np.exp(DRIFT_LOG_SIGMA_MEAN))

#: The drift correlation length in years, for ``drift_model="ou"``.  **Declared,
#: with a measured lower bound and no upper one.**
#:
#: An Ornstein-Uhlenbeck prior is the walk with a finite correlation length: the
#: walk is the ``ell -> infinity`` limit, exactly, so the two nest and ``ell`` is
#: the only new quantity.  It exists because a walk's prior precision is
#: *singular* -- one flat direction per career, pinned today only by forcing
#: ``drift = 0`` at each career's first slot -- and every Step 3 arm is
#: unconverged at ``mode_grad_max`` 1e4-1e5.
#:
#: What the record says, from the committed overlap variogram
#: (``docs/results/data/step3_overlap_drift_points.csv``, 1,506 edges): fitting
#: ``V = a + 2s^2 (1 - exp(-tau/ell))`` against the walk's ``a + b*tau`` and a
#: trend's ``a + b*tau + c*tau^2`` wins on AIC under all three activity controls.
#: The weighted-RSS profile over ``ell`` reads 6.26x the minimum at 5 years,
#: 1.85x at 10, 1.32x at 13, 1.02x at 20, **1.00x at 25**, 1.07x at 40 and 1.26x
#: at 100.  So the record bounds ``ell`` from **below** and not from above: 20 is
#: the lower edge of the flat region and the conservative choice, not a
#: measurement, and nothing here licenses quoting it as one.
#:
#: Unlike :data:`DRIFT_LOG_SIGMA_MEAN`, this constant is safe from the error
#: ADR-014 was written for.  The count-to-threshold elasticity rescales the
#: variogram's *amplitude*, not its *lag axis*, so ``ell`` is invariant under the
#: conversion that voided the -3.4 declaration -- including under the
#: heterogeneous elasticity (0.03-1.2 across the detection table) that makes no
#: scalar conversion of the scale exist at all.
DRIFT_ELL_YEARS = 20.0

#: The declared drift scale for ``drift_model="linear_step"``, in **MSH per
#: sqrt(year)** -- a step in acuity itself, not in its logarithm.
#:
#: **Why the model offers a second drift space at all.**  Under the walk every
#: step is *proportional*: at ``DRIFT_SIGMA`` the 1-sd career-end move is 68% of
#: the base threshold for every observer alike, which on a 200 MSH observer is
#: +-136 MSH over forty years and on a 20 MSH observer +-13.6.  A step that is
#: constant in MSH is written in log coordinates as a state-dependent innovation
#: scale, ``sigma_o = sigma_lin / T_o``, so the state, the clip, the detection
#: table and the log-normal prior on the level are all untouched and only the
#: *step* changes.
#:
#: **It is per-observer heterogeneity with no new parameters.**  ADR-015 proposes
#: a hierarchical ``sigma_o`` and is blocked because ~355 free scales against an
#: exact identifiability ridge is worse than the homogeneity it fixes.  Here
#: ``sigma_o`` is a deterministic function of ``log_threshold``, a parameter
#: already in the vector: one declared scalar, nothing new to fit, and the
#: ``(sigma, zeta) -> (c*sigma, zeta/c)`` ridge stays closed because this is
#: declared.  It does **not** unblock ADR-015, which is about a fitted one.
#:
#: **Measured, not yet recovery-validated.**  4.48 is the pair variogram's
#: forward route on R1, converted through ``d log k / d T``
#: (:func:`~gn_next_gen.models.detection_elasticity.slope_msh`): ``mu_hat`` 1.500
#: [1.400, 1.600], so 4.48 MSH per sqrt-year [4.06, 4.95].  It is the *same*
#: route, record and noise model that set ``DRIFT_LOG_SIGMA_MEAN`` to -2.5
#: (report 18 section 6: measured counting floor plus the white year-level term).
#: Run under that noise model the log route reproduces -2.500 [-2.60, -2.40]
#: exactly, which is what says the conversion in MSH is reading the same thing in
#: different units and not a different thing.
#:
#: Two numbers to keep beside it.  The inverse route reads 2.0028, i.e. 7.41 MSH
#: per sqrt-year -- a gap of 0.503 in log units, against the log space's own
#: forward-inverse gap of 0.466, so the routes disagree by the same amount in
#: both spaces and the disagreement is the method's, not the space's.  And the
#: divisor spread (ADR-014 rule 3) is **1.86** p95/p5 in 1/MSH against **3.05**
#: dimensionless, which is the measured form of this parameterization's whole
#: claim: the per-MSH slope is the flatter divisor, so pooling costs less.
#:
#: **No released run may carry this number.**  ADR-014 rule 4's recovery was run
#: on 2026-12-13 against the linear-step ladder (L1-L4, null S7) and **did not
#: pass**: 3 of the 6 resolved rungs inside the 0.20 bar, 2 of 8 resolving
#: nothing, and G-F3's null reads above its own floor on one of two seeds.
#: 4.48's own rung recovers on both seeds (+0.000 and -0.200).  The linear
#: ladder does **not** measure better than the log one: 6 of 8 resolved against
#: 5 of 8, worst resolved error 0.387 against 0.336.  The gate fails in both
#: spaces and has since report 18, which is a verdict on the pair variogram as
#: an instrument, not on the parameterization.
#: ``docs/plans/step-3-25-linear-step-drift.md`` has the rung table.
DRIFT_LINEAR_SIGMA_MSH = 4.48

#: The floor in ``sigma_o = sigma_lin / max(T_o, floor)``, in MSH.
#:
#: Without it a sharp observer's scale diverges: at 5 MSH, ``sigma_o`` is
#: 0.64 per sqrt-year, a factor of 55 over a forty-year career, and the walk the
#: model intends as a gentle one becomes the opposite of gentle exactly where the
#: likelihood is least able to object -- ``|d log k / d log T|`` is 0.045 there,
#: so nothing in the data pushes back.
#:
#: 20 MSH is where ``|d log k / d T|`` peaks over the deployed table, so it is the
#: threshold below which a smaller ``T`` stops buying more observable drift; and
#: it is well below where the record's observers sit (R1's 5th percentile is
#: 28.6 MSH), so on the record the floor binds on nothing.  It is the prior that
#: reaches down to 6.8 MSH at its 5th percentile, which is why the floor exists.
DRIFT_LINEAR_T_FLOOR_MSH = 20.0

#: Where ``log_split`` is pinned, and why it is pinned at all.
#:
#: ``log r = log k(T) + log(1 + s)`` and Kernel A sees only ``r``.  So does Kernel
#: B, and so does the occupancy term: ``make_static`` builds the emission library
#: with ``split_values=[0.0]``, so **no term in the objective can separate the two**
#: -- the module docstring's claim that the shape terms do is false as implemented.
#: A noise-free fit measured exactly that: the split rate sat at its prior (0.0288
#: against a centre of 0.03, truth 0) while the acuity bent -0.096 to compensate.
#:
#: Pinned at **zero**, not at the prior centre: ``log(1.03) = 0.0296`` has to be
#: absorbed by ``log T``, and at ``|d log k / d log T| = 0.253`` that is a 0.117
#: shift in every recovered threshold -- a 12% systematic, the size of the drift
#: amplitudes this model is trying to measure.  At zero ``log r = log k`` exactly
#: and ``T_o`` is a well-defined estimand.  The sensitivity to the choice is
#: analytic and needs no refit: a frozen ``s`` translates every free observer's
#: ``log T`` by ``log(1+s) / |d log k / d log T|``.
#:
#: **That factor is now computed rather than quoted.**  This comment carried
#: ``~0.22`` from before the drift scale was ever measured, with nothing in the
#: package calculating it -- which is how report 15 came to convert a count-space
#: measurement into a threshold-space constant without it.
#: :func:`gn_next_gen.models.detection_elasticity.elasticity` differentiates the
#: deployed interpolant; over R1's 5,985 observer-year slots the n_days-weighted
#: median is **0.253** (IQR 0.217-0.328), so the old guess was close in the
#: middle of the population and nowhere else: the factor runs 0.03 at 5 MSH to
#: 1.2 at 350 (``docs/results/data/step3_drift_elasticity.csv``, report 18).
SPLIT_LOG_FROZEN = -50.0

#: Prior on each observer's base threshold, in log MSH.  Centred near the Step 2
#: generator's population (log-mean 35 MSH) and deliberately loose.
THRESHOLD_LOG_MEAN = float(np.log(35.0))
THRESHOLD_LOG_SD = 1.0

#: Prior on the split rate, on a log scale.
SPLIT_LOG_MEAN = float(np.log(0.03))
SPLIT_LOG_SD = 1.0

#: Second-difference penalty on the activity spline, per knot.  The weight that
#: decides how much of an isolated observer's signal is attributed to the observer
#: and how much to the Sun, so it is a declared sensitivity, not a constant.
LAMBDA_PENALTY = 20.0

#: Below this career-mean count a pair is handed to Kernel B, where the
#: conditional-binomial reduction is documented to break down.
LOW_COUNT_THRESHOLD = 2.0


# ---------------------------------------------------------------------------
# Assembled inputs
# ---------------------------------------------------------------------------


@dataclass
class NetworkInputs:
    """Everything the likelihood reads, indexed and ready for JAX.

    The observer-year is the unit: one acuity per observer per calendar year, which
    is the resolution the drift prior works at and the resolution that makes the
    pair table collapsible.
    """

    stations: np.ndarray
    years: np.ndarray
    slot_station: np.ndarray
    slot_year: np.ndarray
    slot_of: dict[tuple[int, int], int]
    station_slot_start: np.ndarray
    station_n_slots: np.ndarray
    pair_slot_a: np.ndarray
    pair_slot_b: np.ndarray
    pair_count_a: np.ndarray
    pair_count_b: np.ndarray
    pair_weight: np.ndarray
    pair_rho: np.ndarray
    pair_low_count: np.ndarray
    observations: pd.DataFrame
    obs_slot: np.ndarray
    anchor_station: int
    anchor_slots: np.ndarray
    detection: DetectionGrid
    activity: np.ndarray
    documented_breaks: np.ndarray
    graph: OverlapGraph
    meta: dict = field(default_factory=dict)

    @property
    def n_stations(self) -> int:
        return len(self.stations)

    @property
    def n_slots(self) -> int:
        return len(self.slot_station)

    @property
    def n_pairs(self) -> int:
        return len(self.pair_slot_a)


def reference_autocorrelation(
    counts: np.ndarray, max_lag: int, *, detrend_days: int = 91, legacy_index: bool = False
) -> np.ndarray:
    """Detrended autocorrelation of a daily count series, **indexed by lag from 0**.

    ``out[k]`` is the correlation at lag ``k`` days, so ``out[0]`` is exactly 1.0 and
    the array is the right shape to be read as ``acf[abs(pair_lag)]``.  That indexing
    is the whole contract: :func:`gn_next_gen.stats.discrepancy.autocorrelation`
    returns lags ``1..max_lag`` with no lag-0 entry, so the shift below is required
    and its absence is invisible -- see ``legacy_index``.

    An unmeasurable lag (fewer than 30 usable day pairs, or zero variance) gets
    **0.0**, not NaN and not 1.0: ``kappa = kappa0 / (1 - rho)``, so 0.0 is the most
    overdispersed the pair kernel offers and claims the least information (PI,
    2026-12-12).  A NaN here would reach ``pairwise_loglik_conditional`` and make the
    whole objective NaN; a 1.0 would send the pair down the plain-binomial branch and
    score it as exactly simultaneous.

    Detrending against a 91-day mean is what exposes the rotation structure rather
    than the solar cycle -- Step 1's f07 makes the point: the raw ACF "rides on the
    solar cycle", and only the detrended one shows the 13-day transit trough and
    the 27-day recurrence bump.  Here only the first few lags are used, since the
    day tolerance is small, but the same function serves a widened tolerance.

    Parameters
    ----------
    legacy_index
        Reproduce the off-by-one this function carried until 2026-12-12: the lags
        ``1..max_lag`` written into slots ``0..max_lag-1``, so every pair was given
        the correlation of the *next* lag up and the top lag fell back on 1.0.  On
        the real record that reached 27.0% of pair rows, 9.7% of them on the
        plain-binomial branch.  **For the step-3-24 correction arms only**, so the
        before/after runs at one code state; removed once that report ships.
        It reproduces the *indexing* only -- the 0.0 fallback above applies on both
        paths, because an arm that returns a NaN objective measures nothing.
    """
    from gn_next_gen.stats.discrepancy import autocorrelation

    values = np.asarray(counts, dtype=float)
    acf = autocorrelation(values, max_lag=max(max_lag, 1), detrend_days=detrend_days)
    out = np.ones(max_lag + 1)
    if legacy_index:
        usable = min(len(acf), max_lag + 1)
        out[:usable] = acf[:usable]
    else:
        usable = min(len(acf), max_lag)
        out[1 : 1 + usable] = acf[:usable]
    out[0] = 1.0
    out[1:] = np.nan_to_num(out[1:], nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -0.999, 1.0)


def build_inputs(
    observations: pd.DataFrame,
    *,
    detection: DetectionGrid,
    activity_map: ActivityMap,
    anchor_station: int,
    graph: OverlapGraph | None = None,
    pairs: PairTable | None = None,
    metadata: pd.DataFrame | None = None,
    day_tolerance: int | None = None,
    min_overlap_days: int | None = None,
    min_distinct_values: int | None = None,
    reference_counts: pd.DataFrame | None = None,
    legacy_acf_index: bool = False,
) -> NetworkInputs:
    """Index the network into observer-year slots and matched pairs.

    Parameters
    ----------
    observations
        Long format ``date_ord, station, groups``, **including** the anchor as a
        station of its own.  :func:`anchor_observations` builds that row set from
        the reference catalogue.
    metadata
        Optional ``station, date_ord, note`` -- documented career breaks (ADR-004).
        Only documented breaks get a free jump; undocumented ones are left to the
        random walk, which is what the paired Step 2 case studies measure.
    legacy_acf_index
        Reproduce the pre-2026-12-12 off-by-one in :func:`reference_autocorrelation`,
        which gave every pair the correlation of the next lag up.  Reaches
        ``pair_rho`` and therefore :func:`pairwise_loglik_conditional` only.  It
        exists so the step-3-24 correction arms run at one ``source_sha256``
        (ADR-013 rule 3), with ``make_static``'s ``legacy_activity_weighting`` as
        its disjoint counterpart; both are removed once that report ships.
    """
    required = {"date_ord", "station", "groups"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"observations is missing {sorted(missing)}")

    if graph is None:
        kwargs = {}
        if day_tolerance is not None:
            kwargs["day_tolerance"] = day_tolerance
        if min_overlap_days is not None:
            kwargs["min_overlap_days"] = min_overlap_days
        if min_distinct_values is not None:
            kwargs["min_distinct_values"] = min_distinct_values
        graph = build_overlap_graph(observations, **kwargs)

    # Keep only stations the graph kept, plus the anchor, so the parameter vector
    # has no entries nothing can constrain.
    keep = set(int(s) for s in graph.stations) | {int(anchor_station)}
    frame = observations[observations["station"].isin(keep)].copy()
    frame["year"] = np.floor(decimal_year(frame["date_ord"].to_numpy())).astype(np.int64)

    stations = np.sort(frame["station"].unique()).astype(np.int64)
    slots = (
        frame[["station", "year"]]
        .drop_duplicates()
        .sort_values(["station", "year"])
        .reset_index(drop=True)
    )
    slot_station = slots["station"].to_numpy(dtype=np.int64)
    slot_year = slots["year"].to_numpy(dtype=np.int64)
    slot_of = {
        (int(s), int(y)): i for i, (s, y) in enumerate(zip(slot_station, slot_year, strict=True))
    }
    starts = np.searchsorted(slot_station, stations, side="left")
    counts_per = np.searchsorted(slot_station, stations, side="right") - starts

    years = np.arange(int(slot_year.min()), int(slot_year.max()) + 1)

    # Activity level per calendar year, from the reference where it exists and from
    # the map elsewhere.  The outer loop overwrites this each pass.
    activity = np.full(len(years), np.nan)
    if reference_counts is not None:
        smoothed = smooth_counts(
            reference_counts["date_ord"].to_numpy(),
            reference_counts["n_groups"].to_numpy(),
        )
        by_year = (
            pd.DataFrame(
                {
                    "year": np.floor(decimal_year(smoothed.index.to_numpy())).astype(np.int64),
                    "gn": smoothed.to_numpy(),
                }
            )
            .groupby("year")["gn"]
            .mean()
        )
        aligned = by_year.reindex(years)
        activity = np.asarray(activity_map(aligned.to_numpy()), dtype=float)
    activity = np.where(np.isfinite(activity), activity, activity_map(np.array(1.0)))
    activity = np.clip(activity, detection.activity.min(), detection.activity.max())

    if pairs is None:
        pairs = pair_table(frame, graph, collapse=True)

    station_a, station_b = pairs.station_pairs()
    pair_station_a = station_a[pairs.edge]
    pair_station_b = station_b[pairs.edge]

    # Pack (station, year) into one sorted key and look both sides up with
    # searchsorted.  A dict lookup per row is 4.7M Python iterations on the real
    # network and was the single slowest thing in the assembly, at 15 s.
    year_base = int(slot_year.min())
    year_span = int(slot_year.max()) - year_base + 1

    def pack(station, year):
        return station.astype(np.int64) * year_span + (year.astype(np.int64) - year_base)

    slot_keys = pack(slot_station, slot_year)
    order = np.argsort(slot_keys, kind="stable")
    sorted_keys = slot_keys[order]

    def lookup(station, year):
        wanted = pack(np.asarray(station), np.asarray(year))
        position = np.searchsorted(sorted_keys, wanted)
        clamped = np.clip(position, 0, len(sorted_keys) - 1)
        found = sorted_keys[clamped] == wanted
        return order[clamped], found

    pair_slot_a, found_a = lookup(pair_station_a, pairs.year)
    if not found_a.all():
        raise AssertionError("observer a's slot must exist by construction")

    # Observer b's day can fall in the neighbouring year when the lag crosses a
    # year boundary.  Those rows fall back to b's own nearest year.
    pair_slot_b, found_b = lookup(pair_station_b, pairs.year)
    if not found_b.all():
        missing = np.flatnonzero(~found_b)
        station_first = {
            int(s): (int(starts[i]), int(counts_per[i])) for i, s in enumerate(stations)
        }
        for i in missing:
            start, length = station_first[int(pair_station_b[i])]
            available = slot_year[start : start + length]
            nearest = int(np.argmin(np.abs(available - int(pairs.year[i]))))
            pair_slot_b[i] = start + nearest

    acf = reference_autocorrelation(
        _anchor_daily(frame, int(anchor_station)),
        int(pairs.meta["tolerance"]),
        legacy_index=legacy_acf_index,
    )
    pair_rho = acf[np.abs(pairs.lag).astype(int)]

    career_mean = frame.groupby("station")["groups"].mean()
    low_a = career_mean.reindex(pair_station_a).to_numpy() < LOW_COUNT_THRESHOLD
    low_b = career_mean.reindex(pair_station_b).to_numpy() < LOW_COUNT_THRESHOLD
    pair_low_count = low_a | low_b

    obs_slot = np.array(
        [
            slot_of[(int(s), int(y))]
            for s, y in zip(frame["station"].to_numpy(), frame["year"].to_numpy(), strict=True)
        ],
        dtype=np.int64,
    )

    anchor_slots = np.flatnonzero(slot_station == int(anchor_station))

    documented = np.zeros(len(slot_station), dtype=bool)
    if metadata is not None and len(metadata):
        notes = metadata.copy()
        notes["year"] = np.floor(decimal_year(notes["date_ord"].to_numpy())).astype(np.int64)
        for station, year in zip(notes["station"], notes["year"], strict=True):
            key = (int(station), int(year))
            if key in slot_of:
                documented[slot_of[key]] = True

    return NetworkInputs(
        stations=stations,
        years=years,
        slot_station=slot_station,
        slot_year=slot_year,
        slot_of=slot_of,
        station_slot_start=starts,
        station_n_slots=counts_per,
        pair_slot_a=pair_slot_a,
        pair_slot_b=pair_slot_b,
        pair_count_a=pairs.count_a.astype(np.int64),
        pair_count_b=pairs.count_b.astype(np.int64),
        pair_weight=pairs.weight.astype(float),
        pair_rho=pair_rho,
        pair_low_count=pair_low_count,
        observations=frame,
        obs_slot=obs_slot,
        anchor_station=int(anchor_station),
        anchor_slots=anchor_slots,
        detection=detection,
        activity=activity,
        documented_breaks=documented,
        graph=graph,
        meta={
            "n_stations": len(stations),
            "n_slots": len(slot_station),
            "n_pair_rows": pairs.n_rows,
            "n_pair_observations": pairs.n_pairs,
            "pair_compression": pairs.meta.get("compression", 1.0),
            "tolerance": int(pairs.meta["tolerance"]),
            "low_count_rows": int(pair_low_count.sum()),
            "anchor_station": int(anchor_station),
            "anchor_slots": int(len(anchor_slots)),
            "acf": acf.tolist(),
            "year_lo": int(years.min()),
            "year_hi": int(years.max()),
        },
    )


def _anchor_daily(frame: pd.DataFrame, anchor_station: int) -> np.ndarray:
    """The anchor's own counts on a dense daily grid, for the ACF."""
    rows = frame[frame["station"] == anchor_station]
    if rows.empty:
        return np.zeros(1)
    days = rows["date_ord"].to_numpy(dtype=np.int64)
    lo, hi = int(days.min()), int(days.max())
    dense = np.full(hi - lo + 1, np.nan)
    dense[days - lo] = rows["groups"].to_numpy(dtype=float)
    return dense


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

#: Innovation scale allowed at a *documented* career break.  Metadata-documented
#: breaks get a free jump at this scale and no prior penalty; undocumented ones are
#: left to the random walk, which is what the paired Step 2 case studies
#: (``break-documented`` / ``break-undocumented``) exist to price -- documentation
#: was worth a factor of 2-3 to UEA21 and GRP.
BREAK_SCALE = 1.0

#: The acuity-trajectory shapes a fit may use.  See ``ParameterLayout.drift_model``.
DRIFT_MODELS = ("walk", "centred", "linear", "marginal", "ou", "linear_step")


@dataclass(frozen=True)
class ParameterLayout:
    """Where each block of parameters sits in the flat vector L-BFGS sees."""

    n_stations: int
    n_slots: int
    anchor_row: int
    reference_threshold_msh: float
    #: The acuity clip, in MSH: the interval ``log_rate_ratio`` confines every
    #: slot's ``log_T`` to, and the interval ``parameter_bounds`` hands L-BFGS for
    #: the ``log_threshold`` slice.  **The two have to agree** -- outside the clip
    #: the objective is exactly flat, so a bound wider than the clip manufactures
    #: a null curvature direction out of the optimizer wandering rather than out
    #: of the data.  Keeping both on the layout is what makes that agreement
    #: structural instead of a convention maintained by hand.
    #:
    #: It lives here, beside ``reference_threshold_msh``, because it describes the
    #: box the parameter vector lives in rather than anything about the data.
    threshold_lo_msh: float = THRESHOLD_LO_MSH
    threshold_hi_msh: float = THRESHOLD_HI_MSH
    #: Pin every drift innovation at zero for the whole fit, so each observer's
    #: acuity is one number for life.  This is the **re-maximized null** the
    #: excess-fit statistic needs and never had: ``drift_excess_fit`` zeroes
    #: ``zeta`` in a copy of the fitted vector without re-optimizing anything
    #: else, which prices the drift against a null whose levels were fitted *with*
    #: drift present.  On a benchmark world generated with ``drift_scale=0`` it is
    #: also the truth exactly, which is what makes the comparison readable without
    #: any appeal to curvature at a point nobody has shown to be a mode.
    freeze_drift: bool = False
    #: Which shape an observer's acuity trajectory is allowed to take.
    #:
    #: ``"walk"`` is the production model: one free innovation per observer-year,
    #: ~4,170 parameters on a benchmark world.  ``"linear"`` replaces it with a
    #: single rate per observer -- ``drift = trend_o * elapsed_years`` -- which is
    #: ~30 on the same world, and is the arm that separates *how many* drift
    #: parameters there are from *what shape* they can make.  Both are driftless
    #: at each career's first slot, and both leave the anchor pinned (ADR-003).
    #:
    #: ``"centred"`` is the walk again -- same innovations, same prior, same free
    #: parameter count -- measured from the career *mean* rather than the career
    #: start.  It changes no dimension and only one line of ``log_rate_ratio``,
    #: and it exists because the level-drift confounding the 2x2 factorial
    #: measured is first-order removable by exactly that re-centring.  It is a
    #: different model and not a different coordinate system: the prior rides on
    #: the coordinates, so ``d_eff`` and the gate's ``Z`` are **not** invariant
    #: under it.
    #:
    #: ``"linear_step"`` is the walk with the step measured in **MSH rather than
    #: in log MSH**: ``sigma_o = DRIFT_LINEAR_SIGMA_MSH / max(T_o, floor)``, so
    #: ``Delta log T = (sigma_lin / T) * zeta * sqrt(gap)`` is the log-coordinate
    #: form of ``Delta T = sigma_lin * zeta * sqrt(gap)``.  The state is still
    #: ``log T``, so the clip, the detection table and the prior on the level are
    #: the walk's unchanged; so are ``log_prior`` and ``drift_block_indices``,
    #: because ``zeta`` is still standard normal and the scale still lives in
    #: ``log_rate_ratio``.  It is the walk exactly when ``sigma_lin = sigma * T_o``
    #: per observer, which is the test that catches a wrong branch.
    #:
    #: ``T_o`` is the **career base** threshold, not the running one.  The exact
    #: form scales by ``T_{t-1}`` and so cannot be a ``cumsum`` of ``zeta`` -- it
    #: needs a ``scan``, and with it a new derivation of the run-start pinning.
    #: The approximation's error is bounded by the career's own drift range, which
    #: R1 reports as median 0.065 and p95 0.25 in log acuity.
    #:
    #: **What it changes structurally**: ``log_threshold`` now has a gradient path
    #: through the innovation scale, so the level and drift blocks are coupled in
    #: the *likelihood*.  The prior is untouched.  That coupling is a thing to
    #: measure, not to assume away.
    #:
    #: ``"ou"`` is the walk with a finite correlation length
    #: (:data:`DRIFT_ELL_YEARS`): ``d_k = exp(-gap/ell) d_{k-1} + s_k zeta_k``, so
    #: the walk is its ``ell -> infinity`` limit **exactly** and the two nest.  It
    #: exists because a walk's prior precision is singular -- one flat direction
    #: per career -- while OU's is not, and every Step 3 arm is unconverged.  It
    #: costs almost nothing: ``zeta`` stays standard normal, so ``log_prior`` and
    #: ``drift_block_indices`` are the walk's unchanged, and with them every
    #: downstream assumption that the drift block's prior is exactly the identity.
    #: Only ``log_rate_ratio`` branches.
    #:
    #: The rate lives in the ``log_drift_sigma`` slice, which is exactly
    #: ``n_stations`` wide and has been dead weight since the scale was declared
    #: rather than fitted (see :data:`DRIFT_SIGMA`): ``_unpack`` pins every entry
    #: to a constant and nothing reads it. Reusing it keeps the vector width,
    #: every bound and every checkpoint meaning what they did.
    drift_model: str = "walk"

    def __post_init__(self) -> None:
        # **A typo here is otherwise invisible.**  Every branch that reads this
        # field is written as ``if drift_model == "<name>" ... else <the walk>``,
        # so ``"centered"`` -- the American spelling of a model this project
        # spells ``"centred"`` -- would fit the walk, converge, and be reported
        # under the wrong arm's name.  Nothing downstream could catch it.
        if self.drift_model not in DRIFT_MODELS:
            raise ValueError(
                f"unknown drift_model {self.drift_model!r}; expected one of {DRIFT_MODELS}"
            )

    @property
    def size(self) -> int:
        return 3 * self.n_stations + self.n_slots + 1

    def slices(self) -> dict[str, slice]:
        n, m = self.n_stations, self.n_slots
        return {
            "log_threshold": slice(0, n),
            "log_split": slice(n, 2 * n),
            "log_drift_sigma": slice(2 * n, 3 * n),
            "zeta": slice(3 * n, 3 * n + m),
            "log_kappa0": slice(3 * n + m, 3 * n + m + 1),
        }


def layout_for(
    inputs: NetworkInputs,
    *,
    freeze_drift: bool = False,
    drift_model: str = "walk",
    threshold_lo_msh: float = THRESHOLD_LO_MSH,
    threshold_hi_msh: float = THRESHOLD_HI_MSH,
) -> ParameterLayout:
    anchor_row = int(np.flatnonzero(inputs.stations == inputs.anchor_station)[0])
    return ParameterLayout(
        n_stations=inputs.n_stations,
        n_slots=inputs.n_slots,
        anchor_row=anchor_row,
        reference_threshold_msh=float(inputs.detection.reference_threshold_msh),
        threshold_lo_msh=float(threshold_lo_msh),
        threshold_hi_msh=float(threshold_hi_msh),
        freeze_drift=bool(freeze_drift),
        drift_model=str(drift_model),
    )


def initial_parameters(inputs: NetworkInputs, layout: ParameterLayout) -> np.ndarray:
    """A starting vector: everyone at the prior mean, no drift, no splitting.

    Deliberately **not** symmetric in a way that can vanish a gradient.  Step 1
    recorded the matching trap for the two-class filter: starting both classes
    equal put the optimizer at a point where the gradient along their difference
    was exactly 0.0, "so L-BFGS returns the start unchanged and the two-class fit
    silently collapses".  Here the anchor is pinned and everyone else starts away
    from it, so no such point is reachable.
    """
    theta = np.zeros(layout.size)
    s = layout.slices()
    theta[s["log_threshold"]] = THRESHOLD_LOG_MEAN
    theta[s["log_split"]] = SPLIT_LOG_MEAN
    # Under ``drift_model="linear"`` this slice is a per-observer *trend*, not a
    # log scale, so its driftless start is 0 and not ``DRIFT_LOG_SIGMA_MEAN``.
    # Starting it at -2.0 would open every career at a rate of -2 in log acuity
    # per year, which is where the optimizer was being asked to begin.
    theta[s["log_drift_sigma"]] = 0.0 if layout.drift_model == "linear" else DRIFT_LOG_SIGMA_MEAN
    theta[s["zeta"]] = 0.0
    theta[s["log_kappa0"]] = np.log(5.0)
    return theta


def _unpack(theta, layout: ParameterLayout):
    s = layout.slices()
    log_threshold = theta[s["log_threshold"]]
    log_split = theta[s["log_split"]]
    log_drift_sigma = theta[s["log_drift_sigma"]]
    zeta = theta[s["zeta"]]
    log_kappa0 = theta[s["log_kappa0"]][0]

    # The anchor is pinned, not fitted: k_ref = 1 exactly, no drift, no splitting.
    # This is the one constraint that makes the absolute scale identified at all
    # (ADR-003); without it the whole system has an exact null mode, which is the
    # degeneracy SDSS calls "the zero point of the calibration ... exactly
    # degenerate".
    log_threshold = log_threshold.at[layout.anchor_row].set(jnp.log(layout.reference_threshold_msh))

    # **Two whole blocks are pinned, for the same reason the anchor is: no term in
    # the objective can see them.**  The split rate is invisible to every kernel
    # (SPLIT_LOG_FROZEN), and the drift scale is invisible because the likelihood
    # sees only ``sigma * zeta`` (DRIFT_SIGMA).  They stay in the vector at full
    # width so the layout, the checkpoints and every index set keep their meaning;
    # they are simply no longer free.  ``level_block_indices`` and
    # ``drift_block_indices`` drop them, because an exactly-null direction inside
    # a covariance block makes every inflation ratio NaN.
    log_split = jnp.full_like(log_split, SPLIT_LOG_FROZEN)
    if layout.drift_model == "linear":
        # Under the linear model this slice is not a scale at all -- it carries one
        # trend coefficient per observer -- so it must reach ``log_rate_ratio``
        # unpinned.  The anchor is still forced driftless, by the same ADR-003
        # argument that pins it under the walk.
        log_drift_sigma = log_drift_sigma.at[layout.anchor_row].set(0.0)
    elif layout.drift_model == "marginal":
        # **The slice goes back to being what its name says**, one drift scale per
        # observer, which is the thing :data:`DRIFT_SIGMA` records as unfittable at
        # joint MAP and obtainable only from the marginal likelihood.  It reaches
        # ``log_rate_ratio`` unpinned for the same reason the trend does.
        #
        # The anchor is parked at the prior mean rather than at -50.  Its
        # innovations are forced to zero inside ``log_rate_ratio`` whatever this
        # says, so the value cannot move the trajectory; parking it on the mean
        # keeps it off the prior's gradient, and ``log_prior`` masks it anyway.
        log_drift_sigma = log_drift_sigma.at[layout.anchor_row].set(DRIFT_LOG_SIGMA_MEAN)
    else:
        log_drift_sigma = jnp.full_like(log_drift_sigma, jnp.log(DRIFT_SIGMA))
        log_drift_sigma = log_drift_sigma.at[layout.anchor_row].set(-50.0)
    # And optionally a third, by request rather than by defect: the drift itself.
    # ``freeze_drift`` makes every observer's acuity one number for life, which is
    # the null hypothesis the drift is being tested against.  It is pinned here,
    # in the same place and the same way, so no caller can half-apply it: every
    # term of the objective reads ``zeta`` through this function.
    if layout.freeze_drift:
        zeta = jnp.zeros_like(zeta)
    return log_threshold, log_split, log_drift_sigma, zeta, log_kappa0


def log_rate_ratio(theta, inputs: NetworkInputs, layout: ParameterLayout, static):
    """``log r_o(y) = log k_o(y) + log(1 + s_o)`` for every observer-year slot.

    ``r`` and not ``k`` because that is what a Bradley-Terry likelihood sees: a
    coarse observer and a splitting observer with the same mean are the same thing
    to Kernel A.  The split rate is identified only through the shape terms.
    """
    log_threshold, log_split, log_drift_sigma, zeta, _ = _unpack(theta, layout)

    # **A declared scale, gap-scaled.**  ``sigma`` is no longer read from theta --
    # see DRIFT_SIGMA for the ridge that forced that.  ``sqrt(gap)`` because the
    # walk runs in elapsed years and a slot grid built from observing years has
    # holes: without it a ten-year career interruption is priced as one year, and
    # the benchmark generator already draws N(0, sigma*sqrt(elapsed)), so the
    # annual coarse-graining is exact rather than an approximation.
    if layout.drift_model == "marginal":
        # **One scale per observer, read from theta instead of declared.**  The
        # gap scaling is unchanged, so this arm differs from the walk in exactly
        # one thing: whether ``sigma`` is a constant or a parameter.  That is the
        # whole experiment, and keeping everything else identical is what makes
        # the two comparable.
        per_station = jnp.exp(log_drift_sigma)[static["slot_station_row"]]
        sigma = jnp.where(
            static["documented"],
            BREAK_SCALE,
            per_station * static["slot_gap_sqrt"],
        )
    elif layout.drift_model == "linear_step":
        # **A step in MSH, written in log coordinates.**  ``Delta T = s*zeta`` is
        # ``Delta log T = (s/T)*zeta``, so the whole of this arm is the division:
        # the state, the clip, the table and the prior are the walk's.
        #
        # ``T`` is the **career base** threshold and not the running one.  The
        # exact form would make the innovation depend on the accumulated drift,
        # which is a ``scan`` rather than the ``cumsum`` every other arm uses --
        # and the run-start pin below, which subtracts ``cumulative[run_start]``,
        # is only valid because the innovations do not depend on the trajectory.
        # The error is the career's own drift range, median 0.065 on R1.
        #
        # **The floor is not cosmetic.**  Without it ``sigma_o`` diverges as
        # ``T -> 0``, and it diverges exactly where ``|d log k / d log T|`` is
        # smallest, so the likelihood cannot object.  See the constant.
        base_threshold = jnp.maximum(jnp.exp(log_threshold), static["drift_linear_t_floor_msh"])
        per_station = (static["drift_linear_sigma_msh"] / base_threshold)[
            static["slot_station_row"]
        ]
        sigma = jnp.where(
            static["documented"],
            BREAK_SCALE,
            per_station * static["slot_gap_sqrt"],
        )
    elif layout.drift_model == "ou":
        # **The exact OU discretization, not sigma*sqrt(gap).**  Over a gap ``g``
        # an Ornstein-Uhlenbeck process accumulates innovation variance
        # ``sigma^2 * (ell/2) * (1 - exp(-2g/ell))``, which tends to
        # ``sigma^2 * g`` as ``ell -> infinity``.  Using the walk's ``sqrt(g)``
        # here instead would be the large-ell approximation and would break the
        # nesting the whole model rests on: at ell = 20 and a one-year gap the two
        # differ by 2.4%, which is not a rounding error on a 5,985-slot block.
        #
        # ``sigma`` keeps its meaning exactly -- the per-sqrt-year innovation
        # scale, :data:`DRIFT_SIGMA` -- so reports 15 and 18's measurement of it
        # is not invalidated by this model, only re-read where the same sigma
        # produces less *total* career drift.
        ell = static["drift_ell"]
        gap = static["slot_gap"]
        sigma = jnp.where(
            static["documented"],
            BREAK_SCALE,
            static["drift_sigma"] * jnp.sqrt(0.5 * ell * -jnp.expm1(-2.0 * gap / ell)),
        )
    else:
        sigma = jnp.where(
            static["documented"],
            BREAK_SCALE,
            static["drift_sigma"] * static["slot_gap_sqrt"],
        )
    # **The anchor's driftlessness now needs saying out loud.**  It used to be a
    # side effect of ``log_drift_sigma[anchor] = -50`` multiplying its ``zeta``;
    # with the scale declared and global, that pin multiplies nothing and the
    # anchor would quietly acquire a trajectory -- breaking ``k_ref = 1``, which
    # is the single constraint that makes the absolute scale identified (ADR-003).
    innovation = jnp.where(static["slot_station_row"] == layout.anchor_row, 0.0, sigma * zeta)
    if layout.drift_model == "linear":
        # One rate per observer, carried by the (otherwise dead) drift-sigma slice
        # and read straight out of ``_unpack``.  ``drift = trend * elapsed`` is
        # zero at each career's first slot by construction, which is the same pin
        # the walk gets by subtracting its run-start value -- so the two arms
        # share the identifiability fix and differ only in shape.
        # **Non-centred, exactly as ``zeta`` is.**  The rate is of order 0.03 while
        # its gradient carries a factor of elapsed years, so a raw parameterization
        # is badly scaled for L-BFGS -- measured: every cell of a ten-seed run
        # stopped with a drift-block gradient between 4 and 41, where the walk's
        # reached 0.5.  ``trend = scale * tau`` with ``tau ~ N(0, 1)`` puts both
        # arms on a unit prior and makes their gradients comparable, which is also
        # what makes the comparison between them a fair one.
        # ``static["drift_sigma"]`` and not the module constant: this branch read
        # :data:`DRIFT_SIGMA` directly until 2026-12-04, which made a declared-
        # scale sweep a **silent no-op** on the linear arm -- every value of
        # ``drift_log_sigma_mean`` fitted the same model and the arms differed
        # only by run-to-run noise.  The walk branch above already reads it from
        # ``static``; this is the same number by the same route.
        scale = static["drift_sigma"] / jnp.sqrt(static["station_career_years"])
        tau = jnp.where(jnp.arange(layout.n_stations) == layout.anchor_row, 0.0, log_drift_sigma)
        drift = (scale * tau)[static["slot_station_row"]] * static["slot_elapsed_years"]
    else:
        # Cumulative sum within each station's run of years: one global cumsum,
        # minus the value at the run's start.  The slots are sorted by
        # (station, year), which build_inputs guarantees.
        #
        # **The run start carries no innovation of its own.**  Subtracting
        # ``cumulative[run_start]`` and not
        # ``cumulative[run_start] - innovation[...]`` pins ``drift = 0`` at each
        # career's first slot.  The old form made that slot's ``zeta`` exactly
        # collinear with the career's ``log_threshold`` -- one flat direction per
        # observer, 507 of them on the real record, broken only by the priors and
        # counted as information by any curvature-based statistic.
        if layout.drift_model == "ou":
            # **The AR(1) recursion in closed form, so the single global cumsum
            # survives.**  Writing the recursion out,
            #
            #     d_k = phi_k d_{k-1} + s_k zeta_k ,  phi_k = exp(-gap_k / ell)
            #
            # and unrolling it inside one career gives
            #
            #     d_k = exp(-e_k/ell) * sum_{j<=k} exp(+e_j/ell) s_j zeta_j
            #
            # where ``e`` is years since that career's first slot.  So the whole
            # block is still one ``cumsum`` with the run-start value subtracted,
            # exactly as the walk below -- the only difference is the pair of
            # exponential weights.  Verified against a sequential scan at 4.2e-17
            # and against the walk at ell = 1e12 at 6.5e-9.
            #
            # **``slot_elapsed_years`` and not a global clock.**  ``e`` restarts at
            # zero in every career, so ``exp(+e/ell)`` tops out at about
            # ``exp(90/20)`` and the run-start subtraction still isolates each
            # career.  Measured from 1610 instead, the weight would reach
            # ``exp(416/20)`` ~ 1e9 and the cumsum would cancel catastrophically
            # for every early observer.
            #
            # The run start needs no special case, for the walk's reason: its own
            # innovation enters ``cumulative[run_start]`` and cancels in the
            # subtraction, so ``drift = 0`` there and ``drift_block_indices``
            # keeps the same exclusion.
            decay = static["slot_elapsed_years"] / static["drift_ell"]
            cumulative = jnp.cumsum(jnp.exp(decay) * innovation)
            drift = jnp.exp(-decay) * (cumulative - cumulative[static["slot_run_start"]])
        elif layout.drift_model == "centred":
            # **The same walk, re-centred on the career mean instead of its first
            # slot.**  A ramp centred on its career has zero mean, so to first
            # order it is orthogonal to a shift of that observer's
            # ``log_threshold`` -- which is exactly the confounding the 2x2
            # factorial measured as +3,640,120 nats of pure interaction.
            #
            # Three things fall out and none of them is a coincidence.  The global
            # cumsum's offset at the career's start cancels in the mean, so this
            # stays per-career without a second index.  The run-start innovation
            # is annihilated here too -- adding delta to a career's first step adds
            # delta to every one of its cumulative values, which the mean removes
            # exactly as the run-start subtraction did -- so ``drift_block_indices``
            # keeps the same exclusion and the model has the *same free parameter
            # count* as the walk.  And the prior is untouched: ``zeta`` is still
            # standard normal, so ``log_prior`` needs no branch.
            #
            # **It is still a different model, not a different coordinate
            # system.**  The prior rides on the coordinates, so ``d_eff`` is not
            # invariant under this and neither is the gate's ``Z``.
            # ``drift_excess_fit`` records why that matters: a centred
            # parameterization can flatten the ridge by making the block unable to
            # express drift at all, which fixes nothing.  Any arm using this must
            # be held to recovering real drift on a world that has some.
            cumulative = jnp.cumsum(innovation)
            totals = jnp.zeros(layout.n_stations).at[static["slot_station_row"]].add(cumulative)
            drift = cumulative - (totals / static["station_slot_count"])[static["slot_station_row"]]
        else:
            cumulative = jnp.cumsum(innovation)
            drift = cumulative - cumulative[static["slot_run_start"]]

    log_T = jnp.clip(
        log_threshold[static["slot_station_row"]] + drift,
        float(np.log(layout.threshold_lo_msh)),
        float(np.log(layout.threshold_hi_msh)),
    )
    log_k = bilinear(
        static["log_threshold_grid"],
        static["activity_grid"],
        static["log_k_table"],
        log_T,
        static["slot_activity"],
    )
    log_r = log_k + jnp.log1p(jnp.exp(log_split))[static["slot_station_row"]]
    return log_r, log_T


def _betaln(a, b):
    return gammaln(a) + gammaln(b) - gammaln(a + b)


def pairwise_loglik_conditional(log_r, inputs_static):
    """Kernel A: beta-binomial on each matched pair's own total.

    The latent daily level cancels exactly, so this term is informative about the
    *ratio* of two observers' rates and silent about the level -- which is why the
    anchor, and not this term, sets the scale.
    """
    y_a = inputs_static["count_a"]
    y_b = inputs_static["count_b"]
    n = y_a + y_b
    weight = inputs_static["weight"]
    rho = inputs_static["rho"]
    kappa0 = inputs_static["kappa0"]

    r_a = jnp.exp(log_r[inputs_static["slot_a"]])
    r_b = jnp.exp(log_r[inputs_static["slot_b"]])
    p = jnp.clip(r_a / (r_a + r_b), 1e-9, 1.0 - 1e-9)

    combinatorial = gammaln(n + 1.0) - gammaln(y_a + 1.0) - gammaln(y_b + 1.0)
    binomial = combinatorial + y_a * jnp.log(p) + y_b * jnp.log1p(-p)

    # Overdispersion grows as the lag decorrelates the two observers' Suns.
    spread = jnp.clip(1.0 - rho, 0.0, 1.0)
    kappa = kappa0 / jnp.maximum(spread, 1e-12)
    alpha = p * kappa
    beta = (1.0 - p) * kappa
    overdispersed = combinatorial + _betaln(y_a + alpha, y_b + beta) - _betaln(alpha, beta)

    # dt = 0 is a plain binomial; a lag is honestly overdispersed.  Both branches
    # are evaluated and selected, rather than pushing kappa to infinity, because
    # differencing two very large gammaln values loses the precision the float64
    # accumulation exists to protect.
    term = jnp.where(spread <= 1e-12, binomial, overdispersed)
    term = jnp.where(n > 0, term, 0.0)
    resample = inputs_static["year_weight"][inputs_static["pair_year"]]
    return jnp.sum(weight * resample * term)


def pairwise_loglik_marginal(log_r, inputs_static, *, rows=None):
    """Kernel B: the exact marginalization over the latent count.

    ``P(y_b | y_a) = sum_N P(y_b | N, b) P(N | y_a, a)`` with ``P(N | y_a)``
    proportional to ``P(y_a | N, a)`` times the latent prior the outer loop
    supplies from the current activity estimate.

    The difference from Kernel A is not cosmetic and is the reason both exist.
    Kernel A *eliminates* the latent level by conditioning on the pair's total, so
    it is exactly right about the ratio and silent about everything else.  Kernel B
    *integrates* the latent level against a prior, so it uses the absolute counts
    as well -- which is what makes it work where zeros dominate and the
    conditional-binomial reduction is documented to break down, and what makes it
    sensitive to a misspecified prior in a way Kernel A is not.  Their disagreement
    is therefore informative about misspecification rather than about arithmetic.

    ``rows`` restricts the term to a subset, which the hybrid kernel uses.  It is a
    real restriction and not a weight of zero: only two columns of each
    ``(K, K)`` emission table are ever read, but materializing the tables for
    every row anyway would be a ``4.7M x 42 x 42`` tensor -- 66 GB on a real
    benchmark world.  :func:`_emission_column` gathers the two columns directly,
    and ``rows`` keeps even that to the pairs that need it.

    One stated approximation: the emission library is indexed by the rate ratio
    ``r`` with the split rate folded in, rather than on a two-dimensional
    ``(k, s)`` grid.  In the low-count regime this kernel serves, ``N`` is 0-3 and
    the thin-versus-split distinction moves ``P(y | N)`` by less than the sampling
    noise; the shape information about ``s`` is carried by the occupancy term.
    """
    log_emission = inputs_static["log_emission"]
    log_prior_n = inputs_static["log_prior_n"]
    k_grid_log = inputs_static["k_grid_log"]

    slot_a = inputs_static["slot_a"]
    slot_b = inputs_static["slot_b"]
    count_a = inputs_static["count_a"]
    count_b = inputs_static["count_b"]
    weight = inputs_static["weight"]
    resample = inputs_static["year_weight"][inputs_static["pair_year"]]
    if rows is not None:
        slot_a = slot_a[rows]
        slot_b = slot_b[rows]
        count_a = count_a[rows]
        count_b = count_b[rows]
        weight = weight[rows]
        resample = resample[rows]

    column_a = _emission_column(log_emission, k_grid_log, log_r[slot_a], count_a)
    column_b = _emission_column(log_emission, k_grid_log, log_r[slot_b], count_b)

    log_post = log_prior_n[slot_a] + column_a
    log_post = log_post - logsumexp(log_post, axis=1, keepdims=True)
    log_term = logsumexp(log_post + column_b, axis=1)
    return jnp.sum(weight * resample * log_term)


def _emission_column(log_emission, k_grid_log, log_r, counts):
    """``log P(y = counts[i] | N, r_i)`` for every ``N``, one row per pair.

    Gathers the two needed columns straight out of the library instead of
    building each row's whole ``(K, K)`` table and then slicing it.  The slice was
    always what got used; the table was a 66 GB intermediate on a real benchmark
    world, and it is the reason the first hybrid fit never finished.
    """
    position = jnp.clip(jnp.searchsorted(k_grid_log, log_r) - 1, 0, len(k_grid_log) - 2)
    lo = k_grid_log[position]
    hi = k_grid_log[position + 1]
    t = jnp.clip((log_r - lo) / (hi - lo), 0.0, 1.0)[:, None]
    index = counts.astype(jnp.int32)
    low = log_emission[position, :, index]
    high = log_emission[position + 1, :, index]
    return low * (1.0 - t) + high * t


def occupancy_loglik(log_r, inputs_static):
    """The fingerprint term, written as a likelihood rather than a grid search.

    For each observer-year, the number of spotless reports against what an observer
    of that rate would have produced, with the latent count distribution taken from
    the reference **at that activity level**::

        P(y = 0 | r, AL) = sum_N pi_N(AL) P(0 | N, r)

    which is the occupancy form the spec names, ``1 - (1 - r)^N`` generalized to an
    area-dependent detection function -- the Royle-Nichols curve
    ``ecology_imperfect_detection.md`` identifies as "the formal version of the ADF
    fingerprint".  No EMD, no ``NBEST`` grid search (``reuse_map.md``'s Drop list).

    **How much this term can possibly be worth, measured.**  Conditioned on
    activity level, the reference's own daily count distribution is almost exactly
    Poisson: variance-to-mean runs **0.94 to 1.16** across twelve activity bins,
    mostly within 5% of 1.  Thinning a Poisson gives a Poisson, so the shape of a
    record's count distribution carries *almost no information* about the thinning
    rate once activity is conditioned on.  The term is kept, at weight 1 (PI,
    2026-11-24), and the ``w``-ablation measures what it actually contributes.

    That range is the **corrected** binning (2026-12-12).  On the emergence scale
    the bug used it read 0.88 to 1.17, so fixing the scale moved the reference
    *closer* to Poisson and made this term's own case for itself weaker, not
    stronger.

    This is also the sharpest available explanation of Step 2's f23.  UEA21 and GRP
    appear to extract acuity from exactly this statistic -- but they do not
    condition on activity, so what they are really measuring is the activity
    difference between the observer's era and the anchor epoch.  That is not a
    confound sitting beside their signal; on this evidence it **is** their signal,
    which is why their recovered acuity tracks era activity at rho = -0.62 and
    -0.73 and pins at the grid ceiling for quiet-era observers.
    """
    log_emission = inputs_static["log_emission"]
    k_grid_log = inputs_static["k_grid_log"]
    pmf = inputs_static["slot_count_pmf"]

    zero_column = _emission_column(log_emission, k_grid_log, log_r, jnp.zeros(log_r.shape[0]))
    p_zero = jnp.clip(jnp.sum(pmf * jnp.exp(zero_column), axis=1), 1e-9, 1.0 - 1e-9)
    resample = inputs_static["year_weight"][inputs_static["slot_year_index"]]
    n_days = inputs_static["slot_n_days"] * resample
    n_zero = inputs_static["slot_n_zero"] * resample
    term = n_zero * jnp.log(p_zero) + (n_days - n_zero) * jnp.log1p(-p_zero)
    return jnp.sum(jnp.where(n_days > 0, term, 0.0))


def activity_spline_penalty(log_r, inputs_static):
    """What ties an observer with no usable overlap to the rest of the record.

    Each year's activity level is profiled from every observer who reported in it,
    ``L_y = mean(y_i / r_i)``, and the penalty is the squared second difference of
    ``log L`` across *consecutive* years.  An isolated observer whose rate is wrong
    makes its own years step away from its neighbours', and the penalty is what
    notices.

    This is the satellite lesson in GN form -- "a latent G(t) ... is the
    radiative-transfer transfer standard, so exact overlaps become unnecessary
    wherever the latent-process prior is credible across gaps" -- and it carries
    the matching warning, which the results doc states rather than buries:
    "**Disconnected eras can each float independently unless a smoothness or
    physical prior on G(t) ... ties them. That prior then becomes the dominant
    source of information.**"  Its weight is therefore a declared sensitivity.

    Only triples of consecutive calendar years contribute: a second difference
    taken across a fifty-year gap in the record is not a statement about smoothness.
    """
    calibrated = inputs_static["obs_counts"] / jnp.exp(log_r[inputs_static["obs_slot"]])
    total = jnp.zeros(inputs_static["n_years"]).at[inputs_static["obs_year"]].add(calibrated)
    n = inputs_static["year_n_obs"]
    level = total / jnp.maximum(n, 1.0)
    log_level = jnp.log(jnp.maximum(level, 1e-6))
    triples = inputs_static["year_triples"]
    second = log_level[triples[:, 0]] - 2.0 * log_level[triples[:, 1]] + log_level[triples[:, 2]]
    return -inputs_static["lambda_penalty"] * jnp.sum(second**2)


def log_prior(theta, layout: ParameterLayout, static):
    """Hierarchical priors: thresholds, split rates, and the Uto drift walk."""
    log_threshold, log_split, log_drift_sigma, zeta, log_kappa0 = _unpack(theta, layout)
    free = static["free_station"]

    threshold_term = jnp.sum(
        jnp.where(free, -0.5 * ((log_threshold - THRESHOLD_LOG_MEAN) / THRESHOLD_LOG_SD) ** 2, 0.0)
    )
    # **No split term and no drift-scale term.**  Both parameters are pinned in
    # ``_unpack`` because no term in the objective can see them, so a prior on
    # either would be a constant added to the objective and, worse, would give a
    # pinned entry a gradient of zero against a non-zero curvature -- an exactly
    # null direction inside whatever block it landed in.
    #
    # Non-centred innovations are standard normal -- except at a documented break,
    # where the jump is free and carries no penalty, and at a career's first slot,
    # whose innovation no longer enters the trajectory at all.
    #
    # Under ``freeze_drift`` the drift joins them, for the same reason: ``_unpack``
    # has replaced ``zeta`` by a constant, so the term below would be a constant
    # too.  Dropping it is not an optimization -- it keeps the objective's value
    # comparable between a frozen fit and a free one evaluated at zero drift,
    # which is exactly the comparison the null is for.
    if layout.freeze_drift:
        zeta_term = jnp.zeros((), dtype=threshold_term.dtype)
    elif layout.drift_model == "linear":
        # ``tau ~ N(0, 1)``.  The scale that matches the walk's total career drift
        # is applied inside ``log_rate_ratio``, so both arms carry a unit prior on
        # a standardized parameter.  ``zeta`` reaches nothing under this model and
        # carries no term: penalizing a parameter the objective cannot see is the
        # defect the ridge removal existed to delete.
        free = jnp.arange(layout.n_stations) != layout.anchor_row
        zeta_term = -0.5 * jnp.sum(jnp.where(free, log_drift_sigma**2, 0.0))
    else:
        anchor_slot = static["slot_station_row"] == layout.anchor_row
        free_slot = ~(static["documented"] | static["slot_is_run_start"] | anchor_slot)
        zeta_term = -0.5 * jnp.sum(jnp.where(free_slot, zeta**2, 0.0))
    if layout.drift_model == "marginal" and not layout.freeze_drift:
        # **The one term the note above says is deliberately absent, present here
        # because here the parameter is no longer pinned.**  ``sigma_o`` is fitted
        # under this arm, so a prior on it is a real term with a real gradient --
        # not the constant, exactly-null direction that would be added under the
        # walk.  The anchor is masked for the reason its own slot is: pinned in
        # ``_unpack``, so a penalty on it would be curvature against zero
        # gradient.
        station_free = jnp.arange(layout.n_stations) != layout.anchor_row
        sigma_term = -0.5 * jnp.sum(
            jnp.where(
                station_free,
                ((log_drift_sigma - DRIFT_LOG_SIGMA_MEAN) / DRIFT_LOG_SIGMA_SD) ** 2,
                0.0,
            )
        )
        zeta_term = zeta_term + sigma_term
    kappa_term = -0.5 * ((log_kappa0 - jnp.log(5.0)) / 2.0) ** 2
    return threshold_term + zeta_term + kappa_term


def make_static(
    inputs: NetworkInputs,
    *,
    kernel: str = "conditional",
    fingerprint_weight: float = 1.0,
    lambda_penalty: float = LAMBDA_PENALTY,
    drift_log_sigma_mean: float = DRIFT_LOG_SIGMA_MEAN,
    drift_ell: float = DRIFT_ELL_YEARS,
    drift_linear_sigma_msh: float = DRIFT_LINEAR_SIGMA_MSH,
    drift_linear_t_floor_msh: float = DRIFT_LINEAR_T_FLOOR_MSH,
    max_count: int = MAX_COUNT,
    count_pmf: tuple[np.ndarray, np.ndarray] | None = None,
    legacy_activity_weighting: bool = False,
) -> dict:
    """Freeze every array the objective reads into JAX form, once.

    ``drift_log_sigma_mean`` is no longer a prior location -- it **is** the drift
    scale, as ``exp(drift_log_sigma_mean)``.  The name is kept because the config,
    the runner's sensitivity table and the figure selector all key on it, and
    because the quantity it controls has not changed: how much apparent change is
    attributed to the observer rather than to the Sun.  What changed is that it is
    now declared instead of fitted, so varying it has to move the answer.

    Parameters
    ----------
    legacy_activity_weighting
        Build the count prior on the **emergence** activity scale, as
        :func:`gn_next_gen.models.emissions.empirical_count_pmf` did before
        2026-12-12, while ``slot_activity`` stays instantaneous -- the two differ
        by about six, so the nearest-bin lookup collapses most of the record onto
        the top row.  Reaches ``slot_count_pmf``/``log_prior_n``, and therefore
        :func:`pairwise_loglik_marginal` and :func:`occupancy_loglik`, and nothing
        else.  For the step-3-24 correction arms only; removed once that report
        ships.  Ignored when ``count_pmf`` is supplied.
    """
    drift_sigma = float(np.exp(drift_log_sigma_mean))
    # Read by ``log_rate_ratio`` only under ``drift_model="ou"``; every other model
    # ignores it.  ``make_static`` does not receive the layout, so the value is
    # built unconditionally and the *model* decides whether to look at it -- which
    # keeps one ``static`` dict valid for every arm, as it has always been.
    drift_ell = float(drift_ell)
    if not drift_ell > 0.0:
        raise ValueError(f"drift_ell must be positive, got {drift_ell!r}")
    from gn_next_gen.models.emissions import empirical_count_pmf, k_grid, log_emission_library

    station_row = {int(s): i for i, s in enumerate(inputs.stations)}
    slot_station_row = np.array([station_row[int(s)] for s in inputs.slot_station], dtype=np.int64)
    run_start = np.zeros(inputs.n_slots, dtype=np.int64)
    for i, start in enumerate(inputs.station_slot_start):
        run_start[start : start + inputs.station_n_slots[i]] = start

    year_index = {int(y): i for i, y in enumerate(inputs.years)}
    slot_year_index = np.array([year_index[int(y)] for y in inputs.slot_year], dtype=np.int64)
    slot_activity = inputs.activity[slot_year_index]
    pair_year_index = slot_year_index[inputs.pair_slot_a]

    observations = inputs.observations
    obs_year = np.array(
        [year_index[int(y)] for y in observations["year"].to_numpy()], dtype=np.int64
    )
    year_n_obs = np.bincount(obs_year, minlength=len(inputs.years)).astype(float)

    present = np.flatnonzero(year_n_obs > 0)
    present_set = set(present.tolist())
    triples = np.array(
        [(i - 1, i, i + 1) for i in present if (i - 1) in present_set and (i + 1) in present_set],
        dtype=np.int64,
    ).reshape(-1, 3)

    # Spotless reports per observer-year, for the occupancy term.
    grouped = observations.assign(slot=inputs.obs_slot).groupby("slot")["groups"]
    slot_n_days = np.zeros(inputs.n_slots)
    slot_n_zero = np.zeros(inputs.n_slots)
    slot_n_days[grouped.size().index.to_numpy()] = grouped.size().to_numpy()
    zeros = (
        observations.assign(slot=inputs.obs_slot)
        .groupby("slot")["groups"]
        .apply(lambda block: int((block == 0).sum()))
    )
    slot_n_zero[zeros.index.to_numpy()] = zeros.to_numpy()

    if count_pmf is not None:
        pmf, pmf_activity = count_pmf
    else:
        pmf, pmf_activity = empirical_count_pmf(
            inputs.detection.survey,
            reference_threshold_msh=inputs.detection.reference_threshold_msh,
            max_count=max_count,
            weighting="emergence" if legacy_activity_weighting else "instantaneous",
        )
    bin_of = np.argmin(np.abs(slot_activity[:, None] - pmf_activity[None, :]), axis=1)
    slot_count_pmf = pmf[bin_of]

    # The lookup above is nearest-neighbour, so a slot above the top bin centre is
    # pinned to it silently.  That is legitimate for a quiet world sitting off the
    # reference's range; it is also exactly what an activity-scale mismatch looks
    # like, which is how the pre-2026-12 emergence/instantaneous mix survived.  Say
    # so when it is the majority, and name both ranges so the reader can tell which.
    above = float(np.mean(slot_activity > pmf_activity.max()))
    if above > 0.5:
        warnings.warn(
            f"{above:.0%} of slots sit above the count prior's top bin centre, so "
            "the prior is close to one pooled row.  Bin centres "
            f"{pmf_activity.min():.3g} to {pmf_activity.max():.3g} mHem; slot activity "
            f"{np.min(slot_activity):.3g} to {np.max(slot_activity):.3g}.  Either the "
            "world really sits at the top of the reference's range, or the two are on "
            "different activity weightings -- which differ by about six.",
            RuntimeWarning,
            stacklevel=2,
        )

    log_emission, k_values, _splits = log_emission_library(
        k_values=k_grid(), split_values=np.array([0.0]), max_count=max_count
    )
    log_emission = log_emission[:, 0]

    # Latent-count prior per slot, from the reference's own activity-conditional
    # distribution rather than an assumed Poisson.
    log_prior_n = np.log(np.maximum(slot_count_pmf, 1e-300))

    free_station = inputs.stations != inputs.anchor_station

    # Elapsed years between a slot and the previous one in the same career, which
    # is what the random walk's variance scales with.  One at a run start, where
    # the value is unused because that slot carries no innovation.
    slot_year = np.asarray(inputs.slot_year, dtype=float)
    previous = np.empty_like(slot_year)
    previous[1:] = slot_year[:-1]
    previous[0] = slot_year[0]
    is_run_start = np.arange(inputs.n_slots) == run_start
    gap = np.where(is_run_start, 1.0, np.maximum(slot_year - previous, 1.0))

    # Years since each observer's first slot, and the span of the whole career.
    # The walk needs neither -- it accumulates gaps -- but a linear trend is a
    # *rate*, so it needs elapsed time itself, and its prior needs the span.
    elapsed = (slot_year - slot_year[run_start]).astype(float)
    career_years = np.zeros(inputs.n_stations, dtype=float)
    np.maximum.at(career_years, slot_station_row, elapsed)
    career_years = np.maximum(career_years, 1.0)

    # Slots per career, which the *centred* walk needs and the other two models do
    # not: its drift is the cumulative sum minus that career's mean, and a mean
    # needs a count.  Floored at one so a one-slot career divides by one rather
    # than producing a NaN that would propagate into every observer's gradient.
    station_slot_count = np.maximum(np.bincount(slot_station_row, minlength=inputs.n_stations), 1)

    static = {
        "slot_station_row": jnp.asarray(slot_station_row),
        "slot_run_start": jnp.asarray(run_start),
        "slot_is_run_start": jnp.asarray(is_run_start),
        "slot_gap_sqrt": jnp.asarray(np.sqrt(gap)),
        # The gap itself, which the OU step needs: its decay is ``exp(-gap/ell)``
        # and not a function of ``sqrt(gap)``.  Stored rather than recovered as
        # ``slot_gap_sqrt**2`` so that the floor applied above (gaps clipped at
        # one year, run starts forced to one) is visible in one place.
        "slot_gap": jnp.asarray(gap),
        "drift_ell": drift_ell,
        # Read only under ``drift_model="linear_step"``, and stored on every run
        # for the reason ``drift_ell`` is: an arm that ignored a knob should say
        # so in the record rather than leave a reader to infer it.
        "drift_linear_sigma_msh": float(drift_linear_sigma_msh),
        "drift_linear_t_floor_msh": float(drift_linear_t_floor_msh),
        "station_slot_count": jnp.asarray(station_slot_count.astype(float)),
        # Years since this observer's first slot.  The walk does not need it --
        # it accumulates gaps -- but a linear trend is a *rate*, so it needs the
        # elapsed time itself and not the increments.
        "slot_elapsed_years": jnp.asarray(elapsed),
        # A walk accumulates total drift of sd ``DRIFT_SIGMA * sqrt(span)`` over a
        # career; a trend with sd ``DRIFT_SIGMA / sqrt(span)`` produces the same
        # total.  Matching them is what makes the two arms differ in *shape*
        # rather than in how much drift they are allowed.
        "station_career_years": jnp.asarray(career_years),
        "drift_sigma": float(drift_sigma),
        "slot_activity": jnp.asarray(slot_activity),
        "documented": jnp.asarray(inputs.documented_breaks),
        "free_station": jnp.asarray(free_station),
        "log_threshold_grid": jnp.asarray(inputs.detection.log_threshold),
        "activity_grid": jnp.asarray(inputs.detection.activity),
        "log_k_table": jnp.asarray(inputs.detection.log_k),
        "slot_a": jnp.asarray(inputs.pair_slot_a),
        "slot_b": jnp.asarray(inputs.pair_slot_b),
        "count_a": jnp.asarray(inputs.pair_count_a.astype(float)),
        "count_b": jnp.asarray(inputs.pair_count_b.astype(float)),
        "weight": jnp.asarray(inputs.pair_weight),
        "rho": jnp.asarray(inputs.pair_rho),
        "low_count": jnp.asarray(inputs.pair_low_count),
        "low_count_rows": jnp.asarray(np.flatnonzero(inputs.pair_low_count)),
        "obs_counts": jnp.asarray(observations["groups"].to_numpy(dtype=float)),
        "obs_slot": jnp.asarray(inputs.obs_slot),
        "obs_year": jnp.asarray(obs_year),
        "year_n_obs": jnp.asarray(year_n_obs),
        "year_triples": jnp.asarray(triples),
        "n_years": len(inputs.years),
        "slot_n_days": jnp.asarray(slot_n_days),
        "slot_n_zero": jnp.asarray(slot_n_zero),
        "slot_count_pmf": jnp.asarray(slot_count_pmf),
        "log_prior_n": jnp.asarray(log_prior_n),
        "log_emission": jnp.asarray(log_emission),
        "k_grid_log": jnp.asarray(np.log(k_values)),
        "pair_year": jnp.asarray(pair_year_index),
        "slot_year_index": jnp.asarray(slot_year_index),
        "year_weight": jnp.ones(len(inputs.years)),
        "lambda_penalty": float(lambda_penalty),
        "fingerprint_weight": float(fingerprint_weight),
        "drift_log_sigma_mean": float(drift_log_sigma_mean),
        "drift_ell_years": float(drift_ell),
        "kernel": kernel,
    }
    return static


def composite_loglik(theta, inputs: NetworkInputs, layout: ParameterLayout, static) -> jax.Array:
    """The whole objective: pairwise + occupancy + activity smoothness + priors.

    One sum, at weight 1 for the occupancy term (PI decision 4).  The year-block
    bootstrap resamples every term's score jointly, so the information each really
    contributes -- including the part they share on the same observer-days -- is
    *measured* by the Godambe correction rather than guessed at by a weight.
    """
    _, _, _, _, log_kappa0 = _unpack(theta, layout)
    log_r, _log_T = log_rate_ratio(theta, inputs, layout, static)
    pair_static = dict(static)
    pair_static["kappa0"] = jnp.exp(log_kappa0)

    if static["kernel"] == "conditional":
        pairwise = pairwise_loglik_conditional(log_r, pair_static)
    elif static["kernel"] == "marginal":
        pairwise = pairwise_loglik_marginal(log_r, pair_static)
    elif static["kernel"] == "hybrid":
        # Kernel A on every pair with the low-count rows zero-weighted (cheap: the
        # conditional kernel is a few scalars per row), and Kernel B on the
        # low-count rows *only*, as a real row subset -- see
        # ``pairwise_loglik_marginal`` on why a zero weight is not enough there.
        low = static["low_count"]
        high_static = dict(pair_static)
        high_static["weight"] = jnp.where(low, 0.0, pair_static["weight"])
        pairwise = pairwise_loglik_conditional(log_r, high_static)
        rows = static["low_count_rows"]
        if rows is not None and len(rows):
            pairwise = pairwise + pairwise_loglik_marginal(log_r, pair_static, rows=rows)
    else:
        raise ValueError(
            f"unknown kernel {static['kernel']!r}; expected 'conditional', 'marginal' or 'hybrid'"
        )

    occupancy = static["fingerprint_weight"] * occupancy_loglik(log_r, static)
    smoothness = activity_spline_penalty(log_r, static)
    return pairwise + occupancy + smoothness + log_prior(theta, layout, static)


#: Damped Newton steps the marginal arm's inner solve takes before the Laplace
#: expansion is formed.
#:
#: **Undamped Newton does not converge here, and the reason is not the solver.**
#: Measured on a 12-observer world: full steps reach ``|grad| ~ 1`` in three
#: iterations and then enter a period-2 limit cycle, bouncing 0.41 either side of
#: the mode forever, with ``H`` positive definite (min eigenvalue 1.2) and *no*
#: slot on the acuity clip.  What stops it is :func:`bilinear` -- ``log_k`` is a
#: piecewise-bilinear interpolation of a grid, so the gradient has small jumps
#: wherever ``log_T`` crosses a node and no point has a gradient of exactly zero.
#:
#: Damping fixes the cycle but does not remove the floor, and the floor is the
#: honest limit of this objective rather than a setting to tune.  Measured at the
#: 122-dimension size this arm runs at, from ``zeta = 0``:
#:
#: ====  ================  ===========  =========
#: step  ``g(z)``          ``|grad|``   ``logdet``
#: ====  ================  ===========  =========
#: 3     -323988.726       4.92         329.065
#: 5     -323988.347       2.15         329.099
#: 15    -323988.292       0.80         329.086
#: 27    -323988.270       1.60         328.207
#: ====  ================  ===========  =========
#:
#: ``g`` is converged to 0.05 nats by step 5 and moves 0.02 more in the next
#: twenty-two; ``|grad|`` never reaches zero and chatters between 0.7 and 2.2
#: forever.  **So more steps buy nothing and the extra ones are not free**, which
#: is why this is 6 and not 30.
#:
#: Two consequences are carried forward rather than hidden.  ``logdet`` varies by
#: about +/- 0.5 across the chatter, so the objective carries roughly +/- 0.3 nats
#: of numerical noise -- negligible against the thousands of nats that separate
#: the arms, but enough that the outer optimizer may stop on it.  And the residual
#: gradient is in the regime the joint fit already lives in:
#: ``small_scale_arms.GRAD_BAR`` sets 1.0 as a reached mode on a world this size.
#: The achieved value is recorded per fit, and §D's quadrature reference is what
#: prices the error it leaves.
DRIFT_MARGINAL_NEWTON_STEPS = 6

#: Step fractions the inner solve tries each iteration, longest first, taking
#: whichever most increases the objective.  A fixed ladder rather than a true
#: backtracking loop on purpose: the candidate set does not depend on the data, so
#: the whole solve stays one differentiable expression with no data-dependent
#: control flow, and the selection is a ``argmax`` whose gradient is the chosen
#: branch's.  Monotone by construction -- every iteration takes a step that
#: improves ``g`` or takes the smallest one.
DRIFT_MARGINAL_STEP_LADDER = (1.0, 0.5, 0.25, 0.125, 0.0625)

#: Ridge added to the inner Hessian before it is factorized.  The prior already
#: contributes an exact identity to ``H``, so this is insurance against a slot
#: whose likelihood curvature is both negative and larger than 1, not a crutch
#: the method leans on: it is reported, and a fit that needed it is visible.
DRIFT_MARGINAL_JITTER = 1e-8

#: Smallest curvature the inner *step* is allowed to divide by.
#:
#: **Plain Newton is not globally convergent here and the damage is not subtle.**
#: Measured over twelve toy worlds before this existed: five failed, four by
#: landing where ``H`` is indefinite (minimum eigenvalue down to -1.52) and one by
#: diverging outright -- ``zeta`` reached **543** against a standard normal prior,
#: and the objective came back at -199,796 where the true value is -2,538.  An
#: outer optimizer cannot work on a function that is NaN across part of its
#: domain and occasionally wrong by 197,000 nats.
#:
#: Flooring the eigenvalues of ``H`` before solving makes every step an ascent
#: direction even at a saddle, which is the standard modified-Newton fix.  The
#: floor is far below the ``+1`` the prior contributes, so on a healthy problem it
#: never binds and the step is the exact Newton step.
DRIFT_MARGINAL_EIGENVALUE_FLOOR = 1e-3

#: Largest inner step, in prior standard deviations.  ``zeta`` carries a standard
#: normal, so a single step of five is already enormous and one of 543 is the
#: divergence above.  Capping the norm bounds how far one bad curvature estimate
#: can throw the solve, and the line search then shortens it further if it must.
DRIFT_MARGINAL_MAX_STEP = 5.0


def zeta_integration_indices(layout: ParameterLayout, static) -> np.ndarray:
    """Which ``zeta`` entries the marginal arm integrates over.

    **Exactly the set a walk would call its drift block**, obtained by asking for
    one rather than by rewriting the exclusions.  That matters more than it looks:
    a run-start innovation does not enter the trajectory at all and a documented
    break carries no prior, so either one inside the integral would put an
    identically zero row and column into ``H`` and send ``log det H`` to minus
    infinity.  The walk's own block already excludes both, and the anchor's slots.
    """
    walk = dataclass_replace(layout, drift_model="walk", freeze_drift=False)
    indices, _prior = drift_block_indices(walk, static)
    return indices


def drift_marginal_loglik(
    theta,
    inputs: NetworkInputs,
    layout: ParameterLayout,
    static,
    *,
    zeta_indices=None,
    newton_steps: int = DRIFT_MARGINAL_NEWTON_STEPS,
    include_logdet: bool = True,
):
    r"""The Laplace marginal objective: :math:`\zeta` integrated out, not optimized.

    .. math::

        \log L_\mathrm{marg} = g(\hat\zeta) + \tfrac{m}{2}\log 2\pi
                               - \tfrac12 \log\det H,
        \qquad H = -\nabla^2_\zeta g(\hat\zeta)

    with :math:`g = ` :func:`composite_loglik`.  The terms of ``g`` that do not
    depend on ``zeta`` -- the threshold, scale and ``kappa`` priors -- are
    constants of the inner problem, so they pass through ``g(\hat\zeta)``
    unchanged and leave ``H`` untouched.  Carrying them makes the returned value
    the whole penalized objective and directly comparable in kind to the joint
    one, which is what ``include_logdet=False`` exists to pin.

    **Why this is the only route to a fitted scale.**  ``innovation = sigma * zeta``
    makes the *likelihood* exactly invariant under ``(sigma, zeta) -> (c sigma,
    zeta / c)``, which is the ridge :data:`DRIFT_SIGMA` records and the reason the
    scale was declared rather than fitted.  That invariance is a property of the
    joint objective.  Integrating ``zeta`` against a *fixed* ``N(0, 1)`` breaks
    it -- rescaling ``sigma`` no longer leaves the integral alone, because the
    prior and the measure do not rescale with it -- so ``sigma_o`` is identified
    here and is not identified at joint MAP.

    **The inner solve is unrolled, deliberately.**  ``newton_steps`` damped Newton
    steps with a dense factorization, written as a Python loop, so the whole
    function is one differentiable JAX expression and ``jax.grad`` carries
    ``log det H``'s dependence on the outer parameters without any
    implicit-function machinery.  At the ~122 inner dimensions this is built for,
    a dense solve is cheaper than the bookkeeping that would avoid it.  See
    :data:`DRIFT_MARGINAL_NEWTON_STEPS` for why the damping is not optional.

    Returns
    -------
    (value, aux)
        The objective, and a dict carrying ``zeta_hat``, the achieved inner
        ``grad_max``, ``logdet`` and ``n_inner`` -- the evidence that the
        expansion was taken at a stationary point rather than near one.
    """
    theta = jnp.asarray(theta)
    if zeta_indices is None:
        zeta_indices = zeta_integration_indices(layout, static)
    idx = jnp.asarray(np.asarray(zeta_indices, dtype=np.int64))
    m = int(idx.shape[0])

    def g(z):
        return composite_loglik(theta.at[idx].set(z), inputs, layout, static)

    grad_g = jax.grad(g)
    hess_g = jax.hessian(g)
    g_batch = jax.vmap(g)
    ladder = jnp.asarray(DRIFT_MARGINAL_STEP_LADDER, dtype=theta.dtype)

    z = jnp.zeros((m,), dtype=theta.dtype)
    eye = jnp.eye(m, dtype=theta.dtype)
    for _ in range(int(newton_steps)):
        # ``H = -nabla^2 g`` is the precision of the Laplace Gaussian, and the
        # prior contributes exactly ``+I`` to it -- but only the prior does, and
        # the likelihood can and does overwhelm that.  Flooring the eigenvalues
        # keeps the step an ascent direction at a saddle; see
        # :data:`DRIFT_MARGINAL_EIGENVALUE_FLOOR` for what happens without it.
        h = -hess_g(z) + DRIFT_MARGINAL_JITTER * eye
        values, vectors = jnp.linalg.eigh(h)
        floored = jnp.maximum(values, DRIFT_MARGINAL_EIGENVALUE_FLOOR)
        step = vectors @ ((vectors.T @ grad_g(z)) / floored)
        # And bound it, so one bad curvature estimate cannot throw the solve into
        # a region where the model is not even defined.
        norm = jnp.linalg.norm(step)
        step = step * jnp.minimum(1.0, DRIFT_MARGINAL_MAX_STEP / jnp.maximum(norm, 1e-12))
        candidates = z[None, :] + ladder[:, None] * step[None, :]
        z = candidates[jnp.argmax(g_batch(candidates))]

    h = -hess_g(z) + DRIFT_MARGINAL_JITTER * eye
    # **The log-determinant uses the true curvature, never the floored one.**  The
    # floor exists to choose a step; using it here would manufacture a finite
    # answer at a point where the Laplace expansion does not exist, which is the
    # one thing this function must not do.  A non-positive eigenvalue therefore
    # still yields NaN -- honestly -- and ``min_eigenvalue`` says why.
    spectrum = jnp.linalg.eigvalsh(h)
    logdet = jnp.sum(jnp.log(spectrum))

    value = g(z) + 0.5 * m * jnp.log(2.0 * jnp.pi)
    if include_logdet:
        value = value - 0.5 * logdet
    aux = {
        "zeta_hat": z,
        "inner_grad_max": jnp.max(jnp.abs(grad_g(z))),
        "logdet": logdet,
        "n_inner": m,
        "min_eigenvalue": spectrum[0],
        "n_nonpositive": jnp.sum(spectrum <= 0.0),
    }
    return value, aux


# ---------------------------------------------------------------------------
# The anchor as an observer, and the real network
# ---------------------------------------------------------------------------

#: Station id the anchor survey joins the observer network under.  Matches
#: ``benchmark.scenarios.REFERENCE_STATION`` so the benchmark and the real record
#: take the same code path, and far above v1.3's 1-776 so it cannot collide.
ANCHOR_STATION = 9001

#: The ADR-009 anchorings, by cycle number rather than by date, so they "survive
#: small boundary movements in a future upstream refit".  ``rgo_12_19`` is the
#: named extension ADR-009 records as "a named extension to test in Step 3",
#: excluded by default on D5 grounds and run here as a sensitivity only.
ANCHORINGS = {
    "debrecen_21_23": {"survey": "debrecen", "cycles": (21, 22, 23)},
    "rgo_15_19": {"survey": "rgo", "cycles": (15, 16, 17, 18, 19)},
    "rgo_12_19": {"survey": "rgo", "cycles": (12, 13, 14, 15, 16, 17, 18, 19)},
}


def anchor_span(anchoring: str) -> tuple[int, int]:
    """Day-ordinal span of an anchoring, from the frozen cycle-coverage table."""
    if anchoring not in ANCHORINGS:
        raise ValueError(f"unknown anchoring {anchoring!r}; expected {sorted(ANCHORINGS)}")
    from gn_next_gen.paths import REFERENCE_CYCLE_COVERAGE

    spec = ANCHORINGS[anchoring]
    table = pd.read_csv(REFERENCE_CYCLE_COVERAGE)
    rows = table[(table["survey"] == spec["survey"]) & (table["cycle"].isin(spec["cycles"]))]
    if len(rows) != len(spec["cycles"]):
        raise ValueError(f"{anchoring}: cycle coverage table is missing cycles")
    incomplete = rows.loc[~rows["complete"].astype(bool), "cycle"].tolist()
    if incomplete:
        raise ValueError(
            f"{anchoring}: cycles {incomplete} are not complete in {spec['survey']}; "
            "ADR-009 defines an anchor as whole cycles entirely covered by one survey"
        )
    return int(rows["first_ord"].min()), int(rows["last_ord"].max())


def anchor_observations(
    anchoring: str,
    *,
    threshold_msh: float | None = None,
    station: int = ANCHOR_STATION,
) -> tuple[pd.DataFrame, float]:
    """The anchor survey's own daily counts, as one more station in the network.

    ADR-003 is explicit that the reference is not truth: "other reference segments
    ... are treated as observers with their own parameters", and the survey
    literature says the same thing twice over -- Pan-STARRS found that "the
    reference survey, SDSS, contributed about as much to their mutual differences
    as Pan-STARRS itself", and the derivation concludes "RGO/Debrecen should be
    modeled as an observer with its own uncertainty, not as truth".

    What makes *this* segment special is only that its detection is **fixed**: it
    is the one observer with ``k = 1`` by definition, which is what pins the
    otherwise exactly degenerate absolute scale.

    Returns the observation rows and the threshold that defines the estimand.
    """
    from gn_next_gen.io.reference import daily_counts
    from gn_next_gen.reference.area_law import load_upstream_parameters

    spec = ANCHORINGS[anchoring]
    survey = spec["survey"]
    if threshold_msh is None:
        threshold_msh = float(load_upstream_parameters(survey).threshold_msh)
    first, last = anchor_span(anchoring)

    counts = daily_counts(float(threshold_msh), [survey])
    inside = counts[(counts["date_ord"] >= first) & (counts["date_ord"] <= last)]
    frame = pd.DataFrame(
        {
            "date_ord": inside["date_ord"].to_numpy(dtype=np.int64),
            "station": np.full(len(inside), int(station), dtype=np.int64),
            "groups": inside["n_groups"].to_numpy(dtype=np.int64),
            "source": "anchor",
        }
    )
    return frame, float(threshold_msh)


# ---------------------------------------------------------------------------
# From parameters to a series
# ---------------------------------------------------------------------------


def observer_table(
    theta: np.ndarray,
    inputs: NetworkInputs,
    layout: ParameterLayout,
    static,
    *,
    covariance: np.ndarray | None = None,
    cov_indices: np.ndarray | None = None,
    diagnostics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per observer: the calibration factor, its acuity, its diagnostics.

    ``factor`` is ``1 / r_o``, the multiplier that turns this observer's count into
    a reference-equivalent one, averaged over its career; ``recovered_threshold_msh``
    is the fitted acuity.  The column names match
    :class:`gn_next_gen.baselines.base.CalibrationResult` so the Step 2 scorer reads
    this without changes.
    """
    log_r, log_T = log_rate_ratio(jnp.asarray(theta), inputs, layout, static)
    log_r = np.asarray(log_r)
    threshold = np.exp(np.asarray(log_T))

    frame = pd.DataFrame(
        {
            "station": inputs.slot_station,
            "year": inputs.slot_year,
            "log_r": log_r,
            "threshold_msh": threshold,
            "n_days": np.asarray(static["slot_n_days"]),
        }
    )
    weighted = frame.assign(w=frame["n_days"].clip(lower=1.0))
    per_station = weighted.groupby("station").apply(
        lambda block: pd.Series(
            {
                "factor": float(np.average(np.exp(-block["log_r"]), weights=block["w"])),
                "recovered_threshold_msh": float(
                    np.average(block["threshold_msh"], weights=block["w"])
                ),
                "drift_log_range": float(block["log_r"].max() - block["log_r"].min()),
                "n_years": int(len(block)),
            }
        ),
        include_groups=False,
    )
    per_station = per_station.reset_index()

    sd = _factor_sd(theta, inputs, layout, static, covariance, indices=cov_indices)
    per_station["factor_sd"] = per_station["station"].map(sd).to_numpy()
    per_station["reached"] = True
    per_station["n_hops"] = 0
    if diagnostics is not None:
        per_station = per_station.merge(diagnostics, on="station", how="left")
        per_station["reached"] = per_station["anchored"].fillna(False)
        per_station["n_hops"] = np.where(per_station["reached"], 1, -1)
        per_station.loc[per_station["station"] == inputs.anchor_station, "n_hops"] = 0
    return per_station


def _factor_sd(theta, inputs, layout, static, covariance, indices=None) -> pd.Series:
    """Per-observer sd of the calibration factor, by the delta method.

    ``sd(1/r) = sd(log r) / r``.  With no covariance supplied the column is NaN,
    which the scorer reads as "this method reports no uncertainty" -- a finding in
    its own right rather than a zero.

    The Jacobian is taken **only over the parameters that carry covariance**.
    Differentiating over the whole vector means one forward pass per parameter --
    5,688 of them on a real benchmark world against 699 that are not identically
    zero -- and it was the dominant cost of a fit before this.
    """
    stations = np.unique(inputs.slot_station)
    if covariance is None:
        return pd.Series(np.nan, index=stations)

    if indices is None:
        indices = np.flatnonzero(np.diag(covariance) > 0)
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        return pd.Series(np.nan, index=stations)

    full = jnp.asarray(theta)

    def log_r_of(sub):
        out, _ = log_rate_ratio(full.at[indices].set(sub), inputs, layout, static)
        return out

    jacobian = np.asarray(jax.jacfwd(log_r_of)(jnp.asarray(theta[indices])))
    block = covariance[np.ix_(indices, indices)]
    variance = np.einsum("ij,jk,ik->i", jacobian, block, jacobian)
    frame = pd.DataFrame(
        {
            "station": inputs.slot_station,
            "sd_log_r": np.sqrt(np.maximum(variance, 0.0)),
            "w": np.asarray(static["slot_n_days"]).clip(min=1.0),
        }
    )
    pooled = frame.groupby("station").apply(
        lambda block: float(np.average(block["sd_log_r"], weights=block["w"])),
        include_groups=False,
    )
    return pooled


def combine_series(
    theta: np.ndarray,
    inputs: NetworkInputs,
    layout: ParameterLayout,
    static,
    *,
    draws: np.ndarray | None = None,
) -> pd.DataFrame:
    """Daily reference-equivalent counts, with the uncertainty split Step 2 requires.

    ``gn_sd_factor`` is the part that comes from the observers' calibration factors
    -- identical on every day of a career, so it does **not** average down within a
    year -- and ``gn_sd_spread`` is the part from observers disagreeing on the day
    itself, which does.  Pooling the two as though both averaged down shrinks a
    yearly interval by up to ``sqrt(365) ~ 19``, which is the defect that made Step
    2's first coverage table report the opposite of what it now reports (§12.7).
    """
    observations = inputs.observations
    log_r, _ = log_rate_ratio(jnp.asarray(theta), inputs, layout, static)
    calibrated = observations["groups"].to_numpy(dtype=float) / np.exp(
        np.asarray(log_r)[inputs.obs_slot]
    )

    frame = pd.DataFrame(
        {
            "date_ord": observations["date_ord"].to_numpy(dtype=np.int64),
            "value": calibrated,
        }
    )
    grouped = frame.groupby("date_ord")["value"]
    mean = grouped.mean()
    spread = grouped.std(ddof=1).fillna(0.0)
    n_observers = grouped.size()

    if draws is None:
        factor_sd = pd.Series(np.nan, index=mean.index)
    else:
        # One ``bincount`` per draw instead of one pandas ``groupby`` per draw.  On
        # a real world that is ~10 ms against ~500 ms, i.e. seconds rather than
        # minutes for a 400-draw ensemble.
        days = mean.index.to_numpy()
        codes = np.searchsorted(days, frame["date_ord"].to_numpy())
        per_day = np.bincount(codes, minlength=len(days)).astype(float)
        counts = observations["groups"].to_numpy(dtype=float)
        per_draw = np.empty((len(draws), len(days)))
        for d, vector in enumerate(draws):
            log_r_d, _ = log_rate_ratio(jnp.asarray(vector), inputs, layout, static)
            values = counts / np.exp(np.asarray(log_r_d)[inputs.obs_slot])
            per_draw[d] = np.bincount(codes, weights=values, minlength=len(days)) / np.maximum(
                per_day, 1.0
            )
        factor_sd = pd.Series(per_draw.std(axis=0, ddof=1), index=mean.index)

    day_spread = spread / np.sqrt(np.maximum(n_observers.to_numpy(), 1))
    combined = np.sqrt(
        np.nan_to_num(factor_sd.to_numpy(), nan=0.0) ** 2 + day_spread.to_numpy() ** 2
    )
    if draws is None:
        combined = np.where(n_observers.to_numpy() > 1, day_spread.to_numpy(), np.nan)

    return pd.DataFrame(
        {
            "date_ord": mean.index.to_numpy(),
            "gn": mean.to_numpy(),
            "gn_sd": combined,
            "gn_sd_factor": np.nan_to_num(factor_sd.to_numpy(), nan=0.0),
            "gn_sd_spread": day_spread.to_numpy(),
            "n_observers": n_observers.to_numpy(),
        }
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------


@dataclass
class NetworkFit:
    """Everything one calibration run produced."""

    theta: np.ndarray
    inputs: NetworkInputs
    layout: ParameterLayout
    static: dict
    series: pd.DataFrame
    observers: pd.DataFrame
    correction: object | None
    draws: np.ndarray | None
    passes: list[dict]
    meta: dict = field(default_factory=dict)


#: Smallest year-to-year jump in ``log k`` a break detector will report, whatever
#: the trajectory's own scale says.  The per-observer sd of ``log k`` runs 0.1-0.3
#: on a real network (Step 3 §8), so a jump below this is inside the uncertainty
#: of the very quantity being differenced.
BREAK_FLOOR = 0.15

#: How many robust sigma a standardized increment has to exceed to be called a
#: break.  The drift is a Gaussian random walk, so over a gap of ``g`` years an
#: honest trajectory moves by about ``sigma sqrt(g)``.
BREAK_N_SIGMA = 3.0

#: Increments needed before a career's *own* increment scatter is trusted over the
#: fitted drift scale.  Below this the MAD is too noisy -- and on a two-slot career
#: it is identically zero, which would flag the single increment as a break.
BREAK_MIN_INCREMENTS = 5


def _robust_scale(values: np.ndarray) -> float:
    """1.4826 x MAD: the sd of a Gaussian, read off the median absolute deviation.

    Robust because the thing being measured is the scatter of the increments
    *excluding* the breaks, and a break is exactly the outlier that would inflate
    a plain standard deviation and hide itself.
    """
    if len(values) == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def detect_breaks(
    slot_station: np.ndarray,
    slot_year: np.ndarray,
    log_r: np.ndarray,
    drift_sigma: dict[int, float],
    *,
    n_sigma: float = BREAK_N_SIGMA,
    floor: float = BREAK_FLOOR,
) -> tuple[pd.DataFrame, int]:
    """Read breaks off the fitted trajectory, without cutting any career.

    The fit already carries what a detector needs: ``log r`` is estimated per
    observer-year slot and the drift is a random walk on exactly those slots, so a
    break is a slot-to-slot jump too large for the walk that is supposed to
    produce it.  Nothing here changes the fit -- §1's design note stands, careers
    are not segmented at detected breaks -- and that is the point: the information
    was in the trajectory all along and no estimator was reading it, which is why
    criterion A21 reported NaN for every method.

    **The scale is the career's own increment scatter, not the fitted drift
    prior.**  The first version used ``sigma_o`` from ``log_drift_sigma`` and
    over-detected badly -- 366 detections against 42 true breaks on an S1 world,
    a false-alarm ratio of 0.995 -- because the fitted trajectory wiggles for two
    reasons and that scale only covers one.  ``sigma_o`` is the drift the *model*
    posits; the trajectory also carries estimation noise, which in a sparse
    observer-year is much the larger term.  Comparing a jump against the drift
    prior therefore asks the wrong question.  A robust scale taken from the
    observer's own standardized increments covers both, adapts per career, and --
    this is what makes it legitimate rather than convenient -- is computed
    entirely from the method's own output.  Tuning ``n_sigma`` against the
    benchmark's sealed break days would be fitting to the answer, so it is not
    done.

    The bar grows as ``sqrt(gap)`` because a random walk left alone for a decade
    has wandered; a fixed bar would raise a false alarm on every observer who
    stopped observing and came back.

    Returns the detections and the number of **opportunities** -- consecutive slot
    pairs examined -- which is what gives the Heidke score a sample space.
    """
    station = np.asarray(slot_station, dtype=np.int64)
    year = np.asarray(slot_year, dtype=np.int64)
    value = np.asarray(log_r, dtype=float)
    order = np.lexsort((year, station))
    station, year, value = station[order], year[order], value[order]

    same = station[1:] == station[:-1]
    gap = np.maximum(year[1:] - year[:-1], 1).astype(float)
    jump = value[1:] - value[:-1]
    root_gap = np.sqrt(gap)
    # Standardized to per-year, so one scale describes a career with holes in it.
    standardized = np.where(same, jump / root_gap, 0.0)

    scale = np.zeros(len(jump))
    for who in np.unique(station[1:][same] if same.any() else np.array([], dtype=np.int64)):
        rows = np.flatnonzero(same & (station[1:] == who))
        own = _robust_scale(standardized[rows])
        if len(rows) < BREAK_MIN_INCREMENTS or own <= 0.0:
            own = float(drift_sigma.get(int(who), 0.0))
        scale[rows] = own

    threshold = np.maximum(n_sigma * scale * root_gap, floor)
    flagged = same & (np.abs(jump) > threshold)
    # The jump sits between two slots, so the boundary between them is the
    # estimate.  The scorer's tolerance is a year either way, which is the
    # resolution a year-slotted trajectory can honestly claim.
    detections = pd.DataFrame(
        {
            "station": station[1:][flagged],
            "date_ord": [dt.date(int(y), 1, 1).toordinal() for y in year[1:][flagged]],
            "year": year[1:][flagged],
            "size": jump[flagged],
            "threshold": threshold[flagged],
        }
    )
    return detections, int(np.count_nonzero(same))


#: Box constraints for the mode fit, per parameter group, in the parameter's own
#: (log) units.  **These exist to stop the objective becoming ``nan``, not to
#: shape the answer.**  Three groups are exponentiated inside the objective and
#: ``exp`` overflows past about 709, so an unbounded line search can step into
#: ``inf`` and take the whole pass with it -- measured on R1, where two of four
#: passes returned ``objective = nan`` under scipy's ``ABNORMAL`` termination.
#:
#: Every bound is far outside anything the priors make plausible, so a parameter
#: resting *on* one is a finding rather than a constraint doing work, and
#: ``n_at_bound`` is reported for exactly that reason:
#:
#: ``log_threshold``
#:     the interval ``log_rate_ratio`` already clips to.  Agreeing with the clip
#:     matters on its own: outside it the objective is *exactly flat*, which is a
#:     null curvature direction manufactured by the optimizer wandering out of
#:     the grid rather than by the data.  **This entry is the default's value and
#:     is overridden**: since the clip became a run parameter,
#:     :func:`parameter_bounds` builds this pair from the layout so the two
#:     cannot come apart.
#: ``log_split``
#:     ``exp(5)`` is a split rate of 148 per group and ``exp(-20)`` is 2e-9,
#:     against a prior centred on 0.03 with sd 1.
#: ``log_drift_sigma``
#:     a drift of 7.4 per year at the top, 6e-6 at the bottom, against a prior
#:     centred on ``exp(-2)`` with sd 1.  The anchor is pinned to -50 inside
#:     ``_unpack`` and so is given room below it.
#: ``zeta``
#:     standard-normal innovations; +-40 is 40 sigma.
#: ``log_kappa0``
#:     against a prior centred on ``log(5)`` with sd 2.
#: Bound on a per-observer linear trend, which is **standardized** like ``zeta``
#: -- the scale lives in ``log_rate_ratio`` -- so this is in standard deviations
#: and matches ``zeta``'s own ``(-40, 40)`` for the same reason.
#:
#: It was ``(-2, 2)`` first, written for a raw rate.  Against a unit normal that
#: is two sigma, and the optimizer sat on it: L-BFGS-B reported
#: ``CONVERGENCE: NORM OF PROJECTED GRADIENT`` on every cell of a ten-seed run
#: while the raw drift-block gradient stood at 4 to 41.  A bound a parameter can
#: legitimately reach is not a bound, it is a pin.
TREND_BOUND: tuple[float, float] = (-40.0, 40.0)

PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "log_threshold": (float(np.log(THRESHOLD_LO_MSH)), float(np.log(THRESHOLD_HI_MSH))),
    "log_split": (-20.0, 5.0),
    "log_drift_sigma": (-60.0, 2.0),
    "zeta": (-40.0, 40.0),
    "log_kappa0": (-20.0, 20.0),
}


def drift_block_indices(layout: ParameterLayout, static: dict) -> tuple[np.ndarray, np.ndarray]:
    """The drift parameters the prior regularizes, and its exact curvature there.

    This is the only place that knows the layout; ``inference.composite`` is kept
    free of it, matching the split the rest of the module already keeps.

    **The prior curvature is returned, not differentiated.**  ``log_prior``
    contributes ``-0.5 * ((log_sigma - mu) / DRIFT_LOG_SIGMA_SD)**2`` per free
    station and ``-0.5 * zeta**2`` per penalized innovation, so the block's prior
    Hessian is exactly diagonal -- ``DRIFT_LOG_SIGMA_SD**-2`` and ``1.0``.  The
    innovations being standardized is what makes this true, and it is also what
    makes a prior-whitened spectrum meaningful: whitening by the prior is already
    the parameterization, not a transformation chosen afterwards.

    Two kinds of entry are **excluded rather than folded in**, because for each of
    them "informed beyond the prior" is not a question with an answer:

    * the anchor's ``log_drift_sigma``, pinned to -50 inside ``_unpack`` and
      therefore carrying exactly zero curvature on both sides;
    * any ``zeta`` at a documented break, where ``log_prior`` masks the penalty to
      zero so the jump is free.  Note these are empty on every real run to date --
      ``run_network_calibration.py`` never passes ``metadata=``, so
      ``static["documented"]`` is all ``False`` and ``BREAK_SCALE`` never fires.

    Returns
    -------
    (indices, prior_diagonal)
        Positions in the full vector, and the prior curvature at each, strictly
        positive by construction.
    """
    slices = layout.slices()
    zeta_all = np.arange(slices["zeta"].start, slices["zeta"].stop)
    documented = np.asarray(static["documented"], dtype=bool)
    run_start = np.asarray(static["slot_is_run_start"], dtype=bool)
    anchor_slot = np.asarray(static["slot_station_row"]) == layout.anchor_row
    # Four exclusions now, all of them parameters no curvature can speak about:
    #   - documented breaks, whose jump is free and carries no prior;
    #   - each career's first slot, whose innovation no longer enters the
    #     trajectory at all since ``log_rate_ratio`` pins the run start;
    #   - the anchor's slots, which carry no innovation by construction;
    #   - the whole ``log_drift_sigma`` block, which is pinned in ``_unpack``.
    zeta = zeta_all[~(documented | run_start | anchor_slot)]
    if layout.freeze_drift:
        # A fifth exclusion, and it takes everything: under ``freeze_drift`` no
        # entry of ``zeta`` reaches the objective at all, so every one of them is
        # an exactly null direction.  Returning them would hand
        # ``prior_whitened_spectrum`` a block of zeros and a ``d_eff`` of zero
        # dressed up as a measurement.
        zeta = zeta[:0]

    if layout.drift_model in ("linear", "marginal"):
        # The drift block is the trend slice, not ``zeta``, and its prior
        # curvature is ``1 / scale**2`` rather than the identity: the walk's
        # innovations are standardized by construction, the trends are not.
        #
        # **Under ``marginal`` the same slice carries ``log sigma_o`` and the same
        # answer is right for a different reason.**  ``zeta`` is integrated out
        # there, so it is not a free parameter at all and cannot be the block a
        # spectrum is taken over; what is free is the scale.  Its prior curvature
        # is ``DRIFT_LOG_SIGMA_SD**-2``, which is 1.0 at the declared SD -- equal
        # to the trend's by arithmetic and not by sharing a reason, so it is
        # written out rather than inherited.
        trend_all = np.arange(slices["log_drift_sigma"].start, slices["log_drift_sigma"].stop)
        keep = np.arange(layout.n_stations) != layout.anchor_row
        if layout.drift_model == "marginal":
            return trend_all[keep], np.full(int(keep.sum()), DRIFT_LOG_SIGMA_SD**-2.0)
        # Unit, because the trend is non-centred like ``zeta``: the scale lives in
        # ``log_rate_ratio`` and the parameter itself carries a standard normal.
        return trend_all[keep], np.ones(int(keep.sum()))

    indices = zeta
    prior_diagonal = np.ones(len(zeta))
    return indices, prior_diagonal


def count_clipped_slots(
    log_threshold: np.ndarray,
    tolerance: float = 1e-12,
    layout: ParameterLayout | None = None,
) -> int:
    """Observer-years whose acuity sits on ``log_rate_ratio``'s hard clip.

    Worth its own number because it is **invisible to ``n_at_bound``**: the clip
    is applied to ``log_threshold + drift``, which is not an entry of the vector,
    so a slot can be pinned on either edge while every parameter is comfortably
    inside its box.  ``jnp.clip`` has zero gradient outside the interval, so each
    such slot contributes an exactly-null direction -- a degree of freedom the
    *clip* removed, not one the data failed to constrain.  It rises as a fit
    converges, which is precisely when it would otherwise be mistaken for a
    statement about the record.

    Pass the ``layout`` whenever one is to hand: the clip is a run parameter, and
    without it this counts against the module defaults, which is the wrong
    interval for any run that set its own.
    """
    log_threshold = np.asarray(log_threshold, dtype=float)
    lo = THRESHOLD_LO_MSH if layout is None else layout.threshold_lo_msh
    hi = THRESHOLD_HI_MSH if layout is None else layout.threshold_hi_msh
    low = float(np.log(lo)) + tolerance
    high = float(np.log(hi)) - tolerance
    return int(np.count_nonzero((log_threshold <= low) | (log_threshold >= high)))


def level_block_indices(layout: ParameterLayout) -> np.ndarray:
    """Thresholds, split rates and the overdispersion -- the covariance's own block.

    Factored out because two callers need exactly the same set and a silent
    divergence between them would be invisible: the Godambe correction computes
    its interval over these, and the marginal drift spectrum has to project
    exactly these out again.  The anchor's rows are pinned inside ``_unpack`` and
    carry zero curvature, so they are dropped from both.
    """
    slices = layout.slices()
    thresholds = np.delete(
        np.arange(slices["log_threshold"].start, slices["log_threshold"].stop),
        layout.anchor_row,
    )
    # **The split rates are gone from this block.**  They are pinned in
    # ``_unpack`` because no term in the objective separates ``k`` from ``s``, so
    # every one of them would enter here as an exactly-null direction and make the
    # inflation ratios NaN -- the same reason the anchor's own rows are dropped.
    return np.concatenate(
        [thresholds, np.arange(slices["log_kappa0"].start, slices["log_kappa0"].stop)]
    )


def free_parameter_indices(layout: ParameterLayout) -> np.ndarray:
    """The entries an optimizer should actually search over.

    **1,016 of the real network's 7,510 parameters carry no gradient at all.**
    ``_unpack`` pins ``log_split`` for every station, and ``log_drift_sigma`` too
    under every drift model but ``linear`` and ``marginal``, because no term in
    the objective can see either: the kernels never separate ``k`` from ``s``, and
    the likelihood sees only ``sigma * zeta``.  :func:`level_block_indices` and
    :func:`drift_block_indices` already drop them -- an exactly-null direction
    inside a covariance block makes every inflation ratio NaN -- but ``fit_mode``
    was handing all of them to the optimizer, so 13.5% of every L-BFGS-B history
    pair was built on directions with neither gradient nor curvature.

    The anchor's ``log_threshold`` is pinned too and goes the same way.

    This is a *mask*, not a reshape: the vector keeps full width everywhere
    outside the optimizer, exactly as the pinned blocks already do, so the layout,
    the bounds, the checkpoints and every index set keep their meaning.

    A test asserts the dropped entries really do carry ``max |grad| == 0``, which
    is how they were found; if a future drift model unpins one of these blocks,
    that test fails rather than this function silently lying.
    """
    slices = layout.slices()
    pinned = set(range(slices["log_split"].start, slices["log_split"].stop))
    pinned.add(int(slices["log_threshold"].start) + int(layout.anchor_row))
    if layout.drift_model not in ("linear", "marginal"):
        pinned.update(range(slices["log_drift_sigma"].start, slices["log_drift_sigma"].stop))
    else:
        # Under these two the slice is a trend coefficient or a real per-observer
        # scale and reaches ``log_rate_ratio`` unpinned -- only the anchor's own
        # entry is forced, and ``_unpack`` does that.
        pinned.add(int(slices["log_drift_sigma"].start) + int(layout.anchor_row))
    return np.array(sorted(set(range(layout.size)) - pinned), dtype=int)


def _checkpoint_path(checkpoint_dir: object | None, name: str):
    """``checkpoint_dir / name``, or ``None`` when checkpointing is off."""
    if checkpoint_dir is None:
        return None
    from pathlib import Path

    directory = Path(str(checkpoint_dir))
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def _settle_block(
    objective,
    theta,
    indices,
    *,
    bounds,
    maxiter,
    checkpoint=None,
    method="L-BFGS-B",
    maxcor=None,
    precondition=False,
):
    """Fit one block of the vector to its own mode, holding everything else.

    A spectrum is a statement about curvature **at a stationary point**, and no
    vector this project has on disk is one -- every arm reports ``grad_max`` near
    1e4, and the weak-mode note places the stall inside the drift subspace itself.
    Settling just that block makes theta stationary for the only function the
    Hessian differentiates, and records the gradient before and after so a reader
    can see whether it worked rather than assume it.
    """
    from gn_next_gen.inference.composite import fit_mode

    indices = np.asarray(indices, dtype=np.int64)
    full = jnp.asarray(theta)

    def reduced(sub):
        return objective(full.at[indices].set(sub))

    start = np.asarray(theta, dtype=float)[indices]
    before = float(np.abs(np.asarray(jax.grad(reduced)(jnp.asarray(start)))).max())
    fit = fit_mode(
        reduced,
        start,
        maxiter=maxiter,
        ftol=0.0,
        bounds=[bounds[int(i)] for i in indices],
        checkpoint=checkpoint,
        # No ``free`` here: ``indices`` is already the reduction, and the drift
        # block never contains a pinned entry -- ``drift_block_indices`` drops
        # them for its own reason.
        method=method,
        maxcor=maxcor,
        precondition=precondition,
    )
    settled = np.asarray(theta, dtype=float).copy()
    accepted = bool(np.isfinite(fit.objective))
    if accepted:
        settled[indices] = fit.theta
    after = float(np.abs(np.asarray(jax.grad(reduced)(jnp.asarray(settled[indices])))).max())
    meta = {
        "objective": fit.objective,
        "accepted": accepted,
        "n_iterations": fit.n_iterations,
        "success": fit.success,
        "message": fit.message,
        "seconds": fit.seconds,
        "grad_max_before": before,
        "grad_max_after": after,
        "n_parameters": int(len(indices)),
        "max_log_activity_shift": 0.0,
    }
    return settled, meta


def _marginal_drift_block(layout, static, drift_indices, drift_prior):
    """Widen the index set to the whole free vector and point at the drift inside it.

    The conditional spectrum holds the levels at their fitted values, which
    **overstates** what the data says about drift wherever the two are confounded
    -- and a career-long drift is very nearly a level shift.  Marginalizing takes
    the curvature over both and Schur-complements the levels away.

    The levels' prior diagonal is set to one, and that is exact rather than a
    convenience: a diagonal whitening commutes with the Schur complement, so the
    marginalized block depends only on the *drift* entries of the whitening and
    the levels' own values cancel.  Giving them their true prior curvature would
    change nothing and would invite a reader to think it mattered.
    """
    levels = level_block_indices(layout)
    drift_indices = np.asarray(drift_indices, dtype=np.int64)
    indices = np.concatenate([drift_indices, levels])
    prior = np.concatenate([np.asarray(drift_prior, dtype=float), np.ones(len(levels))])
    block = np.arange(len(drift_indices))
    return indices, prior, block


def drift_excess_fit(objective, theta, layout, d_eff: float) -> dict:
    r"""How much better the drift fits than noise alone would — the gate's statistic.

    .. math::

        Z = \frac{2\,[\,\log L(\hat\delta) - \log L(0)\,] - d_\mathrm{eff}}
                  {\sqrt{2\,d_\mathrm{eff}}}

    **This replaces the null test that voided the last measurement.**  That test
    asked whether ``d_eff`` goes to zero on a drift-free world, and assumed the
    fitted drift scale would collapse there.  It could not: the scale and the
    innovations formed a ridge, so the premise never held, and the test was
    passable only by breaking the model — a centred parameterization would have
    returned zero by switching the drift block off entirely.

    ``Z`` asks a question the parameterization cannot reach.  A block with
    ``d_eff`` effective parameters fitted to pure noise improves the log
    likelihood by ``d_eff/2`` nats in expectation, with variance ``d_eff/2``; so
    on a world with no drift ``Z`` sits near zero **whatever** the scale is, how
    the block is coordinatized, or how much of the fit the prior is doing.  On a
    drifting world the drift explains more than noise would and ``Z`` grows.

    Two objective evaluations on top of the Hessian already computed.
    """
    zeta = layout.slices()["zeta"]
    fitted = jnp.asarray(theta)
    still = jnp.asarray(np.asarray(theta, dtype=float).copy()).at[zeta].set(0.0)
    gain = float(objective(fitted)) - float(objective(still))
    scale = np.sqrt(2.0 * max(d_eff, 1e-12))
    return {
        "loglik_gain": gain,
        "expected_gain": 0.5 * float(d_eff),
        "z": (2.0 * gain - float(d_eff)) / scale,
    }


def _drift_spectrum_frame(spectrum, inputs, layout, static) -> pd.DataFrame:
    """Attribute ``d_eff`` to parameters, and so to observers and to years.

    ``shrinkage`` sums to ``d_eff`` by construction, so this frame is that integer
    decomposed -- and the decomposition, not the integer, is what sets a knot
    spacing.  "One degree of freedom per career before 1850 and six after 1950" is
    an instruction; "d_eff = 400" is not.
    """
    slices = layout.slices()
    sigma_start = slices["log_drift_sigma"].start
    zeta_start = slices["zeta"].start

    rows = []
    for position, index in enumerate(np.asarray(spectrum.indices, dtype=np.int64)):
        share = float(spectrum.shrinkage[position])
        if int(index) < zeta_start:
            station = int(inputs.stations[int(index) - sigma_start])
            rows.append({"kind": "sigma", "station": station, "year": -1, "shrinkage": share})
        else:
            slot = int(index) - zeta_start
            rows.append(
                {
                    "kind": "zeta",
                    "station": int(inputs.slot_station[slot]),
                    "year": int(inputs.slot_year[slot]),
                    "shrinkage": share,
                }
            )
    return pd.DataFrame(rows)


def fit_objective(inputs: NetworkInputs, layout: ParameterLayout, static):
    """The function a fit maximizes, which is not the same function for every arm.

    Every arm but ``marginal`` maximizes :func:`composite_loglik` directly.  The
    ``marginal`` arm maximizes :func:`drift_marginal_loglik`, which is the same
    objective with ``zeta`` integrated out rather than optimized -- so its vector
    is shorter in substance though not in shape, and :func:`parameter_bounds`
    pins the ``zeta`` entries to zero to say so.

    One function so that the outer loop and the settle pass cannot disagree about
    what is being maximized: they built their objectives separately, and a fit
    whose settle pass optimized a different function from its passes would be
    very hard to see.
    """
    if layout.drift_model == "marginal":
        indices = zeta_integration_indices(layout, static)

        def objective(vector):
            value, _aux = drift_marginal_loglik(
                vector, inputs, layout, static, zeta_indices=indices
            )
            return value

        return objective

    def objective(vector):
        return composite_loglik(vector, inputs, layout, static)

    return objective


def parameter_bounds(layout: ParameterLayout) -> list[tuple[float, float]]:
    """``PARAMETER_BOUNDS`` expanded to one pair per entry of the vector."""
    bounds = [(-np.inf, np.inf)] * layout.size
    for name, span in layout.slices().items():
        pair = PARAMETER_BOUNDS[name]
        if name == "log_threshold":
            # **From the layout, not the module dict.**  The clip is a run
            # parameter and the bound has to track it: the entry in
            # ``PARAMETER_BOUNDS`` is the default's value and would silently be
            # wrong for any run that set its own ceiling, in the direction that
            # manufactures a flat direction -- see the field's docstring.
            pair = (
                float(np.log(layout.threshold_lo_msh)),
                float(np.log(layout.threshold_hi_msh)),
            )
        if name == "log_drift_sigma" and layout.drift_model == "linear":
            # A trend in log acuity per year, not a log scale.  The walk's own
            # bound on a single innovation is ``DRIFT_SIGMA * 40``; anything past
            # that is a career the clip would swallow whole, and ``(-60, 2)`` --
            # right for a log scale -- is meaningless here and badly asymmetric.
            pair = TREND_BOUND
        if name == "zeta" and layout.drift_model == "marginal":
            # **Pinned by the box, because under this arm they are not parameters
            # at all.**  ``drift_marginal_loglik`` overwrites every one of these
            # entries with its own inner solution, so each is invisible to the
            # outer objective and would reach L-BFGS-B as an exactly null
            # direction -- 122 of them on a small world, the pathology
            # ``_unpack`` pins ``log_split`` to avoid.  Pinning here and not in
            # ``_unpack`` is deliberate: the inner solve has to be able to write
            # into these entries, and ``_unpack`` would zero them again.
            pair = (0.0, 0.0)
        for index in range(span.start, span.stop):
            bounds[index] = pair
    return bounds


def _at_bound(theta: np.ndarray, bounds, tolerance: float = 1e-8) -> int:
    """How many entries are resting on a box constraint.

    Reported rather than asserted: a bound that binds is a statement about the
    data that the PI should see, and silently clamping it would hide exactly the
    kind of pinned-at-the-ceiling behaviour Step 2 measured in UEA21 and GRP.
    """
    vector = np.asarray(theta, dtype=float)
    return int(
        sum(
            1
            for value, (low, high) in zip(vector, bounds, strict=True)
            if abs(value - low) <= tolerance or abs(value - high) <= tolerance
        )
    )


def _grad_max(objective, theta, *, free: np.ndarray | None = None) -> float:
    """``max |grad objective|`` at ``theta`` -- how stationary a mode really is.

    One backward pass.  Cheap enough to run on every fit, and nothing on disk
    could answer the question without it: ``fit_mode`` records scipy's own
    convergence verdict inside ``NetworkFit.passes``, which was never written to
    a run's ``meta.json``.

    ``free`` restricts the maximum to the entries an optimizer searched, from
    :func:`free_parameter_indices`.  **Both are reported**, because they answer
    different questions and the difference is itself a diagnostic: the pinned
    blocks carry exactly zero, so a gap between the two can only come from an
    entry resting on a box constraint, where a non-zero gradient is what the KKT
    conditions allow rather than evidence of a missed mode.

    Measured on ``ou-20`` (2026-12-08): the argmax is a *free* ``log_threshold``
    entry at 1.45e6 against 6,240 as the largest on any bound entry, so the
    published ``mode_grad_max`` figures are not an artifact of the box.  The
    variant exists so that stays checkable rather than remembered.
    """
    gradient = jnp.abs(jax.grad(objective)(jnp.asarray(theta)))
    if free is not None:
        gradient = gradient[jnp.asarray(free)]
    return float(jnp.max(gradient))


def _year_block_score(objective, theta, indices, static_builder):
    """A closure that reweights whole calendar years and returns the score.

    One gradient evaluation per bootstrap resample, no refitting -- which is what
    keeps 200 resamples affordable on the full network.

    **The year weights are a traced argument, not a closure variable.**  Building a
    fresh closure per resample makes JAX retrace and recompile the whole objective
    every time, which turns 200 cheap gradients into 200 compilations.  This is the
    same trap Step 1 recorded for ``TruncatedLikelihood``: hoist everything that
    does not change out of the inner loop, and the cost collapses.
    """
    full = jnp.asarray(theta)
    sub_theta = jnp.asarray(theta[indices])

    @jax.jit
    def gradient(weights):
        def reduced(sub):
            return objective(full.at[indices].set(sub), static_builder(weights))

        return jax.grad(reduced)(sub_theta)

    def score(multiplicity: np.ndarray) -> np.ndarray:
        return np.asarray(gradient(jnp.asarray(multiplicity, dtype=float)), dtype=float)

    return score


def calibrate_network(
    observations: pd.DataFrame,
    *,
    detection: DetectionGrid,
    activity_map: ActivityMap,
    anchor_station: int,
    name: str = "NetCal",
    kernel: str = "hybrid",
    metadata: pd.DataFrame | None = None,
    graph: OverlapGraph | None = None,
    catalogue: object | None = None,
    fingerprint_weight: float = 1.0,
    lambda_penalty: float = LAMBDA_PENALTY,
    drift_log_sigma_mean: float = DRIFT_LOG_SIGMA_MEAN,
    drift_ell: float = DRIFT_ELL_YEARS,
    n_outer: int = 4,
    n_bootstrap: int = 200,
    n_draws: int = 400,
    seed: int = 0,
    maxiter: int = 600,
    optimizer: str = "L-BFGS-B",
    maxcor: int | None = None,
    precondition: bool = False,
    search_free: bool = False,
    correct: bool = True,
    weak_mode_policy: str = "keep",
    ensemble: str = "corrected",
    bounded: bool = False,
    settle: bool = False,
    ftol: float | None = None,
    gtol: float | None = None,
    probe_negative: int = 0,
    drift_spectrum: bool = False,
    drift_settle: bool = False,
    drift_marginal: bool = False,
    covariance_drift: bool = False,
    freeze_drift: bool = False,
    drift_model: str = "walk",
    drift_linear_sigma_msh: float = DRIFT_LINEAR_SIGMA_MSH,
    drift_linear_t_floor_msh: float = DRIFT_LINEAR_T_FLOOR_MSH,
    threshold_lo_msh: float = THRESHOLD_LO_MSH,
    threshold_hi_msh: float = THRESHOLD_HI_MSH,
    checkpoint_dir: object | None = None,
    day_tolerance: int | None = None,
    min_overlap_days: int | None = None,
    min_distinct_values: int | None = None,
    legacy_acf_index: bool = False,
    legacy_activity_weighting: bool = False,
) -> NetworkFit:
    """Fit every observer concurrently, then correct the uncertainty.

    The outer loop is the activity fixed point: the detection ratio needs an
    activity level, the activity level comes from the series, and the series needs
    the detection ratio.  Three to five passes settle it (``n_outer``).  It is a
    fixed point, not a circle -- the same structure Step 4 formalizes with a latent
    activity state.

    ``legacy_acf_index`` and ``legacy_activity_weighting`` reproduce the two
    pre-2026-12-12 defects, in :func:`build_inputs` and :func:`make_static`
    respectively, so the step-3-24 correction arms run at one ``source_sha256``.
    They touch disjoint terms of the objective and are removed once that report
    ships; see each function for what it does.
    """
    from gn_next_gen.graph import diagnostics as graph_diagnostics
    from gn_next_gen.inference.composite import (
        FIT_METHODS,
        draw_parameters,
        expand_covariance,
        fit_mode,
        godambe_correction,
        prior_whitened_spectrum,
    )

    anchor_rows = observations[observations["station"] == anchor_station]
    if anchor_rows.empty:
        raise ValueError(
            f"the anchor station {anchor_station} is absent from the observations; "
            "a network fit has no scale without it (ADR-003)"
        )
    reference_counts = pd.DataFrame(
        {
            "date_ord": anchor_rows["date_ord"].to_numpy(),
            "n_groups": anchor_rows["groups"].to_numpy(),
        }
    )

    count_pmf = None
    if catalogue is not None:
        from gn_next_gen.models.emissions import count_pmf_from_counts

        count_pmf = count_pmf_from_counts(reference_counts, catalogue.activity)

    inputs = build_inputs(
        observations,
        detection=detection,
        activity_map=activity_map,
        anchor_station=anchor_station,
        graph=graph,
        metadata=metadata,
        day_tolerance=day_tolerance,
        min_overlap_days=min_overlap_days,
        min_distinct_values=min_distinct_values,
        reference_counts=reference_counts,
        legacy_acf_index=legacy_acf_index,
    )
    layout = layout_for(
        inputs,
        freeze_drift=freeze_drift,
        drift_model=drift_model,
        threshold_lo_msh=threshold_lo_msh,
        threshold_hi_msh=threshold_hi_msh,
    )
    theta = initial_parameters(inputs, layout)

    bounds = parameter_bounds(layout) if bounded else None
    # **Opt-in, so every committed fit still reproduces.**  Searching the free
    # subvector is a change of problem, not just of optimizer -- 1,016 of the
    # real network's 7,510 entries carry exactly zero gradient -- so it rides
    # with the optimizer choice rather than switching on by itself.
    if optimizer not in FIT_METHODS:
        raise ValueError(f"unknown optimizer {optimizer!r}; expected one of {FIT_METHODS}")
    free_indices = free_parameter_indices(layout) if search_free else None
    passes: list[dict] = []
    fitted_objective = None
    static = None
    stage_seconds: dict[str, float] = {}
    stage_start = time.time()
    for outer in range(max(int(n_outer), 1)):
        static = make_static(
            inputs,
            kernel=kernel,
            fingerprint_weight=fingerprint_weight,
            lambda_penalty=lambda_penalty,
            drift_log_sigma_mean=drift_log_sigma_mean,
            drift_ell=drift_ell,
            drift_linear_sigma_msh=drift_linear_sigma_msh,
            drift_linear_t_floor_msh=drift_linear_t_floor_msh,
            count_pmf=count_pmf,
            legacy_activity_weighting=legacy_activity_weighting,
        )

        objective = fit_objective(inputs, layout, static)

        # The objective at the point this pass *starts* from.  Recorded because
        # the arms found passes returning NaN, and a pass that begins non-finite
        # is a different fault from one that wanders into NaN during its line
        # search: the first blames the activity refresh that preceded it, the
        # second blames the objective's own domain.
        objective_start = float(objective(jnp.asarray(theta)))
        fit = fit_mode(
            objective,
            theta,
            maxiter=maxiter,
            ftol=ftol,
            gtol=gtol,
            bounds=bounds,
            method=optimizer,
            free=free_indices,
            maxcor=maxcor,
            precondition=precondition,
        )

        # **A pass that did not improve the objective does not get to set theta.**
        # This loop used to take ``fit.theta`` unconditionally, and on Step 3's R1
        # two of the four passes return ``objective = nan`` with scipy's
        # ``ABNORMAL`` termination -- so the vector the covariance was computed at
        # came from a failed optimization, and the 271 directions of negative
        # curvature followed from that rather than from anything about the
        # likelihood.  Nothing reported it, because ``success`` lived in ``passes``
        # and ``passes`` was never written out.
        accepted = bool(np.isfinite(fit.objective)) and fit.objective >= objective_start
        if accepted:
            theta = fit.theta
            # The function this pass minimized, kept so the diagnostics below can
            # ask whether theta is stationary for *it* as well as for the
            # refreshed one.
            fitted_objective = objective

        series = combine_series(theta, inputs, layout, static)
        previous = inputs.activity.copy()
        inputs = _refresh_activity(inputs, series, activity_map, detection)
        shift = float(
            np.nanmax(
                np.abs(
                    np.log(np.maximum(inputs.activity, 1e-9)) - np.log(np.maximum(previous, 1e-9))
                )
            )
        )
        passes.append(
            {
                "pass": outer,
                "objective_start": objective_start,
                "objective": fit.objective,
                "accepted": accepted,
                "n_iterations": fit.n_iterations,
                "success": fit.success,
                "message": fit.message,
                "seconds": fit.seconds,
                "max_log_activity_shift": shift,
            }
        )
        if shift < 0.01:
            break

    stage_seconds["mode"] = time.time() - stage_start
    stage_start = time.time()

    static = make_static(
        inputs,
        kernel=kernel,
        fingerprint_weight=fingerprint_weight,
        lambda_penalty=lambda_penalty,
        drift_log_sigma_mean=drift_log_sigma_mean,
        drift_ell=drift_ell,
        drift_linear_sigma_msh=drift_linear_sigma_msh,
        drift_linear_t_floor_msh=drift_linear_t_floor_msh,
        count_pmf=count_pmf,
        legacy_activity_weighting=legacy_activity_weighting,
    )

    final_objective = fit_objective(inputs, layout, static)

    if settle:
        # One more fit, on the objective the covariance is actually taken of.
        #
        # The outer loop's last action is ``_refresh_activity``, not a fit, so
        # without this the mode belongs to pass k and the Hessian to pass k+1.
        # ``max_log_activity_shift < 0.01`` bounds how far the *activity* moved; it
        # says nothing about the gradient that move leaves behind, and a 1,015-
        # dimensional block only has to be slightly off-stationary to show
        # directions of negative curvature.  Off by default: every committed fit
        # was produced without it, and ``--settle`` is how the arms measure what it
        # is worth before it becomes the default.
        before = float(final_objective(jnp.asarray(theta)))
        settled = fit_mode(
            final_objective,
            theta,
            maxiter=maxiter,
            ftol=ftol,
            gtol=gtol,
            bounds=bounds,
            method=optimizer,
            free=free_indices,
            maxcor=maxcor,
            precondition=precondition,
        )
        accepted = bool(np.isfinite(settled.objective)) and settled.objective >= before
        if accepted:
            theta = settled.theta
            fitted_objective = final_objective
        passes.append(
            {
                "pass": "settle",
                "objective_start": before,
                "objective": settled.objective,
                "accepted": accepted,
                "n_iterations": settled.n_iterations,
                "success": settled.success,
                "message": settled.message,
                "seconds": settled.seconds,
                "max_log_activity_shift": 0.0,
            }
        )
        stage_seconds["settle"] = settled.seconds

    # **theta minimizes the previous pass's objective, not this one.**  The outer
    # loop fits, then calls ``_refresh_activity``, then breaks -- so the last thing
    # that happens before the covariance is computed is a change to the objective,
    # not a fit.  ``grad_max`` is therefore the number that decides what R1's
    # non-positive curvature directions mean: large, and theta is simply off-mode
    # for the function being differentiated; near zero, and the saddle is real.
    # ``grad_max_at_fit`` is the same quantity for the objective theta *was* fitted
    # against, which separates an unconverged optimizer from a shifted objective.
    mode_diagnostics = {
        "grad_max": _grad_max(final_objective, theta),
        # The same maximum over the entries an optimizer could actually move.
        # Identical to ``grad_max`` unless something rests on a box constraint,
        # where a non-zero gradient is what KKT allows rather than a missed mode.
        "grad_max_free": _grad_max(final_objective, theta, free=free_parameter_indices(layout)),
        "grad_max_at_fit": (
            _grad_max(fitted_objective, theta) if fitted_objective is not None else float("nan")
        ),
    }

    # Breaks, read off the fitted trajectory (criterion A21).  Computed here rather
    # than by the caller because it needs the drift scales, which live in theta.
    _, _, log_drift_sigma, _, _ = _unpack(jnp.asarray(theta), layout)
    drift_sigma = {
        int(station): float(np.exp(np.asarray(log_drift_sigma)[row]))
        for row, station in enumerate(inputs.stations)
    }
    slot_log_r, slot_log_threshold = log_rate_ratio(jnp.asarray(theta), inputs, layout, static)
    break_detections, break_opportunities = detect_breaks(
        inputs.slot_station, inputs.slot_year, np.asarray(slot_log_r), drift_sigma
    )
    n_clipped_slots = count_clipped_slots(np.asarray(slot_log_threshold), layout=layout)

    # The drift block's own spectrum: how many drift directions the data holds
    # beyond the prior.  Computed before ``correct`` because the two answer
    # different questions and the sandwich costs ten minutes this does not need.
    spectrum = None
    spectrum_frame = None
    if drift_spectrum and not freeze_drift:
        drift_indices, drift_prior = drift_block_indices(layout, static)
        if drift_settle:
            # A mode for the *reduced* objective, which is the only function being
            # differentiated.  Every theta on disk has ``grad_max`` near 1e4 and
            # the stall is in this very subspace, so a Hessian taken there is not
            # an information matrix.  Levels stay at their fitted values.
            theta, settle_meta = _settle_block(
                final_objective,
                theta,
                drift_indices,
                bounds=parameter_bounds(layout),
                maxiter=maxiter,
                checkpoint=_checkpoint_path(checkpoint_dir, "theta_drift_settled.npy"),
                method=optimizer,
                maxcor=maxcor,
                precondition=precondition,
            )
            passes.append({"pass": "drift_settle", **settle_meta})
            slot_log_r, slot_log_threshold = log_rate_ratio(
                jnp.asarray(theta), inputs, layout, static
            )
            n_clipped_slots = count_clipped_slots(np.asarray(slot_log_threshold), layout=layout)
        block = None
        if drift_marginal:
            # Marginalizing the levels means the full vector enters the Hessian and
            # the drift block is recovered by Schur complement.  It is the honest
            # number where a career-long drift and a level shift are confounded,
            # and it is only available when the level block is positive definite.
            drift_indices, drift_prior, block = _marginal_drift_block(
                layout, static, drift_indices, drift_prior
            )
        spectrum = prior_whitened_spectrum(
            final_objective,
            theta,
            indices=drift_indices,
            prior_diagonal=drift_prior,
            block=block,
            checkpoint=_checkpoint_path(checkpoint_dir, "hessian.dat"),
            progress=True,
            # Gate G-TR-1's instrument.  Shares ``probe_negative`` with the
            # Godambe correction deliberately: one flag, one meaning, and a run
            # cannot probe one block and silently not the other.
            probe_negative=probe_negative,
        )
        spectrum_frame = _drift_spectrum_frame(spectrum, inputs, layout, static)

        # The likelihood alone, with the priors taken off: Z asks how much the
        # drift beats noise, and a prior term would be counted as explanation.
        def likelihood_only(vector):
            return composite_loglik(vector, inputs, layout, static) - log_prior(
                vector, layout, static
            )

        excess = drift_excess_fit(likelihood_only, theta, layout, spectrum.d_eff)

    correction = None
    draws = None
    covariance = None
    if correct:
        # The anchor's own entries are pinned inside ``_unpack``, so they carry
        # exactly zero curvature.  Including them would put two certainly-null
        # directions into the covariance block and make every inflation ratio NaN.
        indices = level_block_indices(layout)
        if covariance_drift:
            # **The ~4,170 drift parameters the released ensemble never drew
            # from.**  Production builds its sandwich over the level block alone,
            # so every innovation sits outside the covariance -- and a block that
            # is not in the covariance cannot widen an interval, which is a
            # concrete candidate for the tail coverage miss.
            # ``scripts/coverage_with_drift.py`` measured the difference on two
            # worlds: 90% coverage 0.549 -> 0.863 (S7) and 0.379 -> 0.922 (S9).
            #
            # This is **not** routed through ``level_block_indices``: that
            # function's two callers must keep returning the same set, because the
            # drift spectrum projects exactly it back out again, and widening it
            # there would silently change what the spectrum measures.
            drift_indices, _prior_curvature = drift_block_indices(layout, static)
            indices = np.concatenate([indices, drift_indices])
            if len(np.unique(indices)) != len(indices):
                raise ValueError(
                    "the level and drift blocks overlap; a duplicated index would "
                    "make the covariance singular rather than merely wrong"
                )

        def static_builder(multiplicity):
            rebuilt = dict(static)
            rebuilt["year_weight"] = multiplicity
            return rebuilt

        def objective_with(vector, built):
            return composite_loglik(vector, inputs, layout, built)

        def deterministic(vector, static=static, inputs=inputs, layout=layout):
            """Priors plus smoothness: everything the bootstrap holds fixed."""
            return log_prior(vector, layout, static) + activity_spline_penalty(
                log_rate_ratio(vector, inputs, layout, static)[0], static
            )

        correction = godambe_correction(
            final_objective,
            theta,
            indices=indices,
            deterministic_objective=deterministic,
            block_score=_year_block_score(objective_with, theta, indices, static_builder),
            n_bootstrap=n_bootstrap,
            n_blocks=len(inputs.years),
            seed=seed,
            weak_mode_policy=weak_mode_policy,
            probe_negative=probe_negative,
        )
        covariance = expand_covariance(correction, layout.size, which=ensemble)
        draws = draw_parameters(theta, covariance, n_draws=n_draws, seed=seed + 1)

    stage_seconds["correction"] = time.time() - stage_start
    stage_start = time.time()

    anchors = {"anchor": [anchor_station]}
    diagnostics = graph_diagnostics.observer_diagnostics(inputs.graph, anchors)
    diagnostics = diagnostics.rename(columns={"anchored_anchor": "anchored_to_anchor"})

    series = combine_series(theta, inputs, layout, static, draws=draws)
    stage_seconds["series"] = time.time() - stage_start
    stage_start = time.time()
    observers = observer_table(
        theta,
        inputs,
        layout,
        static,
        covariance=covariance,
        cov_indices=correction.indices if correction is not None else None,
        diagnostics=diagnostics[
            [
                "station",
                "component",
                "degree",
                "on_bridge",
                "anchored",
                "fingerprint_only",
                "first_year",
                "last_year",
            ]
        ],
    )

    stage_seconds["observers"] = time.time() - stage_start
    empirical_share = float(
        np.mean(
            (inputs.activity >= detection.meta.get("coverage_lo", -np.inf))
            & (inputs.activity <= detection.meta.get("coverage_hi", np.inf))
        )
    )
    meta = {
        "name": name,
        "kernel": kernel,
        "n_outer": len(passes),
        "fingerprint_weight": fingerprint_weight,
        "lambda_penalty": lambda_penalty,
        "drift_log_sigma_mean": drift_log_sigma_mean,
        # Recorded on every run, not only the OU ones: a reader comparing two
        # arms needs to see that a walk arm ignored it rather than guess.
        "drift_ell_years": drift_ell,
        # The acuity clip, for the same reason and a sharper one: since it became
        # a run parameter, a fit whose ceiling is not recorded is a fit that
        # cannot be compared with another, and ``n_clipped_slots`` below is
        # counted against exactly this interval.
        "drift_linear_sigma_msh": float(drift_linear_sigma_msh),
        "drift_linear_t_floor_msh": float(drift_linear_t_floor_msh),
        "threshold_lo_msh": float(layout.threshold_lo_msh),
        "threshold_hi_msh": float(layout.threshold_hi_msh),
        # The optimizer's own settings, for the same reason ``drift_ell_years``
        # is here: two arms differing only in how the mode was searched for are
        # otherwise indistinguishable in the summary table the gates are read off.
        "optimizer": optimizer,
        "maxcor": maxcor,
        "precondition": bool(precondition),
        "search_free": bool(search_free),
        "n_searched": int(len(free_indices)) if free_indices is not None else layout.size,
        "n_parameters": layout.size,
        "n_bootstrap": n_bootstrap if correct else 0,
        # Recorded next to the bootstrap size because the two together are what
        # an interval's width means: a run cannot be compared with another whose
        # ensemble was drawn differently, and §8 compares runs.
        "n_draws": n_draws if correct else 0,
        "activity_years_measured": empirical_share,
        "detection_source": detection.meta.get("source"),
        "stage_seconds": stage_seconds,
        "total_seconds": float(sum(stage_seconds.values())),
        # Convergence, persisted.  ``passes`` carries scipy's success flag and
        # message per outer pass; it was built and then dropped before any run
        # wrote its metadata, so no fit on disk could be checked.
        "passes": passes,
        "n_passes_rejected": int(sum(1 for entry in passes if not entry.get("accepted", True))),
        "bounded": bool(bounded),
        "n_at_bound": _at_bound(theta, bounds) if bounds is not None else 0,
        # On every fit, not only a frozen one: a reader comparing two objectives
        # has to be able to tell from the metadata alone which model each is.
        "freeze_drift": bool(freeze_drift),
        "drift_model": str(drift_model),
        "settle": bool(settle),
        "ftol": ftol,
        "gtol": gtol,
        "probe_negative": int(probe_negative),
        "ensemble": ensemble,
        # A21.  The detections travel as a frame on the metadata, which is the
        # shape ``scoring.score`` already reads; ``break_opportunities`` is what
        # gives the Heidke score a sample space.
        "break_detections": break_detections,
        "break_opportunities": break_opportunities,
        "n_break_detections": int(len(break_detections)),
        # Reported on every fit, not only on a spectrum run: a slot pinned on the
        # acuity clip carries no gradient, so it is a degree of freedom the clip
        # removed rather than one the data failed to constrain -- and ``n_at_bound``
        # cannot see it, because the clip is on ``log_threshold + drift`` and not
        # on an entry of the vector.
        "n_clipped_slots": n_clipped_slots,
        **{f"mode_{k}": v for k, v in mode_diagnostics.items()},
        "activity_map": activity_map.as_row(),
        **inputs.meta,
    }
    if spectrum is not None:
        meta["drift_spectrum"] = {
            "d_eff": spectrum.d_eff,
            "d_eff_raw": spectrum.d_eff_raw,
            "n_nonpositive": spectrum.n_nonpositive,
            "n_prior_dominated": spectrum.n_prior_dominated,
            "gradient_max": spectrum.gradient_max,
            "drift_settle": bool(drift_settle),
            "drift_marginal": bool(drift_marginal),
            **excess,
            **spectrum.meta,
        }
        # A frame rather than a scalar, so the integer can be decomposed per
        # observer and per decade.  The runner's metadata filter drops frames, the
        # same way it already does for ``break_detections``.
        meta["drift_spectrum_frame"] = spectrum_frame
        from gn_next_gen.inference.composite import spectrum_report

        meta["drift_spectrum_eigen"] = spectrum_report(spectrum)
    if correction is not None:
        meta["median_inflation"] = correction.median_inflation
        meta["n_weak_modes"] = correction.n_weak_modes
        # **Which covariance produced the intervals, recorded on the run itself.**
        # Two runs with the same flags but different answers here are not
        # comparable, and every released cell to date carries the ``False``
        # version -- so a score file without this field means "levels only".
        meta["covariance_drift"] = bool(covariance_drift)
        meta["covariance_n_indices"] = int(len(correction.indices))
        meta.update({f"correction_{k}": v for k, v in correction.meta.items()})

    return NetworkFit(
        theta=theta,
        inputs=inputs,
        layout=layout,
        static=static,
        series=series,
        observers=observers,
        correction=correction,
        draws=draws,
        passes=passes,
        meta=meta,
    )


def _refresh_activity(
    inputs: NetworkInputs,
    series: pd.DataFrame,
    activity_map: ActivityMap,
    detection: DetectionGrid,
) -> NetworkInputs:
    """One pass of the fixed point: the new series implies a new activity level."""
    smoothed = smooth_counts(series["date_ord"].to_numpy(), series["gn"].to_numpy())
    by_year = (
        pd.DataFrame(
            {
                "year": np.floor(decimal_year(smoothed.index.to_numpy())).astype(np.int64),
                "gn": smoothed.to_numpy(),
            }
        )
        .groupby("year")["gn"]
        .mean()
        .reindex(inputs.years)
    )
    updated = np.asarray(activity_map(by_year.to_numpy()), dtype=float)
    fallback = float(activity_map(np.array(1.0)))
    updated = np.where(np.isfinite(updated) & (updated > 0), updated, fallback)
    inputs.activity = np.clip(updated, detection.activity.min(), detection.activity.max())
    return inputs


# ---------------------------------------------------------------------------
# A matched simulator, for recovery tests only
# ---------------------------------------------------------------------------


def simulate_matched_network(
    detection: DetectionGrid,
    *,
    n_observers: int = 40,
    n_days: int = 4000,
    first_ord: int = 700_000,
    cycle_days: float = 4015.0,
    gn_min: float = 0.4,
    gn_max: float = 6.0,
    threshold_lo: float = 8.0,
    threshold_hi: float = 160.0,
    observing_fraction: float = 0.45,
    career_fraction: float = 0.5,
    drift_sigma: float = 0.0,
    split_rate: float = 0.0,
    anchor_station: int = ANCHOR_STATION,
    activity_map: ActivityMap | None = None,
    noise_free: bool = False,
    legacy_activity_weighting: bool = False,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A network generated by *this* model, for recovery tests.

    **This is not a benchmark and must never be reported as one.**  It is matched to
    the estimator by construction, so it tests the solver and the parameterization
    and nothing else.  The research corpus is blunt about the distinction:
    "benchmarks that reuse the same generative model as the inference method will
    overstate performance", which is why Step 2's blind benchmark exists and is
    deliberately misspecified in four stated ways.

    What a matched simulation *is* good for is the SDSS test: their noise-free
    simulations reached about 0.1%, "so the residual error came from model
    misspecification rather than from statistics", and the report's conclusion is
    that "calibration quality is therefore limited by model misspecification, not by
    solver or statistics".  Recovery here bounds the solver's own contribution, so
    whatever the blind benchmark leaves over is attributable elsewhere.

    ``noise_free`` is that test, and it is one switch rather than four because the
    four have to move together to mean anything.  It replaces every *sampling*
    step by its own expectation while leaving the model untouched: the latent
    count becomes its activity-conditional **mean** under the same empirical PMF
    (never a substitute law -- swapping in a plain Poisson makes the simulation
    unmatched and introduces a threshold bias of +0.76 in log that belongs to the
    mismatch); detection becomes the deterministic ``latent * k`` instead of a
    binomial thinning plus a Poisson over-count; and the anchor observes every
    day rather than a random nine in ten.  Drift and splitting are already off by
    default.  What remains is the estimator against arithmetic, so anything it
    fails to recover is the solver or the parameterization and nothing else.

    ``legacy_activity_weighting`` has to be here as well as on
    :func:`make_static`, and the two have to be set together.  The count prior is
    read by the simulator and the estimator alike, so correcting only one makes
    this world **unmatched** -- the very failure the paragraph above warns about,
    arriving silently.  It is the step-3-24 bug-compatibility switch, so that
    batch B can fit four *matched* arms rather than two matched and two mixed;
    removed with its counterparts once report 24 ships.

    Returns ``(observations, truth)`` where ``truth`` carries each station's true
    threshold and the latent daily count.
    """
    from gn_next_gen.models.emissions import empirical_count_pmf

    rng = np.random.default_rng(seed)
    days = first_ord + np.arange(n_days)
    phase = 2.0 * np.pi * np.arange(n_days) / cycle_days
    level = gn_min + 0.5 * (gn_max - gn_min) * (1.0 - np.cos(phase))

    # Activity through the activity map, and the latent count from the reference's
    # own activity-conditional distribution -- the same two objects the estimator
    # reads.  Drawing the latent count from a plain Poisson instead makes this test
    # quietly *unmatched*, and the occupancy term then shows a threshold bias of
    # +0.76 in log that belongs to the mismatch rather than to the solver.  Being
    # matched is the whole point here; anything unmatched belongs in the blind
    # benchmark.
    if activity_map is None:
        activity = np.clip(
            np.interp(
                level,
                [gn_min, gn_max],
                [detection.activity_ref * 0.3, detection.activity_ref * 2.0],
            ),
            detection.activity.min(),
            detection.activity.max(),
        )
    else:
        activity = np.clip(
            np.asarray(activity_map(level), dtype=float),
            detection.activity.min(),
            detection.activity.max(),
        )

    pmf, pmf_activity = empirical_count_pmf(
        detection.survey,
        reference_threshold_msh=detection.reference_threshold_msh,
        weighting="emergence" if legacy_activity_weighting else "instantaneous",
    )
    bin_of = np.argmin(np.abs(activity[:, None] - pmf_activity[None, :]), axis=1)
    counts_axis = np.arange(pmf.shape[1])
    if noise_free:
        # The same PMF's conditional mean, kept real-valued: rounding it back to
        # integers would put the sampling noise straight back in, at the one place
        # the test exists to remove it.
        latent = (pmf[bin_of] * counts_axis[None, :]).sum(axis=1)
    else:
        latent = np.array([rng.choice(counts_axis, p=pmf[b]) for b in bin_of], dtype=np.int64)

    thresholds = np.exp(rng.uniform(np.log(threshold_lo), np.log(threshold_hi), n_observers))
    rows = []
    truth_rows = []
    threshold_rows = []
    for index in range(n_observers):
        station = 100 + index
        span = max(int(career_fraction * n_days), 50)
        start = rng.integers(0, max(n_days - span, 1))
        window = np.arange(start, start + span)
        observed = window[rng.random(len(window)) < observing_fraction]
        if len(observed) < 80:
            observed = window[:80]

        walk = np.zeros(len(observed))
        if drift_sigma > 0:
            years = (observed - observed[0]) // 365
            steps = rng.normal(0.0, drift_sigma, int(years.max()) + 1)
            walk = np.cumsum(steps)[years]
        threshold_t = thresholds[index] * np.exp(walk)
        log_k = detection(threshold_t, activity[observed])
        k = np.exp(np.asarray(log_k))

        if noise_free:
            # Both draws share one expectation, ``latent * k``, whether k is above
            # or below one -- the binomial thinning and the Poisson over-count are
            # two halves of the same mean.
            reported = latent[observed] * k
        else:
            seen = rng.binomial(latent[observed], np.minimum(k, 1.0))
            extra = rng.poisson(np.maximum(latent[observed] * (k - 1.0), 0.0))
            reported = seen + extra
        if split_rate > 0:
            reported = reported + rng.binomial(reported, split_rate)

        rows.append(
            pd.DataFrame(
                {
                    "date_ord": days[observed],
                    "station": station,
                    "groups": reported,
                }
            )
        )
        # The acuity this observer actually had, day by day.  ``true_threshold_msh``
        # below is only the career-start level, so with ``drift_sigma > 0`` it is
        # not the truth any per-slot comparison wants -- it is where the walk
        # began.  The schema is the benchmark's sealed ``observer_thresholds``
        # exactly, so ``benchmark.projection.slot_targets`` aggregates this table
        # without knowing which generator produced it.
        threshold_rows.append(
            pd.DataFrame(
                {
                    "station": station,
                    "date_ord": days[observed],
                    "threshold_msh": threshold_t,
                }
            )
        )
        truth_rows.append(
            {
                "station": station,
                "true_threshold_msh": float(thresholds[index]),
                "n_days": int(len(observed)),
                "mean_k": float(np.mean(k)),
            }
        )

    anchor_days = np.arange(n_days) if noise_free else np.arange(n_days)[rng.random(n_days) < 0.9]
    rows.append(
        pd.DataFrame(
            {
                "date_ord": days[anchor_days],
                "station": anchor_station,
                "groups": latent[anchor_days],
            }
        )
    )
    truth_rows.append(
        {
            "station": anchor_station,
            "true_threshold_msh": float(detection.reference_threshold_msh),
            "n_days": int(len(anchor_days)),
            "mean_k": 1.0,
        }
    )

    observations = pd.concat(rows, ignore_index=True)
    truth = pd.DataFrame(truth_rows)
    truth.attrs["latent"] = pd.Series(latent, index=days)
    truth.attrs["activity"] = pd.Series(activity, index=days)
    # The anchor is deliberately absent: its acuity is pinned to the reference by
    # construction and by ADR-003, so it has no trajectory to compare against.
    truth.attrs["thresholds"] = pd.concat(threshold_rows, ignore_index=True)
    return observations, truth
