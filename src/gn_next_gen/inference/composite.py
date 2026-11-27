"""Fitting a composite likelihood, and correcting the uncertainty it gets wrong.

A composite likelihood is a sum of terms that are each a valid likelihood but are
**not independent of one another**.  Here one calendar day seen by twelve observers
enters sixty-six pairwise terms, so the sum counts that day's information
sixty-six times and the curvature at the mode is correspondingly too sharp.  Left
alone, the intervals come out too narrow -- which is exactly the failure Step 2
measured in every chained baseline (about 1.4x too narrow for the three scalings,
6.6x for UEA21).

**This correction is derived here, not cited.**  ``docs/02_research/`` contains no
sandwich or Godambe derivation, no reference for one, and no magnitude estimate for
the over-counting.  What it contains is the mechanism, stated three times: the
assessment's "pairwise likelihoods double-count days seen by many observers
(overconfident unless corrected)"; ``counting_processes_underreporting.md``'s
"composite-likelihood posteriors need curvature adjustment for calibrated
uncertainty"; and Patz et al.'s warning that facets models "appear to give
infinitely precise proficiency as raters are added, since they ignore the
dependence among ratings of the same response".  So the construction below is this
project's own and its only validation is empirical, on the Step 2 benchmark, which
is what the Step 3 spec's acceptance criterion already asks for.

The correction
--------------
::

    H = -grad^2 log CL(theta_hat)        curvature at the mode
    G = Var(grad log CL)                 resampled over BLOCKS
    V = H^-1 G H^-1                      Godambe / sandwich

With independent terms ``G = H`` and ``V`` collapses to ``H^-1``, the ordinary
Laplace covariance -- so the correction is self-cancelling exactly when it is
unnecessary, which is the property that makes it safe to apply always.

**The block is a calendar year, not a day.**  The pair table is collapsed over
identical ``(edge, year, counts, lag)`` rows, which is what makes the real network
affordable, and that collapse deliberately discards day identity.  A year block
contains every one of its days, so resampling years captures the within-day
double counting *and* within-year correlation as well -- it is at least as
conservative as a day bootstrap, never less.

What the interval does and does not cover
-----------------------------------------
``reduced=True`` (the default) computes ``V`` over the per-observer level
parameters and the global overdispersion, holding the drift trajectory at its
posterior mode.  Carrying the drift innovations would mean a Hessian over ~15,000
parameters on the real network, and the drift's effect on the series is reported
the way the plan requires instead: as **prior sensitivity** over
``mu_sigma`` in {-5, -2, 0} (criterion A20), rather than folded into one interval.
Era-wide drift is not identified from sunspot data at all (identifiability trap 2),
so an interval that claimed to cover it would be claiming too much.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

#: Bootstrap resamples for the score variance.  200 on a real run, 100 on a
#: benchmark cell where the grid multiplies the cost by 51 worlds.
N_BOOTSTRAP = 200

#: An eigenmode of the curvature below this fraction of the largest is reported as
#: prior-dominated rather than data-constrained.  SDSS did the same thing and said
#: why: the weakly constrained modes were "projected out and then restored with
#: Gaussian priors", because they are where a least-squares solution invents
#: structure the data does not support.
WEAK_MODE_RATIO = 1e-8


@dataclass
class ModeFit:
    """The penalized-composite mode and what finding it cost."""

    theta: np.ndarray
    objective: float
    n_iterations: int
    success: bool
    message: str
    seconds: float
    meta: dict = field(default_factory=dict)


def fit_mode(
    objective: Callable,
    theta0: np.ndarray,
    *,
    maxiter: int = 600,
    tol: float = 1e-7,
    ftol: float | None = None,
    gtol: float | None = None,
    bounds=None,
) -> ModeFit:
    """L-BFGS-B on ``-objective``, with JAX supplying the gradient.

    ``objective`` returns the composite log-likelihood plus log prior, so this
    maximizes it.  float64 throughout: the objective is a sum of millions of terms
    and float32 rounding there runs to a nat or more (ADR-001), which is the same
    reason Step 1's forward filter pins float64.

    **``bounds`` is the "B", and leaving it ``None`` was costing whole passes.**
    Three entries of the vector are exponentiated -- the split rate, the drift
    scale and the overdispersion -- and ``exp`` of anything past about 709
    overflows to ``inf``, which makes the objective ``nan``.  Nothing stops an
    unbounded line search from stepping there, and on Step 3's R1 two of four
    outer passes came back with ``objective = nan`` and scipy's ``ABNORMAL``
    termination.  The Gaussian priors penalize such a step but cannot bound it.

    **``ftol`` is relative and that matters here.**  One ``tol`` used to set both
    stopping rules, which reads as a single tight tolerance and is not one:
    scipy stops on ``ftol`` when
    ``(f_k - f_k+1) / max(|f_k|, |f_k+1|, 1) <= ftol``, so on Step 3's real
    network -- 21.4 M pair observations, an objective of order 1e7 -- ``1e-7``
    stops the optimizer as soon as an iteration buys less than about one nat,
    while ``gtol`` on the same number asks for a projected gradient below 1e-7
    and never binds.  The two are now separable, and ``ftol=0.0`` leaves ``gtol``
    as the only stopping rule.  Kept at ``tol`` by default so every committed fit
    reproduces.
    """
    import time

    value_and_grad = jax.jit(jax.value_and_grad(objective))

    def fun(vector):
        value, gradient = value_and_grad(jnp.asarray(vector))
        return -float(value), -np.asarray(gradient, dtype=float)

    started = time.time()
    options = {
        "maxiter": maxiter,
        "ftol": tol if ftol is None else float(ftol),
        "gtol": tol if gtol is None else float(gtol),
    }
    result = minimize(
        fun,
        np.asarray(theta0, dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=options,
    )
    return ModeFit(
        theta=np.asarray(result.x, dtype=float),
        objective=-float(result.fun),
        n_iterations=int(result.nit),
        success=bool(result.success),
        message=str(result.message),
        seconds=time.time() - started,
        meta={"n_parameters": int(len(theta0)), "bounded": bounds is not None, **options},
    )


#: Hessian-vector products per batch.  **This is a memory knob, not a speed knob.**
#: ``jax.hessian`` is ``jacfwd(jacrev(...))`` and pushes every tangent through at
#: once: 699 tangents against a 4.7M-row objective never returned at all.  A batch
#: of 24 was still wrong -- measured at 157 GB resident and thrashing -- because a
#: forward pass over a beta-binomial carries a dozen temporaries of
#: ``chunk x rows`` each.  Four is the default so a temporary is a few hundred
#: megabytes rather than several gigabytes.  Measured on a benchmark world with
#: 699 reduced parameters and 4.7M pair rows, which is where 8 comes from:
#:
#: =======  ================  ==============
#: chunk    full Hessian      peak RSS
#: =======  ================  ==============
#: 2        196 s             6.8 GB
#: 4        181 s             7.9 GB
#: **8**    **80 s**          **10.0 GB**
#: 24       never finished    157 GB
#: =======  ================  ==============
#:
#: Memory, not cores, is therefore what caps ``--jobs`` on a grid.
HESSIAN_CHUNK = 8


def hessian_by_chunks(
    fun: Callable,
    x: np.ndarray,
    *,
    chunk: int = HESSIAN_CHUNK,
    progress: bool = False,
) -> np.ndarray:
    """The Hessian of ``fun`` at ``x``, a batch of Hessian-vector products at a time.

    Exact -- not an approximation, only a different evaluation order, and a test
    pins it against ``jax.hessian`` at ``0.00e+00`` for every batch size.  What
    changes is the memory: the footprint is bounded by ``chunk`` rather than by the
    parameter count, which is the difference between minutes and not finishing.

    Measured on a benchmark world with 699 reduced parameters and 4.7M pair rows:
    one single-tangent product costs 0.60 s.
    """
    x = jnp.asarray(x)
    n = int(x.shape[0])
    gradient = jax.grad(fun)
    chunk = max(1, min(int(chunk), n))

    @jax.jit
    def batch(tangents):
        return jax.vmap(lambda v: jax.jvp(gradient, (x,), (v,))[1])(tangents)

    columns = []
    identity = jnp.eye(n)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        columns.append(np.asarray(batch(identity[start:stop]), dtype=float))
        if progress:
            print(f"    hessian {stop}/{n}", flush=True)
    return np.concatenate(columns, axis=0)


@dataclass
class Correction:
    """The Godambe sandwich and the diagnostics that say whether it was needed."""

    covariance: np.ndarray
    naive_covariance: np.ndarray
    indices: np.ndarray
    inflation: np.ndarray
    n_blocks: int
    n_bootstrap: int
    eigenvalues: np.ndarray
    n_weak_modes: int
    meta: dict = field(default_factory=dict)

    @property
    def median_inflation(self) -> float:
        """Median ratio of corrected to naive standard deviation.

        The number that says how overconfident the uncompensated composite
        likelihood was.  1.0 means the terms were effectively independent.
        """
        return float(np.nanmedian(self.inflation))


#: Step sizes the negative-curvature probe walks, in the parameter's own units.
#: Every entry of the reduced block is a log quantity, so 0.001 to 0.1 spans
#: "numerically detectable" to "a 10% change in a rate" -- a range wide enough
#: that a real descent direction shows up in it and narrow enough that a genuine
#: ridge does not wander into another basin.
PROBE_SCALES = (1e-3, 1e-2, 1e-1)


def _probe_negative_directions(
    reduced_objective: Callable,
    sub_theta,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    how_many: int,
) -> dict:
    """Does the objective rise along the directions that curve the wrong way?

    The question behind every weak-mode policy, and it had never been asked.  A
    non-positive eigenvalue of the penalized Hessian at a minimum is impossible --
    a principal submatrix of a positive-definite matrix is positive definite -- so
    either ``theta`` is not a minimum of the function being differentiated, or the
    Hessian is not what it claims.  This separates the two by walking the
    directions and looking.
    """
    if how_many <= 0:
        return {}
    order = np.argsort(eigenvalues)
    chosen = [int(i) for i in order[: int(how_many)] if eigenvalues[int(i)] <= 0.0]
    if not chosen:
        return {"n_negative_probed": 0, "n_negative_improving": 0, "max_objective_gain": 0.0}

    base = float(reduced_objective(sub_theta))
    # Above float64 noise and not a nat above it.  A barely-negative eigenvalue --
    # the case that does the damage, because its inverse is enormous whatever its
    # sign -- lifts the objective by only ``|lambda| eps^2 / 2``, so a threshold
    # set in nats would call a real saddle flat.  100 ulps of the objective's own
    # magnitude is the honest floor: an exact re-evaluation of the same function
    # varies by about one ulp, and the rise here is deterministic.
    floor = 100.0 * np.finfo(float).eps * max(abs(base), 1.0)
    best = 0.0
    improving = 0
    for index in chosen:
        direction = np.asarray(eigenvectors[:, index], dtype=float)
        gain = 0.0
        for scale in PROBE_SCALES:
            for sign in (1.0, -1.0):
                moved = np.asarray(sub_theta, dtype=float) + sign * scale * direction
                gain = max(gain, float(reduced_objective(moved)) - base)
        if gain > floor:
            improving += 1
        best = max(best, gain)
    return {
        "n_negative_probed": len(chosen),
        "n_negative_improving": improving,
        "max_objective_gain": float(best),
        # A nat means one thing at |f| = 150 and another at |f| = 1e7, and the
        # second is the real network.
        "max_objective_gain_relative": float(best / max(abs(base), 1.0)),
    }


def godambe_correction(
    objective: Callable,
    theta: np.ndarray,
    *,
    indices: np.ndarray,
    block_score: Callable[[np.ndarray], np.ndarray],
    deterministic_objective: Callable | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    n_blocks: int | None = None,
    seed: int = 0,
    ridge: float = 1e-8,
    weak_mode_policy: str = "keep",
    weak_mode_ratio: float = WEAK_MODE_RATIO,
    probe_negative: int = 0,
) -> Correction:
    """``V = H^-1 G H^-1`` on the selected parameter block.

    Parameters
    ----------
    objective
        The full penalized composite log-likelihood, as a function of the full
        parameter vector.
    indices
        Which entries of the vector the covariance is computed over.  The others
        are held at ``theta``.
    block_score
        ``block_score(multiplicity) -> gradient`` over the reduced indices, where
        ``multiplicity`` is a per-block resampling weight.  This is what makes the
        bootstrap cheap: one gradient evaluation per resample, no refitting.
    deterministic_objective
        The part of ``objective`` that the bootstrap does **not** resample -- the
        priors and the smoothness penalty.  Required whenever the objective is
        penalized, and getting it wrong is not a detail: the curvature ``H``
        contains the penalty's own information while the bootstrapped score
        variance cannot, so a plain ``H^-1 G H^-1`` understates the variance by
        however much the penalty contributes.  Measured on a small network it came
        out **12x too narrow** -- the correction running backwards.  The meat is
        therefore ``G_likelihood + H_penalty``, which reduces to ``H`` exactly when
        the likelihood terms are independent, so the correction remains a no-op
        when it should be one.
    weak_mode_policy
        What to do with the eigendirections of ``H`` that fall below
        ``weak_mode_ratio`` of the largest.

        ``"keep"`` -- the default, and what every committed result was produced
        with -- inverts through ``pinv`` at its own ``rcond`` of about 1e-15, so a
        weak mode is inverted rather than handled.  On a real network that is not
        a theoretical worry: Step 3's R1 reports 277 weak modes while its
        condition number, taken over *positive* eigenvalues, is 2.4e6 -- which can
        only be true if all 277 have ``lambda <= 0``.  ``pinv`` maps those to
        enormous values and the sandwich squares them, which is what widened one
        released run's modern ensemble by a factor of twenty.

        ``"prior"`` is the SDSS recipe ``WEAK_MODE_RATIO`` already quotes, in its
        own order: the weak directions are **projected out** of the bread, so no
        part of the sandwich is computed along them, and their variance is then
        **restored from the prior** as ``1 / q' H_prior q``.  A direction neither
        the likelihood nor the prior constrains is pinned, not infinite, and
        contributes nothing.

        ``"dominated"`` does the same thing to a larger set, chosen by a
        statistical test rather than a numerical one: every direction with
        ``lambda < q' H_prior q``, which is exactly every direction where the
        *likelihood's own* curvature is negative.  The ratio test leaves those in
        whenever the cancellation is partial -- R1's smallest positive eigenvalue
        is 2.8e-7 of its largest, two orders above the 1e-8 cut -- and they are
        what remains blown up after ``"prior"``.
    probe_negative
        Walk this many of the most negative eigendirections and ask whether the
        objective actually *improves* along them, which decides what a
        non-positive eigenvalue means.  A mode is a mode: if the objective rises
        along ``q``, ``theta`` is not stationary for the function being
        differentiated and no treatment of the covariance is the right fix.  If it
        does not rise, the direction is a genuine ridge and the rank argument
        applies.  Costs two objective evaluations per direction per scale, against
        one full Hessian -- cheap enough to leave on.  0 disables it.
    """
    if weak_mode_policy not in ("keep", "prior", "dominated"):
        raise ValueError(
            f"unknown weak_mode_policy {weak_mode_policy!r}; expected keep, prior or dominated"
        )
    indices = np.asarray(indices, dtype=np.int64)
    full = jnp.asarray(theta)

    def reduced_objective(sub):
        return objective(full.at[indices].set(sub))

    sub_theta = jnp.asarray(theta[indices])
    hessian = hessian_by_chunks(reduced_objective, sub_theta)
    curvature = -0.5 * (hessian + hessian.T)
    curvature = curvature + ridge * np.eye(len(indices)) * np.trace(curvature) / max(
        len(indices), 1
    )

    eigenvalues, eigenvectors = np.linalg.eigh(curvature)
    floor = weak_mode_ratio * eigenvalues.max()
    weak = eigenvalues < floor
    n_weak = int(np.count_nonzero(weak))

    prior_curvature = np.zeros_like(curvature)
    if deterministic_objective is not None:

        def reduced_prior(sub):
            return deterministic_objective(full.at[indices].set(sub))

        prior_hessian = hessian_by_chunks(reduced_prior, sub_theta)
        prior_curvature = -0.5 * (prior_hessian + prior_hessian.T)

    # ``q' H_prior q`` along every eigendirection.  Computed whatever the policy,
    # because ``lambda < along`` is the same statement as ``q' H_like q < 0`` --
    # the likelihood pushing the wrong way along that direction -- and the count
    # is worth reporting even on a run that does nothing about it.
    along = np.einsum("ji,jk,ki->i", eigenvectors, prior_curvature, eigenvectors)
    prior_dominated = eigenvalues < along
    n_dominated = int(np.count_nonzero(prior_dominated))

    probe = _probe_negative_directions(
        reduced_objective, sub_theta, eigenvalues, eigenvectors, probe_negative
    )

    n_restored, n_pinned = 0, 0
    weak_covariance = np.zeros_like(curvature)
    if weak_mode_policy == "keep":
        naive = np.linalg.pinv(curvature, hermitian=True)
    else:
        # "Projected out and then restored with Gaussian priors", in that order,
        # and the order is the whole thing.  A weak direction is removed from the
        # bread entirely, so no part of the sandwich is computed along it, and its
        # variance is then set to the prior's own -- ``1 / q' H_prior q``.
        #
        # Restoring it *into* the bread instead was tried and is much worse: the
        # meat along a flat direction is not small (a flat direction is where the
        # score scatters most), so inverting a tiny prior curvature and then
        # squaring it through the sandwich multiplies the blow-up rather than
        # removing it.  Measured on Step 3's R1: median inflation 408 against the
        # default's 8.0.  The test below pins the distinction with a weak
        # direction whose meat is large.
        # ``"prior"`` takes the ratio test's word for which modes are weak;
        # ``"dominated"`` replaces it with the statistical one.  1e-8 of the
        # largest eigenvalue is a floating-point threshold, not a statement about
        # information: R1's smallest *positive* eigenvalue is 2.8e-7 of the
        # largest, so a few hundred all-but-flat directions pass the ratio test
        # and are still inverted and squared.
        selected = prior_dominated if weak_mode_policy == "dominated" else weak
        usable = selected & (along > 0.0)
        n_restored = int(np.count_nonzero(usable))
        n_pinned = int(np.count_nonzero(selected & ~usable))
        dropped = selected
        strong = np.where(dropped, 0.0, 1.0 / np.where(dropped, 1.0, eigenvalues))
        naive = (eigenvectors * strong) @ eigenvectors.T
        naive = 0.5 * (naive + naive.T)
        prior_variance = np.where(usable, 1.0 / np.where(usable, along, 1.0), 0.0)
        weak_covariance = (eigenvectors * prior_variance) @ eigenvectors.T
        weak_covariance = 0.5 * (weak_covariance + weak_covariance.T)

    if n_blocks is None:
        raise ValueError("n_blocks is required: the bootstrap resamples blocks")
    rng = np.random.default_rng(seed)
    scores = np.empty((n_bootstrap, len(indices)))
    for b in range(n_bootstrap):
        draw = rng.integers(0, n_blocks, n_blocks)
        multiplicity = np.bincount(draw, minlength=n_blocks).astype(float)
        scores[b] = np.asarray(block_score(multiplicity), dtype=float)
    score_variance = np.atleast_2d(np.cov(scores, rowvar=False))

    meat = score_variance + prior_curvature
    covariance = naive @ meat @ naive + weak_covariance
    covariance = 0.5 * (covariance + covariance.T)

    # **How far from the mode is "not at the mode"?**  ``grad_max`` cannot answer
    # that: it is in units of nats per log-parameter and says nothing about
    # whether the optimizer stopped somewhere that matters.  A Newton step
    # ``H^-1 g`` is the distance to the stationary point in the parameters' own
    # units, and dividing it by each parameter's own naive sd makes it
    # dimensionless -- "the mode would move this many standard deviations if we
    # took one more step".  Below about 0.1 the residual non-stationarity is
    # irrelevant to any interval drawn from this covariance; at 1 it is the
    # interval.
    gradient = np.asarray(jax.grad(reduced_objective)(sub_theta), dtype=float)
    newton = naive @ gradient
    naive_variance = np.maximum(np.diag(naive), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        newton_in_sd = np.where(
            naive_variance > 0, np.abs(newton) / np.sqrt(naive_variance), np.nan
        )

    naive_sd = np.sqrt(np.maximum(np.diag(naive), 0.0))
    corrected_sd = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        inflation = np.where(naive_sd > 0, corrected_sd / naive_sd, np.nan)

    return Correction(
        covariance=covariance,
        naive_covariance=naive,
        indices=indices,
        inflation=inflation,
        n_blocks=int(n_blocks),
        n_bootstrap=int(n_bootstrap),
        eigenvalues=eigenvalues,
        n_weak_modes=n_weak,
        meta={
            "prior_information_share": float(
                np.trace(prior_curvature) / max(np.trace(curvature), 1e-300)
            ),
            "condition_number": float(
                eigenvalues.max() / max(eigenvalues[eigenvalues > 0].min(), 1e-300)
            )
            if np.any(eigenvalues > 0)
            else float("inf"),
            "median_inflation": float(np.nanmedian(inflation)),
            "max_inflation": float(np.nanmax(inflation)),
            "weak_mode_policy": weak_mode_policy,
            "n_weak_restored_from_prior": n_restored,
            "n_weak_pinned": n_pinned,
            # Directions where the prior out-informs the likelihood, i.e. where
            # the likelihood's own curvature is negative.  Reported for every
            # policy; acted on only by "dominated".
            "n_prior_dominated": n_dominated,
            # The convergence measure that is in the units of the answer.
            "newton_step_sd_max": float(np.nanmax(newton_in_sd)),
            "newton_step_sd_median": float(np.nanmedian(newton_in_sd)),
            "grad_max_reduced": float(np.max(np.abs(gradient))),
            **probe,
            # Negative curvature at a claimed mode is a different fault from a
            # merely small one, and only the first says the optimizer did not
            # arrive.  Counted so a run can be read without re-deriving it from
            # the condition number.
            "n_negative_curvature": int(np.count_nonzero(eigenvalues <= 0.0)),
        },
    )


def expand_covariance(
    correction: Correction, n_parameters: int, *, which: str = "corrected"
) -> np.ndarray:
    """Place a reduced covariance back into the full parameter space, zero elsewhere.

    The zeros are a statement, not a convenience: the drift trajectory is held at
    its mode and its effect on the series is reported as prior sensitivity instead
    (criterion A20).

    ``which="naive"`` returns ``H^-1`` instead of the sandwich.  That is not a
    recommended way to report an interval -- it is 3.5x too narrow on a real
    network (Step 3 §7) -- it is the arm that *prices* the correction, which the
    Step 3 spec asks for and the benchmark never ran.
    """
    if which not in ("corrected", "naive"):
        raise ValueError(f"unknown covariance {which!r}; expected 'corrected' or 'naive'")
    full = np.zeros((n_parameters, n_parameters))
    index = correction.indices
    block = correction.covariance if which == "corrected" else correction.naive_covariance
    full[np.ix_(index, index)] = block
    return full


def draw_parameters(
    theta: np.ndarray,
    covariance: np.ndarray,
    *,
    n_draws: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Gaussian draws at the mode, from a (possibly singular) covariance.

    An eigendecomposition rather than a Cholesky, because a composite-likelihood
    sandwich is routinely rank-deficient -- a floating connected component gives an
    exact null mode, one per component, which is the Laplacian degeneracy the graph
    diagnostics report. A Cholesky would simply fail there; this draws zero
    variation along those directions, which is the honest answer for a direction
    the data does not constrain.
    """
    rng = np.random.default_rng(seed)
    values, vectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
    values = np.maximum(values, 0.0)
    scale = vectors * np.sqrt(values)
    noise = rng.standard_normal((n_draws, len(theta)))
    return np.asarray(theta)[None, :] + noise @ scale.T


def eigen_report(correction: Correction) -> object:
    """The curvature spectrum, and which modes the prior rather than the data holds."""
    import pandas as pd

    values = np.sort(correction.eigenvalues)[::-1]
    largest = values.max() if len(values) else np.nan
    return pd.DataFrame(
        {
            "rank": np.arange(len(values)),
            "eigenvalue": values,
            "ratio_to_largest": values / largest,
            "prior_dominated": values < WEAK_MODE_RATIO * largest,
        }
    )
