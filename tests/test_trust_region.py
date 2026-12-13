"""The trust-region optimizer: does it do the one thing it was chosen for?

Plan ``docs/plans/step-3-23-trust-region-optimizer.md``.  Step 3's fit has never
reached a mode, and the drift block carries 105 directions of negative curvature
with ``eigen_min = -829,851``.  A line search cannot move along such a direction;
a trust-region method follows it to the trust-region boundary.  The first test
here is that mechanism on a problem small enough to know the answer to, which is
what makes the benchmark arms interpretable.

The rest guard the plumbing: the default path has to stay bit-identical, because
every committed fit was produced through it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gn_next_gen.inference.composite import (
    FIT_METHODS,
    TRUST_METHODS,
    fit_mode,
    hessian_by_chunks,
)

jax.config.update("jax_enable_x64", True)


def _saddle(scale: float = 1.0):
    """A quadratic with one strongly negative curvature direction.

    Maximizing ``-(x0^2 + ... ) + scale * x_last^2`` -- so as an *objective* to be
    maximized it is unbounded along the last coordinate, and the origin is a
    saddle rather than a maximum.  Started exactly at the saddle, the gradient is
    zero: a line-search method has no direction to search and stops immediately,
    while a trust-region method's curvature model sees the negative eigenvalue and
    escapes along it.
    """

    def objective(vector):
        head = vector[:-1]
        tail = vector[-1]
        return -jnp.sum(head**2) + scale * tail**2

    return objective


def test_a_trust_region_escapes_a_ridge_a_line_search_cannot():
    """**The test that proves the mechanism**, not just the plumbing.

    Started just off the saddle -- which is the real situation, where the fit
    carries ``mode_grad_max`` of 1e4-1e5 and is nowhere near stationary -- the
    line search has a descent direction available and still goes nowhere: it
    stops on ``ftol`` after one iteration with the negative-curvature coordinate
    untouched.  Every trust-region method follows that coordinate out, because
    its subproblem solver models curvature instead of searching a ray.

    This is the behaviour report 07 predicts and the reason the benchmark arms
    are worth running; without it they would be uninterpretable.
    """
    objective = _saddle(scale=3.0)
    # Off the saddle by a hair, so the gradient is non-zero -- see
    # ``test_no_scipy_method_escapes_an_exact_saddle`` for why that matters.
    start = np.concatenate([np.zeros(5), [1e-6]])
    bounds = [(-10.0, 10.0)] * 6

    line_search = fit_mode(objective, start, maxiter=200, bounds=bounds)
    assert abs(line_search.theta[-1]) < 1e-3, "the line search cannot follow the ridge"

    for method in TRUST_METHODS:
        trust = fit_mode(
            objective,
            start,
            maxiter=200,
            method=method,
            bounds=bounds if method == "trust-constr" else None,
        )
        assert trust.objective > line_search.objective + 1.0, method
        # It escaped along the negative-curvature coordinate and not some other.
        assert abs(trust.theta[-1]) > 1.0, method
        assert np.abs(trust.theta[:-1]).max() < 1e-3, method


def test_no_scipy_method_escapes_an_exact_saddle():
    """A limitation of the implementations, pinned so the plan cannot overstate them.

    The textbook claim is that a trust-region method terminates at *second-order*
    points.  scipy's do not: all three check the gradient norm before building a
    curvature model, so at an exact saddle they report success without moving --
    the same answer L-BFGS-B gives, for a different reason.

    This matters for gate G-TR-1.  Reaching ``0 of 40`` rising directions is not
    something these methods *guarantee*; it is something they may achieve while
    the gradient is still large enough to drive the subproblem.  The gate stays
    as written, but it is a measurement and not a theorem.
    """
    objective = _saddle(scale=3.0)
    start = np.zeros(6)
    for method in FIT_METHODS:
        fit = fit_mode(
            objective,
            start,
            maxiter=200,
            method=method,
            bounds=[(-10.0, 10.0)] * 6 if method in ("L-BFGS-B", "trust-constr") else None,
        )
        assert np.allclose(fit.theta, start, atol=1e-9), method
        assert fit.success, method


def test_the_default_path_is_unchanged():
    """Every committed fit came through the default path; it must still reproduce.

    Not an approximation: the same vector, to the bit.  ``method``, ``free`` and
    ``maxcor`` are all opt-in, and this is what says so.
    """

    def objective(vector):
        return -jnp.sum((vector - 0.3) ** 2) - 0.1 * jnp.sum(vector**4)

    start = np.linspace(-1.0, 1.0, 9)
    bounds = [(-5.0, 5.0)] * 9
    plain = fit_mode(objective, start, maxiter=50, bounds=bounds)
    explicit = fit_mode(objective, start, maxiter=50, bounds=bounds, method="L-BFGS-B")
    assert np.array_equal(plain.theta, explicit.theta)
    assert plain.objective == explicit.objective
    assert plain.n_iterations == explicit.n_iterations


def test_an_unknown_method_is_refused():
    """A typo must not silently fall through to the incumbent.

    The sibling of ``test_an_unknown_drift_model_is_refused``: ``"trust_constr"``
    with an underscore would otherwise reach scipy, and what scipy does with it
    is not something this project should discover on a two-hour batch.
    """
    with pytest.raises(ValueError, match="unknown method"):
        fit_mode(_saddle(), np.zeros(3), method="trust_constr")
    assert "trust-constr" in FIT_METHODS


def test_the_free_mask_searches_only_its_entries_and_returns_full_width():
    """A masked fit must move the free entries and leave the rest exactly alone."""

    def objective(vector):
        return -jnp.sum((vector - 2.0) ** 2)

    start = np.zeros(5)
    free = np.array([0, 3])
    fit = fit_mode(objective, start, maxiter=100, free=free)
    assert fit.theta.shape == start.shape
    assert np.allclose(fit.theta[free], 2.0, atol=1e-5)
    # The untouched entries are not merely close to their start -- they are it.
    assert np.array_equal(fit.theta[[1, 2, 4]], start[[1, 2, 4]])
    assert fit.meta["n_searched"] == 2
    assert fit.meta["n_parameters"] == 5


def test_the_free_mask_reduces_the_bounds_with_the_vector():
    """A mask that reindexed the vector but not its box would be silently wrong.

    The bound that binds here sits at index 3, so if the bounds were passed
    unreduced the optimizer would read index 1's box instead and stop in the
    wrong place.
    """

    def objective(vector):
        return -jnp.sum((vector - 5.0) ** 2)

    start = np.zeros(5)
    free = np.array([0, 3])
    bounds = [(-10.0, 10.0), (-10.0, 0.0), (-10.0, 10.0), (-10.0, 1.0), (-10.0, 10.0)]
    fit = fit_mode(objective, start, maxiter=100, bounds=bounds, free=free)
    assert fit.theta[0] == pytest.approx(5.0, abs=1e-5)
    assert fit.theta[3] == pytest.approx(1.0, abs=1e-6)


def test_the_hessian_vector_product_is_the_real_curvature():
    """``hessp`` has to be the Hessian of what scipy steps on, sign included.

    A sign slip here would still converge on a convex problem and would send the
    trust region the wrong way on exactly the indefinite ones this is for, so it
    is checked against ``jax.hessian`` rather than inferred from a fit that worked.
    """

    def objective(vector):
        return -jnp.sum(vector**2) + 0.5 * vector[0] * vector[1]

    point = jnp.asarray([0.4, -1.2, 0.7])
    tangent = jnp.asarray([1.0, -0.5, 2.0])
    # What fit_mode builds: the curvature of ``-objective``.
    expected = -np.asarray(jax.hessian(objective)(point) @ tangent, dtype=float)
    product = -np.asarray(jax.jvp(jax.grad(objective), (point,), (tangent,))[1], dtype=float)
    assert np.allclose(product, expected, rtol=0, atol=1e-12)

    # G-TR-0's first bar names ``hessian_by_chunks`` rather than ``jax.hessian``,
    # because that is the function every committed covariance was built with.
    # Column j of the matrix is the product against the j-th basis vector.
    matrix = hessian_by_chunks(lambda v: -objective(v), np.asarray(point, dtype=float))
    for column in range(point.size):
        basis = jnp.zeros(point.size).at[column].set(1.0)
        by_product = -np.asarray(jax.jvp(jax.grad(objective), (point,), (basis,))[1], dtype=float)
        assert np.allclose(by_product, matrix[:, column], rtol=1e-9, atol=1e-12)


def test_preconditioning_changes_the_path_and_not_the_answer():
    """A rescaling is a reparameterization: the optimum must come back unchanged.

    The problem is deliberately badly scaled -- curvatures spanning 1e6 -- which
    is the situation on the real network, where observer blocks differ by orders
    of magnitude in how much data they carry. The preconditioned fit must land on
    the same point, reported in the *original* coordinates.
    """
    curvature = jnp.asarray([1.0, 1e3, 1e6, 1e-2, 5.0])
    target = jnp.asarray([0.5, -0.25, 0.125, 2.0, -1.0])

    def objective(vector):
        return -jnp.sum(curvature * (vector - target) ** 2)

    start = np.zeros(5)
    plain = fit_mode(objective, start, maxiter=400, method="trust-krylov")
    tuned = fit_mode(objective, start, maxiter=400, method="trust-krylov", precondition=True)
    assert np.allclose(tuned.theta, np.asarray(target), atol=1e-4)
    assert np.allclose(tuned.theta, plain.theta, atol=1e-3)
    assert tuned.meta["preconditioned"] is True
    assert plain.meta["preconditioned"] is False


def test_preconditioning_is_refused_without_a_trust_method():
    """L-BFGS-B rescales its own steps; silently ignoring the flag would mislead."""
    with pytest.raises(ValueError, match="precondition needs a trust method"):
        fit_mode(_saddle(), np.zeros(3), precondition=True)


def test_the_spectrum_probe_finds_a_rise_at_a_non_stationary_point():
    """Gate G-TR-1's instrument, on a point whose answer is known in advance.

    ``--no-correct`` skips ``godambe_correction``, where the probe used to live,
    so without this the whole trust-region batch would run and the primary gate
    would have no instrument at all. The objective below curves *upward* along
    its last coordinate, so that direction has a non-positive whitened eigenvalue
    and the objective genuinely rises along it: the probe must say so.
    """
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    def objective(vector):
        return -jnp.sum(vector[:-1] ** 2) + 2.0 * vector[-1] ** 2

    theta = np.array([0.1, -0.2, 0.3])
    indices = np.arange(3)
    prior = np.ones(3)

    spectrum = prior_whitened_spectrum(
        objective, theta, indices=indices, prior_diagonal=prior, probe_negative=3
    )
    assert spectrum.n_nonpositive == 1
    assert spectrum.meta["n_negative_probed"] == 1
    assert spectrum.meta["n_negative_improving"] == 1
    assert spectrum.meta["max_objective_gain"] > 0.0


def test_the_spectrum_probe_is_silent_at_a_genuine_maximum():
    """The null, without which a rising count of zero would mean nothing.

    A strictly concave objective has no non-positive direction to walk, so the
    probe reports zero probed rather than zero improving — and a gate reading
    ``0 of 40`` has to be able to tell those apart.
    """
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    def objective(vector):
        return -jnp.sum(vector**2)

    spectrum = prior_whitened_spectrum(
        objective,
        np.array([0.1, -0.2, 0.3]),
        indices=np.arange(3),
        prior_diagonal=np.ones(3),
        probe_negative=3,
    )
    assert spectrum.n_nonpositive == 0
    assert spectrum.meta["n_negative_probed"] == 0
    assert spectrum.meta["n_negative_improving"] == 0


# --------------------------------------------------------------------------
# G-TR-0's third bar: the real model, on a world the incumbent can handle
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_trust_constr_does_not_land_below_lbfgs_on_the_real_model():
    """On a 30-observer world, the trust region must not do worse than the incumbent.

    The two tests above are the mechanism on a quadratic.  This is the only
    G-TR-0 bar evaluated on the actual network objective, and it is the one that
    would catch a wiring fault the toy problems cannot see -- a bound dropped in
    the reduction, a sign slip that a convex toy forgives, a ``hessp`` closed over
    the wrong objective.

    **The bar is directional, and the plan's two-sided one was wrong.**  G-TR-0
    asked for agreement within ``1e-6`` relative, on the premise that L-BFGS-B
    converges here and so is a reference answer.  It does not: on this world it
    stops after **2 iterations** on ``RELATIVE REDUCTION OF F <= FACTR*EPSMCH`` at
    ``grad_max = 4.56``.  The 0.54 the plan quotes from report 10 is that report's
    *drift-block* gradient, not ``grad_max``, so it was never a bar on this
    quantity.  Measured, ``trust-constr`` lands **above** L-BFGS-B by 0.80 nats
    (4.06e-6 relative) at ``grad_max = 2.26`` -- half the gradient.  A two-sided
    bar would have failed the implementation for being better than its reference.

    What is still worth pinning is that the trust region never lands *below*, and
    never arrives with a larger gradient.  Either would mean the plumbing is
    wrong, and neither is forgiving of the faults listed above.
    """
    from gn_next_gen.models import emissions as em
    from gn_next_gen.models import network as nw
    from gn_next_gen.models.activity_map import ActivityMap

    detection = em.detection_grid("rgo")
    activity_map = ActivityMap(
        survey="rgo",
        amplitude=0.2155,
        exponent=1.1414,
        r_log=0.995,
        residual_sd=0.11,
        gn_lo=0.17,
        gn_hi=10.5,
        n_days=37_000,
        threshold_msh=detection.reference_threshold_msh,
    )
    observations, _truth = nw.simulate_matched_network(
        detection,
        n_observers=30,
        n_days=2000,
        activity_map=activity_map,
        seed=11,
    )
    shared = dict(
        detection=detection,
        activity_map=activity_map,
        anchor_station=nw.ANCHOR_STATION,
        kernel="conditional",
        fingerprint_weight=0.0,
        lambda_penalty=0.0,
        n_outer=2,
        correct=False,
        maxiter=600,
        min_overlap_days=30,
    )
    incumbent = nw.calibrate_network(observations, **shared)
    trusted = nw.calibrate_network(observations, optimizer="trust-constr", **shared)

    # The objective is not a single meta key: ``passes`` carries one entry per
    # outer pass, and each pass re-centres the activity, so only the *last*
    # entries of two runs with the same schedule are the same function.
    reference = float(incumbent.meta["passes"][-1]["objective"])
    reached = float(trusted.meta["passes"][-1]["objective"])
    # The tolerance absorbs floating-point noise only; it is not a two-sided bar.
    slack = 1e-9 * max(abs(reference), 1.0)
    assert reached >= reference - slack, (
        f"trust-constr landed below L-BFGS-B: {reached:.8e} < {reference:.8e}"
    )
    reference_grad = float(incumbent.meta["mode_grad_max_free"])
    reached_grad = float(trusted.meta["mode_grad_max_free"])
    assert reached_grad <= reference_grad, (
        f"trust-constr arrived with the larger gradient: {reached_grad:.4g} > {reference_grad:.4g}"
    )
