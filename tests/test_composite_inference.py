"""Mode finding, and the Godambe correction for a composite likelihood.

The correction is derived in this project rather than taken from a source --
``docs/02_research/`` has the mechanism three times over and no derivation, no
reference and no magnitude estimate.  So it is pinned here against a case whose
answer is known in closed form: if every observation is counted ``m`` times, the
curvature is ``m`` times too sharp, the naive interval is ``sqrt(m)`` times too
narrow, and the sandwich has to put exactly that factor back.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gn_next_gen.inference.composite import (
    draw_parameters,
    eigen_report,
    expand_covariance,
    fit_mode,
    godambe_correction,
)

jax.config.update("jax_enable_x64", True)


def gaussian_problem(n_blocks: int = 400, multiplicity: int = 1, seed: int = 0):
    """``log L(theta) = sum_b m * N(x_b | theta, 1)`` -- each block counted m times.

    The mode is ``mean(x)`` whatever ``m`` is, and its true sd is
    ``1 / sqrt(n_blocks)``.  The naive Laplace sd is ``1 / sqrt(m * n_blocks)``, so
    the correction has to inflate by ``sqrt(m)``.
    """
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal(n_blocks))

    def objective(theta, weights=None):
        if weights is None:
            weights = jnp.ones(n_blocks)
        return -0.5 * multiplicity * jnp.sum(weights * (x - theta[0]) ** 2)

    mode = jnp.asarray([float(jnp.mean(x))])

    # Weights traced, gradient compiled once: a fresh closure per resample would
    # recompile every time and measure the compiler rather than the correction.
    @jax.jit
    def gradient(weights):
        return jax.grad(lambda sub: objective(sub, weights))(mode)

    def block_score(weights):
        return np.asarray(gradient(jnp.asarray(weights, dtype=float)))

    return objective, block_score, np.asarray(x)


# --------------------------------------------------------------------------
# Mode finding
# --------------------------------------------------------------------------


def test_fit_mode_finds_a_known_optimum():
    objective, _score, x = gaussian_problem()
    fit = fit_mode(objective, np.array([3.0]))
    assert fit.success
    assert float(fit.theta[0]) == pytest.approx(float(x.mean()), abs=1e-6)
    assert fit.seconds >= 0.0
    assert fit.meta["n_parameters"] == 1


def test_fit_mode_reports_failure_rather_than_pretending():
    def diverging(theta):
        return theta[0]

    fit = fit_mode(diverging, np.array([0.0]), maxiter=5)
    assert isinstance(fit.message, str) and fit.message


# --------------------------------------------------------------------------
# The correction, against a closed-form answer
# --------------------------------------------------------------------------


@pytest.mark.parametrize("multiplicity", [1, 4, 9, 25])
def test_the_sandwich_puts_back_exactly_the_over_counting_factor(multiplicity):
    """Counting each block ``m`` times must inflate the interval by ``sqrt(m)``.

    This is the whole correction in one number.  At ``m = 1`` the terms really are
    independent and the sandwich must be a no-op -- which is the property that
    makes it safe to apply unconditionally.
    """
    n_blocks = 400
    objective, block_score, x = gaussian_problem(
        n_blocks=n_blocks, multiplicity=multiplicity, seed=1
    )
    theta = np.array([float(x.mean())])
    correction = godambe_correction(
        objective,
        theta,
        indices=np.array([0]),
        block_score=block_score,
        n_bootstrap=400,
        n_blocks=n_blocks,
        seed=3,
    )
    assert correction.median_inflation == pytest.approx(np.sqrt(multiplicity), rel=0.15)

    corrected_sd = np.sqrt(correction.covariance[0, 0])
    assert corrected_sd == pytest.approx(1.0 / np.sqrt(n_blocks), rel=0.15)

    naive_sd = np.sqrt(correction.naive_covariance[0, 0])
    assert naive_sd == pytest.approx(1.0 / np.sqrt(multiplicity * n_blocks), rel=1e-6)


def test_with_independent_terms_the_correction_is_a_no_op():
    n_blocks = 500
    objective, block_score, x = gaussian_problem(n_blocks=n_blocks, multiplicity=1, seed=2)
    correction = godambe_correction(
        objective,
        np.array([float(x.mean())]),
        indices=np.array([0]),
        block_score=block_score,
        n_bootstrap=400,
        n_blocks=n_blocks,
        seed=5,
    )
    assert correction.median_inflation == pytest.approx(1.0, rel=0.12)


def test_the_bootstrap_needs_to_know_how_many_blocks_there_are():
    objective, block_score, x = gaussian_problem()
    with pytest.raises(ValueError, match="n_blocks is required"):
        godambe_correction(
            objective,
            np.array([float(x.mean())]),
            indices=np.array([0]),
            block_score=block_score,
        )


def test_correction_records_what_it_measured():
    n_blocks = 200
    objective, block_score, x = gaussian_problem(n_blocks=n_blocks, multiplicity=4)
    correction = godambe_correction(
        objective,
        np.array([float(x.mean())]),
        indices=np.array([0]),
        block_score=block_score,
        n_bootstrap=200,
        n_blocks=n_blocks,
    )
    assert correction.n_blocks == n_blocks
    assert correction.n_bootstrap == 200
    assert "median_inflation" in correction.meta
    assert "max_inflation" in correction.meta
    assert np.isfinite(correction.meta["condition_number"])


# --------------------------------------------------------------------------
# Degeneracy, which the graph guarantees will happen
# --------------------------------------------------------------------------


def test_a_flat_direction_is_reported_as_prior_dominated():
    """One exact null mode per floating connected component, by construction.

    The Laplacian of a graph with two components has two null modes; the anchor
    pins one, and the other is a direction the data says nothing about.  The
    spectrum has to say so rather than inverting it into a huge variance.
    """

    def objective(theta, weights=None):
        # theta[1] does not appear: an exactly flat direction.
        return -0.5 * 100.0 * theta[0] ** 2

    def block_score(weights):
        return np.array([0.0, 0.0])

    correction = godambe_correction(
        objective,
        np.array([0.0, 0.0]),
        indices=np.array([0, 1]),
        block_score=block_score,
        n_bootstrap=20,
        n_blocks=10,
    )
    assert correction.n_weak_modes >= 1
    report = eigen_report(correction)
    assert bool(report["prior_dominated"].any())
    assert len(report) == 2


def test_draws_put_no_variation_along_a_flat_direction():
    """A Cholesky would simply fail here; the eigendecomposition answers honestly."""
    covariance = np.array([[0.25, 0.0], [0.0, 0.0]])
    draws = draw_parameters(np.array([1.0, 2.0]), covariance, n_draws=500, seed=0)
    assert draws.shape == (500, 2)
    assert draws[:, 1].std() == pytest.approx(0.0, abs=1e-12)
    assert draws[:, 0].std() == pytest.approx(0.5, rel=0.15)
    assert draws[:, 0].mean() == pytest.approx(1.0, abs=0.1)


def test_draws_are_reproducible_from_a_seed():
    covariance = np.eye(2) * 0.1
    first = draw_parameters(np.zeros(2), covariance, n_draws=50, seed=11)
    second = draw_parameters(np.zeros(2), covariance, n_draws=50, seed=11)
    assert np.array_equal(first, second)
    other = draw_parameters(np.zeros(2), covariance, n_draws=50, seed=12)
    assert not np.array_equal(first, other)


def test_draws_recover_nominal_coverage_on_a_known_gaussian():
    covariance = np.array([[4.0]])
    draws = draw_parameters(np.array([0.0]), covariance, n_draws=20_000, seed=2)
    for nominal, z in [(0.50, 0.6745), (0.90, 1.6449)]:
        inside = np.mean(np.abs(draws[:, 0]) <= z * 2.0)
        assert inside == pytest.approx(nominal, abs=0.02)


def test_expand_covariance_places_the_block_and_zeroes_the_rest():
    correction_like = godambe_correction(
        *gaussian_problem(n_blocks=50)[:1],
        np.array([0.0]),
        indices=np.array([0]),
        block_score=gaussian_problem(n_blocks=50)[1],
        n_bootstrap=20,
        n_blocks=50,
    )
    full = expand_covariance(correction_like, 5)
    assert full.shape == (5, 5)
    assert full[0, 0] > 0
    assert np.allclose(full[1:, :], 0.0)
    assert np.allclose(full[:, 1:], 0.0)


@pytest.mark.slow
def test_inflation_grows_with_how_much_the_network_double_counts():
    """The property the correction exists for, on an actual network.

    A day seen by ``n`` observers enters ``n(n-1)/2`` pairwise terms, so the
    over-counting rises steeply with network density.  Measured on matched networks
    of identical length, the 90th-percentile inflation tracks it:

    =========  ===========  ==============
    observers  pairs/day    p90 inflation
    =========  ===========  ==============
    6          4.6          1.19
    12         16.2         1.32
    24         64.3         1.38
    48         259.5        2.01
    =========  ===========  ==============
    """
    from gn_next_gen.models import emissions as em
    from gn_next_gen.models import network as nw
    from gn_next_gen.models.activity_map import ActivityMap

    detection = em.detection_grid("rgo")
    activity_map = ActivityMap(
        "rgo", 0.2155, 1.1414, 0.995, 0.11, 0.17, 10.5, 37_000, detection.reference_threshold_msh
    )

    inflations = []
    for n_observers in (6, 48):
        observations, _truth = nw.simulate_matched_network(
            detection,
            n_observers=n_observers,
            n_days=6000,
            activity_map=activity_map,
            observing_fraction=0.9,
            career_fraction=1.0,
            seed=4,
        )
        fit = nw.calibrate_network(
            observations,
            detection=detection,
            activity_map=activity_map,
            anchor_station=nw.ANCHOR_STATION,
            kernel="conditional",
            fingerprint_weight=0.0,
            lambda_penalty=0.0,
            n_outer=1,
            correct=True,
            n_bootstrap=150,
            n_draws=0,
            maxiter=200,
            min_overlap_days=30,
        )
        inflations.append(float(np.nanpercentile(fit.correction.inflation, 90)))

    sparse, dense = inflations
    assert dense > sparse, "a denser network double-counts more and must inflate more"
    assert dense > 1.2, "a network with hundreds of pairs per day is not independent"


@pytest.mark.parametrize("chunk", [1, 3, 8, 50])
def test_chunked_hessian_is_exactly_jax_hessian(chunk):
    """Batching tangents changes the memory, never the answer.

    ``jax.hessian`` pushes every tangent through at once: on a real benchmark world
    that is 699 tangents against a 4.7M-row objective and it never returned.  A
    batch of 24 was measured at 157 GB resident; 8 costs 10 GB and 80 s.  Since
    this is the only reason the correction is computable at all, the equality has
    to be pinned rather than assumed.
    """
    from gn_next_gen.inference.composite import hessian_by_chunks

    rng = np.random.default_rng(4)
    matrix = rng.standard_normal((15, 15))
    matrix = matrix @ matrix.T

    def fun(x):
        return -0.5 * jnp.dot(x, matrix @ x) + jnp.sum(jnp.cos(x))

    x = rng.standard_normal(15)
    exact = np.asarray(jax.hessian(fun)(jnp.asarray(x)))
    got = hessian_by_chunks(fun, x, chunk=chunk)
    assert np.abs(got - exact).max() == 0.0
    assert got.shape == (15, 15)


def test_chunked_hessian_is_symmetric_on_a_smooth_objective():
    from gn_next_gen.inference.composite import hessian_by_chunks

    rng = np.random.default_rng(9)
    x = rng.standard_normal(9)

    def fun(v):
        return jnp.sum(jnp.sin(v) * jnp.cos(v[::-1])) - 0.5 * jnp.sum(v**2)

    hessian = hessian_by_chunks(fun, x, chunk=2)
    assert np.allclose(hessian, hessian.T, atol=1e-12)


# --------------------------------------------------------------------------
# Weak modes: what the inverse does with a direction the data does not constrain
# --------------------------------------------------------------------------


def saddle_problem(
    n_blocks: int = 300,
    tau: float = 0.5,
    curl: float = 4.0001,
    seed: int = 11,
    noise: float = 0.0,
):
    """Two parameters: ``a`` constrained by data, ``b`` constrained only by its prior.

    ``b``'s likelihood term is deliberately concave the *wrong* way, so the total
    curvature along it is ``1/tau**2 - curl``, a hair below zero at the defaults.
    Barely-negative is the case that does the damage, because the inverse of a
    near-null eigenvalue is enormous whatever its sign.  Nor is it a contrived
    shape:
    Step 3's R1 reports 277 weak modes at a condition number of 2.4e6 taken over
    positive eigenvalues, which can only be true if those 277 are non-positive --
    a mode the optimizer did not actually arrive at.

    ``noise`` scales a term that makes ``b``'s score differ from resample to
    resample, so the *meat* along the weak direction grows while its curvature
    does not.  That is the real shape of the thing -- a flat direction is where
    the score scatters most -- and it is what separates projecting the direction
    out from restoring it into the bread.
    """
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal(n_blocks))
    jitter = jnp.asarray(noise * rng.standard_normal(n_blocks))
    prior_sd_a = 100.0

    def prior(theta):
        return -0.5 * ((theta[0] / prior_sd_a) ** 2 + (theta[1] / tau) ** 2)

    def objective(theta, weights=None):
        if weights is None:
            weights = jnp.ones(n_blocks)
        data = -0.5 * jnp.sum(weights * (x - theta[0]) ** 2)
        # Linear in b, so it moves the score without touching the curvature.
        data = data + theta[1] * jnp.sum(weights * jitter)
        return data + 0.5 * curl * theta[1] ** 2 + prior(theta)

    mode = jnp.asarray([float(jnp.mean(x)), 0.0])

    @jax.jit
    def gradient(weights):
        return jax.grad(lambda sub: objective(sub, weights))(mode)

    def block_score(weights):
        return np.asarray(gradient(jnp.asarray(weights, dtype=float)))

    return objective, prior, block_score, np.asarray(mode)


@pytest.mark.parametrize("noise", [0.0, 30.0])
def test_a_weak_mode_projected_out_gets_the_prior_width_whatever_its_meat(noise):
    """``weak_mode_policy="prior"`` is the SDSS recipe, and it has a closed form.

    A direction the likelihood does not constrain is projected out of the bread
    and given the prior's own width, so the answer is ``tau`` **exactly** -- and
    stays ``tau`` when the meat along that direction is six orders of magnitude
    larger, because no part of the sandwich is computed along it.

    That invariant is the test. Restoring the direction *into* the bread instead
    satisfies the ``noise = 0`` case and fails this one, which is not a hypothesis:
    it was implemented that way first, and on Step 3's R1 it took the median
    inflation from 8.0 to 408 because a flat direction is where the score scatters
    most. Under the default the same direction is inverted through a near-null
    negative eigenvalue and the width is an artefact four orders of magnitude wide.
    """
    tau = 0.5
    objective, prior, block_score, mode = saddle_problem(tau=tau, noise=noise)
    shared = dict(
        indices=np.array([0, 1]),
        block_score=block_score,
        deterministic_objective=prior,
        n_bootstrap=200,
        n_blocks=300,
        seed=5,
    )
    kept = godambe_correction(objective, mode, weak_mode_policy="keep", **shared)
    restored = godambe_correction(objective, mode, weak_mode_policy="prior", **shared)

    assert kept.n_weak_modes == 1 and restored.n_weak_modes == 1
    assert kept.meta["n_negative_curvature"] == 1
    assert restored.meta["n_weak_restored_from_prior"] == 1
    assert restored.meta["n_weak_pinned"] == 0

    assert np.sqrt(restored.covariance[1, 1]) == pytest.approx(tau, rel=1e-6)
    # The default inverts the same direction through a near-null negative
    # eigenvalue and comes back four orders of magnitude too wide.
    assert np.sqrt(kept.covariance[1, 1]) > 1000 * tau

    # The data-constrained direction is untouched by the policy.
    assert np.sqrt(restored.covariance[0, 0]) == pytest.approx(
        np.sqrt(kept.covariance[0, 0]), rel=1e-6
    )


def test_the_policy_is_a_no_op_when_no_mode_is_weak():
    """It may only act where the diagnostic already says the data is silent."""
    n_blocks = 400
    objective, block_score, x = gaussian_problem(n_blocks=n_blocks, multiplicity=4, seed=7)
    shared = dict(
        indices=np.array([0]),
        block_score=block_score,
        n_bootstrap=200,
        n_blocks=n_blocks,
        seed=3,
    )
    theta = np.array([float(x.mean())])
    kept = godambe_correction(objective, theta, weak_mode_policy="keep", **shared)
    restored = godambe_correction(objective, theta, weak_mode_policy="prior", **shared)
    assert kept.n_weak_modes == 0
    assert restored.covariance == pytest.approx(kept.covariance, rel=1e-10)


def test_the_dominated_cut_catches_what_the_ratio_test_leaves_behind():
    """``lambda < q' H_prior q`` is the same statement as "the likelihood pushes
    the wrong way along this direction", and it is a wider net than 1e-8.

    The saddle's weak direction is caught by both tests. A second direction is
    built whose total curvature is positive but *only* because the prior carries
    it -- the ratio test keeps it, the dominated test does not -- and it is the
    kind that remained blown up on R1 after the ratio-based projection.
    """
    tau = 0.5
    objective, prior, block_score, mode = saddle_problem(tau=tau, noise=30.0)
    shared = dict(
        indices=np.array([0, 1]),
        block_score=block_score,
        deterministic_objective=prior,
        n_bootstrap=200,
        n_blocks=300,
        seed=5,
    )
    ratio = godambe_correction(objective, mode, weak_mode_policy="prior", **shared)
    dominated = godambe_correction(objective, mode, weak_mode_policy="dominated", **shared)

    # Reported whatever the policy, so a "keep" run can be read for it too.
    kept = godambe_correction(objective, mode, weak_mode_policy="keep", **shared)
    assert kept.meta["n_prior_dominated"] == dominated.meta["n_prior_dominated"] >= 1

    # Both agree on the direction the ratio test already caught.
    assert np.sqrt(ratio.covariance[1, 1]) == pytest.approx(tau, rel=1e-6)
    assert np.sqrt(dominated.covariance[1, 1]) == pytest.approx(tau, rel=1e-6)
    # The dominated set is never smaller than the ratio set.
    assert dominated.meta["n_prior_dominated"] >= ratio.n_weak_modes


def test_an_unknown_weak_mode_policy_is_refused():
    objective, block_score, x = gaussian_problem(n_blocks=50)
    with pytest.raises(ValueError, match="weak_mode_policy"):
        godambe_correction(
            objective,
            np.array([float(x.mean())]),
            indices=np.array([0]),
            block_score=block_score,
            n_bootstrap=5,
            n_blocks=50,
            weak_mode_policy="nonsense",
        )


def test_the_probe_finds_the_direction_the_objective_rises_along():
    """The test that says what a non-positive eigenvalue *means*.

    ``saddle_problem`` is built so the total curvature along ``b`` is
    ``1/tau**2 - curl``, a hair below zero -- which is to say the objective
    *increases* along ``b`` and the supplied mode is not a mode in that direction.
    Every weak-mode policy is a way of coping with that; none of them asks whether
    it is true.  This does, and it is the measurement that decides whether Step 3's
    271 non-positive directions are a covariance problem or a mode-finding one.

    The rise is tiny by construction -- ``|lambda| eps**2 / 2`` for a
    barely-negative eigenvalue -- so a threshold set in nats would miss it.  That
    is why the probe's floor is 100 ulps of the objective and not one nat.
    """
    objective, prior, block_score, mode = saddle_problem()
    correction = godambe_correction(
        objective,
        mode,
        indices=np.array([0, 1]),
        block_score=block_score,
        deterministic_objective=prior,
        n_bootstrap=20,
        n_blocks=300,
        seed=5,
        probe_negative=2,
    )
    assert correction.meta["n_negative_probed"] == 1
    assert correction.meta["n_negative_improving"] == 1
    assert correction.meta["max_objective_gain"] > 0.0


def test_the_probe_stays_silent_when_every_direction_curves_the_right_way():
    """A genuine minimum has nothing to report, and the probe must say so.

    Otherwise its count could never be read as evidence: a diagnostic that fires
    on a healthy fit is not a diagnostic.
    """
    objective, block_score, x = gaussian_problem(n_blocks=200)
    mode = np.array([float(np.mean(np.asarray(x)))])
    correction = godambe_correction(
        objective,
        mode,
        indices=np.array([0]),
        block_score=block_score,
        n_bootstrap=20,
        n_blocks=200,
        seed=3,
        probe_negative=5,
    )
    assert correction.meta["n_negative_probed"] == 0
    assert correction.meta["n_negative_improving"] == 0


def test_a_relative_ftol_stops_short_on_a_large_objective():
    """``ftol`` is relative, so the same number means different things.

    This is the mechanism behind Step 3's unconverged mode, isolated: the *same*
    ill-conditioned quadratic, once plain and once plus a constant that puts the
    objective at 1e7, which is the order of magnitude a 21.4 M-observation
    composite likelihood sits at.  A constant changes no gradient and no
    curvature -- only the number L-BFGS-B's stopping rule is measured against,
    ``(f_k - f_k+1) / max(|f_k|, |f_k+1|, 1) <= ftol``.  The offset fit stops an
    order of magnitude earlier and lands with a gradient hundreds of times larger,
    and ``ftol=0`` hands the decision to ``gtol`` and recovers the mode.

    An exactly-conditioned quadratic will not show this -- L-BFGS-B reaches the
    answer in one step and ``gtol`` fires first -- which is why the curvatures here
    span four orders of magnitude.  A real network's do too.
    """
    n = 40
    curvature = jnp.asarray(np.logspace(0.0, 4.0, n))
    target = jnp.asarray(np.linspace(-2.0, 2.0, n))

    def quadratic(theta, offset):
        return -0.5 * jnp.sum(curvature * (theta - target) ** 2) + offset

    def gradient_at(fit, offset):
        grad = jax.grad(lambda t: quadratic(t, offset))(jnp.asarray(fit.theta))
        return float(np.max(np.abs(np.asarray(grad))))

    start = np.zeros(n)
    small = fit_mode(lambda t: quadratic(t, 0.0), start, maxiter=4000)
    large = fit_mode(lambda t: quadratic(t, 1e7), start, maxiter=4000)
    settled = fit_mode(lambda t: quadratic(t, 1e7), start, maxiter=4000, ftol=0.0)

    assert large.n_iterations * 5 < small.n_iterations
    assert gradient_at(large, 1e7) > 100 * gradient_at(small, 0.0)
    assert gradient_at(settled, 1e7) < gradient_at(small, 0.0)
    # And scipy says exactly why it stopped, which is the part no run on disk
    # recorded: ``passes`` was built and dropped before ``meta.json`` was written.
    assert "RELATIVE REDUCTION OF F" in large.message
