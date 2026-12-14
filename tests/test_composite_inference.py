"""Mode finding, and the Godambe correction for a composite likelihood.

The correction is derived in this project rather than taken from a source --
``docs/02_research/`` has the mechanism three times over and no derivation, no
reference and no magnitude estimate.  So it is pinned here against a case whose
answer is known in closed form: if every observation is counted ``m`` times, the
curvature is ``m`` times too sharp, the naive interval is ``sqrt(m)`` times too
narrow, and the sandwich has to put exactly that factor back.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gn_next_gen.inference.composite import (
    clustered_score_variance,
    draw_parameters,
    eigen_report,
    expand_covariance,
    fit_mode,
    godambe_correction,
    godambe_effective_dimension,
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


@pytest.fixture(scope="module")
def inflation_by_density():
    """p90 Godambe inflation on a sparse and a dense matched network.

    Two fits, shared by the two tests below, because each is about a minute.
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
    return {"sparse": sparse, "dense": dense}


@pytest.mark.slow
def test_inflation_grows_with_how_much_the_network_double_counts(inflation_by_density):
    """The property the correction exists for, on an actual network.

    A day seen by ``n`` observers enters ``n(n-1)/2`` pairwise terms, so the
    over-counting rises steeply with network density.  This is the *ordering*,
    which holds on both the pre- and post-2026-12-12 worlds.  The magnitude is
    the test below, and it no longer does.
    """
    assert inflation_by_density["dense"] > inflation_by_density["sparse"], (
        "a denser network double-counts more and must inflate more"
    )


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Exposed 2026-12-12 by correcting the count prior's activity scale. This "
        "test's own fits use Kernel A alone with no fingerprint term, so the prior "
        "never enters the likelihood -- what changed is the simulated record, which "
        "went from 6.45 groups a day and 3.3% spotless to 2.97 and 21.9%. On that "
        "sparser, more realistic world the p90 inflation on a 48-observer network "
        "falls from 2.18 to 1.09 (the suite measures 1.03), and the MEDIAN falls "
        "from 1.94 to 0.771 -- below 1, which the correction's own logic says "
        "cannot happen: a composite likelihood that double-counts cannot claim less "
        "information than the sandwich. So the bar was not merely optimistic, the "
        "estimate is suspect, and lowering the bar to 1.03 would bless it. Bears "
        "directly on report 17's finding that NetCal's intervals are not calibrated: "
        "an inflation that collapses to ~1 widens nothing. FOLLOW-UP: its own plan "
        "-- G's bootstrap at 150 replicates on sparse data is the first suspect. "
        "Strict, so that fixing it fails here and forces this note rewritten."
    ),
)
def test_a_dense_network_inflates_by_more_than_a_fifth(inflation_by_density):
    """The magnitude, measured where the ordering above only gives a direction."""
    assert inflation_by_density["dense"] > 1.2, (
        "a network with hundreds of pairs per day is not independent"
    )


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


# --------------------------------------------------------------------------
# The prior-whitened spectrum: how many degrees of freedom the data supports
# --------------------------------------------------------------------------


def _whitened_problem(information, *, prior=1.0):
    """A quadratic whose prior-whitened eigenvalues are ``information/prior + 1``.

    ``objective = -0.5 * sum((info + prior) * x^2)`` is a penalized log-posterior
    whose curvature is ``info + prior``; whitened by ``prior`` the eigenvalues are
    ``info/prior + 1``, so ``d_eff`` is known in closed form and the test does not
    have to trust the implementation to compute its own answer.
    """
    information = np.asarray(information, dtype=float)
    prior_diagonal = np.full(len(information), float(prior))
    total = jnp.asarray(information + prior_diagonal)

    def objective(theta):
        return -0.5 * jnp.sum(total * theta**2)

    return objective, prior_diagonal, information


def test_d_eff_is_the_closed_form_on_a_diagonal_quadratic():
    """Every term known by hand, so a wrong formula cannot hide behind a fixture."""
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    information = np.array([0.0, 1.0, 3.0, 9.0, 99.0])
    objective, prior_diagonal, info = _whitened_problem(information)
    spectrum = prior_whitened_spectrum(
        objective,
        np.zeros(len(information)),
        indices=np.arange(len(information)),
        prior_diagonal=prior_diagonal,
    )

    expected = info / (info + 1.0)  # 0, 1/2, 3/4, 9/10, 99/100
    assert np.allclose(np.sort(spectrum.information_share), np.sort(expected), atol=1e-10)
    assert spectrum.d_eff == pytest.approx(expected.sum(), abs=1e-10)
    # The per-parameter decomposition is the point of ``shrinkage``: it is what
    # turns one integer into a per-observer or per-decade profile, and it can only
    # do that if it sums to the integer.
    assert spectrum.shrinkage.sum() == pytest.approx(spectrum.d_eff, abs=1e-10)
    assert ((spectrum.shrinkage >= -1e-12) & (spectrum.shrinkage <= 1.0 + 1e-12)).all()


def test_d_eff_is_exactly_zero_when_the_data_says_nothing():
    """The limit that disqualifies every threshold-based count.

    With no likelihood curvature at all, a ratio-to-largest count reports the full
    dimension and an ``eigenvalues > along`` count reports whatever floating-point
    noise decides.  This one has to report 0, because 0 is the answer.
    """
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    objective, prior_diagonal, _ = _whitened_problem(np.zeros(12))
    spectrum = prior_whitened_spectrum(
        objective, np.zeros(12), indices=np.arange(12), prior_diagonal=prior_diagonal
    )
    assert spectrum.d_eff == pytest.approx(0.0, abs=1e-12)
    assert spectrum.n_prior_dominated == 0  # mu == 1 exactly: held, not dominated
    assert np.allclose(spectrum.shrinkage, 0.0, atol=1e-12)


def test_d_eff_approaches_the_dimension_as_the_data_takes_over():
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    objective, prior_diagonal, _ = _whitened_problem(np.full(8, 1e6))
    spectrum = prior_whitened_spectrum(
        objective, np.zeros(8), indices=np.arange(8), prior_diagonal=prior_diagonal
    )
    assert 8 - spectrum.d_eff < 1e-4


def test_d_eff_respects_a_non_unit_prior():
    """Whitening is by the prior supplied, not by an assumed identity."""
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    information = np.array([4.0, 4.0, 4.0])
    objective, prior_diagonal, _ = _whitened_problem(information, prior=4.0)
    spectrum = prior_whitened_spectrum(
        objective, np.zeros(3), indices=np.arange(3), prior_diagonal=prior_diagonal
    )
    # info/prior = 1 everywhere, so every direction is exactly half data-held.
    assert np.allclose(spectrum.information_share, 0.5, atol=1e-10)
    assert spectrum.d_eff == pytest.approx(1.5, abs=1e-10)


def test_the_clamp_keeps_every_share_in_range_at_a_non_stationary_point():
    """At a saddle the raw ratio diverges; the reported share may not.

    ``d_eff`` is read off vectors that are not always modes -- that is the whole
    reason the arms exist -- so the statistic has to stay in ``[0, n]`` there and
    say how much fiat that took, rather than returning a number past its own
    dimension.
    """
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    # One direction with negative total curvature: a saddle of the penalized
    # objective, which cannot happen at a true mode and does happen at a stalled one.
    total = jnp.asarray(np.array([-3.0, 2.0, 11.0]))

    def objective(theta):
        return -0.5 * jnp.sum(total * theta**2)

    spectrum = prior_whitened_spectrum(
        objective, np.zeros(3), indices=np.arange(3), prior_diagonal=np.ones(3)
    )
    assert spectrum.n_nonpositive == 1
    assert ((spectrum.information_share >= 0.0) & (spectrum.information_share <= 1.0)).all()
    assert 0.0 <= spectrum.d_eff <= 3.0
    # and the unclamped sum is carried beside it, so the fiat is visible
    assert spectrum.d_eff_raw != pytest.approx(spectrum.d_eff)


def test_an_unregularized_parameter_is_refused_rather_than_folded_in():
    """A zero prior entry means "informed beyond the prior" has no meaning there."""
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    objective, prior_diagonal, _ = _whitened_problem(np.ones(5))
    prior_diagonal[2] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        prior_whitened_spectrum(
            objective, np.zeros(5), indices=np.arange(5), prior_diagonal=prior_diagonal
        )


def test_marginalizing_a_confounded_direction_lowers_d_eff():
    """The conditional number overstates exactly where the blocks are confounded.

    Two parameters the data sees only through their sum: conditionally each looks
    well determined, marginally the pair carries one degree of freedom, not two.
    """
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    def objective(theta):
        return -0.5 * (100.0 * (theta[0] + theta[1]) ** 2 + theta[0] ** 2 + theta[1] ** 2)

    conditional = prior_whitened_spectrum(
        objective, np.zeros(2), indices=np.arange(2), prior_diagonal=np.ones(2)
    )
    marginal = prior_whitened_spectrum(
        objective,
        np.zeros(2),
        indices=np.arange(2),
        prior_diagonal=np.ones(2),
        block=np.array([0]),
    )
    assert marginal.d_eff < conditional.d_eff
    assert marginal.meta["marginalized"] is True
    assert conditional.meta["marginalized"] is False


def test_an_indefinite_complement_falls_back_to_the_conditional(tmp_path):
    """The expected outcome on this model, so it must not be an exception.

    Marginalizing needs the complement block positive definite, and on the real
    network that block is the levels -- the very thing the weak-mode experiment
    found riddled with non-positive curvature.  Raising there discarded a
    three-hour Hessian to report something already known; falling back returns
    the conditional number with ``min_eig_complement`` beside it, which says why
    the marginal one is unavailable rather than only that it is.
    """
    from gn_next_gen.inference.composite import prior_whitened_spectrum

    # Entry 1 carries negative total curvature, so the complement of block {0}
    # is indefinite and the Schur complement is undefined.
    total = jnp.asarray(np.array([6.0, -4.0]))

    def objective(theta):
        return -0.5 * jnp.sum(total * theta**2) - 0.5 * (theta[0] - theta[1]) ** 2

    spectrum = prior_whitened_spectrum(
        objective,
        np.zeros(2),
        indices=np.arange(2),
        prior_diagonal=np.ones(2),
        block=np.array([0]),
    )
    assert spectrum.meta["marginalized"] is False
    assert spectrum.meta["min_eig_complement"] < 0.0
    assert spectrum.meta["n_block"] == 1
    assert np.isfinite(spectrum.d_eff)


def test_the_spectrum_agrees_with_the_correction_on_the_same_block():
    """Same curvature, two readers: the eigenvalues must line up after whitening."""
    from gn_next_gen.inference.composite import (
        godambe_correction,
        prior_whitened_spectrum,
    )

    objective, block_score, _ = gaussian_problem(n_blocks=120, multiplicity=1, seed=5)
    theta = np.array([0.0])
    correction = godambe_correction(
        objective,
        theta,
        indices=np.array([0]),
        block_score=block_score,
        n_blocks=120,
        n_bootstrap=20,
        ridge=0.0,
    )
    spectrum = prior_whitened_spectrum(
        objective, theta, indices=np.array([0]), prior_diagonal=np.ones(1)
    )
    assert spectrum.eigenvalues[0] == pytest.approx(correction.eigenvalues[0], rel=1e-10)


def test_the_spectrum_report_is_ordered_and_accumulates_to_d_eff():
    from gn_next_gen.inference.composite import prior_whitened_spectrum, spectrum_report

    objective, prior_diagonal, _ = _whitened_problem(np.array([0.5, 7.0, 40.0]))
    spectrum = prior_whitened_spectrum(
        objective, np.zeros(3), indices=np.arange(3), prior_diagonal=prior_diagonal
    )
    frame = spectrum_report(spectrum)
    assert list(frame.columns) == [
        "rank",
        "eigenvalue",
        "likelihood_eigenvalue",
        "information_share",
        "cumulative_d_eff",
    ]
    assert (np.diff(frame["eigenvalue"]) <= 1e-12).all(), "largest first"
    assert frame["cumulative_d_eff"].iloc[-1] == pytest.approx(spectrum.d_eff, abs=1e-10)


# --------------------------------------------------------------------------
# Resumability: a long Hessian has to survive a crash without losing the lot
# --------------------------------------------------------------------------


def _quadratic_objective(n: int, seed: int = 11):
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, n))
    matrix = matrix @ matrix.T + n * np.eye(n)
    target = jnp.asarray(matrix)

    def objective(theta):
        return -0.5 * jnp.dot(theta, target @ theta) + jnp.sum(jnp.sin(theta))

    return objective, rng.standard_normal(n)


def test_a_resumed_hessian_is_bit_identical_to_an_uninterrupted_one(tmp_path):
    """The property the whole checkpoint design rests on, tested rather than argued.

    "Close enough" is not enough here: half the matrix would come from one pass
    and half from another, and a spectrum read off a matrix stitched from two
    numerically different halves is not the spectrum of anything.  It holds
    because a resume starts on a ``chunk`` boundary with the same ``chunk``, so
    every tangent batch has the shape it had the first time.

    The interruption is staged by hand rather than by killing a process: JAX
    traces the objective once and runs it compiled, so a Python-side counter never
    fires per chunk.  Writing a half-finished checkpoint and poisoning the tail is
    both deterministic and strictly stronger -- if the resumed matrix matches, the
    tail cannot have been read from the file, because the file held garbage.
    """
    from gn_next_gen.inference.composite import _HessianStore, hessian_by_chunks

    n, chunk, done = 12, 3, 6
    objective, x = _quadratic_objective(n)
    reference = hessian_by_chunks(objective, x, chunk=chunk)

    path = tmp_path / "hessian.dat"
    store = _HessianStore(path, n=n, chunk=chunk, x=np.asarray(x, dtype=float))
    store.matrix[:done] = reference[:done]
    store.matrix[done:] = 12345.0  # the tail is garbage and must be recomputed
    store.commit(done)
    del store

    resumed = hessian_by_chunks(objective, x, chunk=chunk, checkpoint=path)
    assert np.abs(resumed - reference).max() == 0.0
    assert json.loads(path.with_name("hessian.dat.json").read_text())["rows_done"] == n


def test_rows_done_never_runs_ahead_of_what_was_flushed(tmp_path):
    """A torn block must be recomputed, never believed.

    ``commit`` flushes before it advances the counter, so the invariant is that
    every row below ``rows_done`` is on disk.  If it ever ran the other way a
    crash between the two would leave a half-written block marked finished, and
    the error would be invisible -- a wrong Hessian, not a missing one.
    """
    from gn_next_gen.inference.composite import _HessianStore, hessian_by_chunks

    n, chunk = 9, 3
    objective, x = _quadratic_objective(n)
    reference = hessian_by_chunks(objective, x, chunk=chunk)

    path = tmp_path / "hessian.dat"
    store = _HessianStore(path, n=n, chunk=chunk, x=np.asarray(x, dtype=float))
    store.commit(0)
    del store
    # Nothing was computed, so nothing may be claimed.
    assert json.loads(path.with_name("hessian.dat.json").read_text())["rows_done"] == 0
    assert (
        np.abs(hessian_by_chunks(objective, x, chunk=chunk, checkpoint=path) - reference).max()
        == 0.0
    )


def test_a_finished_hessian_checkpoint_recomputes_nothing(tmp_path):
    from gn_next_gen.inference.composite import hessian_by_chunks

    objective, x = _quadratic_objective(9)
    path = tmp_path / "hessian.dat"
    first = hessian_by_chunks(objective, x, chunk=3, checkpoint=path)

    calls = {"n": 0}

    def counted(theta):
        calls["n"] += 1
        return objective(theta)

    again = hessian_by_chunks(counted, x, chunk=3, checkpoint=path)
    assert calls["n"] == 0, "a complete checkpoint must be read, not re-earned"
    assert np.abs(again - first).max() == 0.0


def test_a_checkpoint_for_a_different_vector_is_refused_not_reused(tmp_path):
    """The failure mode that would be silent and would poison the answer."""
    from gn_next_gen.inference.composite import hessian_by_chunks

    objective, x = _quadratic_objective(9)
    path = tmp_path / "hessian.dat"
    hessian_by_chunks(objective, x, chunk=3, checkpoint=path)

    elsewhere = x + 1.0
    fresh = hessian_by_chunks(objective, elsewhere, chunk=3)
    reused = hessian_by_chunks(objective, elsewhere, chunk=3, checkpoint=path)
    assert np.abs(reused - fresh).max() == 0.0
    assert json.loads(path.with_name("hessian.dat.json").read_text())["rows_done"] == 9


def test_a_checkpoint_written_at_another_chunk_size_is_refused(tmp_path):
    """Batch shape decides the fusion, so mixing chunk sizes breaks bit-identity."""
    from gn_next_gen.inference.composite import hessian_by_chunks

    objective, x = _quadratic_objective(12)
    path = tmp_path / "hessian.dat"
    hessian_by_chunks(objective, x, chunk=3, checkpoint=path)

    calls = {"n": 0}

    def counted(theta):
        calls["n"] += 1
        return objective(theta)

    hessian_by_chunks(counted, x, chunk=4, checkpoint=path)
    assert calls["n"] > 0, "a different chunk size must start over, not resume"


def test_the_mode_fit_checkpoints_its_vector_atomically(tmp_path):
    """Crash insurance for the half-hour stage, and no half-written file ever."""
    objective, x = _quadratic_objective(6)
    path = tmp_path / "theta.npy"
    fit = fit_mode(objective, x, maxiter=200, checkpoint=path, checkpoint_every=1)

    assert path.is_file()
    assert not list(tmp_path.glob("*.tmp")), "the temporary must be renamed away"
    saved = np.load(path)
    assert np.abs(saved - fit.theta).max() == 0.0
    assert fit.meta["checkpoints_written"] > 0


# --------------------------------------------------------------------------
# The Godambe effective dimension: the expected gain of a composite LRT
# --------------------------------------------------------------------------


@pytest.mark.parametrize("multiplicity", [1, 4, 9, 25])
def test_the_godambe_dimension_is_the_over_counting_factor(multiplicity):
    """``d_eff_godambe / d_eff`` must come back as exactly ``m``.

    This is the companion of
    :func:`test_the_sandwich_puts_back_exactly_the_over_counting_factor`, for the
    other thing the over-counting breaks.  That test is about how wide an
    interval should be; this one is about how much likelihood a block is
    *expected* to gain, which is what a drift gate divides by.

    The closed form: counting each block ``m`` times gives ``H = m*n`` and a score
    of ``m * sum w_b (x_b - theta)``, so ``J = m^2 * n``.  Against a unit prior,
    ``d_eff = 1 - 1/(mn+1) -> 1`` while ``d_eff_godambe = m^2 n / (mn+1) -> m``.
    **At ``m = 1`` the ratio must be 1** -- the correction has to be a no-op where
    the terms really are independent, or it cannot be applied unconditionally.
    """
    n_blocks = 400
    _objective, block_score, x = gaussian_problem(
        n_blocks=n_blocks, multiplicity=multiplicity, seed=1
    )
    variability, scores = clustered_score_variance(
        block_score, n_indices=1, n_blocks=n_blocks, n_bootstrap=400, seed=3
    )
    assert scores.shape == (400, 1)

    # The prior-whitened penalized curvature, by hand: likelihood m*n plus a unit
    # prior, whitened by that same unit prior, so the basis is the identity.
    mu = np.array([multiplicity * n_blocks + 1.0])
    vectors = np.eye(1)

    result = godambe_effective_dimension(mu, vectors, variability)
    assert result["n_dropped"] == 0
    assert result["ratio"] == pytest.approx(multiplicity, rel=0.15)
    assert result["d_eff"] == pytest.approx(1.0, rel=1e-2)
    assert result["d_eff_godambe"] == pytest.approx(multiplicity, rel=0.15)
    # Unused x, kept so the closed form above is checkable from the test body.
    assert len(x) == n_blocks


def test_the_godambe_dimension_drops_the_directions_that_have_no_inverse():
    """A non-positive curvature direction is dropped and counted, not inverted.

    The real fits this is built for are **not at a mode** -- S7's free arm had 344
    and 807 non-positive directions -- so this is the ordinary case, not an edge
    one.  ``d_eff`` already clamps them to zero; the Godambe version has to make
    the same choice, because dividing a positive quadratic form by a negative
    eigenvalue would subtract from a quantity that is a dimension.
    """
    mu = np.array([4.0, -2.0, 0.0])
    vectors = np.eye(3)
    variability = np.diag([8.0, 100.0, 100.0])

    result = godambe_effective_dimension(mu, vectors, variability)
    assert result["n_dropped"] == 2
    assert result["n_directions"] == 3
    # Only the first direction contributes: 8 / 4.
    assert result["d_eff_godambe"] == pytest.approx(2.0)
    assert result["per_direction"][1] == 0.0
    assert result["per_direction"][2] == 0.0


def test_a_barely_positive_direction_cannot_dominate_the_godambe_sum():
    """The failure that made two seeds of one scenario differ by 2,600x.

    ``mu = 1 + (data curvature in prior units)``, so ``0 < mu < 1`` is a direction
    whose *data* curvature is negative -- the fit is not at a mode there -- and
    ``mu`` just above zero divides a perfectly ordinary ``v' J v`` by almost
    nothing.  ``d_eff`` never noticed because ``1 - 1/mu`` is very negative there
    and gets clipped to 0.

    Measured, before the support was fixed: S7's two seeds returned 107x and
    **278,891x**, the second carrying 807 non-positive directions.  The test puts
    one pathological direction next to one honest one and requires the honest one
    to be the whole answer.
    """
    mu = np.array([4.0, 1e-9])
    vectors = np.eye(2)
    variability = np.diag([8.0, 1.0])

    result = godambe_effective_dimension(mu, vectors, variability)
    # 8 / 4 from the informed direction, and nothing at all from 1 / 1e-9.
    assert result["d_eff_godambe"] == pytest.approx(2.0)
    assert result["n_prior_held"] == 1
    assert result["n_nonpositive"] == 0
    # The excluded mass is reported rather than silently dropped.
    assert result["excluded_variability"] == pytest.approx(1.0)
    assert result["excluded_share"] == pytest.approx(1.0 / 9.0)


def test_the_godambe_dimension_refuses_a_mismatched_basis():
    """A ``J`` and a basis describing different blocks is a silent wrong answer.

    Both are plain float arrays in the same index order by convention only, so
    nothing but this check stands between a mis-sliced caller and a plausible
    number.
    """
    with pytest.raises(ValueError, match="same block in the same order"):
        godambe_effective_dimension(np.array([2.0, 3.0]), np.eye(2), np.eye(3))


def test_the_extracted_bootstrap_is_what_the_sandwich_still_uses():
    """The refactor must not have moved the correction.

    ``clustered_score_variance`` was lifted out of ``godambe_correction`` so the
    gate could reuse it.  Same seed, same blocks, same resamples must give the
    meat the sandwich was already built from -- otherwise every released ensemble
    changed meaning for a refactor.
    """
    n_blocks = 300
    _objective, block_score, _x = gaussian_problem(n_blocks=n_blocks, multiplicity=4, seed=5)
    variability, _scores = clustered_score_variance(
        block_score, n_indices=1, n_blocks=n_blocks, n_bootstrap=200, seed=7
    )

    rng = np.random.default_rng(7)
    scores = np.empty((200, 1))
    for b in range(200):
        draw = rng.integers(0, n_blocks, n_blocks)
        scores[b] = np.asarray(block_score(np.bincount(draw, minlength=n_blocks).astype(float)))
    assert variability == pytest.approx(np.atleast_2d(np.cov(scores, rowvar=False)))


def test_a_non_positive_curvature_trace_reports_nan_not_a_sentinel():
    """The share had a clamp where it needed a sign test.

    ``trace(H_prior) / max(trace(H), 1e-300)`` is not a guard: at a mode the
    penalized curvature's trace is positive, so the clamp only binds when the
    point is **not** a mode -- and then it returns about ``4e+300`` instead of
    saying so.  Two ADR-016 arms wrote 2.6e+303 and 3.2e+303 into their metadata
    that way, and nothing downstream could tell a share from a sentinel because
    both are floats.

    ``curl`` sets how concave the likelihood is along ``b``; at 500 the negative
    direction outweighs the positive one and the whole trace goes negative, which
    is the condition the record hit.
    """
    objective, prior, block_score, mode = saddle_problem(tau=0.5, curl=500.0)
    shared = dict(
        indices=np.array([0, 1]),
        block_score=block_score,
        deterministic_objective=prior,
        n_bootstrap=50,
        n_blocks=300,
        seed=5,
    )
    bad = godambe_correction(objective, mode, **shared)
    assert bad.meta["trace_curvature"] < 0.0
    assert np.isnan(bad.meta["prior_information_share"])
    # The clamp would have returned this instead, which looks like a measurement.
    assert bad.meta["trace_prior_curvature"] / 1e-300 > 1e299

    # A point that *is* a mode still gets a share, computed the same way.
    objective, prior, block_score, mode = saddle_problem(tau=0.5, curl=4.0001)
    fine = godambe_correction(
        objective,
        mode,
        indices=np.array([0, 1]),
        block_score=block_score,
        deterministic_objective=prior,
        n_bootstrap=50,
        n_blocks=300,
        seed=5,
    )
    assert fine.meta["trace_curvature"] > 0.0
    assert fine.meta["prior_information_share"] == pytest.approx(
        fine.meta["trace_prior_curvature"] / fine.meta["trace_curvature"]
    )
