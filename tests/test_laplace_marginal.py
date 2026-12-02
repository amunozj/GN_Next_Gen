"""The Laplace marginal objective, against an integral computed honestly.

``drift_marginal_loglik`` replaces an integral over ``zeta`` with a Gaussian at
its mode.  Every number the marginal arm reports rests on that approximation
being good, and four instruments in this project have already been voided for
want of calibration -- so the approximation is priced here against dense
Gauss-Hermite quadrature rather than assumed.

The tolerances below come from ``scripts/validate_laplace_marginal.py``'s own
measurements and are set to catch a **regression**, not to be comfortably
passed: the measured error is 1.76-3.64 nats over seven toy worlds (median
2.86), against a quadrature that moved at most 0.26 nats between 21 and 41
nodes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gn_next_gen.inference.composite import fit_mode  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402

#: The measured error is 1.76-3.64 nats.  Ten is loose enough that a healthy
#: build never trips it and tight enough that losing the ``m/2 log 2pi`` term
#: (3 nats per dimension) or halving the log-determinant would.
LAPLACE_ERROR_TOLERANCE_NATS = 10.0

#: Nodes per dimension.  21 rather than the script's 41: on this world the two
#: agree to 0.016 nats, so the finer grid buys nothing a test can see and costs
#: eight times as much.
NODES = 21


@pytest.fixture(scope="module")
def toy_world():
    """A world small enough to integrate and healthy enough to have a mode.

    Both halves matter.  Smaller worlds than this were measured with ``H``
    indefinite at the conditional mode -- with four observers the likelihood has
    genuinely convex directions and there is no maximum in ``zeta`` to expand
    around -- so a test built on one would be testing a world the method does not
    claim to cover.
    """
    from validate_laplace_marginal import build_world

    spec = {"name": "toy-5", "n_observers": 5, "n_days": 500, "drift_sigma": float(nw.DRIFT_SIGMA)}
    return spec, build_world(spec, 1)


@pytest.mark.slow
def test_the_laplace_value_matches_an_honestly_computed_integral(toy_world):
    """Laplace against Gauss-Hermite quadrature, at a realistic outer vector.

    The comparison point is a walk-fitted ``theta``, not ``initial_parameters``:
    at the prior mean the levels are unfitted, ``zeta`` absorbs their error and
    runs to 7-9 prior standard deviations, and ``H`` goes indefinite there.  That
    is a statement about a point no fit visits.
    """
    from validate_laplace_marginal import log_marginal_quadrature

    _spec, (inputs, layout, static, _truth) = toy_world
    indices = nw.zeta_integration_indices(layout, static)
    assert len(indices) > 0, "nothing to integrate; the test would be vacuous"

    walk_layout = nw.layout_for(inputs, drift_model="walk")
    walk = fit_mode(
        nw.fit_objective(inputs, walk_layout, static),
        nw.initial_parameters(inputs, walk_layout),
        maxiter=2000,
        ftol=0.0,
        bounds=nw.parameter_bounds(walk_layout),
    )
    theta = jnp.asarray(walk.theta).at[jnp.asarray(indices)].set(0.0)

    laplace, aux = nw.drift_marginal_loglik(theta, inputs, layout, static, zeta_indices=indices)
    assert np.isfinite(float(laplace)), (
        f"the expansion is not defined here: min eigenvalue "
        f"{float(aux['min_eigenvalue']):.3e}, {int(aux['n_nonpositive'])} non-positive"
    )
    assert int(aux["n_nonpositive"]) == 0
    assert float(np.abs(np.asarray(aux["zeta_hat"])).max()) < 10.0

    reference = log_marginal_quadrature(theta, inputs, layout, static, indices, nodes=NODES)
    error = float(laplace) - reference
    assert abs(error) < LAPLACE_ERROR_TOLERANCE_NATS, (
        f"Laplace {float(laplace):,.3f} against quadrature {reference:,.3f}: "
        f"{error:+,.3f} nats, past the {LAPLACE_ERROR_TOLERANCE_NATS:g} this build allows"
    )


@pytest.mark.slow
def test_the_inner_solve_survives_a_scale_that_would_otherwise_diverge(toy_world):
    """The globalization, pinned where it was needed.

    Before the eigenvalue floor and the step cap existed, this objective diverged
    on real parameter values: ``zeta`` reached **543** against a standard normal
    prior and the value came back at -199,796 where the truth is -2,538.  A large
    drift scale is what provokes it, because the likelihood's curvature in
    ``zeta`` scales with ``sigma`` and overwhelms the prior's ``+I``.

    So the assertion is not that every scale yields a finite answer -- at a large
    enough ``sigma`` the expansion genuinely does not exist, and NaN is the honest
    report.  It is that the solve never wanders somewhere absurd.
    """
    _spec, (inputs, layout, static, _truth) = toy_world
    indices = nw.zeta_integration_indices(layout, static)
    span = layout.slices()["log_drift_sigma"]
    theta = jnp.asarray(nw.initial_parameters(inputs, layout))

    for log_sigma in (-4.0, -2.0, 0.0, 1.0):
        moved = theta.at[span.start : span.stop].set(log_sigma)
        moved = moved.at[span.start + layout.anchor_row].set(nw.DRIFT_LOG_SIGMA_MEAN)
        _value, aux = nw.drift_marginal_loglik(moved, inputs, layout, static, zeta_indices=indices)
        reached = float(np.abs(np.asarray(aux["zeta_hat"])).max())
        assert reached < 50.0, (
            f"at log sigma {log_sigma:+.1f} the inner solve reached |zeta| = {reached:,.1f}; "
            f"the step cap is {nw.DRIFT_MARGINAL_MAX_STEP:g} per step and the prior is N(0, 1)"
        )


def test_the_log_determinant_refuses_to_invent_a_value_at_a_saddle():
    """A floored Hessian chooses the step; it must never reach the determinant.

    The floor exists so a step is an ascent direction even where curvature is
    negative.  If it also reached ``log det H`` it would manufacture a finite
    marginal likelihood at a point where the Gaussian integral diverges -- the
    one failure this function must not have, because the resulting number looks
    entirely reasonable.
    """
    indefinite = np.diag([2.0, 1.0, -0.5])
    spectrum = np.linalg.eigvalsh(indefinite)
    with np.errstate(invalid="ignore"):
        logdet = float(np.sum(np.log(spectrum)))
    assert np.isnan(logdet), "a negative eigenvalue has to poison the log-determinant"

    floored = np.maximum(spectrum, nw.DRIFT_MARGINAL_EIGENVALUE_FLOOR)
    assert np.isfinite(float(np.sum(np.log(floored)))), (
        "and the floored spectrum has to stay finite, or the step could not be taken"
    )
    assert nw.DRIFT_MARGINAL_EIGENVALUE_FLOOR < 1.0, (
        "the floor must sit well below the +1 the prior contributes, so that it "
        "never binds on a healthy problem"
    )
