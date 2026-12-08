"""What ``inference.confounding`` must get right for the ridge measurement to mean anything.

The quantity these tests pin is a *claim about the model*, not about the fit's
coordinates, so the central test is the invariance one: a change of coordinates
that carries the prior with it must leave every canonical correlation alone,
while the same transform with the prior held standard must be allowed to move
them.  If those two came out the same way, the pricing in ``scripts/ridge_geometry``
would be measuring the parameterization rather than the confounding.
"""

from __future__ import annotations

import numpy as np
import pytest

from gn_next_gen.inference.confounding import (
    canonical_correlations,
    reparameterized,
    rewhitened,
)


def _positive_definite(rng, n: int, *, scale: float = 1.0) -> np.ndarray:
    root = rng.normal(size=(n, n))
    return scale * (root @ root.T) + n * np.eye(n)


def _symmetric_sqrt(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return vectors @ np.diag(np.sqrt(values)) @ vectors.T


def _planted(rng, rho: np.ndarray, n_first: int, n_second: int) -> np.ndarray:
    """A curvature whose canonical correlations are exactly ``rho``, blocks arbitrary.

    ``X = B^(1/2) M A^(1/2)`` with ``M`` carrying the planted singular values, so
    ``B^(-1/2) X A^(-1/2) = M`` identically.  The blocks are deliberately *not*
    the identity: a test that only passes on whitened-to-identity blocks would
    not notice an inverse square root applied on the wrong side.
    """
    first = _positive_definite(rng, n_first)
    second = _positive_definite(rng, n_second, scale=3.0)
    middle = np.zeros((n_first, n_second))
    middle[: len(rho), : len(rho)] = np.diag(rho)
    cross = _symmetric_sqrt(first) @ middle @ _symmetric_sqrt(second)
    return np.block([[first, cross], [cross.T, second]])


def test_planted_correlations_come_back_on_blocks_that_are_not_the_identity():
    rng = np.random.default_rng(20268122)
    rho = np.array([0.93, 0.61, 0.24, 0.02])
    result = canonical_correlations(_planted(rng, rho, 7, 4), 7)
    np.testing.assert_allclose(result.rho, rho, atol=1e-10)
    np.testing.assert_allclose(result.condition, (1 + rho) / (1 - rho), rtol=1e-9)


def test_the_vectors_come_back_in_the_blocks_own_coordinates():
    """A pair must span a 2x2 section whose correlation is its ``rho``.

    This is what lets the script read a direction against the layout and name the
    observers on the ridge.  Checked by rebuilding the 2x2 section from the
    returned vectors and the original matrix, which uses nothing the solver did.
    """
    rng = np.random.default_rng(7)
    rho = np.array([0.88, 0.4])
    curvature = _planted(rng, rho, 6, 3)
    result = canonical_correlations(curvature, 6)
    first, second = result.first_vectors, result.second_vectors
    for k, expected in enumerate(rho):
        u, v = first[:, k], second[:, k]
        b = u @ curvature[:6, :6] @ u
        a = v @ curvature[6:, 6:] @ v
        x = u @ curvature[:6, 6:] @ v
        assert abs(x / np.sqrt(a * b)) == pytest.approx(expected, abs=1e-9)


def test_a_nearly_flat_direction_is_reported_and_not_rounded_away():
    rng = np.random.default_rng(3)
    rho = np.array([1.0 - 1e-10, 0.3])
    result = canonical_correlations(_planted(rng, rho, 5, 3), 5)
    assert result.rho[0] == pytest.approx(1.0 - 1e-10, abs=1e-12)
    assert result.condition[0] > 1e9


def test_a_coordinate_change_that_carries_its_prior_does_not_move_anything():
    """The property that makes this a statement about the model.

    ``canonical_correlations`` knows nothing about priors -- it reads a matrix --
    so transforming both blocks of the curvature *is* the full coordinate change,
    and the correlations have to be invariant under it.
    """
    rng = np.random.default_rng(11)
    curvature = _planted(rng, np.array([0.9, 0.55, 0.2]), 6, 4)
    transform = rng.normal(size=(6, 6))
    first = curvature[:6, :6]
    cross = curvature[:6, 6:]
    moved = np.block(
        [
            [transform.T @ first @ transform, transform.T @ cross],
            [cross.T @ transform, curvature[6:, 6:]],
        ]
    )
    np.testing.assert_allclose(
        canonical_correlations(curvature, 6).rho,
        canonical_correlations(moved, 6).rho,
        atol=1e-9,
    )


def test_holding_the_prior_standard_is_what_lets_a_reparameterization_pay():
    """The counterpart: ``reparameterized`` must be able to move ``rho``.

    Were it invariant too, pricing a candidate fix would be impossible and the
    whole of part C of the plan would be measuring nothing.
    """
    rng = np.random.default_rng(13)
    curvature = _planted(rng, np.array([0.95, 0.6, 0.3]), 6, 4)
    shrunk = reparameterized(curvature, 6, 0.1 * np.eye(6))
    assert canonical_correlations(shrunk, 6).rho[0] < canonical_correlations(curvature, 6).rho[0]


def test_the_identity_transform_changes_nothing():
    rng = np.random.default_rng(17)
    curvature = _planted(rng, np.array([0.8, 0.4]), 5, 3)
    np.testing.assert_allclose(reparameterized(curvature, 5, np.eye(5)), curvature, atol=1e-12)


def test_rewhitening_is_the_reparameterization_it_claims_to_be():
    rng = np.random.default_rng(19)
    curvature = _planted(rng, np.array([0.7, 0.5]), 5, 3)
    basis, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    prior = np.exp(rng.normal(size=5))
    np.testing.assert_allclose(
        rewhitened(curvature, 5, basis, prior),
        reparameterized(curvature, 5, basis / np.sqrt(prior)),
        atol=1e-12,
    )


def test_a_null_direction_is_excluded_and_the_exclusion_is_reported():
    """The expected path at a non-stationary point, not an exceptional one.

    A block with an exactly null direction cannot be inverted, and the danger is
    not the failure but the *near* miss: a 1e-18 eigenvalue manufactures a
    correlation of 1 out of rounding.  So the floor must bite, and the caller
    must be able to see that it did.
    """
    rng = np.random.default_rng(23)
    curvature = _planted(rng, np.array([0.8, 0.3]), 5, 3)
    values, vectors = np.linalg.eigh(curvature[:5, :5])
    values[0] = 1e-18
    curvature[:5, :5] = vectors @ np.diag(values) @ vectors.T
    result = canonical_correlations(curvature, 5)
    assert result.n_first_kept == 4
    assert result.first_trace_excluded > 0.0
    assert result.rho.max() < 1.0


def test_a_block_with_no_positive_curvature_raises_rather_than_inventing_a_number():
    curvature = np.block([[-np.eye(3), np.zeros((3, 2))], [np.zeros((2, 3)), np.eye(2)]])
    with pytest.raises(ValueError, match="no positive curvature"):
        canonical_correlations(curvature, 3)


def test_the_ranking_mass_puts_the_flattest_direction_first():
    rng = np.random.default_rng(29)
    result = canonical_correlations(_planted(rng, np.array([0.99, 0.5, 0.1]), 5, 3), 5)
    assert np.all(np.diff(result.mass) <= 0.0)
    assert result.leading(0.5) == 1


def test_the_floor_and_the_block_sizes_are_validated():
    curvature = np.eye(6)
    with pytest.raises(ValueError, match="strictly inside"):
        canonical_correlations(curvature, 0)
    with pytest.raises(ValueError, match="relative_floor"):
        canonical_correlations(curvature, 3, relative_floor=0.0)
    with pytest.raises(ValueError, match="must be square"):
        canonical_correlations(np.ones((3, 4)), 2)
