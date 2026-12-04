r"""How much two parameter blocks are confounded, direction by direction.

The drift block's 1.14M-nat over-fit on a drift-free world decomposed into a 2x2
factorial where **neither block gains anything alone** -- ``levels_only``
-445,040, ``drift_only`` -2,048,411 -- and the entire gain sat in the
interaction, +3,640,120.  In the quadratic approximation that interaction is
exactly :math:`-\gamma\,a^*b^*`: the cross-block curvature times how far out
along the flat direction the joint fit sits.  So the factorial says *a ridge
exists* and *how expensive it is*, and says nothing about **which** directions
are on it.

This module answers that.  Partition the whitened curvature of the penalized
objective over two blocks,

.. math::

    W = \begin{pmatrix} B & X \\ X^\top & A \end{pmatrix},

and the **canonical correlations** are the singular values of
:math:`B^{-1/2} X A^{-1/2}`.  Each :math:`\rho_k \in [0, 1)` whenever
:math:`W \succ 0`, and it is how confounded that pair of directions is, with no
threshold anywhere -- the design ``prior_whitened_spectrum`` already chose for
``d_eff``, and for the same reason: a count with a threshold in it answers with
the threshold.  The 2x2 section a pair spans has condition number
:math:`(1+\rho)/(1-\rho)`, so 0.5 is a condition number of 3 and 0.9999 is
20,000.  The singular vectors **name the ridge**: which levels against which
drift.

**Why a floor is unavoidable, and why it is swept rather than chosen.**  The
inverse square roots need both blocks positive definite, and the level block is
riddled with non-positive curvature at any point that is not a mode -- it is why
``prior_whitened_spectrum`` carries a Schur fallback at all.  Restricting to each
block's positive subspace is therefore the expected path, not an exceptional one.
But a *nearly* zero eigenvalue is worse than a negative one: it manufactures a
:math:`\rho` indistinguishable from 1 out of rounding.  That is not a
hypothetical.  The Godambe correction in this project read 107x on one seed and
278,891x on its twin *before the support was fixed*, for exactly this reason,
because :math:`v^\top J v / \mu` has no bound as :math:`\mu \to 0^+`.  (The
published pair, on the fixed support, is 75x and 201,510x; the pre-fix numbers
are kept here because they are the ones that show the unboundedness.)

So ``canonical_correlations`` takes a
*relative* floor, reports the trace it excluded, and callers are expected to
sweep it: a :math:`\rho_\max` that moves with the floor is noise, and the
sweep is what says so.

**What is layout-free here, and deliberately.**  Nothing in this module knows
what a drift parameter is.  ``models.network`` supplies the index sets and the
transforms, matching the split ``inference.composite`` already keeps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Eigenvalues below this fraction of a block's largest are dropped before the
#: inverse square root.  1e-6 is loose enough to keep genuinely small but real
#: curvature and tight enough that float64 rounding -- ~1e-16 relative, amplified
#: by the inverse square root to ~1e-8 -- cannot reach it.  **Callers sweep it.**
DEFAULT_RELATIVE_FLOOR = 1e-6


@dataclass(frozen=True)
class Confounding:
    """Canonical correlations between two blocks, and what they were taken over.

    Attributes
    ----------
    rho
        Canonical correlations, descending.  Reported **unclipped**: a value at or
        above 1 means the matrix was not positive definite on the kept subspaces,
        which is a fact about the point and not something to round away.
    first_vectors, second_vectors
        Columns are the paired directions, in each block's own original
        coordinates, ordered to match ``rho``.  ``first_vectors[:, k]`` and
        ``second_vectors[:, k]`` span the 2x2 section whose condition number is
        ``condition[k]``.
    n_first_kept, n_second_kept
        Directions that survived the floor, out of each block's full dimension.
    first_trace_excluded, second_trace_excluded
        Fraction of each block's **absolute** eigenvalue mass that the floor
        removed.  Absolute, so that negative curvature counts as excluded rather
        than cancelling against the positive part and reporting a clean zero.
    n_first_prior_dominated
        Directions of the first block with whitened eigenvalue at or below one --
        the data saying less than the prior.  Meaningful only where the whitening
        is genuine, which for this project is the drift block; reported anyway so
        a caller can see it is large and discount accordingly.
    relative_floor
        The floor actually used, carried so a swept result is self-describing.
    """

    rho: np.ndarray
    first_vectors: np.ndarray
    second_vectors: np.ndarray
    n_first: int
    n_second: int
    n_first_kept: int
    n_second_kept: int
    first_trace_excluded: float
    second_trace_excluded: float
    n_first_prior_dominated: int
    relative_floor: float

    @property
    def condition(self) -> np.ndarray:
        r"""``(1 + rho) / (1 - rho)`` -- the 2x2 section's condition number.

        Infinite where ``rho`` reaches 1, which is the honest value: an exactly
        confounded pair has an exactly flat direction.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return (1.0 + self.rho) / (1.0 - self.rho)

    @property
    def mass(self) -> np.ndarray:
        r"""``rho^2 / (1 - rho^2)``, the weight used to rank directions.

        Chosen over ``rho`` itself because it is the quantity that grows without
        bound as a direction becomes flat, so ranking by it puts the directions
        that actually cost the optimizer at the top instead of merely the ones
        with the largest correlation.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.rho**2 / (1.0 - self.rho**2)

    def leading(self, fraction: float = 0.5) -> int:
        """How many directions carry ``fraction`` of the finite ill-conditioning mass.

        Returns ``0`` when any direction is exactly flat, because then the share
        of a single direction is undefined rather than large.
        """
        mass = self.mass
        if not np.all(np.isfinite(mass)) or mass.sum() <= 0.0:
            return 0
        return int(np.searchsorted(np.cumsum(mass) / mass.sum(), fraction) + 1)


def _inverse_sqrt_subspace(
    block: np.ndarray, relative_floor: float
) -> tuple[np.ndarray, int, float, int]:
    """``V diag(lambda^-1/2)`` on the kept subspace, plus what was dropped.

    Returned as the rectangular factor rather than the symmetric square root
    because the caller only ever multiplies by it, and the rectangular form makes
    the restriction visible in the shapes instead of hiding it in a pseudo-inverse.
    """
    values, vectors = np.linalg.eigh(0.5 * (block + block.T))
    total = float(np.abs(values).sum())
    floor = relative_floor * float(values.max()) if values.max() > 0.0 else np.inf
    keep = values > floor
    excluded = float(np.abs(values[~keep]).sum() / total) if total > 0.0 else 0.0
    prior_dominated = int(np.count_nonzero(values <= 1.0))
    factor = vectors[:, keep] / np.sqrt(values[keep])
    return factor, int(keep.sum()), excluded, prior_dominated


def canonical_correlations(
    curvature: np.ndarray,
    n_first: int,
    *,
    relative_floor: float = DEFAULT_RELATIVE_FLOOR,
    n_vectors: int | None = None,
) -> Confounding:
    r"""How confounded two blocks of a curvature matrix are, direction by direction.

    Parameters
    ----------
    curvature
        Symmetric whitened curvature over both blocks, ``(n, n)``.  The first
        ``n_first`` rows are one block and the rest are the other.  Sign
        convention: **positive definite at a mode**, which is what
        ``-0.5 * (H + H.T)`` of a log posterior gives.
    n_first
        Size of the leading block.
    relative_floor
        Eigenvalues below this fraction of a block's largest are dropped before
        the inverse square root.  Sweep it; see the module docstring.
    n_vectors
        Keep only this many leading direction pairs.  ``None`` keeps all of them,
        which on a 4,500-parameter benchmark block is a 4,170 x 356 array -- fine,
        but usually more than a caller wants to carry around.

    Returns
    -------
    Confounding

    Notes
    -----
    The vectors are returned in each block's **original** coordinates, so they can
    be read against the layout directly: an entry of ``first_vectors`` is a
    weight on one ``zeta``, an entry of ``second_vectors`` a weight on one
    threshold.  That is the whole point -- a spectrum says a ridge is there, and
    only the vectors say whose careers it runs through.
    """
    curvature = np.asarray(curvature, dtype=float)
    if curvature.ndim != 2 or curvature.shape[0] != curvature.shape[1]:
        raise ValueError(f"curvature must be square, got {curvature.shape}")
    size = curvature.shape[0]
    if not 0 < n_first < size:
        raise ValueError(f"n_first must be strictly inside (0, {size}), got {n_first}")
    if not 0.0 < relative_floor < 1.0:
        raise ValueError(f"relative_floor must be in (0, 1), got {relative_floor}")

    first = curvature[:n_first, :n_first]
    second = curvature[n_first:, n_first:]
    cross = curvature[:n_first, n_first:]

    first_factor, n_first_kept, first_excluded, prior_dominated = _inverse_sqrt_subspace(
        first, relative_floor
    )
    second_factor, n_second_kept, second_excluded, _ = _inverse_sqrt_subspace(
        second, relative_floor
    )
    if n_first_kept == 0 or n_second_kept == 0:
        raise ValueError(
            "a block has no positive curvature above the floor "
            f"({n_first_kept} and {n_second_kept} directions kept); "
            "canonical correlations are undefined and must not be invented"
        )

    reduced = first_factor.T @ cross @ second_factor
    left, rho, right = np.linalg.svd(reduced, full_matrices=False)

    keep = len(rho) if n_vectors is None else min(int(n_vectors), len(rho))
    return Confounding(
        rho=rho[:keep],
        first_vectors=first_factor @ left[:, :keep],
        second_vectors=second_factor @ right[:keep].T,
        n_first=int(n_first),
        n_second=int(size - n_first),
        n_first_kept=n_first_kept,
        n_second_kept=n_second_kept,
        first_trace_excluded=first_excluded,
        second_trace_excluded=second_excluded,
        n_first_prior_dominated=prior_dominated,
        relative_floor=float(relative_floor),
    )


def reparameterized(
    curvature: np.ndarray,
    n_first: int,
    transform: np.ndarray,
    *,
    prior_diagonal: np.ndarray | float = 1.0,
) -> np.ndarray:
    r"""The whitened curvature after reparameterizing the first block, prior held standard.

    Substituting :math:`\zeta = T\eta` sends the data curvature to
    :math:`T^\top B_\mathrm{data} T` and the cross block to :math:`T^\top X`,
    while the prior on :math:`\eta` stays standard normal and so contributes the
    identity.  That asymmetry is the whole content of the operation and is worth
    stating plainly: **this is a different model, not a different coordinate
    system.**  Canonical correlations *are* invariant under a change of
    coordinates that carries the prior along with it (``test_confounding`` pins
    that).  They move here precisely because the prior does not move.

    This project has already recorded what that licenses and what it does not.
    ``drift_excess_fit``'s docstring notes that a centred parameterization "would
    have returned zero by switching the drift block off entirely" -- so a
    transform that flattens the ridge has not thereby fixed anything, and must
    still be shown to recover real drift on a world that has some.

    **The data/prior split is exact on the first block only.**  In non-centred
    coordinates the prior contributes exactly ``prior_diagonal`` to the penalized
    curvature and the whitening divides it out, so the whitened prior is exactly
    the identity and ``B_data = B - I`` is arithmetic, not approximation.  The
    second block is left untouched, which is why callers must pass the block whose
    prior they actually know -- for this project, drift first, matching
    ``network._marginal_drift_block``'s own ordering.

    Parameters
    ----------
    curvature
        Whitened curvature over both blocks, first block leading.
    n_first
        Size of the leading block.
    transform
        ``T``, shape ``(n_first, n_first)``.  Need not be invertible: a singular
        ``T`` is a model with fewer effective drift directions, which is a
        legitimate candidate and not an error.
    prior_diagonal
        The whitened prior curvature on the first block, ``1.0`` when the
        parameterization is non-centred (which is the only case this project has).

    Returns
    -------
    np.ndarray
        The new whitened curvature, same shape as ``curvature``.
    """
    curvature = np.asarray(curvature, dtype=float)
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (n_first, n_first):
        raise ValueError(
            f"transform must be ({n_first}, {n_first}) to act on the leading block, "
            f"got {transform.shape}"
        )
    prior = np.broadcast_to(np.asarray(prior_diagonal, dtype=float), (n_first,))

    first_data = curvature[:n_first, :n_first] - np.diag(prior)
    cross = curvature[:n_first, n_first:]

    out = np.array(curvature, dtype=float, copy=True)
    out[:n_first, :n_first] = transform.T @ first_data @ transform + np.diag(prior)
    out[:n_first, n_first:] = transform.T @ cross
    out[n_first:, :n_first] = out[:n_first, n_first:].T
    return 0.5 * (out + out.T)


def rewhitened(
    curvature: np.ndarray,
    n_first: int,
    basis: np.ndarray,
    prior_curvature: np.ndarray,
    *,
    prior_diagonal: np.ndarray | float = 1.0,
) -> np.ndarray:
    r"""The whitened curvature under a different prior on the first block.

    A *spectral* prior -- tighter on the low-frequency components of a random
    walk, looser on year-to-year wiggle -- is the targeted alternative to a
    reparameterization: it curves the confounded directions without constraining
    the ones the drift block exists to detect.  Pricing the whole family costs one
    matrix product per candidate, because a change of prior is just the
    reparameterization :math:`T = Q\,D^{-1/2}`: expressing the block in ``basis``
    and then rescaling each component so its prior is standard normal again.

    Implemented by delegation rather than by repeating the algebra, so the two can
    never drift apart; ``test_confounding`` checks the delegation against the
    direct form.

    Parameters
    ----------
    basis
        ``Q``, shape ``(n_first, n_first)``, the basis the new prior is diagonal
        in -- a per-career DCT, for a spectral prior on a walk.
    prior_curvature
        ``D``, the new prior's diagonal in that basis, strictly positive.  Larger
        is a tighter prior.
    """
    basis = np.asarray(basis, dtype=float)
    prior_curvature = np.asarray(prior_curvature, dtype=float)
    if prior_curvature.shape != (n_first,):
        raise ValueError(
            f"prior_curvature must have {n_first} entries, got {prior_curvature.shape}"
        )
    if not np.all(prior_curvature > 0.0):
        raise ValueError("prior_curvature must be strictly positive to be whitened by")
    return reparameterized(
        curvature,
        n_first,
        basis / np.sqrt(prior_curvature),
        prior_diagonal=prior_diagonal,
    )
