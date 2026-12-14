r"""``d log k / d log T``: the factor that converts a drift measurement into the model's units.

**Why this module exists.** The model's drift scale ``sigma_o`` is the annual
innovation sd of an observer's **log acuity threshold**: ``log_T = log_threshold
+ drift`` in :func:`~gn_next_gen.models.network.log_rate_ratio`.  That ``log_T``
reaches an observable only through ``log_k = bilinear(..., log_T, activity)``.
Anything measured on *counts* -- a pair log-ratio variogram, say -- is therefore
in **log count**, and converting it to the model's units needs

.. math::

    s(\log T, a) = \frac{\partial \log k}{\partial \log T}

evaluated where the observer actually sits.  Report 15 declared a count-space
measurement as a threshold-space constant because nothing computed this.  The
constant :data:`~gn_next_gen.models.network.SPLIT_LOG_FROZEN`'s own docstring has
quoted ``~0.22`` for the factor since before that, with no code behind it.

**It is differentiated, not re-derived.**  :func:`elasticity` takes the gradient
of the *same* :func:`~gn_next_gen.models.emissions.bilinear` call the likelihood
makes, so it cannot drift away from the model.  Deriving it in closed form from
:func:`~gn_next_gen.reference.area_law.fraction_above` would give the derivative
of the **parametric** table, and the deployed default is ``source="empirical"``
-- a counting ratio in the reference catalogue, which the law mis-predicts by 4%
at 40 MSH rising to 13% at 200 (``docs/results/data/step3_detection_ratio.csv``).

**It is not one number.**  Over the real record's fitted thresholds ``|s|`` runs
from about 0.03 at 5 MSH to 1.2 at 350 MSH, so a pooled measurement divided by a
pooled derivative is not a conversion.  Convert per observer, then pool.

**The map is concave, which matters twice.**  ``|s|`` *rises* with ``T``, so a
walk in log threshold is compressed non-linearly into log count: the conversion
carries a Jensen bias that a single division cannot see, and the compression
bends a variogram sub-linear on its own.  The second of those is why
[15](../../../docs/results/step-3-15-the-drift-scale.md) section 4's reading of
the saturation as bounded acuity is withdrawn.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from gn_next_gen.models.emissions import DetectionGrid, bilinear

__all__ = [
    "ElasticityCheck",
    "elasticity",
    "elasticity_field",
    "finite_difference_elasticity",
    "observer_elasticity",
    "observer_slope_msh",
    "slope_msh",
]


#: How far off a grid node to ask for the one-sided slopes.  Large enough to
#: clear float32 ties in ``bilinear``'s ``clip``, small enough never to cross a
#: cell boundary: the deployed threshold grid's spacing is ~0.044 in ``log T``.
_NODE_EPSILON = 1e-5


def _log_k(grid: DetectionGrid, log_threshold, activity):
    """``log k`` through the deployed interpolant, as JAX arrays."""
    return bilinear(
        jnp.asarray(grid.log_threshold),
        jnp.asarray(grid.activity),
        jnp.asarray(grid.log_k),
        log_threshold,
        activity,
    )


def elasticity(
    grid: DetectionGrid,
    log_threshold: np.ndarray | float,
    activity: np.ndarray | float,
) -> np.ndarray:
    """``d log k / d log T`` at each ``(log_threshold, activity)``, by autodiff.

    Negative everywhere the table is informative: raising an observer's threshold
    can only lower the count it reports.

    Parameters
    ----------
    grid
        The detection table the fit reads.  Pass the world's own grid for a
        benchmark world -- do not reuse the real record's.
    log_threshold, activity
        Broadcast against each other; one value per evaluation point.

    Returns
    -------
    numpy.ndarray
        The signed elasticity, same shape as the broadcast inputs.

    Notes
    -----
    :func:`~gn_next_gen.models.emissions.bilinear` is piecewise-linear, so this
    derivative is piecewise-**constant** within a grid cell.  On the deployed
    161-node threshold grid the spacing is about 0.044 in ``log T``, which is
    small against the drift scales being measured (~0.1), but
    :func:`finite_difference_elasticity` exists to prove that rather than assume
    it.
    """
    log_threshold = jnp.asarray(np.asarray(log_threshold, dtype=float))
    activity = jnp.asarray(np.asarray(activity, dtype=float))
    log_threshold, activity = jnp.broadcast_arrays(log_threshold, activity)
    shape = log_threshold.shape

    def one(lt, act):
        return _log_k(grid, lt, act)

    gradient = jax.vmap(jax.grad(one), in_axes=(0, 0))
    flat_threshold = log_threshold.reshape(-1)
    flat_activity = activity.reshape(-1)

    # **Both one-sided limits, averaged.**  ``bilinear`` is piecewise-linear, so
    # its derivative at a knot is genuinely two-valued -- and JAX resolves the
    # ``clip`` tie inside it by splitting the gradient in half, which returns
    # *half* the slope at any point landing exactly on a grid node.  Asking at
    # ``x +- eps`` and averaging takes the mean of the two adjacent cell slopes,
    # which is what ``numpy.gradient`` gives and the only value that is
    # continuous as a point crosses a node.  Away from a node the two agree
    # exactly and the average costs nothing but the second evaluation.
    step = _NODE_EPSILON * (1.0 + jnp.abs(flat_threshold))
    upper = gradient(flat_threshold + step, flat_activity)
    lower = gradient(flat_threshold - step, flat_activity)
    return np.asarray(0.5 * (upper + lower), dtype=float).reshape(shape)


def finite_difference_elasticity(
    grid: DetectionGrid,
    log_threshold: np.ndarray | float,
    activity: np.ndarray | float,
    *,
    step: float = 0.25,
) -> np.ndarray:
    """The same slope by central difference over ``step`` in ``log T``.

    The guard on :func:`elasticity`.  A step of 0.25 spans about six grid cells,
    so the two agree only if the table is smooth at the scale the conversion
    cares about; if they do not, the grid is too coarse and the conversion is
    reading interpolation artifacts rather than the area law.
    """
    log_threshold = np.asarray(log_threshold, dtype=float)
    activity = np.asarray(activity, dtype=float)
    up = np.asarray(_log_k(grid, jnp.asarray(log_threshold + step), jnp.asarray(activity)))
    down = np.asarray(_log_k(grid, jnp.asarray(log_threshold - step), jnp.asarray(activity)))
    return (up - down) / (2.0 * step)


def slope_msh(
    grid: DetectionGrid,
    log_threshold: np.ndarray | float,
    activity: np.ndarray | float,
) -> np.ndarray:
    """``d log k / d T`` at each point: the slope **per MSH**, not per log MSH.

    The Jacobian for a drift scale declared in MSH per sqrt(year) --
    ``drift_model="linear_step"`` -- as :func:`elasticity` is the one for a scale
    declared in log acuity.  ADR-014 rule 2 is why this is code and not a comment:
    the two spaces need a conversion that is computed where the observer sits, and
    a factor that exists only in prose does not count.

    It is :func:`elasticity` divided by ``T``, by the chain rule, so it is the
    derivative of the **same** ``bilinear`` call the likelihood makes and cannot
    drift away from the model.

    **Why the linear-step arm wants this one.**  Over the deployed table
    ``|d log k / d log T|`` spans a factor of forty, which is what makes a pooled
    conversion of a count-space measurement inadmissible under ADR-014 rule 3.
    ``|d log k / d T|`` is much flatter -- a factor of about 2.2 across R1's
    fitted observers -- because ``k(T)`` flattens at both ends and the division by
    ``T`` undoes most of the variation.  Flatter, not flat: rule 3 still asks for
    the spread to be reported.

    Returns
    -------
    numpy.ndarray
        The signed slope in ``1/MSH``, same shape as the broadcast inputs.
    """
    log_threshold = np.asarray(log_threshold, dtype=float)
    activity = np.asarray(activity, dtype=float)
    log_threshold, activity = np.broadcast_arrays(log_threshold, activity)
    return elasticity(grid, log_threshold, activity) / np.exp(log_threshold)


def elasticity_field(grid: DetectionGrid) -> np.ndarray:
    """``d log k / d log T`` at every node of the table, for the figure and the CSV.

    The two end rows are read **half a cell inward**.  Outside its range the
    table is clamped flat, so at the first and last nodes the outward one-sided
    slope is genuinely zero and :func:`elasticity` correctly averages to half --
    an honest statement about the model and a misleading one about the area law,
    which is what this field is a picture of.  The model's own acuity clip --
    ``[THRESHOLD_LO_MSH, THRESHOLD_HI_MSH]``, 1-200 MSH by default since
    2026-12-13 and a run parameter -- sits strictly inside the deployed grid
    (0.5-600 MSH), so no observer is ever evaluated there.
    """
    inward = grid.log_threshold.astype(float).copy()
    if len(inward) > 1:
        inward[0] += 0.5 * (grid.log_threshold[1] - grid.log_threshold[0])
        inward[-1] -= 0.5 * (grid.log_threshold[-1] - grid.log_threshold[-2])
    log_threshold = np.repeat(inward[:, None], len(grid.activity), axis=1)
    activity = np.repeat(grid.activity[None, :], len(inward), axis=0)
    return elasticity(grid, log_threshold, activity)


@dataclass(frozen=True)
class ElasticityCheck:
    """How far the autodiff slope and the finite difference disagree.

    **The bar is on the pooled mean, and the pointwise spread is reported beside
    it.**  The conversion uses a weighted average of ``|s|`` over a population,
    never one point, so the question that matters is whether the discretization
    moves *that*.  Pointwise the two must differ -- the interpolant's derivative
    is piecewise-constant and a six-cell central difference is not -- and the
    difference is largest in the tails, below ~15 MSH where the survival curve
    turns over and above ~250 MSH where the table is extrapolated.  Both are
    outside where the record's observers sit.
    """

    pooled_relative: float
    max_abs_difference: float
    median_abs_difference: float
    max_relative: float
    n_points: int

    @property
    def agrees(self) -> bool:
        """The pooled conversion moves by less than 2%."""
        return self.pooled_relative <= 0.02


def check_discretization(
    grid: DetectionGrid,
    log_threshold: np.ndarray,
    activity: np.ndarray,
    *,
    step: float = 0.25,
) -> ElasticityCheck:
    """Compare the two slopes where the observers actually are.

    Evaluated on the real population rather than on the whole grid: the table's
    far tail is extrapolated and nobody reads it, so a disagreement out there is
    not a reason to distrust a conversion made at 30-100 MSH.
    """
    exact = elasticity(grid, log_threshold, activity)
    rough = finite_difference_elasticity(grid, log_threshold, activity, step=step)
    difference = np.abs(exact - rough)
    scale = np.maximum(np.abs(exact), 1e-9)
    pooled_exact = float(np.abs(exact).mean())
    pooled_rough = float(np.abs(rough).mean())
    return ElasticityCheck(
        pooled_relative=abs(pooled_exact - pooled_rough) / max(pooled_exact, 1e-12),
        max_abs_difference=float(difference.max()),
        median_abs_difference=float(np.median(difference)),
        max_relative=float((difference / scale).max()),
        n_points=int(np.size(exact)),
    )


def observer_elasticity(
    grid: DetectionGrid,
    station: np.ndarray,
    log_threshold: np.ndarray,
    activity: np.ndarray,
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One ``|s_o|`` per observer, weighted by how much each slot was observed.

    An observer's drift is one walk through *their* part of the table, so the
    conversion for that observer is the average slope along the stretch they
    occupy -- weighted by observing days, because a slot with four days says
    almost nothing about where they sat.

    Returns
    -------
    (stations, s_abs)
        The unique stations, sorted, and the weighted mean ``|d log k / d log T|``
        for each.
    """
    station = np.asarray(station)
    weight = np.asarray(weight, dtype=float)
    slot = np.abs(elasticity(grid, log_threshold, activity))

    stations, index = np.unique(station, return_inverse=True)
    numerator = np.zeros(len(stations))
    denominator = np.zeros(len(stations))
    np.add.at(numerator, index, slot * weight)
    np.add.at(denominator, index, weight)
    return stations, numerator / np.maximum(denominator, 1e-12)


def observer_slope_msh(
    grid: DetectionGrid,
    station: np.ndarray,
    log_threshold: np.ndarray,
    activity: np.ndarray,
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One ``|d log k / d T|`` per observer, weighted by observing days.

    :func:`observer_elasticity` for the linear-step arm, and weighted the same
    way for the same reason: an observer's drift is one walk through *their*
    stretch of the table, and a slot with four days in it says almost nothing
    about where they sat.

    Returns
    -------
    (stations, slope_abs)
        The unique stations, sorted, and the weighted mean ``|d log k / d T|``
        for each, in ``1/MSH``.
    """
    station = np.asarray(station)
    weight = np.asarray(weight, dtype=float)
    slot = np.abs(slope_msh(grid, log_threshold, activity))

    stations, index = np.unique(station, return_inverse=True)
    numerator = np.zeros(len(stations))
    denominator = np.zeros(len(stations))
    np.add.at(numerator, index, slot * weight)
    np.add.at(denominator, index, weight)
    return stations, numerator / np.maximum(denominator, 1e-12)
