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

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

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


#: The methods :func:`fit_mode` knows how to drive.  ``L-BFGS-B`` is the
#: incumbent and the default; the three trust-region entries are plan step-3-22.
#: ``trust-constr`` is the only one of the three that takes bounds, which is why
#: it is the candidate rather than the faster ``trust-krylov``: ten entries of
#: the real network's vector rest on the ``log(500 MSH)`` acuity ceiling.
FIT_METHODS = ("L-BFGS-B", "trust-constr", "trust-krylov", "trust-ncg")

#: Methods that take ``hessp`` and need one.
TRUST_METHODS = ("trust-constr", "trust-krylov", "trust-ncg")


def fit_mode(
    objective: Callable,
    theta0: np.ndarray,
    *,
    maxiter: int = 600,
    tol: float = 1e-7,
    ftol: float | None = None,
    gtol: float | None = None,
    bounds=None,
    checkpoint: str | Path | None = None,
    checkpoint_every: int = 50,
    method: str = "L-BFGS-B",
    free: np.ndarray | None = None,
    maxcor: int | None = None,
    precondition: bool = False,
    n_hutchinson: int = 32,
    seed: int = 0,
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

    **``checkpoint`` is crash insurance, not a result.**  A full-network pass is
    half an hour, and losing it to a dropped session or an OOM elsewhere on the box
    costs more than the measurement it feeds.  Given a path, the current vector is
    written there every ``checkpoint_every`` iterations, atomically (a temporary
    file then a rename), so a torn write cannot leave a half-vector behind.  It is
    deliberately *not* read back here: resuming L-BFGS-B from a vector without its
    inverse-Hessian approximation is a different optimization, so the caller
    decides whether a saved vector is a warm start or a finished stage.

    **``method`` selects the search direction, and that is the point** (plan
    step-3-22).  L-BFGS-B builds its direction from a line search, which cannot
    move along a direction of negative curvature -- and the real network's drift
    block carries 105 non-positive directions with ``eigen_min = -829,851``.  A
    trust-region method terminates at second-order points because it follows
    those directions to the trust-region boundary instead of stalling on them.
    The three trust methods take ``hessp``, supplied here as
    ``jax.jvp(jax.grad(...))`` -- the same expression :func:`hessian_by_chunks`
    is built on, measured at **64.0 ms, 2.02x a gradient**, on the real network.

    **``free`` is the mask of entries worth searching**, from
    ``network.free_parameter_indices``.  On the real network 1,016 of 7,510
    parameters are pinned inside ``_unpack`` and carry *exactly* zero gradient;
    optimizing over them pollutes L-BFGS-B's history pairs and gives the Hessian
    a 1,016-dimensional null space that CG's trust radius would otherwise have to
    share.  The vector returned is always full width -- the pinned entries keep
    the values ``theta0`` gave them -- so nothing downstream sees a reshape.

    **``maxcor`` is scipy's L-BFGS-B memory**, 10 pairs by default for ~6,494
    free dimensions.  Exposed because it is the cheapest possible test of whether
    the incumbent's trouble is the search direction at all.

    **The default path is bit-identical to the one before any of this existed**,
    and a test pins that: with ``method="L-BFGS-B"``, ``free=None`` and
    ``maxcor=None`` the options dict and the ``minimize`` call are unchanged, so
    every committed fit still reproduces.

    **``precondition`` rescales the variables**, which is the only way to
    precondition these methods: scipy exposes no preconditioner through any of
    them.  ``theta = D u`` with ``D = |diag(H)|^(-1/2)``, the Hessian diagonal
    estimated by Hutchinson (``E[v * Hv]`` over Rademacher ``v``) in
    ``n_hutchinson`` products -- about 2 s at the measured 64 ms each.  The box
    rescales with it, and **everything returned is in the original coordinates**,
    or the gate would be reading a different quantity from every other arm.

    Parameters
    ----------
    seed
        Only the Hutchinson probes use it; the fit itself is deterministic.
    """
    if method not in FIT_METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {FIT_METHODS}")
    import time

    full0 = np.asarray(theta0, dtype=float)
    # **The reduction, and the only place the vector is ever narrow.**  Everything
    # that leaves this function is full width: ``expand`` puts the searched
    # entries back and the pinned ones keep the values ``theta0`` gave them, which
    # is what lets the layout, the bounds and the checkpoints keep their meaning.
    if free is None:
        searched = objective
        start = full0
        search_bounds = bounds
    else:
        index = jnp.asarray(np.asarray(free, dtype=int))
        base = jnp.asarray(full0)

        def expand(reduced):
            return base.at[index].set(reduced)

        def searched(reduced):
            return objective(expand(reduced))

        start = full0[np.asarray(free, dtype=int)]
        search_bounds = None if bounds is None else [bounds[i] for i in np.asarray(free, dtype=int)]

    # **The preconditioner, as a change of variables.**  Applied after the free
    # mask so it never sees a pinned direction, whose curvature is exactly zero
    # and whose scale would therefore be infinite.
    scale = None
    if precondition:
        if method not in TRUST_METHODS:
            raise ValueError("precondition needs a trust method; L-BFGS-B rescales its own steps")
        gradient_for_diag = jax.grad(searched)
        probe = jax.jit(lambda x, v: jax.jvp(gradient_for_diag, (x,), (v,))[1])
        rng = np.random.default_rng(seed)
        point = jnp.asarray(start)
        total = np.zeros(len(start))
        for _ in range(int(n_hutchinson)):
            v = rng.integers(0, 2, size=len(start)).astype(float) * 2.0 - 1.0
            total += v * np.asarray(probe(point, jnp.asarray(v)), dtype=float)
        diagonal = np.abs(total / float(n_hutchinson))
        # A floor, not a clip to one: a direction the data barely curves is
        # exactly the one preconditioning is for, and dividing by its own tiny
        # curvature is how a preconditioner turns into a step-size bug.  The
        # median is the scale the rest of the vector lives on.
        floor = max(np.median(diagonal), 1e-12) * 1e-6
        scale = 1.0 / np.sqrt(np.maximum(diagonal, floor))
        unscaled = searched
        searched = lambda u: unscaled(jnp.asarray(scale) * u)  # noqa: E731
        start = start / scale
        if search_bounds is not None:
            search_bounds = [
                (low / sc, high / sc) for (low, high), sc in zip(search_bounds, scale, strict=True)
            ]

    value_and_grad = jax.jit(jax.value_and_grad(searched))

    def fun(vector):
        value, gradient = value_and_grad(jnp.asarray(vector))
        return -float(value), -np.asarray(gradient, dtype=float)

    hessp = None
    if method in TRUST_METHODS:
        # The same expression ``hessian_by_chunks`` is built on, one tangent at a
        # time.  Negated because scipy minimizes ``-objective`` and the curvature
        # has to be the curvature of the function it is actually stepping on.
        gradient_of = jax.grad(searched)
        _hvp = jax.jit(lambda x, v: jax.jvp(gradient_of, (x,), (v,))[1])

        def hessp(vector, tangent):  # noqa: F811 - scipy's hessp contract
            product = _hvp(jnp.asarray(vector), jnp.asarray(tangent))
            return -np.asarray(product, dtype=float)

    callback = None
    n_written = 0
    if checkpoint is not None:
        destination = Path(checkpoint)
        destination.parent.mkdir(parents=True, exist_ok=True)
        seen = {"count": 0}

        def callback(intermediate_result, _state=None):  # noqa: F811 - scipy's callback contract
            # ``trust-constr`` calls back as ``(xk, state)`` where every other
            # method passes one argument, so the second is optional rather than
            # two callbacks that could drift apart.
            seen["count"] += 1
            if seen["count"] % max(1, int(checkpoint_every)):
                return
            vector = getattr(intermediate_result, "x", intermediate_result)
            full = np.asarray(vector, dtype=float)
            # Undo both transforms in the order they were applied, or a resumed
            # run would warm-start from preconditioned coordinates and the file
            # would look like a perfectly ordinary theta while being nothing of
            # the kind.
            if scale is not None:
                full = full * scale
            if free is not None:
                full = np.asarray(expand(jnp.asarray(full)), dtype=float)
            _atomic_save(destination, full)

    started = time.time()
    if method == "L-BFGS-B":
        options = {
            "maxiter": maxiter,
            "ftol": tol if ftol is None else float(ftol),
            "gtol": tol if gtol is None else float(gtol),
        }
        # Only when asked, so the default options dict is byte-for-byte the one
        # every committed fit was produced with.
        if maxcor is not None:
            options["maxcor"] = int(maxcor)
    elif method == "trust-constr":
        # ``ftol`` has no meaning here; ``xtol`` is the step-size rule and is left
        # at scipy's default so ``gtol`` is the only stopping rule that binds,
        # for the reason the ``ftol`` note above gives.
        options = {"maxiter": maxiter, "gtol": tol if gtol is None else float(gtol)}
    else:
        options = {"maxiter": maxiter, "gtol": tol if gtol is None else float(gtol)}

    result = minimize(
        fun,
        start,
        jac=True,
        hessp=hessp,
        method=method,
        # ``trust-krylov`` and ``trust-ncg`` take no bounds at all; passing them
        # would raise rather than be ignored, so the arm that uses them is
        # diagnostic and reports any entry that leaves the box.
        bounds=search_bounds if method in ("L-BFGS-B", "trust-constr") else None,
        options=options,
        callback=callback,
    )
    theta = np.asarray(result.x, dtype=float)
    if scale is not None:
        theta = theta * scale
    if free is not None:
        theta = np.asarray(expand(jnp.asarray(theta)), dtype=float)
    if checkpoint is not None:
        _atomic_save(Path(checkpoint), theta)
        n_written = seen["count"] // max(1, int(checkpoint_every))
    return ModeFit(
        theta=theta,
        objective=-float(result.fun),
        # ``trust-constr`` reports ``niter``; the rest report ``nit``.
        n_iterations=int(getattr(result, "nit", getattr(result, "niter", 0))),
        success=bool(result.success),
        message=str(result.message),
        seconds=time.time() - started,
        meta={
            "n_parameters": int(len(theta0)),
            "n_searched": int(len(start)),
            "method": method,
            "preconditioned": scale is not None,
            "bounded": search_bounds is not None,
            "checkpoints_written": n_written,
            **options,
        },
    )


def _atomic_save(destination: Path, array: np.ndarray) -> None:
    """Write ``array`` to ``destination`` so a crash cannot leave it half-written.

    ``np.save`` straight onto the destination can be interrupted between the header
    and the body, and the next run would then load a truncated file and believe it.
    Writing a sibling temporary and renaming makes the swap atomic on POSIX.
    """
    temporary = destination.with_name(destination.name + ".tmp")
    # An explicit handle, because ``np.save`` on a path without a ``.npy``
    # suffix silently appends one and the rename would then miss the file.
    with open(temporary, "wb") as handle:
        np.save(handle, array, allow_pickle=False)
    temporary.replace(destination)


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


#: Row-blocks completed between one checkpoint flush and the next.  At the real
#: network's ~1.7 s per block this is about 85 s of work at risk, against one
#: ``flush`` plus a small JSON write every minute and a half.
CHECKPOINT_EVERY_CHUNKS = 50


def hessian_by_chunks(
    fun: Callable,
    x: np.ndarray,
    *,
    chunk: int = HESSIAN_CHUNK,
    progress: bool = False,
    checkpoint: str | Path | None = None,
    checkpoint_every: int = CHECKPOINT_EVERY_CHUNKS,
) -> np.ndarray:
    """The Hessian of ``fun`` at ``x``, a batch of Hessian-vector products at a time.

    Exact -- not an approximation, only a different evaluation order, and a test
    pins it against ``jax.hessian`` at ``0.00e+00`` for every batch size.  What
    changes is the memory: the footprint is bounded by ``chunk`` rather than by the
    parameter count, which is the difference between minutes and not finishing.

    Measured on a benchmark world with 699 reduced parameters and 4.7M pair rows:
    one single-tangent product costs 0.60 s.

    **``checkpoint`` makes a long Hessian resumable**, which matters at the drift
    block's ~6,500 dimensions where one matrix is twenty minutes.  Rows are written
    straight into a ``numpy.memmap`` at ``checkpoint``, and a sibling ``.json``
    records how many are finished.  ``rows_done`` is advanced **only after**
    ``flush()`` returns, so a crash mid-block leaves a torn block that is simply
    recomputed -- never a torn block believed to be finished.

    Resuming is bit-identical rather than merely close, and that is a property of
    the batching, not an accident: the resume starts on a ``chunk`` boundary and
    uses the same ``chunk``, so every tangent batch has exactly the shape it had
    on the first pass and XLA fuses it the same way.  The ``.json`` therefore
    records ``chunk`` and a digest of ``x``, and refuses a checkpoint written with
    either one different rather than silently mixing two matrices.
    """
    x = jnp.asarray(x)
    n = int(x.shape[0])
    gradient = jax.grad(fun)
    chunk = max(1, min(int(chunk), n))

    @jax.jit
    def batch(tangents):
        return jax.vmap(lambda v: jax.jvp(gradient, (x,), (v,))[1])(tangents)

    identity = jnp.eye(n)
    if checkpoint is None:
        columns = []
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            columns.append(np.asarray(batch(identity[start:stop]), dtype=float))
            if progress:
                print(f"    hessian {stop}/{n}", flush=True)
        return np.concatenate(columns, axis=0)

    store = _HessianStore(Path(checkpoint), n=n, chunk=chunk, x=np.asarray(x, dtype=float))
    done = store.rows_done
    if progress and done:
        print(f"    hessian resuming at {done}/{n}", flush=True)
    blocks_since_flush = 0
    for start in range(done, n, chunk):
        stop = min(start + chunk, n)
        store.matrix[start:stop] = np.asarray(batch(identity[start:stop]), dtype=float)
        blocks_since_flush += 1
        if blocks_since_flush >= max(1, int(checkpoint_every)):
            store.commit(stop)
            blocks_since_flush = 0
        if progress:
            print(f"    hessian {stop}/{n}", flush=True)
    store.commit(n)
    return np.array(store.matrix, dtype=float)


class _HessianStore:
    """A memmapped ``(n, n)`` Hessian plus how many of its rows are trustworthy."""

    def __init__(self, path: Path, *, n: int, chunk: int, x: np.ndarray) -> None:
        self.path = path
        self.state_path = path.with_name(path.name + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.digest = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
        self.rows_done = 0
        mode = "w+"
        if self.state_path.is_file() and path.is_file():
            state = json.loads(self.state_path.read_text())
            matches = (
                int(state.get("n", -1)) == n
                and int(state.get("chunk", -1)) == chunk
                and state.get("digest") == self.digest
            )
            if matches:
                self.rows_done = min(int(state.get("rows_done", 0)), n)
                mode = "r+"
        self.n = n
        self.chunk = chunk
        self.matrix = np.memmap(path, dtype=np.float64, mode=mode, shape=(n, n))

    def commit(self, rows_done: int) -> None:
        self.matrix.flush()
        self.rows_done = int(rows_done)
        payload = {
            "n": self.n,
            "chunk": self.chunk,
            "digest": self.digest,
            "rows_done": self.rows_done,
        }
        temporary = self.state_path.with_name(self.state_path.name + ".tmp")
        temporary.write_text(json.dumps(payload) + "\n")
        temporary.replace(self.state_path)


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


def clustered_score_variance(
    block_score: Callable[[np.ndarray], np.ndarray],
    *,
    n_indices: int,
    n_blocks: int | None,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """``J``, the variability of the composite score, by a block bootstrap.

    This is the *meat* of the sandwich before the penalty's own curvature is
    added to it, and it is the quantity a Wilks expectation silently assumes
    equals the sensitivity ``H``.  For a composite likelihood it does not: every
    observer-day is scored once per co-observing partner, so the terms are
    dependent and ``J`` is inflated relative to ``H`` by roughly how often each
    datum is reused.

    ``block_score(multiplicity) -> gradient`` is the one expensive call, and the
    caller supplies it already jitted with ``multiplicity`` as a traced argument,
    so the ``n_bootstrap`` resamples compile once between them.  Nonparametric
    multinomial resampling of whole blocks, no refitting: the score is evaluated
    at the same ``theta`` every time, which is what makes this affordable.

    **The returned matrix has rank at most ``n_bootstrap``.** That is fine for a
    trace against an inverse, which is what :func:`godambe_effective_dimension`
    needs, and is not fine for anything that inverts ``J`` itself.  The raw
    scores come back alongside so a caller can check stability against its own
    resample count rather than trusting a single draw.

    Returns
    -------
    (variability, scores)
        ``variability`` is ``(n_indices, n_indices)``; ``scores`` is
        ``(n_bootstrap, n_indices)``.
    """
    if n_blocks is None:
        raise ValueError("n_blocks is required: the bootstrap resamples blocks")
    rng = np.random.default_rng(seed)
    scores = np.empty((n_bootstrap, n_indices))
    for b in range(n_bootstrap):
        draw = rng.integers(0, n_blocks, n_blocks)
        multiplicity = np.bincount(draw, minlength=n_blocks).astype(float)
        scores[b] = np.asarray(block_score(multiplicity), dtype=float)
    return np.atleast_2d(np.cov(scores, rowvar=False)), scores


def godambe_effective_dimension(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    variability: np.ndarray,
) -> dict:
    r"""The expected composite likelihood-ratio gain, ``tr(J (H+P)^-1)``.

    :func:`prior_whitened_spectrum` answers "how many directions does the data
    constrain" with ``d_eff = tr(H_data (H+P)^-1) = sum (1 - 1/mu)``.  Read as the
    **expected gain** of a likelihood-ratio test it carries an assumption that is
    false here: ``E[2 log Lambda] = d_eff`` is Wilks, and Wilks needs a genuine
    likelihood.  For a composite one the mean is ``tr(J (H+P)^-1)`` with ``J`` the
    score's variability -- the Godambe sandwich's meat -- and the two agree only
    when ``J = H_data``.

    In the whitened basis this is

    .. math::  d_\mathrm{eff}^{G} = \sum_k \frac{v_k^T J v_k}{\mu_k}

    which needs no matrix inverse: ``v_k^T J v_k`` is one quadratic form per
    direction.  **Directions with ``mu <= 0`` are dropped**, exactly as ``d_eff``
    drops them -- the fit is not at a mode, those directions have no inverse, and
    silently keeping them would turn a negative curvature into a negative
    contribution to a quantity that is a dimension.  ``n_dropped`` says how many,
    so the correction inherits the non-convexity rather than hiding it.

    Sanity, and the reason the unit tests can be decisive: if the objective were
    ``m`` independent copies of a true likelihood then ``H_c = m H`` and
    ``J_c = m^2 J``, so the ratio to ``d_eff`` is exactly ``m``.  With one copy it
    is 1.

    Parameters
    ----------
    eigenvalues, eigenvectors
        From ``numpy.linalg.eigh`` of the **prior-whitened** penalized curvature,
        the same matrix :func:`prior_whitened_spectrum` decomposes.
    variability
        ``J`` in the same (whitened) basis and the same index order.
    """
    mu = np.asarray(eigenvalues, dtype=float)
    vectors = np.asarray(eigenvectors, dtype=float)
    j = np.asarray(variability, dtype=float)
    if vectors.shape[0] != j.shape[0]:
        raise ValueError(
            f"variability is {j.shape[0]}x{j.shape[1]} but the basis has "
            f"{vectors.shape[0]} rows; they must be the same block in the same order"
        )
    quadratic = np.einsum("ik,ij,jk->k", vectors, j, vectors)

    # **The support is ``mu > 1``, and the cut is the load-bearing choice here.**
    #
    # ``mu = 1 + (data curvature in prior units)``, so ``mu > 1`` is exactly "the
    # data curves this direction the right way".  ``d_eff`` already assigns zero
    # outside it: ``1 - 1/mu`` goes negative for ``0 < mu < 1`` and is clipped to
    # 0, so a direction the prior holds -- or one where the fit is not at a mode
    # and the data's own curvature is *negative* -- counts for nothing.
    #
    # Taking ``mu > 0`` instead is unbounded and was measured to be: before this
    # support fix, on S7 the two seeds returned 107x and **278,891x** (the
    # published pair, after it, is 75x and 201,510x), because seed 20268123 carries 807
    # non-positive directions and the ones that land just above zero divide a
    # positive ``v' J v`` by a near-zero ``mu``.  Non-negativity is not the
    # problem; unboundedness is.  Restricting both sums to the same support is
    # also what makes their ratio mean anything, since that ratio is the number
    # the correction is for.
    #
    # ``excluded_variability`` reports what the cut leaves out, so the choice is
    # auditable rather than silent.
    usable = mu > 1.0
    positive = mu > 0.0
    per_direction = np.where(usable, quadratic / np.where(usable, mu, 1.0), 0.0)
    share = np.clip(
        np.where(usable, 1.0 - 1.0 / np.where(usable, mu, 1.0), 0.0),
        0.0,
        1.0,
    )
    d_eff = float(share.sum())
    excluded = float(np.sum(np.where(positive & ~usable, quadratic, 0.0)))
    total_variability = float(quadratic.sum())
    godambe = float(per_direction.sum())
    return {
        "d_eff_godambe": godambe,
        "d_eff": d_eff,
        "ratio": godambe / d_eff if d_eff > 0 else float("nan"),
        "n_dropped": int(np.count_nonzero(~usable)),
        "n_nonpositive": int(np.count_nonzero(~positive)),
        "n_prior_held": int(np.count_nonzero(positive & ~usable)),
        "n_directions": int(mu.size),
        "excluded_variability": excluded,
        "excluded_share": excluded / total_variability if total_variability > 0 else float("nan"),
        "per_direction": per_direction,
        "mu": mu,
        "quadratic": quadratic,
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
    # **The ridge is scaled by the trace, so it inherits the trace's sign.**  On a
    # point where the trace is negative -- which happens; see ``trace_curvature``
    # in the metadata below -- this *subtracts* from the diagonal rather than
    # adding to it, pushing every eigenvalue further the wrong way.  At
    # ``ridge = 1e-8`` the effect is 1e-8 relative and below any reported
    # precision, so it is left alone rather than silently moving every published
    # covariance; ``abs(np.trace(curvature))`` is the fix if that ever changes.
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

    score_variance, _scores = clustered_score_variance(
        block_score,
        n_indices=len(indices),
        n_blocks=n_blocks,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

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

    # The curvature's trace is the sum of its eigenvalues, so a non-positive one
    # says the negative directions outweigh every positive one: the point is not
    # a mode in aggregate, whatever ``grad_max`` reads.  Recorded as a number
    # rather than left to be inferred from a ratio that cannot express it.
    trace_curvature = float(np.trace(curvature))
    trace_prior = float(np.trace(prior_curvature))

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
            # **The share is undefined unless the denominator is positive.**  An
            # earlier form divided by ``max(trace, 1e-300)``, which is not a guard
            # on this quantity: at a mode the penalized curvature has a positive
            # trace, so the clamp only ever binds when something is wrong, and
            # then it manufactures ``trace(H_prior) / 1e-300`` -- about 2.6e+303,
            # which two ADR-016 arms duly wrote into their metadata.  A sentinel
            # and a share are both floats, so nothing downstream could tell them
            # apart.  NaN says "not measured here"; the two traces beside it say
            # what happened instead.
            "trace_curvature": trace_curvature,
            "trace_prior_curvature": trace_prior,
            "prior_information_share": (
                trace_prior / trace_curvature if trace_curvature > 0.0 else float("nan")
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


@dataclass
class Spectrum:
    """How much the data adds to the prior on a parameter block, direction by direction.

    The question this answers is "how many degrees of freedom does the record
    actually constrain here", and it is deliberately **not** the question
    :class:`Correction` answers.  ``Correction`` asks how wide an interval should
    be; this asks how many parameters there is evidence for -- which is what a
    reparameterization decision needs and what no threshold-based count can give,
    because every such count is set by its threshold.
    """

    indices: np.ndarray
    eigenvalues: np.ndarray
    information_share: np.ndarray
    shrinkage: np.ndarray
    prior_diagonal: np.ndarray
    gradient_max: float
    n_nonpositive: int
    n_prior_dominated: int
    d_eff: float
    d_eff_raw: float
    meta: dict = field(default_factory=dict)


def prior_whitened_spectrum(
    objective: Callable,
    theta: np.ndarray,
    *,
    indices: np.ndarray,
    prior_diagonal: np.ndarray,
    block: np.ndarray | None = None,
    chunk: int = HESSIAN_CHUNK,
    progress: bool = False,
    checkpoint: str | Path | None = None,
    probe_negative: int = 0,
) -> Spectrum:
    r"""Effective degrees of freedom of a parameter block, in units of its own prior.

    .. math::

        d_\mathrm{eff} = \operatorname{tr}\!\big(H_\mathrm{data}
            (H_\mathrm{data} + H_\mathrm{prior})^{-1}\big)
          = \sum_i \max\!\big(0,\, 1 - 1/\mu_i\big)

    where :math:`\mu_i` are the eigenvalues of the **prior-whitened** curvature of
    the penalized objective.  Every direction casts a continuous vote in
    ``[0, 1)``: fully prior-held is 0, fully data-held is 1, **and there is no
    threshold anywhere**.  That matters because the two counts already in this
    module both hide one -- ``WEAK_MODE_RATIO`` is a floating-point floor set by
    the largest eigenvalue, and ``eigenvalues > along`` scores a direction with
    :math:`\mu = 1 + 10^{-12}` as fully constrained.  Asking "how many parameters
    does the record support" with either would be answering with the threshold.

    **The prior is supplied, not differentiated, and that is a redefinition worth
    naming.**  The caller passes ``prior_diagonal``, the exact diagonal of the
    prior curvature over ``indices``.  For a non-centred random walk this is
    available in closed form -- the innovations are standardized, so the prior
    curvature on them is the identity -- which both removes a second Hessian and,
    more importantly, removes a convention: whitening by the prior makes
    :math:`d_\mathrm{eff}` **invariant under every reparameterization of the block
    that preserves the prior**, which is exactly the class of changes such a
    measurement exists to choose among.

    What it does *not* do is treat a data-dependent penalty as prior information.
    Anything that reads the observations -- a smoothness penalty profiled from the
    counts, for instance -- stays inside ``objective`` and is therefore counted on
    the data side, where it belongs.  The consequence has to be reported rather
    than assumed away: some of :math:`d_\mathrm{eff}` is then that penalty's doing
    rather than the observations', which an ablation prices.

    Parameters
    ----------
    objective
        The **full penalized** objective, the same one whose mode ``theta`` is.
    theta
        The full parameter vector.  Entries outside ``indices`` are held fixed.
    indices
        Which entries the curvature is taken over.
    prior_diagonal
        The prior curvature's diagonal over ``indices``, strictly positive.  A
        non-positive entry means an unregularized parameter, for which "informed
        beyond the prior" has no meaning, so it raises rather than being folded in.
    block
        An optional subset of ``indices`` to report the spectrum *of*, with the
        rest marginalized by a Schur complement.  ``None`` uses all of ``indices``
        and reports the **conditional** number, which holds the others at
        ``theta`` and therefore overstates what the data says whenever the two
        sets are confounded.

    Returns
    -------
    Spectrum
        With ``shrinkage`` summing to ``d_eff`` exactly, so the total decomposes
        per parameter -- and hence per observer, or per decade -- which is what
        turns one integer into a resolution profile.
    """
    indices = np.asarray(indices, dtype=np.int64)
    prior_diagonal = np.asarray(prior_diagonal, dtype=float)
    if prior_diagonal.shape != indices.shape:
        raise ValueError(
            f"prior_diagonal has {prior_diagonal.shape} entries for {indices.shape} indices"
        )
    bad = np.flatnonzero(~(prior_diagonal > 0.0))
    if len(bad):
        raise ValueError(
            "prior_diagonal must be strictly positive; "
            f"{len(bad)} entries are not, at positions {bad[:10].tolist()}"
            " (an unregularized parameter cannot be whitened by its prior)"
        )

    full = jnp.asarray(theta)

    def reduced_objective(sub):
        return objective(full.at[indices].set(sub))

    sub_theta = jnp.asarray(np.asarray(theta, dtype=float)[indices])
    gradient_max = float(np.abs(np.asarray(jax.grad(reduced_objective)(sub_theta))).max())

    hessian = hessian_by_chunks(
        reduced_objective, sub_theta, chunk=chunk, progress=progress, checkpoint=checkpoint
    )
    # No ridge.  ``godambe_correction`` adds ``1e-8 * trace/n`` to keep ``pinv``
    # well behaved, which is harmless for an interval and not harmless here: it
    # shifts every eigenvalue by about 1e-4 of the mean curvature, and ``d_eff``
    # is a sum of thousands of terms each sensitive at exactly that scale.
    curvature = -0.5 * (hessian + hessian.T)

    whiten = 1.0 / np.sqrt(prior_diagonal)
    whitened = curvature * whiten[:, None] * whiten[None, :]

    reported = np.arange(len(indices)) if block is None else np.asarray(block, dtype=np.int64)
    marginalized = False
    min_eig_complement = float("nan")
    if block is not None and len(reported) < len(indices):
        other = np.setdiff1d(np.arange(len(indices)), reported, assume_unique=False)
        inner = whitened[np.ix_(other, other)]
        min_eig_complement = float(np.linalg.eigvalsh(inner)[0])
        if min_eig_complement > 0.0:
            coupling = whitened[np.ix_(reported, other)]
            whitened = whitened[np.ix_(reported, reported)] - coupling @ np.linalg.solve(
                inner, coupling.T
            )
            whitened = 0.5 * (whitened + whitened.T)
            marginalized = True
        else:
            # **Fall back to the conditional rather than raising.**  A Schur
            # complement needs the complement block positive definite, and here it
            # is the level block, which is exactly the thing the weak-mode note
            # found to be riddled with non-positive curvature.  So this is the
            # expected outcome, not an exceptional one -- and raising threw away a
            # three-hour Hessian to report a fact that was already known.  The
            # caller gets the conditional number with ``marginalized=False`` and
            # ``min_eig_complement`` beside it, which says *why* the marginal one
            # is unavailable instead of merely that it is.
            whitened = whitened[np.ix_(reported, reported)]
            whitened = 0.5 * (whitened + whitened.T)

    mu, vectors = np.linalg.eigh(whitened)
    positive = mu > 0.0

    # **Is this block's theta a mode at all?**  ``n_nonpositive`` says the
    # curvature points the wrong way somewhere; only walking those directions
    # says whether the objective actually rises along them, and that is the
    # difference between a genuine ridge and a point that is simply not
    # stationary.  The same question ``godambe_correction`` asks of the level
    # block -- but that runs only under ``--correct``, and the drift arms are
    # fitted with ``--no-correct`` because the sandwich is the expensive half of
    # a fit.  Asking it here is what makes the question answerable on a run that
    # measures the spectrum and nothing else (gate G-TR-1, plan step-3-22).
    #
    # The eigenvectors are in **whitened** coordinates, so each is mapped back
    # by ``whiten`` before it is walked: ``q^T (D H D) q = (D q)^T H (D q)``.
    # For the drift block ``prior_diagonal`` is exactly ones and ``D`` is the
    # identity, but writing it generally is what keeps this honest if a future
    # prior is not unit-diagonal.
    probe: dict = {}
    if probe_negative > 0 and not marginalized:
        # **Only on the conditional block.**  Under ``marginalized`` the matrix
        # just decomposed is a Schur complement, which is not the curvature of
        # any function of these coordinates alone -- so walking its eigenvectors
        # against the conditional objective would be comparing two different
        # things and reporting the difference as a saddle.
        block_indices = np.asarray(indices)[reported]
        full = jnp.asarray(np.asarray(theta, dtype=float))
        pinned = jnp.asarray(block_indices)

        def walked(sub):
            return float(objective(full.at[pinned].set(jnp.asarray(sub))))

        probe = _probe_negative_directions(
            walked,
            np.asarray(theta, dtype=float)[block_indices],
            mu,
            whiten[reported][:, None] * vectors,
            probe_negative,
        )
    # ``raw`` is ``1 - 1/mu`` wherever that is defined, **including** the
    # directions the clamp will discard: a negative eigenvalue gives a term above
    # one and an eigenvalue in (0, 1) gives a negative one.  Keeping both is the
    # point -- ``d_eff_raw`` beside ``d_eff`` is how much the clamp had to do, and
    # a large gap means the vector is not a mode and the number should not be read.
    nonzero = mu != 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(nonzero, 1.0 - 1.0 / np.where(nonzero, mu, 1.0), np.nan)
    share = np.clip(np.where(positive, raw, 0.0), 0.0, 1.0)
    # ``(V**2) @ share`` and not the hat-matrix diagonal, so the per-parameter
    # column sums to ``d_eff`` exactly and each entry stays in [0, 1]: the rows of
    # ``V**2`` sum to one, so this is a convex mixture of per-direction shares.
    shrinkage = (vectors**2) @ share

    return Spectrum(
        indices=indices[reported],
        eigenvalues=mu,
        information_share=share,
        shrinkage=shrinkage,
        prior_diagonal=prior_diagonal[reported],
        gradient_max=gradient_max,
        n_nonpositive=int(np.count_nonzero(~positive)),
        n_prior_dominated=int(np.count_nonzero(mu < 1.0)),
        d_eff=float(share.sum()),
        d_eff_raw=float(np.nansum(raw)),
        meta={
            **probe,
            "n_block": int(len(reported)),
            "n_indices": int(len(indices)),
            "marginalized": marginalized,
            "min_eig_complement": min_eig_complement,
            "eigen_min": float(mu.min()) if len(mu) else float("nan"),
            "eigen_max": float(mu.max()) if len(mu) else float("nan"),
        },
    )


def spectrum_report(spectrum: Spectrum) -> object:
    """The whitened spectrum as a table, largest first, with the running ``d_eff``."""
    import pandas as pd

    order = np.argsort(spectrum.eigenvalues)[::-1]
    values = spectrum.eigenvalues[order]
    share = spectrum.information_share[order]
    return pd.DataFrame(
        {
            "rank": np.arange(len(values)),
            "eigenvalue": values,
            "likelihood_eigenvalue": values - 1.0,
            "information_share": share,
            "cumulative_d_eff": np.cumsum(share),
        }
    )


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
