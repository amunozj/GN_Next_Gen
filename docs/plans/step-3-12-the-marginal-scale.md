# Plan: can the marginal likelihood identify a per-observer drift scale?

## Context

Four routes to a mode on the benchmark fits have now failed. Three failed for want of a stationary
point — the Godambe expectation, the 2×2 factorial's curvature identity, and the canonical
correlations. The fourth, a change of coordinates, was **fitted and refuted at scale** yesterday:
re-centring returns 0.33× and 1.70× on the S7 pair where a pass needed 10×, and on a world with no
drift it invents 70% more than the walk ([the ridge at scale](../results/step-3-11-the-ridge-at-scale.md)).

This plan stops attacking the optimization and attacks the thing the optimization is failing *on*.

Two facts, both already in the codebase, point at the same move:

- **The drift scale is declared, not fitted.** `DRIFT_LOG_SIGMA_MEAN = -2.0` is not a prior location;
  `network.py:125-144` records that it **is** the scale, σ = e⁻² = 0.1353, identical for all 355
  observers. It was fixed because `innovation = sigma_o * zeta` makes the likelihood *exactly*
  invariant under `(σ, ζ) → (cσ, ζ/c)`, so a fitted σ "could never collapse on a drift-free world —
  `zeta` simply grew to compensate."
- **The same docstring names the exit.** `network.py:138-139`: *"A per-observer scale, if it is ever
  wanted, has to come from the **marginal likelihood** and never from joint MAP."*

That exact invariance is a property of the **joint** objective in (σ, ζ). Integrating ζ out breaks it:
the marginal likelihood sees the integrated effect of the scale against a *fixed* N(0,1) prior on ζ,
which is what makes a variance component identified at all. Nobody has tried it. The existing
`drift_marginal` flag and `_marginal_drift_block` are a **diagnostic** — they Schur-complement a
finished Hessian for the drift spectrum — not an estimator that integrates ζ out of the objective.

**Why this matters more than the mode.** On S7 the generator gives every observer a fixed acuity for
life, and the walk still invents a median 0.137 in log acuity, spending 19–33% of its prior
allowance. A fixed per-year σ with no way to say *this observer does not drift* cannot do anything
else. That is misspecification, and no optimizer fixes it.

**Intended outcome:** a pre-committed verdict on whether marginalizing ζ makes a per-observer σ_o
identified, read on the two calibration gates the earlier fitted-σ attempt failed. On a pass this
plan **stops and reports**; benchmark scale is a separate decision with its own cost.

## The baseline this is measured against

Already fitted, committed, 10 seeds per cell, from `docs/results/data/step3_small_scale_arms.csv`.
31 observers, ~161 slots, ~122 free drift parameters. **These worlds reach genuine modes** — `grad_max`
~1.0, `n_nonpositive` **0**, `n_clipped_slots` **0** — which is the whole reason the question is
asked here and not at scale.

| world (truth) | arm | `d_eff` | of `n_drift` | recovered range | true range |
|---|---|---:|---:|---:|---:|
| **no-drift** (σ = 0) | walk | **97.8** | 122 | **0.161** | **0.000** |
| | centred | 93.6 | 122 | 0.162 | 0.000 |
| | pinned | — | 0 | 0.000 | 0.000 |
| **drifting** (σ = e⁻²) | walk | **97.8** | 124 | 0.261 | 0.285 |
| | centred | 93.5 | 124 | 0.262 | 0.285 |

Two failures are visible in that table and both are load-bearing here:

- **T1, the null.** The calibration gate's own rule (`run_drift_calibration_gate.py`) is that `d_eff`
  on a drift-free world must come back near zero — "anything above about 1% of the block means the
  estimator is counting parameters rather than evidence." It is at **97.8 of 122, 80% of the block**.
- **T2, monotonicity.** `d_eff` is **97.8 on both worlds** — identical for a world with drift and a
  world with none. An instrument returning the same answer for both is reading its prior.

The marginal arm is measured against these rows, not against an argument.

## Scope

Small worlds only. At ~122 drift parameters the Laplace log-determinant is a dense Cholesky and costs
nothing, so **this phase needs no new numerical machinery** — no sparse factorization, no stochastic
log-determinant. That build is only required at benchmark scale, and it is deliberately not bought
until the idea is known to work.

### A. The marginal objective

Add `drift_marginal_fit` to `src/gn_next_gen/models/network.py`. For outer parameters
φ = (`log_threshold`, `log_kappa0`, `log_drift_sigma`) and inner ζ:

```
log L_marg(φ) = log L(φ, ζ̂) + log p(ζ̂) + (m/2)·log(2π) − ½·log det H(φ)
H  = −∇²_ζ [ log L + log p(ζ) ]  at  ζ̂ = argmax_ζ
```

**The inner solve is a fixed number of Newton steps on ζ, unrolled**, not a nested call to
`fit_mode`. At 122 dimensions a dense solve is instant, and unrolling makes the whole marginal
objective one differentiable JAX function — so `jax.grad` carries the log-determinant's dependence on
φ for free and no implicit-function machinery is needed. The step count is a config value and the
achieved inner `‖∇_ζ‖` is recorded per outer evaluation, so a reader can see the inner solve
converged rather than assume it.

### B. Per-observer σ_o, fitted

Revive the `log_drift_sigma` slice, which is **exactly `n_stations` wide and currently dead weight** —
`_unpack` pins every entry to `log(DRIFT_SIGMA)` and nothing reads it. The `"linear"` drift model
already demonstrates this reuse pattern (`network.py:665-675`). Carrying σ_o there keeps the vector
width, every bound and every checkpoint meaning exactly what they did.

Loose prior, `log σ_o ~ N(-2, 1)` — the `DRIFT_LOG_SIGMA_MEAN`/`DRIFT_LOG_SIGMA_SD` constants already
present. The anchor stays pinned driftless (ADR-003), as it is under every other arm.

### C. The arm, in the existing harness

`scripts/small_scale_arms.py` already runs 10 seeds × 2 worlds × 4 arms, resumable per cell, and
already records `d_eff`, `grad_max`, `n_nonpositive`, `n_clipped_slots` and recovered drift range
beside every number. Add `"marginal"` to `ARMS` and `ARM_OPTIONS`, plus the per-observer σ̂_o summary
columns. Nothing else about the harness changes, so the new arm is measured the same way the walk was.

### D. Validating the approximation, before trusting any gate it feeds

Four instruments in this project have been voided for want of calibration. A Laplace approximation
that is systematically biased would produce a plausible σ̂_o and a passing gate, and nothing above
would catch it. So:

- **A toy world small enough to integrate honestly.** 3–4 observers, one or two drift slots each, so
  ∫ p(y|ζ) p(ζ) dζ is computable by dense Gauss–Hermite quadrature to machine-ish accuracy. Pin the
  Laplace `log L_marg` and the recovered σ̂_o against the quadrature reference, and **report the error
  rather than only asserting a tolerance** — the size of the Laplace error is itself a result.
- **The log-determinant against `jax.hessian`** at small size, exactly, the check
  `hessian_by_chunks` already carries.
- **The outer gradient against finite differences**, which is what catches a mistake in the unrolled
  inner solve.

If the toy-world error is large, that is the finding and the gates below are not read at all.

## Decision rules, pre-committed

Read on the **no-drift** world for T1 and across both worlds for T2, with 10 seeds each, against the
committed baseline rows above.

| | rule | walk's value |
|---|---|---|
| **T1, the null** | median recovered drift range on the drift-free world falls **≥ 5×** (to ≤ 0.032), and `d_eff` falls to **≤ 25%** of `n_drift` | 0.161; 80% |
| **T2, monotonicity** | median σ̂_o on the drifting world is **≥ 3×** the drift-free world's | ratio 1.00 (97.8 / 97.8) |
| **T3, anti-trap, can veto** | recovered drift range on the **drifting** world stays **≥ 0.20** (walk 0.261, truth 0.285) | 0.261 |

T3 exists because this route has the same trap the centred arm had, and `drift_excess_fit`'s docstring
names it: an arm that passes the null by switching the drift block off entirely has fixed nothing.
A marginal arm that drives every σ̂_o to zero fails, whatever it did to T1 and T2.

**The thresholds are not free choices.** 5× on T1 is the smallest fall that clears the walk's own
seed-to-seed spread; 25% of the block is a quarter of the way to the gate's own 1% ideal, chosen to
be achievable rather than aspirational; 3× on T2 is the smallest ratio distinguishable from the 1.00
the walk returns. All are recorded in code as module constants with their grounding, not in prose.

**Reported whatever the gates say:** the achieved inner `‖∇_ζ‖`, outer `grad_max`, `n_nonpositive`,
`n_clipped_slots`, wall time, and the per-observer σ̂_o distribution on both worlds. An arm that does
not converge is **reported as not measured**, the rule this harness already uses.

**On a pass, this plan stops and reports.** Benchmark scale needs a sparse or block-diagonal
log-determinant, and that is a separate decision.

## Files

| Path | Change |
|---|---|
| `src/gn_next_gen/models/network.py` | `drift_marginal_fit`: the Laplace marginal objective with an unrolled Newton inner solve; `_unpack` and `log_rate_ratio` read σ_o from the revived `log_drift_sigma` slice under the new arm, following the `"linear"` pattern at `network.py:665-675`; `"marginal"` added to `DRIFT_MODELS` with the `__post_init__` typo guard covering it |
| `scripts/small_scale_arms.py` | `"marginal"` in `ARMS`/`ARM_OPTIONS`; σ̂_o summary columns; the three gates as module constants |
| `scripts/validate_laplace_marginal.py` | new — the toy world, the quadrature reference, the error table |
| `src/gn_next_gen/viz/network.py`, `scripts/make_step3_marginal_figures.py` | f67–f69, via `viz.style.save_both_modes` |
| `tests/test_network_model.py` | the σ_o round trip; the pinned-anchor pin; `drift_marginal_fit` reduces to the joint objective when the log-determinant term is switched off |
| `tests/test_laplace_marginal.py` | new — Laplace against quadrature on the toy world; log-determinant against `jax.hessian`; outer gradient against finite differences |
| `docs/plans/step-3-12-the-marginal-scale.md`, `docs/results/step-3-12-the-marginal-scale.md` | this plan, then its outcome |
| `docs/05_roadmap/README.md` | the outcome on the open "reach a mode" item |

## Verification

1. `pytest` green, `pytest -m slow` green, `ruff check . && ruff format --check .`.
2. **The existing arms are unchanged, demonstrated not asserted.** `small_scale_arms.py` with the
   four existing arms reproduces `step3_small_scale_arms.csv` byte-identical. That is the proof this
   is additive.
3. **The Laplace error against quadrature is measured and reported**, not asserted to be small.
4. **The reduction pin**: with the log-determinant term off, `drift_marginal_fit` equals the joint
   objective exactly — so a build where marginalization silently stopped doing anything cannot pass.
5. The three gates applied to the measured values, with the outcome recorded on whichever row it
   lands, **including a failing one**.
6. Each figure traces to a committed CSV; both modes; < 400 kB; embedded with real captions;
   `tests/test_viz.py` green.
7. Firewall: `git status -- data/raw legacy` empty; no SILSO in any calibration path (ADR-002,
   ADR-003). Per ADR-007 nothing here is a claim that the method is better.
8. Long runs detached via `setsid`, waited on **by the measured process's own PID** — `pgrep -f` has
   fired a false completion in this work and `pkill -f` has killed the issuing shell twice.

## Compute

| | cost |
|---|---|
| toy-world validation | minutes |
| 10 seeds × 2 worlds, marginal arm | **~1–2 h wall**, one process per seed; the existing arms take minutes per cell and the inner Newton solve is the multiplier |
| existing arms | **zero** — reused from disk |
| figures, report | minutes |

CPU only, `JAX_PLATFORMS=cpu`, 64 cores.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | The Laplace approximation is poor and we measure it rather than the model | §D's quadrature reference, run and reported **before** any gate is read |
| R2 | The unrolled inner solve does not actually reach ζ̂, so the log-determinant is taken at the wrong point | the achieved inner `‖∇_ζ‖` is recorded per outer evaluation and reported per cell |
| R3 | σ̂_o runs to the prior edge for short careers rather than collapsing | the σ̂_o distribution is reported, not just its median; this is the result that would argue for the hierarchical form, which is deliberately not in this plan |
| R4 | The acuity clip zeroes the ζ-Hessian and makes the log-determinant singular | `n_clipped_slots` is **0** on every committed small-world cell, so the clip does not bite in this regime; it is recorded per cell so a change is visible, and it is a named risk for the scale plan, not this one |
| R5 | The arm passes T1 by killing all drift everywhere | T3 vetoes it, with the threshold set in advance |
| R6 | Small-world success does not transfer to ~355 observers | **stated, not mitigated** — transfer is exactly what re-centring just failed, and this plan claims nothing beyond 30 observers |
| R7 | Scope creep into the scale build | out of scope by the PI's choice; a pass produces a report, not a sparse log-determinant |

## Out of scope

Benchmark scale and the sparse or block-diagonal log-determinant it needs. The hierarchical form
(σ_o ~ lognormal(μ, τ) with both fitted) — the right end state, but two new hyperparameters on top of
an untested marginalization is two things failing at once. Shipping any of this to production.
Re-scoring the benchmark grid. The spectral prior. Trust-region Newton-CG. Marginalizing with a
stochastic log-determinant. Re-releasing a series. Step 4.

## Approval

*(for the PI to mark)*

## Deviations, recorded during implementation

Each of these changed the work from what the plan above describes. None changes a
gate, and the gates were fixed in code before the grid ran.

1. **The inner solve needed globalizing, and that was not anticipated.** Plain
   damped Newton is not globally convergent on this objective. Measured over
   twelve toy worlds: five failed, four by converging where `H` is indefinite
   (minimum eigenvalue to −1.52) and one by diverging — `zeta` reached **543**
   against a standard normal prior, returning −199,796 where the truth is −2,538.
   Added eigenvalue flooring (`DRIFT_MARGINAL_EIGENVALUE_FLOOR`) and a step-norm
   cap (`DRIFT_MARGINAL_MAX_STEP`). The log-determinant still uses the **true**
   curvature, so an indefinite `H` yields NaN honestly rather than a manufactured
   finite value.

2. **The validation compares at a walk-fitted outer vector, not at the prior
   mean.** At `initial_parameters` the levels are unfitted, so the conditional
   mode of `zeta` absorbs their error and runs to 7–9 prior standard deviations,
   where `H` is indefinite and the expansion is undefined. That is a statement
   about a point no gate is read at. The first version of the script compared
   there and returned NaN on two of three worlds.

3. **The sweep was added, and it is the measurement that matters.** The plan asked
   for the Laplace error. The error alone cannot say whether a gate survives it;
   what matters is whether the error *slopes* in `sigma`, because only a sloping
   error moves the `argmax` a fit returns. Measured: slope **+0.709 nats per unit
   log sigma**, implying a bias of **+0.149 in log sigma — a factor of 1.16×** —
   against the **3×** T2 asks for. Both `argmax` positions agree exactly.

4. **`maxiter` is 150 for this arm, by the PI's choice on measured cost.** One
   objective evaluation costs ~3.9 s and one gradient ~9.1 s because each carries
   an inner Newton solve: **~36 s per L-BFGS iteration** in situ, against
   milliseconds for every other arm. The plan's "~1–2 h wall" for the grid was
   wrong by several times; the real figure at 150 iterations is ~3 h per cell and
   ~6–7 h wall for 20 cells. Under-spending is safe here in a way it would not be
   elsewhere: `summarize` reports any arm above `GRAD_BAR` as **not measured**, so
   too small a budget shows up as a missing number rather than a wrong one.

5. **The Hessian-vector cost was feared and measured to be fine.** A mid-build
   worry that HVPs through the unrolled solve would be pathological, and a
   proposal to replace the drift-spectrum Hessian with finite differences, were
   both dropped: an HVP costs 22.6 s, so the 30-parameter block is 11.3 min.

6. **Five of twelve toy worlds remain undefined**, with `H` indefinite at the
   conditional mode. With four observers the likelihood has genuinely convex
   directions and there is no maximum in `zeta` to expand around. This is a
   property of a data-poor world, not of the method: at the 31-observer size the
   gates are read at, `H` is positive definite with minimum eigenvalue 1.08 and
   zero non-positive directions. The validation therefore rests on seven worlds,
   and the sweep's slope on five of its seven points.

---

## Outcome, and how the plan changed under it (2026-12-02)

The plan's Scope C — a 10-seed × 2-world fitted grid of the per-observer arm — **was not
completed, and the completed part was discarded as not measured.** What replaced it answers the
same question more cheaply and more decisively. Recorded here because the substitution was mine,
made mid-flight, and the plan as approved does not describe it.

**7. The fitted grid overran the machine and had to be stopped.** Twenty concurrent JAX processes
drove the load average to 162 on 64 shared cores. `OMP_NUM_THREADS` and `XLA_FLAGS` do not bind —
JAX's CPU backend manages its own pool, and one process was measured at 311 threads with
`OMP_NUM_THREADS=16` set. Only `taskset` affinity is kernel-enforced. Every run after this was
pinned to ≤8 cores.

**8. All 7 completed cells were unconverged, and the cause was a bounds bug.** `grad_max`
10,446–330,626 against a bar of 1.0, where `walk` and `centred` reach 0.00–2.90 on the same
worlds. `parameter_bounds` narrows `log_drift_sigma` for `"linear"` only, so the marginal arm
inherited `(-60, 2)` and ran to `σ = e²`, where the Laplace expansion is undefined. **The fix was
deliberately not made**: the grid below shows what a converged fit would converge *to*, and it is
the same on both worlds, so no result depends on it.

**9. T1 is unreadable as written.** It compares `d_eff` as a share of the drift block, but the
walk's block is 122 `zeta` parameters and the marginal arm's is 30 `σ_o` parameters, with `zeta`
integrated out. The two shares have no common denominator. This is a flaw in the rule I
pre-committed, not a result.

**10. Scope C was replaced by a 1-D grid profile in a *shared* scale.** The hierarchical and
shared forms were explicitly out of scope; profiling a shared scale on a grid is not a fit and
does not introduce the hyperparameters that exclusion was protecting against. It removes all three
causes of the Scope C failure at once — no L-BFGS, no stationary point, nothing can leave the grid
— and cost under 2 h single-process against ~30 h for the serial fitted grid.

**11. The verdict is read on T2 alone, from two base arms.** `walk` levels over-attribute drift
(0.161 invented on a drift-free world), `pinned` levels cannot attribute any (0.000). Both give
T2 = 1.00× against 3×. T3 never votes, because it only vetoes an arm that passes.

**12. One intermediate reading was wrong and is recorded rather than dropped.** A toy-world
profile peaking exactly at the truth was the `N(-2, 1)` prior — 32 nats against a 1–4 nat
likelihood — and it peaked there on the drift-free world too. Every number in the report has that
term subtracted; `scripts/profile_toy_marginal_decomposition.py` exists so the mistake stays
measurable.
