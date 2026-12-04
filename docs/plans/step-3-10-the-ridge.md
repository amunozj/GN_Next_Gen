# Plan: measure the level↔drift ridge, and price the fixes before building one

## Context

The last plan settled the question it set out to settle and replaced it with a sharper one. On a
world with no drift at all, the fit gained 1,146,669 nats from the drift block — and the exact 2×2
factorial showed that **neither block gains anything alone** (`levels_only` −445,040, `drift_only`
−2,048,411) while the whole gain sits in the interaction (+3,640,120), on all four worlds. At a mode
that is actually reachable — 30 observers, drift-block gradient ≤ 0.54, zero non-positive directions,
20/20 cells — the same statistic reads **4.94×** rather than the benchmark's 775×. So the over-fit is
not misspecification. It is a **ridge**: a near-flat direction in which a level shift and a drift
trade off, down which the optimizer slides a long way and never arrives.

In the quadratic approximation the interaction term is exactly `−γ·a*·b*` — the cross-block coupling
times how far out along the flat direction the joint fit sits. That identity is why the factorial is
the right readout, and also why it cannot be inverted into curvatures here: anchoring it needs a
stationary point, and the pinned benchmark fit has `grad_max` in the tens of thousands. **The same
obstruction killed the Godambe expectation.** Two negative results, one cause.

What nobody has measured is *which directions* are confounded. The roadmap now says "break the
level↔drift ridge — open, and now the only thing on the critical path", and there are at least six
candidate routes. Picking among them by argument would be guessing. This plan measures the ridge's
geometry, then **prices the two cheap routes analytically from the same matrix**, and confirms the
pricing on the small worlds where a mode is actually reached.

**Intended outcome:** a named set of confounded directions, a per-route prediction of what would
happen to them, and one confirmed prediction — so the next plan builds the right thing.

## Scope

### A. Canonical correlations between the level and drift blocks

Whiten the curvature of the penalized objective over `level ∪ drift` and partition it:

```
W = [[B, Cᵀ], [C, A]]        drift first, matching _marginal_drift_block's ordering
ρ = singular values of  B^(-1/2) Cᵀ A^(-1/2)
```

Each `ρ_k ∈ [0,1)` when `W ≻ 0`. It is **how confounded** that direction pair is, with no threshold
anywhere — the same design the project already chose for `d_eff`. The 2×2 section spanned by a pair
has condition number `(1+ρ)/(1−ρ)`, so `ρ = 0.9999` is `κ = 20,000` and `ρ = 0.5` is `κ = 3`. The
left and right singular vectors **name the ridge**: which levels against which drift.

Three reuses carry almost all of this:

- **`network._marginal_drift_block`** (`src/gn_next_gen/models/network.py:1707`) already builds
  exactly this index set and prior — `[drift_indices, levels]` with the levels' prior set to one —
  because the marginal spectrum needs the same matrix. No new index logic.
- **`composite.prior_whitened_spectrum(..., checkpoint=...)`** builds and checkpoints the joint
  Hessian via `hessian_by_chunks`; **`godambe_drift.load_whitened`** reads it back as `−½(H+Hᵀ)`.
  Whitening is the identity on both blocks here, which that function already documents.
- **`godambe_drift.rebuild`** (`scripts/godambe_drift.py:139`) gives `inputs/layout/static` at the
  saved `theta` for the four benchmark cells, with its two saved invariants as the proof it matched.

**Positive-definiteness is the live obstruction and is handled, not assumed.** The level block is
known to be riddled with non-positive curvature at the benchmark's non-stationary points — it is why
`prior_whitened_spectrum` has a Schur fallback at all. So the inverse square roots are taken on the
**positive-curvature subspace of each block**, restricted exactly as `godambe_effective_dimension`
already restricts to `μ > 1`, and every output carries the fraction of each block's trace that was
excluded. Where that fraction is not small, the reading is reported as descriptive of the point, not
of a mode.

Measured in two places, and the difference is the point:

| bed | cells | block size | status of the number |
|---|---|---|---|
| small worlds, `walk` arm | 10 seeds × {no-drift, drifting} | ~161 | **at a genuine mode** — well-defined |
| benchmark | S7/S9 × 2 seeds | ~4,530 | at `grad_max` 22k–40k — descriptive only |

### B. What the ridge directions are made of

For the pairs carrying the ill-conditioning mass (ranked by `ρ²/(1−ρ²)`, reported down to 50% and
90% of the total), three diagnostics on the singular vectors:

- **`ramp_fraction`** — the variance share of the drift-side trajectory explained by a per-observer
  linear trend in `static["slot_elapsed_years"]`. This is the number that separates "career-length
  ramp against a level" from everything else, and it is what decides between the cheap routes and
  the expensive ones.
- **`observer_concentration`** — share of the drift-side weight on the top 3 observers, with their
  station ids. **Cross-checked against a result already committed**: the gain decomposition put 50%
  of the drift leg on 1–3 observers of ~355, station 769 alone at 36.4%
  (`docs/results/data/step3_gain_observers.csv`). If the ridge directions land on the same
  observers, two independent measurements agree; if they do not, that disagreement is the finding.
- **level-side content** — whether the partner direction is one observer's threshold, the shared
  `log_kappa0`, or a coherent many-observer mode. A many-observer mode is the signature of the
  latent-activity channel, and it is the one no reparameterization of the drift block can reach.

### C. Price the two cheap routes from the same matrix

Both candidates are linear algebra on `W`, seconds each, **with no model change**.

**Route 1 — re-centre the walk on the career mean.** Today `drift = cumsum − cumsum[run_start]`
(`src/gn_next_gen/models/network.py:611`); the candidate is `drift = cumsum − career_mean(cumsum)`.
A ramp centred on its career has zero mean, so it becomes first-order orthogonal to a level shift.
This is `ζ → Tζ` with `T = L⁻¹(I−P)L`, where `L` is `cumsum × σ√gap`, `P` averages within a career,
and `L⁻¹` is the matching `diff`. The priced counterfactual is

```
B_data' = Tᵀ B_data T + I        C_data' = C_data T
```

**`B_data = B − I` is exact and the identity is only available on the drift block** — the prior
contributes exactly `prior_diagonal` to the penalized curvature and whitening divides it out, so the
whitened prior is exactly `I` there. The level block's prior is the fiction `_marginal_drift_block`
sets for the Schur complement, so nothing is subtracted from `A`.

A pleasant consistency check falls out and becomes a test: both centrings annihilate the run-start
innovation (adding δ to the career's first step adds δ to every `cumsum` entry, which both
`− cumsum[run_start]` and `− career_mean` remove), so the centred model has **exactly the same free
parameter count**, and `drift_block_indices`' run-start exclusion stays correct unchanged.

**Route 2 — a spectral prior on ζ.** The confounded components are expected to be the low-frequency
ones. Re-whitening with a non-unit prior diagonal in a per-career DCT basis prices the whole family
at once: `B' = Qᵀ B_data Q + D(tilt)` for a handful of tilt exponents, where `Q` is the per-career
DCT. One matrix product per candidate.

**Routes not priced here**, because they are not expressible as a map on this matrix: preconditioning,
trust-region Newton-CG, a hierarchical drift prior, and marginalizing ζ out. They stay for a later
plan.

### D. Confirm the pricing on the small worlds

The pricing algebra is the part of this plan most likely to be quietly wrong, so it is checked
against the model rather than trusted.

1. Add `drift_model="centred"` as a third branch beside `walk` and `linear`, following the `linear`
   precedent exactly — `log_rate_ratio`, `log_prior`, `drift_block_indices`, `initial_parameters`,
   `parameter_bounds` — and thread it through `netcal.fit_netcal` / `calibrate_netcal`, **both
   signatures and both explicit forwards**, as that file's own warning about `**_kwargs` demands.
2. Run it as a **fourth arm** on the small worlds, through the existing resumable
   `scripts/small_scale_arms.py` cells.
3. Measure its canonical correlations with Part A, and compare against Part C's prediction.

**If measured and predicted `ρ_max` disagree by more than 0.05, Part C's benchmark predictions for
route 1 are withdrawn in the report.** The route-2 pricing needs no `T` and survives that failure
independently.

**The trap this must not fall into, named in advance.** `drift_excess_fit`'s own docstring records it:
*"a centred parameterization would have returned zero by switching the drift block off entirely."*
Re-centring is **a different model, not a different coordinate system** — the prior rides on the
coordinates, so `d_eff` is not invariant under it and neither is the gate's `Z`. A centred arm that
flattens the ridge by making the drift block unable to express drift has not fixed anything. So it is
held to the drifting worlds too: it must still recover real drift at the amplitude the `walk` arm
reaches there (**0.261 against a true 0.285, 92%**), or the arm is reported as failing, whatever it
did to `ρ`.

### E. Report and figures

`docs/results/step-3-10-the-ridge.md`, figure-first and self-contained.

- **f61** — the canonical-correlation spectrum, small worlds against benchmark, with the implied
  condition numbers on a second axis and the excluded-trace fraction stated per panel.
- **f62** — what the top directions are made of: drift-side temporal shapes, observer concentration
  beside the committed gain-decomposition shares, level-side content.
- **f63** — the pricing: predicted `ρ_max` under re-centring and under each spectral tilt, with the
  **measured** centred arm overlaid on its prediction.

## Decision rules, pre-committed

Read on the **small worlds**, `walk` arm, median over the 10 no-drift seeds, since that is where the
quantity is well-defined. The benchmark reading is reported beside it and is descriptive.

| `ramp_fraction` | observer concentration | reading | route named |
|---|---|---|---|
| ≥ 0.7 | — | the ridge is a career-length ramp against the level | re-centring and/or the spectral prior |
| < 0.3 | ≥ 0.5 on ≤ 3 observers | cross-observer, through the latent activity, on few careers | drift free only where identified; preconditioning |
| < 0.3 | < 0.5 | distributed ill-conditioning | trust-region Newton-CG |
| 0.3–0.7 | — | mixed | report; the centred arm runs regardless, since it is already built |

And on the centred arm, all three must hold for it to be called a success:

1. predicted and measured `ρ_max` agree within 0.05;
2. `ρ_max` falls materially below the `walk` arm's;
3. on the drifting worlds it still recovers ≥ 0.8× the true drift amplitude, and the no-drift ratio
   stays at or below the `walk` arm's 4.94×.

**If the cheap routes are ruled out, this plan stops and reports.** Building a trust-region optimizer,
a preconditioner or a hierarchical prior requires a new plan and the PI's approval.

## Files

| Path | Change |
|---|---|
| `src/gn_next_gen/inference/confounding.py` | **new** — `canonical_correlations`, the positive-subspace restriction, `reparameterized` and `rewhitened` for C. Layout-free, matching `composite.py`'s split |
| `scripts/ridge_geometry.py` | **new** — joint Hessians (benchmark via `godambe_drift.rebuild`, small worlds via a new reusable rebuild), ρ, the vector diagnostics, the priced counterfactuals |
| `scripts/small_scale_arms.py` | the `centred` arm in `ARMS`; factor the world rebuild out so `ridge_geometry` imports it rather than copying it |
| `src/gn_next_gen/models/network.py` | the `centred` branch in `log_rate_ratio`, `log_prior`, `drift_block_indices`, `initial_parameters`, `parameter_bounds` |
| `src/gn_next_gen/baselines/netcal.py` | nothing new if `drift_model` already threads through; verified, not assumed |
| `src/gn_next_gen/viz/network.py`, `scripts/make_step3_ridge_figures.py` | f61, f62, f63 |
| `tests/test_confounding.py` | **new** — synthetic blocks with known ρ |
| `tests/test_network_model.py` | the `centred` branch's pins |
| `docs/plans/step-3-10-the-ridge.md`, `docs/results/step-3-10-the-ridge.md` | this plan, then its outcome |
| `docs/05_roadmap/README.md` | outcome |

## Verification

1. `pytest` green near ~88 s; `pytest -m slow` green; `ruff check . && ruff format --check .`.
2. **`canonical_correlations` recovers ρ on synthetic blocks** built with planted values, including
   a ρ → 1 case and a rank-deficient block that exercises the positive-subspace restriction. Also:
   invariant under an invertible transform applied to *both* a block and its prior, which is the
   property that makes it a statement about the model rather than the coordinates.
3. **The rebuild reproduces the fit.** The saved `likelihood` in each small-world cell JSON is
   reproduced to float tolerance at the saved `theta` — the same invariant check
   `godambe_drift.rebuild` already makes, and the thing that catches a world rebuilt differently
   from how it was fitted.
4. **`T` is verified against the model, not asserted.** For a random ζ,
   `trajectory_centred(ζ) == trajectory_walk(Tζ)` to float accuracy. The whole route-1 pricing rests
   on this one identity, and if it fails the route-1 predictions are withdrawn per D.
5. **The centred branch is pinned like `linear` was**: the run-start innovation carries exactly zero
   gradient, the free parameter count is unchanged from `walk`, and `drift_block_indices` returns the
   same index set.
6. **Positive-definiteness is reported, never quietly patched** — the excluded trace fraction per
   block appears in every CSV row and in f61's panels.
7. The decision rule is applied to the measured `ramp_fraction` and concentration, and the outcome
   recorded on whichever row it lands.
8. Firewall: AST audit clean; `git diff main -- data/raw legacy` adds nothing.
9. Long runs detached via `setsid`, waited on **by the measured process's own PID** — `pgrep -f` has
   matched the bash wrapper and fired a false completion in this work before, and `pkill -f` has
   self-matched and killed the issuing shell twice.

## Compute

| | cost |
|---|---|
| A, small worlds — 20 joint Hessians at ~161 parameters | **minutes** |
| A, benchmark — 4 joint Hessians at ~4,530, checkpointed and resumable | **~1.5 h** (~20–25 min each) |
| B, C — vector diagnostics and priced counterfactuals | **minutes**, dense ops on matrices already in memory |
| D — centred arm, 20 cells at 5–10 min, parallel across cores | **~1 h wall** |

CPU only, `JAX_PLATFORMS=cpu`, 64 cores. Nothing here refits the benchmark.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | The level block is not positive definite at the benchmark, so ρ is not defined there | expected, not exceptional — restricted to the positive subspace with the excluded fraction reported, and the small-world reading is the one the rule is read on |
| R2 | The `T` algebra is wrong and the route-1 pricing is silently garbage | verification 4 is a direct identity check against the model, and D measures what C predicted |
| R3 | The centred arm kills the ridge by killing the drift block | pre-committed: it is held to recovering ≥ 0.8× the true amplitude on the drifting worlds, per `drift_excess_fit`'s recorded warning |
| R4 | The ridge is distributed and names no single route | that is a reportable finding and it rules out the cheap family, which is what the plan exists to decide |
| R5 | Small-world geometry does not resemble the benchmark's | both are measured; a disagreement says the ridge is a property of scale or of the real overlap graph, which is itself the answer |
| R6 | Scope creep into building the optimizer | the plan stops at the named route; building one needs a new plan |

## Out of scope

Trust-region Newton-CG, Hessian preconditioning, a hierarchical drift prior, and marginalizing ζ out
with a stochastic log-determinant — all named by the measurement, none built here. Shipping
`drift_model="centred"` to production. Changing the production covariance index set. Re-scoring the
benchmark. Re-releasing a series. Step 4, which stays held.

## Approval

*(for the PI to mark)*

## Deviations

Recorded in full, with their evidence, in
[docs/results/step-3-10-the-ridge.md](../results/step-3-10-the-ridge.md) §6. In brief:

- **D1** — Route 1 could not be priced as planned. No map `T` on the drift block represents
  re-centring; it is a joint unit-triangular shear of the *level* block by the drift block.
  Verification item 4 caught this before any compute was spent. Replaced by measuring the
  implemented `drift_model="centred"` directly. Route 2's pricing is unaffected and keeps its
  `tilt = 0` control, which reproduces the measured value to 2.2e-15.
- **D2** — `centred` needed one branch, not five. Both centrings annihilate each career's first
  innovation, so the prior, block indices, bounds and starting vector were already correct.
- **D3** — `drift_model` had no validation; `"centered"` would have silently fitted the walk.
  `ParameterLayout.__post_init__` now rejects anything outside `DRIFT_MODELS`.
- **D4** — two concurrency bugs in the harness (fixed output paths with ten writers; `--seeds`
  ignored on the benchmark bed, putting two processes on one checkpoint). Both fixed, affected
  checkpoints deleted and recomputed.
- **D5** — the benchmark arm of Part A is a **negative result**: ρ comes back above 1 on all four
  cells with ~99% of each block's curvature discarded and the floor sweep moving by up to 3.67.
  Withheld rather than qualified, per R1.
