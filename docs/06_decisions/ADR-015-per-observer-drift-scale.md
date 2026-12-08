# ADR-015: Proposed — the drift scale becomes per observer, and the obstacle that has to fall first

- Status: **Proposed** (2026-12-05). Not accepted, and deliberately not implemented here: adopting it
  is a Step 4 decision and §"Consequences" names what would have to be shown first.
- Relates to: [ADR-014](ADR-014-measurements-carry-their-space.md) (whose rule 4 this is the fallout
  of), [ADR-013](ADR-013-gate-design-at-one-core-count.md) (the gate rules both failed measurements
  were run under)

## Context

**This ADR exists because the PI pre-committed to writing it, on 2026-12-05, before the result that
triggered it was seen.** The commitment was: *if the forward route also fails its gate, treat the
ladder's finding — that the implied conversion factor varies up to 3× within one arm — as evidence
the model should carry a per-observer `σ_T` rather than one declared scalar.* Writing it down in
advance is what stops the result being reinterpreted once it is on the screen
([ADR-012](ADR-012-gate-design.md)'s reason for existing). The forward route then failed:
**0 of 8 planted rungs recovered, 7 of 8 reading "no drift resolvable" on worlds that have some**
([report 17](../results/step-3-17-the-drift-conversion.md) §6).

**What the model does today.** `DRIFT_LOG_SIGMA_MEAN = −2.5` is one scalar for all ~355 observers,
and it is **declared rather than fitted**, for a reason that is not a convenience: the joint MAP is
*exactly* invariant under `(σ, ζ) → (c·σ, ζ/c)`, so fitting it slides along a ridge. Fixing the
scalar removes that ridge exactly — there is no parameter left to slide along.

**What the evidence does and does not say.**

| | what it shows |
|---|---|
| the ladder (inverse route, §5) | the single pooled conversion recovers the **top** rung to 0.03 in `μ` and misses the middle rungs by 0.1–0.52; the implied factor runs 0.10–0.56 and varies 1.3×–3.0× *within one arm* against the generator's analytic 0.273 |
| the forward ladder (§6) | 0 of 8 recovered with its original noise model, **3 of 8 once that is repaired** — and the misses that remain split by *realization*, not by rung, which points at a composition artifact in the observed curve rather than at the scalar |
| the detection table | `∂log k/∂log T` runs **0.03 to 1.2** across the table (median 0.253), so a population that is homogeneous in threshold space is necessarily heterogeneous in count space, and the reverse |
| the generator | already plants `σ_o` per observer, `\|N(0.08, 0.04)\|`, and a single-scalar estimator still recovers its top rung |

**The honest reading is that two explanations survive**, and the measurements so far do not separate
them: (a) the model's single `σ_T` is the wrong object, which is this ADR's proposal; (b) the
*estimators* pooling a conversion over a 40× elasticity range are the wrong object, and the model is
fine. The last row above is why (b) cannot be dismissed — the generator is already heterogeneous and
the scalar estimator still works at the top of the range.

## Decision (proposed, not accepted)

The model carries a **per-observer** drift scale `σ_o`, drawn from a population prior whose location
and spread are the declared quantities, replacing the single declared `DRIFT_SIGMA`.

It is proposed on the strength of the elasticity range, not of the ladder: whatever the drift
population looks like in threshold space, the *count-space* drift the data can see is `s_o · σ_o`
with `s_o` spanning a factor of forty, so a model with one `σ` in threshold space is asserting a
homogeneity that has never been tested and that the detection table makes unlikely.

## Alternatives considered

- **Keep the scalar and fix the two estimators instead.** The live alternative, and cheaper. The
  inverse route's pooled conversion already violates [ADR-014](ADR-014-measurements-carry-their-space.md)
  rule 3 and the forward route's noise model is measured wrong by threefold. Both are repairable
  without touching the model. **This should be done regardless** — see Consequences — and it may be
  that doing it removes the case for this ADR entirely.
- **Fit the single scalar.** Closed. Report 12: both marginal routes peak at the declared value even
  on a world with **no drift** (T2 = 1.00× against a pre-committed 3× bar), and the joint MAP ridge
  is exact.
- **A centred per-observer parameterization.** Considered and rejected during Step 3: its joint MAP
  sets `σ_o = exp(μ − n_o)`, which passes the null test by switching the drift block off — a worse
  failure than the one it fixes, because it looks like a pass.
- **Per-observer `σ_o` with no pooling.** Rejected without a run: ~355 free scales on a model that
  does not reach a mode with one, against an identifiability ridge that is exact in the scalar case
  and will not be weaker with 355 of them.

## Consequences

- **The obstacle is identifiability, and it has to fall first.** This proposal is not adoptable until
  something is shown that the scalar case could not show: that a hierarchical `σ_o` is identified
  against the `(σ, ζ)` ridge, and that it **passes a null** — a drift-free world must not recover a
  drift population. Report 12's T2 is the template and the bar; a parameterization that passes by
  switching the block off is the failure mode to test for by name.
- **It does not fix either measured defect, and one of them is now fixed without it.** The forward
  matcher's noise model was wrong by about threefold on the real record; repairing it took the
  ladder from 0 of 8 to 3 of 8 and left the declared constant at −2.500 (§6). The inverse route's
  pooled conversion is still wrong by rule 3's own criterion (§5), and the forward route still has
  no composition control. All of these are independent of how many `σ`s the model carries — which is
  the strongest argument for alternative 1 and against this ADR.
- **Cost, named in advance.** Adopting it makes every Step 3 number a reading at a superseded model
  ([ADR-013](ADR-013-gate-design-at-one-core-count.md) rule 5), adds a block to the covariance
  machinery, and removes the one exact ridge-removal the model currently relies on.
- **What stays true meanwhile.** `DRIFT_LOG_SIGMA_MEAN = −2.5` remains the released value and remains
  **provisional**. Nothing measured supports −3.4; −2.0 has no solar basis; and inside the credible
  bracket `[−3, −1.5]` the series mean moves 9.71%, against 9.28% for a plain refit — a bound, not a
  lever.
- **Follow-up, done, and it weakened this ADR's case.** `forward_variogram`'s independent-Poisson
  noise was replaced by the floor measured on the days plus a white year-level term, and the ladder
  re-run: 0 of 8 → 3 of 8, null restored, record unchanged at −2.500. The cheapest *fair* test of the
  forward estimator now exists, and it says the route's remaining problem is composition rather than
  parameterization. **This ADR should not be argued again until that control exists**, because until
  then a per-observer `σ` would be proposed on the strength of a residual that has a named cause.
