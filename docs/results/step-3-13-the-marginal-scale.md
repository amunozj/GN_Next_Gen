# Step 3 — The marginal scale: the drift scale is identified, and it is not informative

*Renumbered 2026-12-13 — this report was **12**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 13 of 13 in the Step 3 sequence.** Four routes to a mode had closed, and
> [12](step-3-12-the-ridge-at-scale.md) had refuted the last one that worked by changing
> coordinates. This takes the one exit the model's own docstring names: the drift scale is declared
> rather than fitted because `innovation = sigma_o * zeta` makes the joint likelihood *exactly*
> invariant under `(sigma, zeta) -> (c*sigma, zeta/c)`, and only the **marginal** likelihood can
> break that. It does break it — marginalizing `zeta` gives a sharp, well-resolved maximum in sigma
> where joint MAP has a flat ridge — **but the maximum lands in the same place whether or not the
> world drifts at all.** T2 measures **1.00×** against a gate of 3×, so the scale it identifies
> carries no information about drift. **The route closes and this stands:** the drift scale must be
> declared, which makes Step 4's drift sensitivity analysis the only available treatment rather than
> an optional robustness check. Start from [the reading guide](step-3-00-reading-guide.md) or
> [the surviving claims](step-3-02-results.md); this is the detailed record behind the fifth and
> last closed route.

> **Correction, 2026-12-03, revised the same day — one item about the gate, not the answer.** T2
> requires a ratio of **≥ 3×**, i.e. ≥ 1.10 in log sigma. The grid it is read off runs
> `[-6, -5, -4, -3, -2.5, -2, -1.5, -1.2]`, and its **ceiling is the binding constraint**: the
> drift-free median peak is log sigma = −2.0 and the highest node is −1.2, only 0.8 above it, so the
> largest ratio the grid can express from that baseline is `exp(0.8)` = **2.23×** and **3× cannot be
> reached**. The measured 1.00× is still the honest answer, since the peaks genuinely coincide and
> this report's central claim — that the marginal likelihood is confident and wrong — needs no
> threshold at all; a future version should state a bar the grid can express, or extend the grid.
> See [the audit](step-3-14-logical-audit.md) K1, and its own
> [corrections](step-3-14-logical-audit.md#corrections-to-this-audit): **the audit's first version of
> this banner was wrong on both counts.** It described the grid as uniformly spaced 0.5 — it is not —
> and on that basis gave the expressible ratios as 1.00/1.65/2.72/4.48 and called "the grid point 0.8
> log-units away" a point that names no node. **−1.2 is a node**, exactly 0.8 from the peak, so the
> sentence it flagged (in "What this means for Step 4") was correct as written and stands. Finding K2
> is withdrawn.

**Verdict: the route is closed. T2 measures 1.00× against a gate of 3×.**

The drift scale `DRIFT_SIGMA` is declared rather than fitted, because
`innovation = sigma_o * zeta` makes the joint likelihood *exactly* invariant under
`(sigma, zeta) -> (c*sigma, zeta/c)`. [network.py](../../src/gn_next_gen/models/network.py#L135-L144)
records that invariance and names the one exit from it:

> A per-observer scale, if it is ever wanted, has to come from the marginal likelihood and
> never from joint MAP.

This report takes that exit and reports what is at the end of it. Marginalizing `zeta` does
break the invariance — the objective acquires a sharp, well-resolved maximum in `sigma` where
joint MAP has a flat ridge. **But the maximum lands in the same place whether or not the world
drifts at all**, so the scale it identifies carries no information about drift. That is a
property of the objective, measured on a grid, with no optimizer involved.

| | rule | required | measured | |
|---|---|---|---|---|
| **T1** | invented drift falls ≥5×; `d_eff` share ≤0.25 | — | **not readable as written** | see [T1](#t1-cannot-be-read-as-written) |
| **T2** | median `sigma_hat` on the drifting world ≥3× the drift-free world's | ≥ 3.00× | **1.00×** (both base arms) | **fail** |
| **T3** | recovered drift on the drifting world ≥0.20 (anti-trap veto) | ≥ 0.20 | not reached | — |

T3 never gets to vote: it vetoes an arm that passes T1 and T2 by switching drift off, and
nothing here passes.

## The measurement

A **1-D grid in a shared drift scale**, not a fit. The per-observer arm was fitted first and
every cell failed — see [why the fitted arm is not measured](#why-the-fitted-arm-is-reported-as-not-measured).
A grid removes all three of that failure's causes at once: no L-BFGS, no stationary point to
locate, and nothing can leave the grid. What remains is the shape of the objective.

Two starting points, chosen to disagree. The sweep holds every non-drift parameter at a fitted
vector, so it is a slice and the levels could bias it. The `walk` arm's levels were fitted with
drift free and **invent a median 0.161 of drift range on a world whose truth is exactly zero**;
the `pinned` arm's levels were fitted under a strictly no-drift model and invent exactly 0.000.
They are biased in opposite directions, so a conclusion holding from both does not rest on either.

All **96 grid points have `H` positive definite**, so the Laplace expansion is defined at every
point read and no `argmax` is won by a value that is not a likelihood.

![Marginal log-likelihood against the shared drift scale, two panels, one per base arm. In each panel six curves are drawn, three from drift-free worlds in blue and three from drifting worlds in orange, each shifted to its own maximum. Every curve rises steeply from the left and peaks at or immediately beside the dashed vertical line at log sigma = -2, with the blue and orange curves interleaved rather than separated.](figures/step-3/f67_marginal_profile_light.png)

**Figure f67** — each curve is the marginal log-likelihood of one world, shifted to its own peak
because absolute values differ by tens of thousands of nats between cells. The dashed line is the
drifting world's true scale, which is also the declared scale. Blue curves come from worlds with
**no drift at all** and orange from worlds generated at `exp(-2)`; they peak together. The
curves are sharply peaked, so this is not a flat objective whose `argmax` is noise — it is a
well-determined scale that happens to carry no information about drift.

![Two panels. Left: peak log sigma per cell, plotted as dots grouped by base arm and coloured by world, with a dashed line at -2. Ten of the twelve dots sit exactly on -2; one drifting cell sits at -1.5 and one drift-free cell at -2.5. Right: bar chart of the T2 sigma ratio for each base arm, both bars at 1.00, far below a dashed red line at 3.](figures/step-3/f68_marginal_gate_light.png)

**Figure f68** — the gate, read off those peaks. Ten of twelve cells peak at exactly
log σ = −2.0; the two exceptions fall on *opposite* sides and one of them is a drift-free world
peaking *lower*, which is the only movement in the right direction anywhere in the experiment.
Median peak is −2.0 on both worlds from both base arms, so the ratio is `exp(0) = 1.00` against
the 3× the gate requires.

**The 3× could not have been reached on this grid, whatever the objective did.** The nodes are
`[-6, -5, -4, -3, -2.5, -2, -1.5, -1.2]`, so from a drift-free peak at −2.0 the expressible ratios
upward are `exp(0.5)` = 1.65× at −1.5 and `exp(0.8)` = 2.23× at the top node −1.2. A pre-committed
bar has to be expressible at the resolution it will be read at, bounds included; this one was not,
and that is recorded as the second rule-design lesson behind
[ADR-012](../06_decisions/ADR-012-gate-design.md). It does not rescue the route: the peaks coincide
to the node, and a gate of 1.65× would have failed on the same measurement.

## What the result survives, and what it does not claim

The prior on `log_drift_sigma` is `N(-2, 1)` — centred on exactly the scale every peak lands at.
That coincidence is the first thing a reader should distrust, so it is answered directly.

![Two panels. Left: for one drift-free cell, the prior alone and the prior-removed likelihood are both plotted against log sigma, each shifted to its own maximum; the likelihood descends about 2,900 nats across the grid while the prior descends 240. Right: the worst inner solve gradient over cells against log sigma on a log axis, rising from below 1 near log sigma = -2 to above 100 at log sigma = -4.](figures/step-3/f69_marginal_caveats_light.png)

**Figure f69** — left: the prior is already subtracted from every number in this report, and at
30 observers it is the weaker term by an order of magnitude anyway, so the peak is not the prior
showing through. Right: the inner Newton solve's achieved gradient degrades sharply at small
`sigma`. A failed inner solve *understates* `g(zeta_hat)`, which pushes the low-scale end of
each curve down and **deepens** the curves in f67 — so those depths are not curvature and no
claim is made from them. The peak locations sit where the inner solve is converged
(`inner_grad_max` at most 7.3 across the peak region, against up to 104.3 at the small-scale
end), which is what the gates read.

Two further limits, stated rather than mitigated:

- **These are slices, not profile likelihoods.** Every non-drift parameter is held at a fitted
  vector rather than re-fitted at each `sigma`. The two oppositely-biased base arms bound the
  effect but do not remove it. A true profile would need ~10 full re-fits per cell.
- **One size, one generator.** 30 observers, 3000 days, the matched-network simulator. Nothing
  here claims anything about ~355 observers or about real data.

## Why the fitted arm is reported as not measured

The per-observer marginal arm was fitted first, 7 cells completed before the run was stopped,
and **not one reached a mode**: `grad_max` between **10,446 and 330,626** against this project's
small-world bar of **1.0**. On the same five worlds the `walk` and `centred` arms reach
**0.00–2.90**, so this is the arm and not the gradient scale of a different objective. Three of
the seven even reported `CONVERGENCE: RELATIVE REDUCTION` — L-BFGS declaring success because the
objective stopped moving relative to its own magnitude.

**The cause is a bounds bug, not an obstruction.**
[`parameter_bounds`](../../src/gn_next_gen/models/network.py#L2133) narrows
`log_drift_sigma` for the `"linear"` arm and for nothing else, so the marginal arm inherited
`(-60.0, 2.0)` — letting `sigma_o` reach `e^2 = 7.39`. The toy-world sweep had already measured
the Laplace expansion dying above about log σ = −1.0 (`H` indefinite, no value returned), with
`inner_grad_max` climbing monotonically with `sigma` (0.0 → 1.3 → 2.1 → 3.5 → 5.8 → 9.6 → 26.0).
The box therefore handed the optimizer three full units of log σ in which its own objective is
undefined, and that is where the worst cells went: **drifting seed 7 finished with
`sigma_hat_max = 7.38906` — `e^2`, exactly on the bound — 29 of 30 eigenvalues non-positive, and
a gradient of 330,626.**

Fixing the box would make those fits converge. It would not change the answer: the grid above
shows what they would converge *to*, and it is the same on both worlds. **The bounds fix is
therefore recorded as a known defect and deliberately not made**, since no result depends on it.

## T1 cannot be read as written

T1 was pre-committed as "`d_eff` falls to ≤25% of `n_drift`". That comparison cannot be made.
Under the walk, `d_eff` is 97.8 of **122 `zeta` parameters**; under the marginal arm it is ~25 of
**30 `sigma_o` parameters**. `zeta` is *integrated out* under the marginal arm, so the two shares
have no common denominator and their ratio is not a quantity.

This is a flaw in the rule as I wrote it, not a result. Any future version of this gate should
use recovered drift range on the drift-free world, which every arm reports in identical units
and where the walk's 0.161 against a truth of 0.000 is a real baseline.

## Corrections to readings made during this work

Recorded because each one looked like a result at the time:

1. **A toy-world profile peaking exactly at the truth was the prior.**
   `log_marginal_quadrature` adds `prior_outside`, which carries the `N(-2, 1)` on each free
   `log_drift_sigma`; with four free stations that parabola spans **32 nats** against a measured
   total range of 31.7. It peaked at −2.0 on the *drift-free* world too, which is what gave it
   away. Every number in this report has that term subtracted.
2. **The toy worlds' flatness was a small-world artifact, not non-identification.** With the
   prior removed, the toy likelihood is monotone toward `sigma -> 0` with a total range of
   1.05–3.90 nats, on worlds with only ~2 innovations per observer. At 30 observers the same
   objective is sharply peaked. A scaling argument I gave for why this would get *worse* with
   more observers was wrong in direction.
3. **The thousands-of-nats curve depths are not curvature.** See f69, right panel.

## What this means for Step 4

Three findings transfer, and the first is the one that matters:

- **The drift scale must be declared, and Step 4's drift sensitivity analysis is therefore the
  only available treatment, not an optional robustness check.** Three independent routes to a
  fitted scale have now closed: joint MAP (exactly invariant, by construction), the per-observer
  marginal, and the shared marginal. Step 4's acceptance criterion "era-wide drift sensitivity
  ... reported" is the right design and should be treated as load-bearing.

  **What that declaration costs was measured after this report, and it is not small.** The ridge
  removal pins `log σ_o` at the declared value, so the declaration is now the model rather than a
  prior the fit can slide along: sweeping `μ_σ` from −5 to 0 moves the series mean by **68%**
  ([02](step-3-02-results.md) §3, refit 2026-12-03). **Qualified on 2026-12-04**
  ([15](step-3-15-the-drift-scale.md)): both endpoints of that sweep are values the cited source
  rejects, and four arms inside the defensible range `[−3, −1.5]` span **9.71%** against a plain
  refit's **9.28%**, so inside that range the number is a bound rather than a lever. And the scale
  itself is no longer only declared — 1,506 overlapping observer pairs measure it at **−3.42**,
  with no model fit in the estimator, which gives the declaration the empirical basis this report
  had to conclude without. Read together with this report's own finding,
  that is the uncomfortable position Step 4 inherits — a parameter that **moves the answer by a
  third**, that the data cannot choose, and about which the one instrument that gives a sharp
  answer gives a *wrong* one. The sensitivity analysis is not a robustness check appended to a
  result; it is part of the result.
- **The marginal likelihood is an actively misleading instrument for the drift scale.** It is not
  weak or flat — it is confident and wrong, selecting `sigma ≈ exp(-2)` on a world with zero
  drift, with the peak 13-60 nats clear of the grid point 0.8 log-units away. Step 4 plans tempered SMC for
  marginal likelihoods and model comparison; **that machinery should not be used to select a
  drift scale**, and if it is used for anything adjacent, this is the measured precedent for
  checking it against a null world first.
- **The drift block invents drift on a drift-free world, and marginalizing does not fix it.**
  The walk returns `d_eff` = 97.8 on both worlds — identical for a world with drift and one
  without — and recovers 0.161 where the truth is 0.000. Step 4 inherits this detection layer,
  so its PPC suite should include a drift-null check as a first-class test.

## Provenance

| | |
|---|---|
| Branch / commit | `step-3-marginal-scale`, this commit |
| Environment | `gn-next-gen`, JAX 0.12.1, `JAX_PLATFORMS=cpu`, float64 enabled |
| Profiles | `scripts/profile_marginal_scale.py` → `data/step3_marginal_profile.csv` (96 points), `_peaks.csv` |
| Toy decomposition | `scripts/profile_toy_marginal_decomposition.py` → `data/step3_marginal_toy_decomposition.csv` |
| Laplace validation | `scripts/validate_laplace_marginal.py` → `data/step3_laplace_validation.csv`, `data/step3_laplace_sweep.csv` |
| Figures | `scripts/make_step3_marginal_figures.py` → `figures/step-3/f67–f69`, both modes |
| Fitted cells (not measured) | `outputs/step3/small_scale/*/seed-*/marginal.json`, 7 cells |
| Compute | under 2 h wall, single process, `taskset`-pinned to ≤8 cores |
| Raw data / legacy | untouched; `git status -- data/raw legacy` clean. The branch's `data/raw` diff against `main` is the pre-existing `gn_published_series_2026-11` acquisition (commit `2ff294b`, 8 `MANIFEST.csv` rows), which is the new-folder exception |
| Firewall | ADR-002 respected: no isotope, aurora or proxy input anywhere. No SILSO in any path (ADR-003) |
| ADR-007 | nothing here is a claim that any method is better than another |
