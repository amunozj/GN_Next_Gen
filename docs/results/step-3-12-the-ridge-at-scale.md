# The ridge at benchmark scale: 11× at 30 observers is not 11× at 355

*Renumbered 2026-12-13 — this report was **11**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 12 of 13 in the Step 3 sequence.** [11](step-3-11-the-ridge.md) demonstrated an 11×
> reduction in the level↔drift ridge's condition number from re-centring each career's drift on its
> own mean — on 30-observer worlds, at a genuine mode. The open question was whether 11× at 30
> observers is 11× at ~355, where the ridge is longer and the overlap graph sparser, and it could
> only be settled by **fitting**, since the curvature measurement that produced the 11× is not
> estimable at benchmark scale. This fitted the centred arm on all four benchmark worlds and read
> the pre-committed rule. **It does not carry:** `mode_grad_max` went 0.33× (worse) and 1.70×
> (inside the no-effect band), nothing is 10×, and on the null world the centred arm invents **70%
> more** drift than the walk. **The coordinates route closes**, and this stands. Start from
> [the reading guide](step-3-00-reading-guide.md) or [the surviving claims](step-3-02-results.md);
> this is the detailed record behind the fourth closed route.

> **Corrected 2026-12-03 — four items, the closure unaffected.** §3 applied the unchanged
> ≤10×/>100× rule and reported "misspecification", and f65's caption named a "100× misspecification
> floor". **That reading had been withdrawn two days before this report** by
> [10 §3](step-3-10-where-the-gain-lives.md), on the same ground §2 here states — every statistic in
> f64 is defined at a non-stationary point. Both now say so and are explicitly for continuity, not a
> live diagnosis. Three smaller items, all fixed in place: "it stopped *later* **everywhere** — more
> iterations on three of four cells" contradicted itself (wall time is longer on all four, iterations
> on three of them); "the two cells where re-centring lowered `grad_max` by more than 2×" was one
> cell, not two, since the other `CONVERGENCE` cell is this report's own 1.70×; and §4's walk column
> runs over n = 574 against the same arm's n = 705 in [08 §3](step-3-08-benchmark-truth.md), which is
> the breakdown's three-year career floor and now says so. See
> [the audit](step-3-14-logical-audit.md) H1, N3, N4, N7.

**Branch** `step-3-drift-identifiability` · **Plan** [step-3-12-the-ridge-at-scale.md](../plans/step-3-12-the-ridge-at-scale.md) ·
2026-12-01 · CPU, `JAX_PLATFORMS=cpu`

## The short version

Re-centring each observer's drift on their career mean cuts the worst level↔drift section's condition
number **11×** on 30-observer worlds, at identical free parameter count and no loss of drift recovery
([the ridge](step-3-11-the-ridge.md)). This fitted that same change on all four benchmark worlds, ~355
observers each, and read the pre-committed rule.

**It does not carry.** The rule was read on the S7 pair — the null world, where the generator gives
every observer a fixed acuity for life — and it returns *worse*.

| S7 cell | walk `mode_grad_max` | re-centred | factor | rule's reading |
|---|---:|---:|---:|---|
| seed 20268122 | 22,242 | **66,677** | **0.33×** | worse — further from a mode |
| seed 20268123 | 39,749 | **23,429** | 1.70× | inside the 2× no-effect band |

The rule requires both seeds. Its joint reading is **"worse: re-centring moved the fit further from a
mode"**, and even on the generous seed the move is smaller than the walk's own seed-to-seed spread.
Nothing here is 10×.

Three things stop this being an artefact of the arm, and each is a separate measurement:

- **It is not that the centred arm stopped early.** It ran *longer* on every cell — 2,154–5,292
  iterations against the walk's 687–4,400, and 1.8× to 29× the wall time. On S7/20268122 it spent
  1.8× the time to reach both a higher gradient **and** a lower likelihood (Δ 1,140,401 → 903,562).
- **It is not that re-centring crippled the drift block.** The anti-trap passes, with room: on S9 the
  centred arm's partial Spearman against true drift is **0.376** (walk 0.322, floor 0.25) and its
  attenuation slope **0.394** (walk 0.347, floor 0.25). It recovers real drift slightly *better*.
- **It is not that `d_eff` moved underneath the ratio.** Here `d_eff` is nearly invariant — 2,942 →
  2,936 and 2,392 → 2,382, −0.2% and −0.4% — unlike the −4.30% it moved on the small worlds. Δ and
  the ratio are therefore reading the same thing.

What the two arms *do* agree on, on the one world where the truth is known exactly, is the wrong
direction: on S7 the generator's drift is the zero vector, and the centred arm invents a median
**0.233** in log acuity against the walk's **0.137** — **70% more**, at every career length.

**The coordinates route closes.** Per the plan, this stops at the report: nothing is shipped, the
benchmark grid is not re-scored, and per ADR-007 no claim is made that either arm is better. The open
item becomes the optimizer/marginalization route, not a change of parameterization.

## 1. What was fitted, and what was reused

One `fit_netcal` per cell with `drift_model="centred"`, under the configuration
`run_benchmark_truth._arm_config` already fixes for the walk — `bounded`, `settle`, `ftol=0.0`,
`n_outer=3`, `maxiter=4000`, `drift_spectrum=True`, `drift_settle=True` — so a difference between the
arms cannot be a difference of budget. Four cells: S7 (`drift_scale = 0`) and S9 (1.75× drift), two
seeds each.

**The pinned arm was not refitted, and the reuse is proved rather than assumed.** Under
`freeze_drift=True`, `_unpack` zeroes `zeta`, so `innovation` is zero and `cumsum` is zero; both
`− cumsum[run_start]` and `− career_mean(cumsum)` then return zero. The two drift models are the
*same function*, with the same bounds, the same starting vector and the same (empty)
`drift_block_indices`. That is checked two ways, and either failing stops the script:

- `tests/test_network_model.py::test_a_frozen_drift_block_makes_the_two_models_the_same_function` —
  bit-identity of `log_rate_ratio`, `log_prior`, `composite_loglik`, `parameter_bounds`,
  `initial_parameters` and `drift_block_indices`, **plus** a guard that the *unfrozen* models differ,
  so the test cannot pass for a build where `drift_model` stopped doing anything;
- a run-time check that the saved pinned `theta` gives **exactly** the same objective under both
  frozen layouts, and that the centred fit's `(slot_station, slot_year)` grid matches
  `pinned/slots.parquet`.

So both arms are measured against literally the same null, not two independently-converged ones —
which also saved four ~40-minute fits.

The truth projection needed one line. `projection.theta_from_truth` inverted a target trajectory with
`level = own[0]`, the walk's run-start pinning, hardcoded; the centred inversion anchors at
`own.mean()`. The function's own round-trip assertion is the proof, and
`tests/test_benchmark_projection.py` pins it on S9, where the two anchors genuinely differ. (The
innovations are *not* bit-identical across the two anchors, as first claimed: `np.diff` is
translation-invariant in exact arithmetic, and subtracting a different constant first perturbs the
last bit. They agree to ~5e-15, and the test pins 1e-12.)

**These changes are additive, demonstrated not asserted.** `run_benchmark_truth.py --report` at the
default `--drift-model walk` reproduces the committed `step3_benchmark_truth.csv` at the same md5,
and `analyse_drift_absorption.py` with no `--arm` reproduces its four committed CSVs byte-identical.

## 2. Distance from a mode

![Three panels comparing the walk and re-centred arms on four benchmark cells: joint gradient at the fit with no-effect bands, non-positive curvature directions as paired bars, and drift-block gradient before and after the settle pass](figures/step-3/f64_scale_mode_light.png)

**Figure f64** — Left: the joint `max|∇|` each arm stopped at, one connected pair per cell, with the
grey band marking a factor of 2 either side of the walk (the no-effect band) and the dashes marking
10× below it — the level a pass required. **No orange point reaches a dash; on S7/20268122 it moves
the wrong way, and on three of four cells it lands inside the band.** Middle: the number of
non-positive curvature directions in the drift block is essentially unchanged (344→363, 807→795,
361→381, 963→961), so re-centring did not convert a saddle into a basin. Right: the drift block's own
gradient, with the post-`drift_settle` value marked; the one large fall, S9/20268122's 45,419 → 773,
is not accompanied by a fall in the joint gradient, which is 13,410 → 12,014.

Every statistic in f64 is defined at a non-stationary point. That is the whole reason this experiment
exists: the canonical-correlation measurement that produced the 11× cannot be run here at all — on
these four cells it returns ρ = 3.60–5.28 with ~99% of each block's curvature non-positive, the third
instrument to fail on the same missing precondition after the Godambe expectation and the 2×2
factorial's curvature identity ([the ridge](step-3-11-the-ridge.md) §8).

The full table, from `docs/results/data/step3_centred_arm.csv`:

| cell | arm | `mode_grad_max` | drift `∇` | non-pos. | clipped | iters | wall s | optimizer message |
|---|---|---:|---:|---:|---:|---:|---:|---|
| S7 / 20268122 | walk | 22,242 | 2,842 | 344 | 0 | 4,400 | 4,959 | ABNORMAL |
| | centred | **66,677** | 6,336 | 363 | 0 | 5,292 | 8,891 | ABNORMAL |
| S7 / 20268123 | walk | 39,749 | 5,371 | 807 | 0 | 779 | 3,380 | CONVERGENCE |
| | centred | **23,429** | 3,157 | 795 | 0 | 2,349 | 11,597 | ABNORMAL |
| S9 / 20268122 | walk | 13,410 | 45,419 | 361 | 15 | 3,086 | 580 | ABNORMAL |
| | centred | **12,014** | 773 | 381 | 15 | 2,428 | 6,198 | ABNORMAL |
| S9 / 20268123 | walk | 619,287 | 175,825 | 963 | 13 | 687 | 404 | CONVERGENCE |
| | centred | **91,693** | 12,946 | 961 | 14 | 2,154 | 11,771 | ABNORMAL |

Two readings of this table, and the second is weaker than it looks.

**R4 is excluded in the strongest form.** The pre-committed risk was that `grad_max` moves only
because the centred arm stopped earlier. It stopped *later*: **1.8× to 29× the wall time on all
four** cells, and more iterations on three of the four (S9/20268122 ran 2,428 against the walk's
3,086). On S7/20268122 it is worse on both axes at
once: a 3× higher gradient and a Δ that is 21% *lower*, after 1.8× the compute. There is no budget
story that rescues that cell.

**The seed pattern is suggestive and not evidence.** The two cells where re-centring lowered
`grad_max` **at all** are exactly the two where the walk terminated on its own convergence test
(`RELATIVE REDUCTION OF F <= FACTR*EPSMCH`), and the two where it did not are the two where the walk
terminated abnormally. Only one of the two falls by more than 2×, S9/20268123 at 6.75×; S7/20268123
falls 1.70×, which this report places *inside* the 2× no-effect band and calls the generous seed. That is n = 2 against n = 2, perfectly confounded with seed, and it is
recorded here as a lead rather than a finding. S9/20268123's 6.75× fall is from 619,287 — a value
that is itself 46× its twin seed's, which is why the plan stated in advance that S9 cannot carry the
rule.

## 3. The excess-fit statistic, with its parts drawn separately

![Three panels: the nat gain over the re-maximized null, the effective dimension, and their ratio against the 10x and 100x thresholds, each comparing the walk and re-centred arms across four cells](figures/step-3/f65_scale_excess_light.png)

**Figure f65** — Δ, `d_eff` and the ratio in that order, because the ratio moves when either part
moves. Left: the gain over the re-maximized null disagrees in direction between the two S7 seeds —
down 21% on 20268122, up 20% on 20268123. Middle: `d_eff` barely moves at all here (−0.2% and −0.4%
on S7), so unlike the small worlds the ratio is not being driven by its denominator. Right: every
cell stays far above the 100× floor that the rule used to read as misspecification under both arms —
a reading withdrawn in [10](step-3-10-where-the-gain-lives.md) §3 and drawn here to show that
re-centring does not move it. S9 is drawn open because a large ratio there is partly *correct*
recovery and the noise-absorption rule does not apply.

The honesty clause was fixed in advance because `d_eff` is **not invariant** under re-centring: it
fell 4.30% on the small worlds while Δ moved +0.06%, which is why the small-world arm failed half its
own criterion. On the benchmark worlds it happens to be nearly invariant, so Δ and the ratio agree.
That is a fact about these four cells, not a general property, and Δ and `d_eff` are still reported
separately in every row above.

The confirmatory reading — `run_benchmark_truth.verdict`'s unchanged ≤ 10× / > 100× rule, applied to
the centred S7 ratios — returns **"misspecification"**, with both readings of Δ agreeing, exactly as
it does for the walk. Re-centring changes nothing about that diagnosis.

**That diagnosis does not stand, and is reported here only for continuity.** The misspecification
reading of this statistic was **withdrawn on 2026-11-29** in
[10](step-3-10-where-the-gain-lives.md) §3, on the ground that the ratio is not interpretable at a
non-stationary point — which is §2's own premise above: every statistic in f64 is defined at a
non-stationary point. What the rule still establishes is that re-centring does not change where the
statistic lands, which is this section's actual question. Per ADR-007 this is a diagnosis on four
worlds either way, not a claim that either arm is the better method.

## 4. What the drift block did with the freedom

![Two panels: an ECDF of per-observer recovered drift range on the null world against a truth of exactly zero, and a scatter of recovered against true drift on the drifting world with both attenuation slopes](figures/step-3/f66_scale_recovery_light.png)

**Figure f66** — Left, the null world: S7's generator gives every observer a fixed acuity, so the
truth is the dashed line at exactly 0 and every unit of spread is invented. **The re-centred curve
lies entirely to the right of the walk's** — median 0.233 against 0.137. Right, the drifting world:
recovered against true per-observer drift, with both fitted attenuation slopes and the unbiased
diagonal. The re-centred arm sits slightly closer to the diagonal (0.394 against 0.347), which is
what clears the anti-trap.

The S7 result is the cleanest statement in this report, because it needs no expectation, no
stationary point and no curvature — the truth is a vector of zeros and the statistic is a median.
Broken out by career length (`step3_drift_absorption_walk_centred.csv`):

| career years | walk invented | re-centred invented | n |
|---|---:|---:|---:|
| 3–5 | 0.084 | **0.131** | 158 |
| 5–8.2 | 0.135 | **0.225** | 72 |
| 8.2–15 | 0.224 | **0.324** | 121 |
| 15–23 | 0.245 | **0.389** | 112 |
| 23–103 | 0.408 | **0.507** | 111 |
| log-log slope | 0.603 | **0.503** | 574 |

The breakdown covers **574 of the 705** observers: the bins start at three years
(`min_years = 3` in `step3_drift_absorption_walk_centred.csv`), because a shorter career has too few
years to place on a log-log slope. The pooled medians quoted elsewhere, including the 0.137 and
0.233 above, are on all 705.

The centred arm invents more at every length. Its growth slope is *closer* to the random walk's 0.5 —
which is the shape the prior expects — but it reaches that shape by inventing more in short careers,
not less in long ones. A smaller slope over a uniformly higher curve is not an improvement.

**The anti-trap, and it had the power to veto.** `drift_excess_fit`'s own docstring names the trap: a
centred parameterization could return a flattering Δ by making the drift block unable to express
drift at all. It did not.

| S9 | walk | re-centred | floor |
|---|---:|---:|---:|
| partial Spearman, net of career length | 0.322 | **0.376** | ≥ 0.25 |
| attenuation slope | 0.347 | **0.394** | ≥ 0.25 |
| invented residual median | 0.090 | 0.150 | — |

Both pass with room, and both move the right way. The residual moves the wrong way, consistently with
S7. So the centred arm is not a flattened arm that bought its numbers by doing nothing: it recovers
real drift marginally better **and** invents more where there is none, which is a coherent picture of
a block with slightly more freedom, not less.

## 5. The rule, and what it decides

Pre-committed in the plan and in code (`run_benchmark_truth.GRAD_MAX_BROKEN = 10.0`,
`GRAD_MAX_NO_EFFECT = 2.0`, `RECOVERY_VETO_* = 0.25`), read on the S7 pair only:

| `mode_grad_max`, **both** S7 seeds | reading | consequence |
|---|---|---|
| falls ≥ 10× | the ridge was the obstruction at scale | ship it and re-score |
| falls 2–10× | partial — one obstruction among others | report and re-plan |
| within 2× | the ridge is not the obstruction at scale | the coordinates route closes |
| **rises** | **worse** | **← measured: min factor 0.334** |

The 2× band is not arbitrary: it sits inside the walk arm's own 1.8× seed-to-seed spread on these two
cells (22,242 against 39,749), so anything smaller cannot be told apart from which seed was drawn.
The better of the two seeds returns 1.70×, inside that band.

**What this does and does not say.** It does not retract the 11×: that measurement stands, at a
genuine mode, on 30-observer worlds, where it was checked against zero excluded curvature and zero
movement across three decades of floor. It says the 11× **does not transfer** to ~355 observers, and
it says so on a diagnostic that exists at a non-stationary point, with the arm held to still
recovering real drift. The natural reading is that at 30 observers the level↔drift ridge was the
binding constraint, and at 355 it is one of several — the fit is far enough from a mode that removing
one near-flat direction out of a much longer, sparser overlap graph does not change where the
optimizer stops.

It also mildly disconfirms the premise underneath the whole coordinates programme. If the drift
block's over-fit were principally a geometry problem, a change of coordinates that provably flattens
the geometry at small scale should at least not make the null world's invented drift 70% worse. It
did.

## 6. What is now open

The remaining routes are the ones a change of parameterization cannot reach:

- **A better optimizer**, since the fit does not reach a mode and more iterations of L-BFGS-B are
  demonstrably not the answer — the centred arm spent up to 29× the wall time for this. Trust-region
  Newton-CG with the drift block's structure exploited, or Hessian preconditioning.
- **Marginalizing `ζ`** rather than optimizing it, with a stochastic log-determinant — which removes
  the question of where the drift block's mode is instead of looking for it.
- **The spectral prior** (route 2), priced at 3.9× alone and 36× composed on the small worlds. It is a
  new term in `log_prior` and `drift_block_indices`, not a change of coordinates, and so is not
  refuted by anything here. It is also untested at scale, and this report is the reason to test it at
  scale before believing its small-world number.

Out of scope and unchanged by this result: shipping `drift_model="centred"`, re-scoring the benchmark
grid, a hierarchical drift prior, changing the production covariance index set, Step 4.

## Provenance

| | |
|---|---|
| Fits | `outputs/step3/benchmark_truth/{S7,S9}/seed-{20268122,20268123}/centred/`, four cells, one process each |
| Null | reused from `.../pinned/`, exact-equality checked at run time |
| Tables | `docs/results/data/step3_centred_arm.csv`, `step3_drift_{absorption,absorption_scores,absorption_walk,recovery}_centred.csv` |
| Baseline | `docs/results/data/step3_benchmark_truth.csv`, `step3_drift_{absorption_walk,recovery}.csv`, unchanged and re-verified byte-identical |
| Figures | `scripts/make_step3_scale_figures.py` → `viz.network.scale_{mode,excess,recovery}_figure` |
| Firewall | sunspot-only; no isotope, aurora or proxy input; no SILSO in any calibration path (ADR-002, ADR-003) |
| Raw data | untouched by this work — `git status -- data/raw legacy` is empty. The branch's `data/raw` diff against `main` is the earlier `gn_published_series_2026-11` acquisition (commit 2ff294b, 8 `MANIFEST.csv` rows), which is the rule's new-folder-plus-manifest exception and predates this report |
