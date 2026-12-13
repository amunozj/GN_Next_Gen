# Step 3, out-of-band: what the drift block recovers, and what a gain is worth

*Renumbered 2026-12-13 — this report was **08**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 09 of 13 in the Step 3 sequence.** The sealed-truth measurement
> ([08](step-3-08-benchmark-truth.md)) had shown the drift block over-fitting a drift-*free* world,
> which leaves open the different question of whether it carries any information at all — and it had
> priced its verdict against a Wilks expectation that a pairwise composite likelihood does not
> satisfy. This answers both on the one kind of world where the answer is checkable. The block
> **does** track real drift (partial ρ = **0.32** against a null of 0.04) but recovers only
> **35%** of its amplitude, which lands the pre-committed rule in its middle band; and the composite
> correction the last report asked for was built and shows that **no likelihood-ratio pricing of the
> drift block is valid until the fit reaches a mode** — the same correction on two seeds of one
> scenario differs 2,700-fold. **Both halves stand**, though the 35% is itself a convergence
> artifact per [10 §2](step-3-10-where-the-gain-lives.md), and §5's implication is retracted in
> place. Start from [the reading guide](step-3-00-reading-guide.md) or
> [the surviving claims](step-3-02-results.md); this is the detailed record behind the recovery
> measurement and the mode precondition.

> **Corrected 2026-12-03.** §2 reported "roughly **58%** of the recovered trajectory is real and
> **42%** is invented". That did not follow from its own inputs — 0.126 + 0.090 = 0.216 where the
> measured median recovered range is 0.1723, so it added a fitted amplitude to a residual scatter
> and normalized by neither measured quantity — and it was carried onward two incompatible ways.
> **The share is withdrawn**, here and in §6 and the roadmap ledger. The attenuation slope (0.347,
> intercept 0.080), the partial ρ (0.322), the invented residual median (0.090) and the recovered
> and true medians (0.172, 0.363) are unchanged, each reproduces from
> `data/step3_drift_recovery.csv`, and each is now reported in its own units. See
> [the audit](step-3-14-logical-audit.md) F1.

**Plan:** [`docs/plans/step-3-09-drift-recovery.md`](../plans/step-3-09-drift-recovery.md)
**Branch:** `step-3-drift-identifiability` · **Date:** 2026-11-29

> **One positive result and one negative one.**
> The drift block **does** track real drift — partial ρ = **0.32** against a null of 0.04 — but
> recovers only **35%** of its amplitude and invents nearly as much again, which lands the recovery
> rule in its **middle band: report and re-plan**. Separately, the composite-likelihood correction
> the last report asked for was built, and it shows that **no likelihood-ratio pricing of the drift
> block is valid until the fit reaches a mode**: the same correction on two seeds of one scenario
> differs 2,700-fold. The misspecification verdict of 2026-11-28 is therefore neither confirmed nor
> overturned — its denominator is unsound for a second, independent reason.

This answers the question the last report left open — *does the block carry information, or only
over-fit?* — on the one kind of world where the answer is checkable, and it closes Step 3 spec open
questions 2 (drift prior and its sensitivity) and 3 (correction method for the composite
likelihood), the second in the negative.

Nothing here re-releases a series, and Step 4 stays held.

---

## 1. The experiment

S7 and S9 are the **same two seeds**: the same ~355 observers, the same observing days, the same
anchor. They differ in one generator setting, `drift_scale` 0.0 against 1.75, so the pair is a
controlled comparison rather than two measurements. S9 is the representable replacement for S8,
whose truth left the model's acuity clip on 5–7% of station-days and which is retired as a
monotonicity arm.

![Left: recovered against true per-observer drift range for 705 observers, with S7's zero-truth column in amber at the origin, a dotted 1:1 line, and a fitted red line of slope 0.35 lying well below it. Middle: two bars, raw Spearman 0.76 and partial 0.32, against dashed decision thresholds at 0.40 and 0.10. Right: the free-minus-pinned gain for each seed, with S7 taller than S9 on both.](figures/step-3/f57_drift_recovery_light.png)

**Figure f57** — the left panel is the result: real drift is recovered, but every point sits below
the 1:1 line a faithful block would lie on, and the amber column at true = 0 is the floor of
invented drift that S7 established. The middle panel is the pre-committed rule being read, and shows
why the **partial** correlation is the statistic and not a refinement of one: the raw 0.76 is mostly
the shared trend with career length, which both quantities have. The right panel is the surprise of
§3.

| | S7 (`drift_scale` 0) | S9 (`drift_scale` 1.75) |
|---|---:|---:|
| true drift range, median | **0.0000** | 0.3633 |
| recovered range, median | 0.1370 | 0.1723 |
| Spearman, recovered vs true | undefined | 0.7555 |
| **partial ρ, net of career length** | undefined | **0.3218** |
| attenuation (slope of recovered on true) | undefined | **0.3473** |
| invented residual, median | 0.1370 | 0.0896 |

n = 705 observers pooled over both seeds, anchor excluded.

## 2. The recovery rule, read

| partial ρ | reading | what follows |
|---|---|---|
| ≥ 0.40 | the block tracks the realized drift | keep drift; fix the estimator |
| ≤ 0.10 | no usable per-observer signal | removal on the table |
| **0.10–0.40** | **← 0.322 lands here** | **report the attenuation and re-plan** |

The thresholds were fixed before the measurement and the outcome is the middle row, so this report
does not choose between the other two. What it can say is what the middle means quantitatively.

**The block recovers about a third of the drift's amplitude, and invents a comparable amount.** On
S9 the fitted slope of recovered on true drift range is **0.347** (intercept 0.080), so a true range
enters the fit attenuated to about a third of itself; the residual scatter about that line has a
median of **0.090**, against a measured median recovered range of **0.172** and a true median of
**0.363**. Partial ρ is **0.322**. That is on a world whose drift is 1.75× the generator's nominal
scale, which is more drift than the default world carries.

**Each of those is reported in its own units, and deliberately not combined into a share.** An
attenuation slope and a residual scatter do not partition a trajectory: this section used to add
them (0.126 + 0.090) and normalize by a total that is neither of the measured quantities, giving a
"58% real, 42% invented" split that does not follow from its own inputs — 0.216 is not the 0.172
that was measured. The slope and the residual are the result; the share was arithmetic laid on top
of it.

Two things follow without needing the rule resolved:

- **"Remove the drift block" is no longer supported by the evidence.** ρ = 0.32 against a null sd of
  0.038 is not a weak signal; the block is tracking the realized walk, not just its average scale.
  The earlier S7-only result showed over-fitting, which is a different thing from carrying no
  information, and this is the measurement that separates them.
- **Neither is "the block is fine".** A 0.35 attenuation slope and a residual scatter of comparable
  size mean any per-observer acuity trajectory this model publishes is attenuated to roughly a third
  of the amplitude it should have, with invented structure of the same order laid over it.

## 3. The gain gets *smaller* when the drift is real

The free-versus-pinned gain `Δ` is what the last report measured on S7 and read as misspecification.
Measured on S9, where there is real drift for the block to explain, it **falls** on both seeds:

| seed | Δ on S7 (no drift) | Δ on S9 (real drift) | change |
|---|---:|---:|---:|
| 20268122 | 1,140,401 | 715,551 | **−37%** |
| 20268123 | 5,130,671 | 3,350,868 | **−35%** |

If the gain were the block responding to drift, adding drift should raise it. It does the opposite,
consistently, on a paired design. The most economical reading is that most of `Δ` is not about drift
at all — which is consistent with §4, where the gain turns out to be priced against the wrong
expectation by two orders of magnitude.

**One confound, declared rather than discovered.** S7 and S9 differ in *two* ways, not one:
`_scale_drift` clears documented breaks at factor 0 and keeps them at 1.75, so S7 has no breaks and
S9 has them. Breaks enter through a separate `BREAK_SCALE` branch of the projection, so they are
separable in principle; they are not separated here.

**S9's projection is not readable, by design.** 0.88% of its station-days lie outside the model's
acuity clip, so `theta_from_truth` reports `n_clipped > 0` and refuses to call the projection
representable. That flag does not touch `Δ` or the recovery statistics, both of which are computed
from the fitted slots and the sealed thresholds directly.

## 4. The gate's expectation cannot be corrected at a point that is not a mode

`d_eff / 2` is a **Wilks** expectation, and this objective is a pairwise composite likelihood that
scores each observer-day 18.3 times, so the right denominator is the Godambe `tr(J (H+P)⁻¹)`. The
last report flagged this as the one cheap thing that would sharpen its verdict. It was computed. It
does not sharpen anything, and the reason is worth more than the number would have been.

![Left: on a log axis, two nearly equal grey Wilks bars for seeds 8122 and 8123, beside two blue Godambe bars that differ by three orders of magnitude, annotated 75x and 201,510x. Right: ratios of seed 8123 to seed 8122 on a log axis, with the Godambe inflation at 2,688x in red and the three mode indicators between 1.8x and 3.6x in blue.](figures/step-3/f58_godambe_expectation_light.png)

**Figure f58** — the same correction, applied to two seeds of the *same* scenario, differs by three
orders of magnitude. Each bar is stable to a few percent across 200 and 800 resamples, so this is
not Monte Carlo noise: `tr(J)` genuinely differs **2,700-fold** between two worlds that differ only
in their seed. The right panel is the diagnosis and its limit — every distance-from-a-mode indicator
is worse on the runaway seed, but by only 1.8× to 3.6×, against 2,688× in the correction.

| | seed 20268122 | seed 20268123 |
|---|---:|---:|
| `d_eff` (Wilks) | 2,942.5 | 2,392.3 |
| `d_eff_godambe` | 220,612 | **482,074,686** |
| inflation | 75.0× | **201,510×** |
| stability across B = 200 → 800 | 0.5% | 2.6% |
| `grad_max` at the fit | 22,242 | 39,749 |
| `d_eff_raw − d_eff` (clamp work) | 357 | 1,288 |
| non-positive directions | 344 | 807 |
| low-count rows, via Kernel B | 12.4% | 34.1% |
| what the optimizer reported | `ABNORMAL` | `CONVERGENCE` |

**The conclusion is a negative one, and it is not that the correction is large.** It is that neither
expectation is defined at these points. A likelihood-ratio statistic prices a gain against the
curvature at a *stationary* point; the gradient here is still tens of thousands of nats. Wilks
survives the violation only cosmetically — `d_eff` is a dimension, bounded by construction between 0
and the block size, so it cannot report that anything is wrong. The Godambe trace is unbounded, so
it does.

Three consequences follow.

1. **The misspecification verdict published on 2026-11-28 is neither confirmed nor overturned.** The
   pre-commitment was that a Godambe correction supersedes Wilks and the same 10×/100× thresholds are
   re-read against it. There is no usable corrected number to re-read: one seed gives 10.3× and the
   other 0.02×, which are different rows of the rule. **The honest status of that verdict is that its
   denominator is unsound, by a second and independent argument to the one already recorded.**
2. **The convergence precondition is back, and it is now load-bearing for a different reason.** The
   ridge-removal plan set `n_nonpositive == 0` as a gate and the last report argued it might be
   unmeetable. Whether or not it is, *no likelihood-ratio pricing of the drift block is valid until
   the fit reaches a mode* — not the gate's `Z`, not `Δ`, and not the corrected version of either.
3. **`CONVERGENCE` from L-BFGS-B does not mean stationary.** Seed 20268123's optimizer reported
   `CONVERGENCE: RELATIVE REDUCTION OF F`, and it is the seed that is *further* from a mode on all
   four indicators. The message is about step size, not about the gradient. The last report noted
   that the clean-exit world had the larger `Δ` and called it suggestive; this is the mechanism, and
   it removes that observation's force as evidence against the optimizer reading.

**What was built is sound and stays.** `clustered_score_variance` and `godambe_effective_dimension`
reduce to the Wilks quantity exactly when `J = H_data`, are pinned by unit tests at multiplicities
m ∈ {1, 4, 9, 25}, and the `μ > 1` support is the same one `d_eff` counts on. The machinery is
correct; the point it was asked to evaluate is not a mode.

## 5. The ensemble's covariance leaves the drift block out, and that is the coverage miss

> **Correction, 2026-11-29.** This section's measurement stands; the implication drawn from it in §6
> -- "put the drift block in the ensemble's covariance" -- does **not**. Statistics already on disk
> for all 663 scored cells say the failure is a *shape* defect: NetCal's `pit_ks` is 0.324 against
> its own 0.074 critical value, while CEA17 reaches 0.136 against its own 0.092 on the same worlds
> with the same CRPS (0.434
> against NetCal's 0.436) at 1.7x less width. Adding the drift block here made **CRPS worse** on both
> worlds, and the pooled arm already over-covers at 50% and already fails the width bar. See
> [step-3-10-where-the-gain-lives.md](step-3-10-where-the-gain-lives.md) §4.

`calibrate_network` builds its sandwich over `level_block_indices(layout)` alone
(`models/network.py:2063`), so all ~4,170 drift parameters sit **outside** the covariance the
released ensemble is drawn from. An omitted block cannot widen an interval, which makes it a
concrete candidate for interval coverage failing at the tails — a Step 3 acceptance criterion.

Measured on two worlds, holding everything else fixed — same `theta`, same `static`, same seed, same
1,000 draws, the same `scoring.align` and `scoring.uncertainty_scores` the criterion uses. The only
difference is which parameters are allowed to carry uncertainty.

| world | covariance | n indices | 50% | 68% | 90% | 95% | width₉₀ |
|---|---|---:|---:|---:|---:|---:|---:|
| S7 20268122 | levels (production) | 355 | 0.288 | 0.418 | 0.549 | 0.654 | 0.97 |
| S7 20268122 | **levels + drift** | 4,525 | 0.647 | 0.745 | **0.863** | **0.922** | 3.74 |
| S9 20268122 | levels (production) | 354 | 0.275 | 0.327 | 0.379 | 0.425 | 0.91 |
| S9 20268122 | **levels + drift** | 4,523 | 0.641 | 0.745 | **0.922** | **0.941** | 4.00 |

Deviation from nominal, against the criterion's ≤ 0.10 tolerance:

| world | covariance | 50% | 68% | 90% | 95% |
|---|---|---:|---:|---:|---:|
| S7 | levels | −0.212 | −0.262 | −0.351 | −0.296 |
| S7 | levels + drift | **+0.147** | +0.065 ✓ | −0.037 ✓ | −0.028 ✓ |
| S9 | levels | −0.225 | −0.353 | −0.521 | −0.525 |
| S9 | levels + drift | **+0.141** | +0.065 ✓ | +0.022 ✓ | −0.009 ✓ |

**The omitted block is the tail miss.** On both worlds, 68%, 90% and 95% go from failing by 0.26–0.53
to passing, and the two worlds agree to within 0.06 at every level. Intervals widen about 4×
(width₉₀ 0.91–0.97 → 3.74–4.00), which is where that coverage comes from. Note the sandwich was
already inflating heavily in both arms — `median_inflation` 11.0–15.7 — so this is the drift block
adding *width*, not the correction working harder.

**And it over-corrects in the middle.** 50% coverage lands at 0.64, failing by +0.14 in the other
direction on both worlds. Too wide at the centre and right in the tails is the signature of a
distribution with the wrong *shape* rather than the wrong scale — a Gaussian interval drawn around a
parameter set whose posterior is not Gaussian. That is a different defect from the one this section
closes, and it is not addressed here.

**Scope, stated plainly.** This is a diagnosis on **two worlds and one method**, not a re-scoring of
the benchmark. It does not say what the pooled criterion (0.610 / 0.698 / 0.801 / 0.831) would
become — those numbers are pooled over scenarios and methods this experiment does not touch, and
their levels-only arm over-covers at 50% where these worlds under-cover. What it does establish is
that the block is large enough to matter and that its omission is not a rounding error.

## 6. What this changes

- **Do not remove the drift block.** §1 measures real recovery (partial ρ = 0.32, attenuation 0.35)
  on a world where there is drift to recover. The earlier S7-only result showed over-fitting, which
  is a different thing from carrying no information.
- **Do not leave it as it is either.** The invented residual has a median of 0.090 against a
  recovered median of 0.172, and the rule's middle band is a genuine "re-plan", not a pass.
- **Put the drift block in the ensemble's covariance.** §5 is the strongest single result here and
  it touches a failing acceptance criterion. The change is one index set; the cost is a Hessian over
  ~4,500 rather than ~355 indices, about 40 minutes per world.
- **Reaching a mode is the blocker for every likelihood-ratio statement about drift** — the gate's
  `Z`, `Δ`, and any correction of either (§4). It is no longer one precondition among several.
- **Marginalizing ζ rather than profiling it** remains the leading candidate fix for §1's attenuation
  and §4's non-stationarity at once, and remains unbuilt and gated.

Deliberately **not** concluded: nothing here says anything about the real 1610–2010 record. S7 and S9
are synthetic worlds, and what they establish are properties of the model, the objective and the
estimator.

## 7. Reproducing

```bash
conda activate gn-next-gen
python scripts/run_benchmark_truth.py --scenario S9           # ~3.5 h, two worlds, CPU
python scripts/analyse_drift_absorption.py --scenario S7 S9
python scripts/godambe_drift.py --scenario S7 --bootstrap 200 800   # ~50 min, no refit
python scripts/coverage_with_drift.py --scenario S7 S9 --seeds 20268122  # ~80 min
python scripts/make_step3_drift_recovery_figures.py
```

Committed numbers: [`step3_drift_recovery.csv`](data/step3_drift_recovery.csv),
[`step3_godambe.csv`](data/step3_godambe.csv),
[`step3_coverage_with_drift.csv`](data/step3_coverage_with_drift.csv),
[`step3_benchmark_truth.csv`](data/step3_benchmark_truth.csv),
[`step3_drift_absorption.csv`](data/step3_drift_absorption.csv). Per-world objective ladders, fitted
slots, Hessians and the per-direction Godambe decomposition stay in git-ignored `outputs/step3/`.

**Lineage.** Sunspot-only. No isotope, aurora or proxy input anywhere (ADR-002); no SILSO in any
calibration path (ADR-003). Sealed truth is read only by `benchmark/projection.py` and by scripts,
which `tests/test_benchmark_blindness.py` keeps out of `models | inference | baselines | graph`.
