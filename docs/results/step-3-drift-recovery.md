# Step 3, out-of-band: what the drift block recovers, and what a gain is worth

**Plan:** [`docs/plans/step-3-drift-recovery.md`](../plans/step-3-drift-recovery.md)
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

**The block recovers about a third of the drift and invents about as much again.** On S9 the fitted
slope is 0.347, so of a true median range of 0.363 the fit returns about 0.126 as signal, while the
residual scatter around that line has a median of 0.090. Roughly **58% of the recovered trajectory
is real and 42% is invented** — on a world whose drift is 1.75× the generator's nominal scale, which
is more drift than the default world carries.

Two things follow without needing the rule resolved:

- **"Remove the drift block" is no longer supported by the evidence.** ρ = 0.32 against a null sd of
  0.038 is not a weak signal; the block is tracking the realized walk, not just its average scale.
  The earlier S7-only result showed over-fitting, which is a different thing from carrying no
  information, and this is the measurement that separates them.
- **Neither is "the block is fine".** A 0.35 attenuation and a comparable invented component mean
  any per-observer acuity trajectory this model publishes is roughly a third signal by amplitude.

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
