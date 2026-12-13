# Step 3, out-of-band: where the million nats live, and what happens at a real mode

*Renumbered 2026-12-13 — this report was **09**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 10 of 13 in the Step 3 sequence — this is the current reading.** Three reports had
> circled one fact without explaining it: on a world whose true drift is exactly zero, the fit gains
> over a million nats from the drift block. [08](step-3-08-benchmark-truth.md) called that
> misspecification; [09](step-3-09-drift-recovery.md) showed the denominator it was priced against
> was unsound. This decomposes the gain exactly, without refitting, and repeats the measurement on
> small worlds where L-BFGS-B genuinely converges. Two results: the gain is **interaction** between
> the level block and the drift block — a **ridge**, in which a level shift and a career-long trend
> trade off — concentrated on a handful of heavily observed careers; and at a genuine mode the same
> statistic reads **4.94×** rather than 775×. **So the misspecification verdict of 2026-11-28 does
> not survive, and reaching a mode becomes the whole problem.** §4 separately rules out the
> variance-scaling family of interval fixes. Start from
> [the reading guide](step-3-00-reading-guide.md) or [the surviving claims](step-3-02-results.md);
> this is the detailed record behind the ridge diagnosis.

> **Correction, 2026-12-03 — three wordings, no conclusion affected.** §1's "neither the level block
> nor the drift block helps on its own — each one alone makes the fit worse" is false on one of the
> four worlds in its own table: on S7/20268123 the level block alone gains **+3,783,553**. The
> defensible form — *drift alone is negative on all four, levels alone on three of four, and on all
> four the gain lives overwhelmingly in the interaction* — supports the ridge reading just as well,
> and all four row sums close. §4 states the critical KS distance as ≈ 0.11 but divides by
> per-method values (0.074, 0.092), and its "4.4× worse calibrated" is a ratio to NetCal's own
> critical value, not to CEA17's 0.136, against which the factor is 2.4×. See
> [the audit](step-3-14-logical-audit.md) B1, G1, G2.

**Plan:** [`docs/plans/step-3-10-where-the-gain-lives.md`](../plans/step-3-10-where-the-gain-lives.md)
**Branch:** `step-3-drift-identifiability` · **Date:** 2026-11-29

> **The over-fit is an artifact of never reaching a mode, and the gain is a ridge, not drift.**
> On ten 30-observer worlds with no true drift, where the fit genuinely converges, the drift block
> gains **4.94×** what noise absorption predicts — against **775×** and **4,289×** on the benchmark,
> where no fit has ever reached a mode. And the benchmark's gain decomposes exactly: **drift alone is
> negative on all four worlds, levels alone on three of the four**, and on all four the gain lives
> overwhelmingly in their interaction. **The misspecification verdict of 2026-11-28 does not
> survive.**

This closes the question three reports have circled: whether the drift block is misspecified or
merely unconverged. It is unconverged, and the thing it does when unconverged is slide along a ridge
between two blocks.

Nothing here re-releases a series, and Step 4 stays held.

---

## 1. What the gain is made of

`Δ` is the gap between the free fit and a re-maximized zero-drift null. Both vectors are on disk, so
it can be decomposed without refitting.

![Left: grouped bars for four worlds showing levels alone, drift alone and interaction, where drift alone is strongly negative on every world and the interaction is large and positive. Middle: the same gap split into pairwise and occupancy contributions on a log axis, with occupancy three to four orders of magnitude smaller. Right: cumulative share of the drift leg against observers ranked by contribution, on a log x-axis, rising past half the gain within the first few observers.](figures/step-3/f59_gain_decomposition_light.png)

**Figure f59** — the left panel is the result. The pinned arm does not merely switch drift off; it
*re-maximizes the levels* with drift off, so the gap confounds two blocks. A 2×2 factorial separates
them exactly and without choosing a path, and on every world **drift alone is strongly negative**:
the fitted trajectory, applied at the null's own levels, makes the fit two to four million nats
*worse*. The gain exists only in combination. The middle panel eliminates the standing suspect, and
the right panel shows the drift leg resting on a handful of observers.

| world | levels alone | drift alone | interaction | gap |
|---|---:|---:|---:|---:|
| S7 20268122 | −445,040 | −2,048,411 | +3,640,120 | 1,146,669 |
| S7 20268123 | +3,783,553 | −4,040,135 | +5,393,426 | 5,136,844 |
| S9 20268122 | −1,004,061 | −3,375,668 | +5,093,279 | 713,550 |
| S9 20268123 | −3,642,714 | −3,048,005 | +10,094,960 | 3,404,241 |

**This is a ridge between the level block and the drift block.** `_marginal_drift_block`'s docstring
already suspected it — *"a career-long drift is very nearly a level shift"* — and this measures it.
The free fit has not found drift in the data; it has slid along a direction where a level shift and a
career-long trend cancel, and collected likelihood on the way. Zero slots are clipped at any of the
four corners, so it is not an artifact of the acuity clip.

**The occupancy term is not the culprit.** It contributes **209 nats of 1,146,669** on S7 20268122
and stays three to four orders of magnitude below the pairwise kernels on every world, despite
running over 890,028 observer-days at `fingerprint_weight = 1.0`.

**And the drift leg sits on almost nobody.** Zeroing one observer's drift at a time is additive here
— the per-observer losses sum to 100–104% of the leg — so the ranking is a decomposition rather than
an attribution. Half the gain comes from **one to three observers out of ~355**, and 90% from 8–38.
On S7 20268122 station 769 alone carries **36.4%** (597,931 nats) across 21 slots and 4,835 observing
days. These are heavily observed careers, not sparse ones: more data means more leverage on the ridge.

## 2. The same measurement, at a mode that is reachable

The benchmark's drift block has ~4,170 parameters and no fit has ever converged on it. A 30-observer
world has ~124, and L-BFGS-B does.

![Left: per-seed ratios on a log axis for four world-and-arm combinations, with the no-drift walk cluster near 5, the drifting walk near 14, dashed decision thresholds at 10 and 100, and dotted lines far above marking the benchmark's 775 and 4,289. Middle: worst-case drift-block gradient and non-positive direction count, small world against benchmark, on a log axis: 0.54 and 0 against 39,749 and 807. Right: recovered against true per-world median drift range, with squares at a true range of exactly zero.](figures/step-3/f60_small_scale_arms_light.png)

**Figure f60** — the middle panel is what makes the left one admissible. Across all twenty `walk`
cells the drift-block gradient never exceeds **0.54** and **no** curvature direction is non-positive,
against 39,749 and 807 on the benchmark. The precondition every earlier measurement failed is met
here.

| world | arm | converged | median ratio | range | drift parameters |
|---|---|---:|---:|---|---:|
| no-drift | `walk` | **10 / 10** | **4.94×** | 3.45–6.17 | 122 |
| drifting | `walk` | 10 / 10 | 14.35× | 10.44–21.86 | 124 |
| no-drift | `linear` | 6 / 10 | 4.98× | 2.19–8.96 | 30 |
| drifting | `linear` | 3 / 10 | 29.45× | 17.28–52.51 | 30 |

**The pre-committed rule, read on converged cells only:**

| ratio | reading | measured |
|---|---|---|
| **≤ 10×** | the benchmark's 775× is an artifact of never reaching a mode | **← 4.94× lands here** |
| > 100× | the over-fit is structural and survives a real mode | — |
| in between | neither | — |

Three things beyond the rule.

**The statistic works once it is at a mode.** It roughly triples between the drift-free world and
the drifting one (4.94× → 14.35×), which is precisely the response the benchmark's version never
showed — there, quadrupling the drift made `d_eff` *fall*.

**So does the recovery.** At a mode the `walk` arm returns a median drift range of **0.261** against
a true **0.285** — about **92%** of the amplitude. On the benchmark the same block recovered
**35%** ([drift recovery](step-3-09-drift-recovery.md) §1). The attenuation reported there is, on this
evidence, also a convergence artifact rather than a property of the model.

**The block still invents a trajectory where there is none** — median recovered range **0.161** on a
world whose truth is exactly flat. That is the ordinary price of 122 free parameters, and it is what
the drift-free ratio of 4.94× is measuring. What was never ordinary is paying 775× the noise
expectation for it.

**The `linear` arm is reported but not relied on.** Only 9 of its 20 cells cleared the convergence
gate, so its numbers are carried with that caveat rather than quoted as a comparison. What they
suggest — a similar ratio on the drift-free world with a quarter of the parameters, and a higher
ratio where there is real drift to find — is a reason to test it properly, not a result.

## 3. What this means for the published verdicts

- **The misspecification reading of 2026-11-28 is withdrawn.** It rested on 775× and 4,289× measured
  at points with gradients of 22,242 and 39,749 and 344 and 807 non-positive directions. At a mode
  the same statistic reads 4.94×. The 2026-11-29 report had already found its *denominator* unsound;
  this finds its *numerator* unsound too, for the same reason.
- **Reaching a mode is the whole problem**, and it is now the only one on the critical path. Not the
  drift prior, not the parameterization, not the gate's expectation.
- **The target for optimizer work is named.** It is not generic non-convergence: it is a ridge
  between the level and drift blocks, concentrated on a handful of heavily observed careers. Anything
  that breaks that confounding — a joint reparameterization, a block strategy that moves levels and
  drift together, or `trust-constr`'s handling of near-flat directions — is aimed at the right thing.
- **The drift block itself is not the defect.** §1 shows it carries no gain on its own, and the last
  report showed it recovers real drift when there is some (partial ρ = 0.32). Removing it was never
  supported; it is still not.

## 4. Interval coverage is a shape problem, and more variance makes it worse

§5 of [the last report](step-3-09-drift-recovery.md) showed that adding the drift block to the ensemble's
covariance moves 90% and 95% coverage into tolerance on two benchmark worlds, and implied that was
the production fix. **It is not, and the statistics that say so were already on disk** —
`pit_ks` and `crps_yearly` for all 663 scored cells, computed by `uncertainty_scores` and never read.

Pooled over S2–S4, scenario-balanced, per method:

| method | `pit_ks` | years | critical | × critical | CRPS | width₉₀ | × bar | cov₅₀ | cov₉₀ | levels failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CEA17** | **0.136** | 219.1 | 0.092 | 1.5× | 0.434 | 2.486 | 1.00× | 0.591 | 0.872 | **0** |
| NetCal | 0.324 | 341.6 | 0.074 | 4.4× | 0.436 | 4.203 | 1.69× | 0.610 | 0.801 | 2 |
| NetCal-M | 0.322 | 341.6 | 0.074 | 4.4× | 0.510 | 5.063 | 2.03× | 0.638 | 0.792 | 3 |
| HoSc98 | 0.454 | 219.7 | 0.092 | 5.0× | 0.255 | 0.609 | 0.24× | 0.388 | 0.494 | 4 |

The 5% critical KS distance is `1.36/√n`, and **n is not the same for every method**: these methods
cover different spans, so the bar is per method and is tabulated above rather than quoted once.
`diagnose_coverage` computes it per method, and `data/step3_coverage_diagnosis.csv` carries both
`n_years` and `ks_critical`.

**NetCal has the same CRPS as the best-calibrated method on the same worlds** — 0.436 against 0.434,
a proper scoring rule, so sharpness is not what it is missing — while its PIT KS is **2.4× CEA17's**
(0.324 against 0.136), **4.4× its own critical value**, and it is **1.7× wider than the width bar it
already fails**. It is paying 70% more width for no gain in
predictive quality. CEA17 reaching 0.136 is the existence proof that these worlds admit a calibrated
predictive, so this is NetCal's defect and not the scoring's.

That rules out the whole family of variance-scaling fixes, including the one §5 implied: `coverage_50`
already over-covers at 0.610, and the two-world experiment that fixed 90/95 did so by widening ~4× —
which would take width from 4.203 to roughly 16, and made **CRPS worse on both worlds** (0.230 →
0.369 and 0.365 → 0.430). `draw_parameters` emits Gaussian draws by construction; a wrong shape
cannot be corrected by choosing which block carries the variance.

## 5. Reproducing

```bash
conda activate gn-next-gen
python scripts/localize_gain.py --scenario S7 S9              # ~1 h, no refitting
python scripts/small_scale_arms.py --seeds 1 2 3 4 5 6 7 8 9 10   # ~2 h across 5 processes
python scripts/small_scale_arms.py --summarize
python scripts/diagnose_coverage.py                           # seconds, reads existing scores
python scripts/make_step3_gain_figures.py
```

Committed numbers: [`step3_gain_terms.csv`](data/step3_gain_terms.csv),
[`step3_gain_blocks.csv`](data/step3_gain_blocks.csv),
[`step3_gain_observers.csv`](data/step3_gain_observers.csv),
[`step3_small_scale_arms.csv`](data/step3_small_scale_arms.csv),
[`step3_small_scale_ratios.csv`](data/step3_small_scale_ratios.csv),
[`step3_coverage_diagnosis.csv`](data/step3_coverage_diagnosis.csv).

**Lineage.** Sunspot-only. No isotope, aurora or proxy input anywhere (ADR-002); no SILSO in any
calibration path (ADR-003). The small worlds are synthetic and touch no benchmark data at all.
