# Step 3 — Results

*Renumbered 2026-12-13 — this report was **01**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 02 of 13 in the Step 3 sequence — start here.** Eleven reports written over three weeks
> had left several headline claims withdrawn or qualified by later ones in the same folder, so that
> reconstructing what was still true meant reading all eleven in date order and keeping score. This
> document states the **surviving claim per topic**: the five closed routes to a mode (§1), what is
> established without one (§2), the sensitivity ordering (§3), the benchmark comparison (§4), what
> Step 4 inherits (§5), and the decisions left to the PI (§6). It is current throughout and
> supersedes nothing — reports 03–13 remain the detailed record. For the map of the whole sequence,
> including which report retracted which, see [the reading guide](step-3-00-reading-guide.md).

> **Corrected 2026-12-03 — four items, one of which changed a conclusion.** §3's **112×**
> sensitivity ordering is **withdrawn**. Its two families of arms were fitted either side of commit
> `aa83c6b`, which removed three likelihood ridges, and their own `meta.json` files recorded the
> difference (6,492-entry drift block against 5,439) while nothing read them — see
> [the audit](step-3-14-logical-audit.md) A1. All six arms were refitted at one code state on one
> device, and the ordering did not merely regain its footing: **the drift axis moved from 0.96% to
> 68%**, against the fingerprint weight's 106%, so the two are the same order of magnitude and the
> pre-committed 3× rule is **not met**. §3 and §6 are rewritten accordingly, and the declared drift
> scale is now a first-order decision rather than a footnote. **Re-read at the new declared −3.4 on
> 2026-12-04** ([16](step-3-16-the-drift-shape.md)): **2.27×**, so the rule is **not met at either
> declared value**. Both readings stand, the newer governing the released configuration
> ([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 5). **Qualified 2026-12-04:** the 68% is
> the span of a sweep whose two endpoints the cited source rejects; inside the defensible range
> `[−3, −1.5]` the spread is **9.71%**, the size of a plain refit, and the scale is now **measured**
> on the real record at `μ_σ = −3.42` rather than borrowed from essay-rater psychometrics
> ([15](step-3-15-the-drift-scale.md)) — **a number withdrawn on units 2026-12-04**: it is measured in
> **log count** and the constant it was placed in is in **log threshold**, so it reads `μ_count` until
> the detection table's elasticity is applied (report 17). The measurement stands; the declaration does
> not. Three smaller items, fixed in place:
> §5's `zeta` row mixed a 30-observer number (0.161) with a benchmark one (35%) that its own source
> calls an artifact (L1); §4's "~5,100 drift parameters" is 4,170 in the measurement it cites (L2);
> and §1 route 1's "three of seven cells" belonged to a different experiment (M1).

**Step 3 is a Fail, and this document is what it established anyway.**

Eleven reports stand behind this one, written over three weeks in the order the work
happened. That order is now a liability: several headline claims in them have been **withdrawn or
qualified by later ones in the same folder**, and a reader reconstructing what is still true has to
read all eleven in date order and keep score. This document states **the surviving claim per topic**.
Where a claim was retracted it says so in one line and moves on; the detail stays in the source.

It supersedes nothing. The eleven reports remain the detailed record and are cited throughout.

> **The caveat that governs every fitted number below.** No Step 3 fit at benchmark scale has reached
> a mode. `mode_grad_max` runs 2×10⁴–2×10⁵ where this project's small-world bar is 1.0, and L-BFGS-B
> reporting `CONVERGENCE` does not mean stationary — the seed that reported it was the one further
> from a mode on all four indicators. Every number drawn from a fit is therefore a property of a
> *stopped optimization*. Numbers measured without fitting — the graph, the catalogue, the activity
> map, the count distribution — do not carry this caveat, and §2 is exactly the set that does not.

---

## 1. What Step 3 set out to do, and where it stopped

Step 3's job was to fit every observer concurrently against a single reference, with a drifting
per-observer detection model, and to deliver that with honest uncertainty. The fit runs, produces a
series, and scores on the benchmark. It does not reach a mode, and five routes to one have closed.

| # | Route | What was tried | Why it closed |
|---|---|---|---|
| 1 | **More optimizer** | L-BFGS-B, more passes, tighter `ftol`, bounded and settled arms | Gradient stalls at 2×10⁴–2×10⁵ across the nine arms, every one of which exits `ABNORMAL` or on the iteration cap — **no arm reaches a `CONVERGENCE` exit at all**. Where L-BFGS-B *does* report `CONVERGENCE: RELATIVE REDUCTION`, [09](step-3-09-drift-recovery.md) §4 establishes that it means the objective ceased to move relative to its own size, not stationarity |
| 2 | **Diagnose the curvature** | Godambe expectation `tr(J(H+P)⁻¹)`; the 2×2 gain factorial; canonical correlations | All three are statements about a **stationary point**. On two seeds of the same scenario the Godambe expectation read 75× and 201,510×, because `tr(J)` itself differed 2,700-fold. The instruments need the precondition they were meant to establish |
| 3 | **Blame the model** | Excess-fit against a re-maximized zero-drift null | Read 775× and 4,289× on null worlds and looked decisive. **Withdrawn 2026-11-29**: at a genuine mode on 30-observer worlds the same statistic reads **4.94×**, inside its own ≤10× "blame the optimizer" row, and rises to 14.35× when there is real drift. The over-fit was an artifact of never reaching a mode |
| 4 | **Change the coordinates** | Re-centring the walk on each career's mean, which cuts the level–drift condition number from 339 to 31 (**11×**) at 30 observers | **Does not carry to scale** (2026-12-01). On the benchmark's four worlds `mode_grad_max` went 22,242 → 66,677 (worse) and 39,749 → 23,429 (inside the 2× no-effect band); nothing is 10×. On the null world the centred arm invents **70% more** drift than the walk. The 11× stands as measured at 30 observers and simply does not transfer |
| 5 | **Marginalize the drift scale** | `log L_marg = g(ζ̂) + (m/2)log 2π − ½ log det H` on a 1-D grid in a shared σ | **Closed on the estimand, not on a fit** (2026-12-02). Marginalizing really does break the `(σ,ζ) → (cσ, ζ/c)` invariance and gives a sharp interior peak — but the peak lands at log σ = −2.0 on a world with **no drift** as firmly as on one generated at `exp(−2)`. T2 measures **1.00× against a required 3×** |

**What is left does not go through geometry**: a trust-region or preconditioned optimizer, and the
spectral prior (3.9× alone, 36× composed at 30 observers), untested at ~355.

![Horizontal bars for each Step 3 acceptance criterion, coloured by outcome, showing six passes, seven failures and three unmeasured against their thresholds.](figures/step-3/f51_step3_criteria_light.png)

**Figure f51** — every acceptance criterion with its measured value against its threshold. Six pass,
seven fail, three were unmeasured at verification time (one of which, A18b, has since been measured
and passes — see §2). The failures are not spread evenly: they concentrate in the two families this
document treats separately, point error (§4) and interval calibration (§4), and both trace back to
the same missing mode.

---

## 2. What is established without the mode

**This section carries no convergence caveat.** Everything in it was measured without fitting the
network model, or reproduces independently of the fit, and the verification confirmed each one from
scratch.

### The overlap graph is a hard constraint, not a modelling choice

![Left: the distribution of loop closure over 3,586 independent loops, centred on zero with a median absolute value of 0.060. Right: 11,850 observer-worlds of chained-minus-concurrent error against effective resistance, the points scattered about zero and a binned median rising from -0.13 near the anchor to about zero at the far end, annotated with a slope of +0.063 per decade.](figures/step-3/f30_path_consistency_light.png)

**Figure f30** — Left: a consistent set of per-observer scales is a potential, and a potential closes
every loop exactly, so a non-zero closure is error **no** choice of per-observer scale can absorb.
Over 3,586 independent loops the legacy-style robust pairwise links fail to close by a median
**0.060** in log and 0.216 at p90. Right: criterion A18b. The concurrent fit's deficit against
`Pathfinding` shrinks steadily with effective resistance — slope **+0.063 per decade**, ρ = +0.388 —
but **read the sign before the slope**: the binned median is below zero at every resistance. The
mechanism the step assumed is real, and the concurrent fit *starts behind and catches up* rather than
winning anywhere.

Measured on the real record, both anchorings alike:

| | |
|---|---|
| Overlap reaches | **1774 and no earlier** — anything before it comes from a prior, not from observation |
| Severed years | **120 of 393** |
| Floating observers | **83 of 509**, in 59 components; each is one exact Laplacian null mode |
| The two ADR-009 anchors | **tied**, effective resistance 5.6×10⁻⁶ through KMAS |

The 1774 wall is a property of the record. Step 4's contraction map should expect prior-dominated
years before it and report them as such.

### The catalogue beats the law, and the activity confound is real

- **Detection ratio: measure it in the catalogue**, binned by activity. The parametric law is biased
  one way by **4–13%** (deviation D1). The Step 1 grain correction **does not apply** to a measured
  ratio — counting rows above a threshold is already per-group-day.
- **Activity weighting must be instantaneous**, one scale shared by the detection grid, the activity
  map and the count PMF. The two candidate weightings differ by about six; mixing them misplaces
  every observer on the activity axis.
- **Activity before 1874**: `AL = 0.2155·GN^1.1414` (RGO) and `0.2038·GN^1.1600` (Debrecen) — r > 0.994,
  agreeing across a century, and through the origin, so a grand minimum has no area.
- **The latent count is almost exactly Poisson at fixed activity** — variance/mean median **1.014**
  over 24 bins. So an ADF-style shape fingerprint carries almost no acuity information, and a
  shape-based term should not be relied on. This is a negative result that saves Step 4 work.
- **Acuity is weakly identified**: `d log k / d log T` ≈ **−0.24**. The threshold is constrained about
  four times less well than the rate. Report the rate; read any acuity-recovery panel as a picture of
  a weakly identified parameter.
- **The composite likelihood needs its sandwich**, and the meat is `G_lik + H_penalty`. Uncorrected it
  is **3.5× overconfident** on a real network (median inflation 3.53); the plain sandwich runs 12× the
  wrong way.

### The Maunder level and the activity confound are both fixed by the emission model

On S3 the recovered level is **0.94×** the truth, against **24.1×** (GRP) and **25.9×** (UEA21), and
the Spearman correlation between recovered acuity and the era's activity falls from −0.62/−0.73 to
**+0.129**. This is the step's clearest substantive win and it does not depend on the mode.

---

## 3. The sensitivity ordering

**The parameter nobody can identify moves the series as much as the parameter we chose.**

Across five e-folds of the declared drift scale the series mean moves **68%**. Across the
fingerprint weight's plausible range it moves **106%**. The pre-committed rule asked for the drift
spread to be smallest by at least 3× over the next-smallest axis; it is smaller by **1.6×**, so the
rule is **not met**.

This replaces a reading of **112×** that stood from 2026-12-02 to 2026-12-03 and is now withdrawn.
That number was not arithmetic that went wrong; it was two different models set side by side. The
three drift arms had been fitted on 2026-11-27, the three fingerprint arms on 2026-12-02, and
commit `aa83c6b` landed between them and removed three likelihood ridges — among them the one that
made the drift scale unidentifiable, by **pinning** `log σ_o` instead of fitting it. Their own
`meta.json` files record the difference and nothing read them: the drift arms carry a 6,492-entry
drift block, the fingerprint arms 5,439. The audit found it ([A1](step-3-14-logical-audit.md)); all
six arms were then refitted on 2026-12-03 at one code state, on one device, at `maxiter 600`.

**The refit did not repair the ordering's footing — it reversed what the ordering says**, for a
reason that was predictable from the removal itself. Before it, `μ_σ` was the prior mean on a *free*
`log σ_o`, and the likelihood was exactly invariant under (σ, ζ) → (cσ, ζ/c): sweeping the prior
slid it along a ridge the fit could escape, which is why the sweep read 0.96% and why
[06](step-3-06-drift-spectrum.md) found a factor of 150 in the prior leaving the realized trajectory
unchanged. After it, `μ_σ` **is** the drift scale — per-year innovation sd from `exp(−5) = 0.0067`
to `exp(0) = 1.0` — and sweeping it is no longer a question about a prior. The same sweep that
measured a prior now measures the model, and the model is sensitive to it.

| axis | points | mean GN | spread |
|---|---|---|---:|
| **declared drift scale** `μ_σ` | −5 / −2 / 0 | 7.3841 / **7.6800** / 4.5699 | **68%** |
| *the same axis inside `[−3, −1.5]`* | −3 / −2.5 / −2 / −1.5 | 8.0710 / 8.3674 / **7.6809** / 7.6268 | *9.71%, a bound* |
| *re-read at the declared −3.4* ([16](step-3-16-the-drift-shape.md)) | −5 / −3.4 / 0 | 7.5618 / **7.7338** / 4.8366 | *59.90%* |
| *fingerprint, re-read at −3.4* | 0 / 0.5 / 1 / 2 | 3.7117 / 4.3593 / **7.7338** / 8.7615 | *136.05%* |
| **fingerprint weight** `w` | 0 / 0.5 / 1 / 2 | 3.7212 / 4.6118 / **7.6800** / 7.3914 | **106%** |

*(`docs/results/data/step3_sensitivity_ordering.csv`, written by `scripts/summarize_step3_runs.py`;
arms by `scripts/run_drift_spectrum_experiment.py`, which now fits both families so they cannot
drift apart again. Every row carries `code_source_sha256` and `device_backend`, and all six agree.)*

The drift panel is also no longer **monotone**: the mean rises slightly from `μ_σ = −5` to `−2` and
then falls by a third at `0`. The accompanying `d_eff` tells the same story — **770** at `μ_σ = −5`,
**4,279** at `−2`, **4,730** at `0` — so at the small scale the drift block is almost entirely
prior-dominated and at the large one it is free to absorb a third of the level. The 68% is the span
of that behaviour, not a slope.

> **Range qualifier, 2026-12-04 — the 68% is the span of a sweep, not of a defensible range.**
> The arms are `μ_σ ∈ {−5, −2, 0}`, and [network.py:144](../../src/gn_next_gen/models/network.py#L144)
> records that the source they trace to **recommends −2 and calls −5 and 0 its two failure modes**.
> Split into legs on the same convention: **−5 vs −2 is 4.01%**, **−2 vs 0 is 68.06%** — the whole
> spread is the leg into the rejected endpoint, and at `μ_σ = 0` an observer's threshold
> random-walks by a factor of **558** over a forty-year career. Four arms inside the defensible
> range `[−3, −1.5]`, fitted at one code state and one device, span **9.71%**, which is the size of
> a plain refit of one arm (**9.28%**), so inside that range the scale's effect is an **upper bound
> rather than a measurement**. The scale itself is no longer borrowed: measured from 1,506
> overlapping observer pairs it is **`μ_count = −3.42`**. **The "4.1× smaller than the declared −2"
> that stood here is withdrawn 2026-12-04**: the pairs measure drift in log *count* and the declared
> constant is in log *threshold*, so the two were never comparable. See
> [14 — the drift scale](step-3-15-the-drift-scale.md) and its correction banner.

**This is comfortably above the noise floor, and the floor is now measured on this fit.** Refitting
the same arm on CPU — identical flags, seed and code digest — returns a mean of **8.1949** against
the GPU's **7.6800**, **6.7%** apart (`docs/results/data/step3_device_probe.csv`;
[05](step-3-05-verification.md) §"CPU vs GPU"). So 68% is about **10×** the floor. The old 0.96%
never had that margin: [04](step-3-04-weak-mode-experiment.md) measured 0.5% between devices on the
pre-removal fit, so the retired drift spread stood at twice its own noise — part of why it deserved
less confidence than it got. All six arms ran on one device in any case.

![Two panels sharing a y-axis of mean GN over the record, roughly 3.7 to 7.7. Left: mean GN against the declared drift scale at -5, -2 and 0, rising slightly from 7.4 to 7.7 and then falling steeply to 4.6, titled "spread 68%". Right: mean GN against fingerprint weight at 0, 0.5, 1 and 2, rising steeply from 3.7 through 4.6 to 7.7 and then easing back to 7.4, titled "spread 106%". A ringed marker in each panel marks the shared baseline fit at the same height, 7.68.](figures/step-3/f70_sensitivity_ordering_light.png)

**Figure f70** — the two axes on one footing, on a shared y-axis so the comparison needs no
arithmetic. The ringed marker is the *same fit* in both panels, which is what makes the comparison
legitimate at all. Neither panel is flat and neither is monotone: the two axes move the series by
the same order of magnitude, which is the finding. The earlier version of this figure showed a flat
left panel titled "spread 1.0%"; that panel was drawn from arms fitted before the ridge removal and
is withdrawn.

**What follows, and what does not.**

- **It follows that the drift scale is a first-order choice for Step 4, not a footnote.** Declaring
  `μ_σ = −2` rather than `0` is worth a third of the series mean. Because the removal pinned `log
  σ_o`, that declaration is now **load-bearing and unfalsifiable from the sunspot data alone** —
  which is exactly the decision §6 item 1 puts to the PI, and the reason it is first on that list.
- **It follows that `w` remains the larger of the two**, but by **1.6×**, not 112×. `w = 1` was a
  planning decision taken before any of this was measured and it still sits on the steep part of a
  curve that doubles the series, so it is still a decision §6 states — it is no longer in a
  different league from the drift scale.
- **It follows that the declaration needs an empirical basis, and now has one.** `μ_σ = −2` traced
  entirely to a psychometrics simulation on essay raters. Measuring it directly from overlapping
  observers gives a number ([15](step-3-15-the-drift-scale.md)) — but in **log count**, not the log
  threshold the constant is in, so **the empirical basis is not yet in hand**. Report 17 derives
  the conversion; scoping puts the corrected value near −2.3, close to the −2 it replaced.
- **It follows that [13](step-3-13-the-marginal-scale.md)'s finding costs more, not less.** That
  report found the marginal likelihood **confident and wrong** about this same scale — a decisive
  peak at the drift-free value on worlds that do drift. When the scale moved the series by 1% that
  was a closed route; now that it moves it by 68%, it is the main open risk a declared scale
  carries, and "the scale stays declared" needs re-reading in that light rather than being inherited.
- **It does not follow that either number is the series.** Every arm here is unconverged —
  `mode_grad_max` runs 34,227 to 188,349 against a small-world bar of 1.0 — and all six are fitted
  at `maxiter 600` with the sandwich off. They are consistent *with each other*, which is what an
  ordering needs, and they are **not the released configuration**.
- **It does not follow that the drift block is otherwise harmless.** Separately from the level, it
  invents a median 0.137 of drift range on a benchmark world with none (0.161 on the 30-observer
  worlds); see §5 and [09](step-3-09-drift-recovery.md).

---

## 4. The benchmark comparison

51 worlds, 13 methods, 102 cells, run 2026-11-25/26. Per ADR-007 nothing here calls a method better
without a benchmark score, and the scores disagree with each other in a way the headline must carry.

> **The same card, read for all thirteen methods** (added 2026-12-05):
> [19](step-3-19-the-all-method-scorecard.md) scores every method in the benchmark against the bars
> in §1's f51, with no refit. **No method clears the card**, **nobody clears the point-error bar**
> at all, and **A18 is passed by `HoSc98` at 24 of 30** against NetCal's 9 — so the criterion
> measures "beats `Pathfinding`" rather than the thesis it was written for. Nothing below is
> retracted; two of its bars lose their authority.

> **The same card again, cut on connectivity** (added 2026-12-07):
> [20](step-3-20-the-period-card.md) scores those eleven criteria separately on the years the
> overlap graph reaches the anchor and the years it does not, per world. **The pooled number below
> is a mixture of two regimes.** `NetCal`'s point error is 0.436 on connected years and **0.430**
> on disconnected ones, while `naive-median` goes 0.295 → **0.459** and five of the seven published
> methods return **nothing at all** past the wall. The floor comparison therefore **reverses**:
> `NetCal` beats the raw median in **4** of 30 worlds connected and **16** of 30 disconnected. The
> 0.335 bar in the table below is `HoSc98`'s *connected* score to every digit, and `HoSc98` has no
> disconnected score to pool.

### Point error: the pooled and era-resolved verdicts disagree, and both are reported

| | NetCal | bar | verdict |
|---|---|---|---|
| Pooled yearly cRMSE | **0.500** | 0.335 (HoSc98) | **fail by 49%** |
| Beats the raw-median floor | **6 of 30** worlds | 25 | **fail** |
| Maunder window | **0.396** | floor 0.534 | **best of thirteen** |
| A18: concurrent beats chained | **9 of 30** worlds | 20 | **fail** |

**The honest headline is that these disagree.** NetCal is the best method in the project's hardest
era and a losing one on the pool, and the two facts have the same cause: it wins where the graph is
sparse and loses where it is dense, which is also what A18b's resistance slope says from the other
direction. Picking either number alone would misrepresent the step.

### Interval calibration: the failure is predictive *shape*, and widening does not fix it

This is the finding most likely to be misread, so it is stated before the table. NetCal's intervals
fail **not because they are too narrow but because they are the wrong shape**. `draw_parameters`
emits Gaussian draws by construction, and no choice of covariance block corrects a wrong shape.

| method | PIT KS | critical | CRPS | 90% width | cov 50 | cov 68 | cov 90 | cov 95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NetCal** | **0.324** | 0.074 | 0.436 | **4.203** | 0.610 | 0.698 | 0.801 | 0.831 |
| **CEA17** | **0.136** | 0.092 | 0.434 | **2.486** | 0.591 | 0.738 | 0.872 | 0.903 |
| NetCal-M | 0.322 | 0.074 | 0.510 | 5.063 | 0.638 | 0.707 | 0.792 | 0.825 |
| HoSc98 | 0.454 | 0.092 | 0.255 | 0.609 | 0.388 | 0.429 | 0.494 | 0.522 |

*(`docs/results/data/step3_coverage_diagnosis.csv`, all 663 scored cells.)*

**CEA17 matches NetCal's CRPS to within 0.002 at 1.7× less width, with a PIT KS less than half of
NetCal's.** A calibrated predictive is achievable on these worlds, and NetCal is paying ~70% more
width for no gain in predictive quality. NetCal's own 50% and 95% deviations (0.110 and 0.119) exceed
the ±0.10 tolerance, and its 90% width is 4.20 groups against CEA17's 2.49.

### The covariance omission: a real defect, a real fix, and the wrong answer anyway

`calibrate_network` builds its sandwich over `level_block_indices` alone, so every drift parameter
sits **outside the covariance** the released ensemble draws from — **4,170** of them on the benchmark
world this was measured on (4,525 indices carrying drift, less 355 levels), and 5,439 on the real
record after the ridge removal. A block not in the
covariance cannot widen an interval, so this was the one concrete candidate for the tail miss. Two
diagnosed worlds said it was: adding the block moved 90% coverage 0.549 → 0.863 on S7 and 0.379 →
0.922 on S9 (`docs/results/data/step3_coverage_with_drift.csv`).

> **Corrected 2026-12-07 — "same code otherwise" is wrong, and the conclusion stands anyway.**
> The *after* column below was fitted 2026-12-02 on GPUs; the *before* column is the released cells
> of **2026-11-25, on CPU, before commit `aa83c6b` removed three likelihood ridges**. Two things
> moved besides the flag. `covariance_drift` is read after `theta` is final, so it cannot move a
> point estimate — and the point estimate moved on 51 of 51 worlds, which is how the straddle was
> found. **[Report 21](step-3-21-the-covariance-pair.md) refitted both arms in one job** at the live
> `μ_σ = −2.5`: 90% coverage moves 0.792 → 0.910 and width 5.05 → 8.34, paired t = 6.7 and 5.5 over
> 30 worlds, against this table's 0.801 → 0.909 and 4.20 → 7.70. **The effect is the flag's**; this
> table was reading it through a dirty window. Two caveats it adds: the point-error gap between
> these columns is **t = −0.47**, i.e. the fit's own run-to-run noise and not a code-state shift, so
> nothing here may be read as one; and `NetCal-M`'s two columns are **unrepaired** — 20 fitted the
> headline arm only. This table stays as published, at `μ_σ = −2.0` (ADR-013 rule 5).

**So the whole grid was re-scored with it.** 51 worlds × 2 NetCal arms = 102 cells, re-fitted
2026-12-02/03 with `--covariance-drift`, same seeds, same sealed truth, same draw count — **but not
the same code state or device as the before column**, see the banner above. The cells were written
under `seed-NNNN__covdrift/`, so the **eleven baselines were not re-fitted and not rewritten**: none
of their 2,316 output files has a modification time inside the re-score window, which is what keeps
them out of the comparison entirely.

![Left: empirical against nominal coverage pooled over S2-S4, with each NetCal arm drawn twice,
dashed with the level block only and solid with the drift block added; both dashed curves sit below
the diagonal at 90 and 95 percent and both solid curves sit above it at every level. Right: a
dumbbell chart of 90 percent interval width, yearly CRPS and PIT KS distance in units of CEA17's own
values, with red arrows showing every one of the six quantities moving further from CEA17 after the
fix, and the prior-only null marked at 4.0.](figures/step-3/f71_covdrift_coverage_light.png)

**Figure f71** — the fix does exactly what the two diagnosed worlds said it would, and it still does
not produce usable intervals. Left: the tail miss is repaired — 90% coverage moves 0.801 → **0.909**
and 95% moves 0.831 → **0.926**. But the curves do not land on the diagonal, they cross it: 50%
coverage moves 0.610 → **0.808**. Right: the price. Width, CRPS and PIT KS all move *away* from
CEA17, the arm NetCal is competing with.

| pooled S2–S4 | NetCal before | NetCal after | NetCal-M before | NetCal-M after |
|---|---:|---:|---:|---:|
| coverage at 50% | 0.610 (+0.110) | **0.808 (+0.308)** | 0.638 (+0.138) | **0.845 (+0.345)** |
| coverage at 68% | 0.698 (+0.018) | **0.855 (+0.175)** | 0.707 (+0.027) | **0.893 (+0.213)** |
| coverage at 90% | 0.801 (−0.099) | **0.909 (+0.009)** | 0.792 (−0.108) | **0.937 (+0.037)** |
| coverage at 95% | 0.831 (−0.119) | **0.926 (−0.024)** | 0.825 (−0.125) | **0.948 (−0.002)** |
| **levels inside ±0.10** | **2 of 4** | **2 of 4** | 1 of 4 | 2 of 4 |
| 90% interval width | 4.203 | **7.697** (1.83×) | 5.063 | 8.187 (1.62×) |
| CRPS, yearly | 0.436 | **0.633** (1.45×) | 0.510 | 0.668 (1.31×) |
| PIT KS | 0.324 | **0.345** (1.06×) | 0.322 | 0.356 (1.11×) |

*(`docs/results/data/step3_covdrift_coverage.csv` and `step3_covdrift_cost.csv`, written by
`scripts/make_covdrift_coverage_table.py` from all 102 re-scored cells; 0 cells failed to score.
Deviations in parentheses, against a ±0.10 bar. CEA17, unchanged: width 2.486, CRPS 0.434, PIT KS
0.136.)*

**The result is not "coverage fixed".** NetCal passes the same **two of four** levels it passed
before, in the other direction — it was under-covering the tails and now over-covers the centre, and
68%, which was its one clean pass at +0.018, now misses by +0.175. The grid-scale over-correction at
50% is **+0.31**, more than twice the +0.14 the two diagnosed worlds showed, so the two-world
diagnosis understated the shape defect rather than overstating the repair.

**And the predictive comparison gets worse on every axis.** Before the fix NetCal matched CEA17's
CRPS to within 0.002 at 1.7× the width. After it, NetCal's CRPS is **46% worse than CEA17's** at
**3.1× the width** — and 7.70 is 77% of the width of the prior-only null, the method that covers by
saying nothing. PIT KS does not improve at all (0.324 → 0.345, against its own critical
value of 0.074, and CEA17's 0.136 against 0.092).

**What this establishes, stated narrowly.** The omitted drift block *is* the cause of the tail
under-coverage: putting it in moves 90% and 95% coverage onto the nominal values across 51 worlds,
not just the two where it was diagnosed. That is a real defect with a real cause, and it is now
measured at grid scale. It is **not** a repair of NetCal's intervals, because the measured defect is
predictive *shape* — `draw_parameters` emits Gaussian draws by construction — and no choice of
covariance block corrects a shape. Scaling the covariance up moves the whole curve up; it cannot bend
it onto the diagonal.

The production path carries this behind a `--covariance-drift` flag, with each run recording which
covariance produced its intervals. **It is not a change of default.** On this evidence it should not
become one: it buys two coverage levels and loses two, at 1.8× the width and 1.45× the CRPS. Per
ADR-007 nothing here supports calling NetCal better calibrated than CEA17, before or after.

> **f33 in the main results document carries a standing "do not quote" and that does not lift.**
> Coverage cannot be judged while the mode is not a mode, and no fit at benchmark scale has reached
> one. What f71 establishes is the *change* a covariance block makes at grid scale — a methods
> question with a real answer — and not a trustworthy coverage level for NetCal.

### What is not in the comparison

Four arms are unrun and all four should ride the same re-fit, so the comparison stays on one set of
fits: the structural ensemble, `NetCal-H` (**51 of 51 since 2026-12-04**, run on its own
co-fitted pair rather than in the re-run — [17](step-3-17-the-godambe-correction.md)), break skill
(NaN in all 663 rows), and the
missing `S3p` cells that leave `REALISM_PAIR` with no data behind it.

---

## 5. What Step 4 inherits

### The settings

The table in [§12 of the main results doc](step-3-03-global-network-calibration.md) carries these, and
two of its rows were corrected on 2026-12-02 after the verification found them unsound — the
weak-direction count and the cost shape were read off an unconverged fit and a defective covariance
respectively. In both cases the qualitative finding survived and the level did not.

### The parameters

Until 2026-12-02 **"initialize from Step 3" resolved to nothing**: the runner wrote seven
parquet/json files per run and never the fitted vector, and `slots.parquet`'s `log_r` is a product of
`log_threshold`, `log_split`, `log_kappa0` and the `zeta` innovations that separates back into none of
them. The runner now writes `theta.npy`, and `scripts/export_step4_handoff.py` turns a run into a
documented handoff that round-trips to the vector exactly.

**The per-block verdicts travel with it**, because a vector handed over without them would pass on a
drift block with three known pathologies and nothing on it to say so:

| block | size (real record) | verdict | why |
|---|---:|---|---|
| `log_threshold` | 508 | **use with caveat** | The best-determined block, but `d log k / d log T` = −0.24 means it is constrained four times less well than the rate |
| `log_split` | 508 | **do not inherit** | Pinned at 0 and carries no information — the emission library is built with `split_values=[0.0]`, so no term separates the split from the threshold |
| `log_drift_sigma` | 508 | **do not inherit** | Dead weight: the scale is declared, not fitted, and three routes to fitting it have closed |
| `zeta` | 5,985 | **do not inherit** | Does not reach a mode; on a world whose truth is exactly 0.000 it invents a median drift range of **0.137 at the benchmark's ~355 observers** (0.161 at 30). Its attenuation on real drift reads ~35% at benchmark scale, but [10](step-3-10-where-the-gain-lives.md) §2 recovers **92%** at 30 observers where the fit converges, and concludes the 35% is itself a convergence artifact |
| `log_kappa0` | 1 | **use** | Single scalar, well determined, no known pathology |

### The warnings

1. **Do not inherit the annual random-walk drift parameterization unchanged.** 5,985 innovations over
   417 years leave the objective nearly flat in a large subspace, and the published series was relying
   on early stopping as de facto regularization. Step 4's latent-population model adds dynamics on top
   of the same observer parameters and inherits that flat subspace. This is a **blocking decision for
   Step 4's plan**, and this document adds evidence rather than resolving it.
2. **The drift scale must be declared, so Step 4's drift sensitivity analysis is the only available
   treatment, not an optional robustness check.** Three routes have closed.
3. **The marginal likelihood is an actively misleading instrument for this scale** — confident and
   wrong, selecting σ ≈ `exp(−2)` on a world with zero drift. Step 4 plans tempered SMC for marginal
   likelihoods and model comparison; that machinery should not be used to select a drift scale, and if
   it is used for anything adjacent, check it against a null world first.
4. **The drift block invents drift on a drift-free world and marginalizing does not fix it.** Step 4
   inherits this detection layer, so its PPC suite should include a drift-null check as a first-class
   test.

---

## 6. Open decisions for the PI

Stated as decisions rather than left in the body, because each one changes what Step 4 does.

1. **The drift reparameterization, and the scale that now comes with it.** Warning 1 above.
   Blocking for Step 4's plan, and **raised in priority on 2026-12-03**: the ridge removal pinned
   `log σ_o` at the declared `μ_σ`, so the declaration is no longer a prior the fit can slide along
   — §3 measures it moving the series mean by **68%**. The data cannot choose it (three routes
   failed to identify it) and the marginal likelihood is confident and wrong about it
   ([13](step-3-13-the-marginal-scale.md)), so it is a declaration that has to be argued for and
   carried into the ensemble as a reported sensitivity, not a default.
   **Answered in part on 2026-12-04** ([15](step-3-15-the-drift-scale.md)): the scale is now
   *measured* on the real record rather than borrowed — 1,506 overlapping observer pairs give
   `μ_count = −3.42` (95% CI [−3.46, −3.38]) with no model fit anywhere in the estimator — and the
   68% is the span of a sweep whose endpoints the cited source rejects. **That answer is suspended
   2026-12-04**: the measurement is in log count, the declaration in log threshold, and the
   conversion between them was never applied. Inside `[−3, −1.5]` the spread
   is 9.71%, the size of a plain refit, so it is a bound. **What is still the PI's: which value to
   declare once the conversion lands, and whether to carry a range into the ensemble**, and the measurement sees
   only the *idiosyncratic* part of drift — common-mode drift cancels in a pair ratio and remains
   unidentified from sunspot data alone.
2. **The fingerprint weight.** `w = 1` was a planning decision taken before any of this was measured,
   and the latent count's near-exact Poisson behaviour (var/mean 1.014) is an independent argument
   that the shape fingerprint carries little acuity information. §3 measures what the series does
   across `w` on one footing: **106%**, the larger of the two axes but only by 1.6×.
   **The evidence will be reported; the choice is the PI's.**
3. **The three unrun benchmark arms**, plus the missing `S3p` cells. The verification argues all
   should ride the same re-fit rather than being run piecemeal now.
4. **Whether Step 2's f23 caveat should change.** Pinning `log_split` removed the threshold's
   shrinkage to its prior on a matched synthetic network (mean error +0.04 in log, a slight
   *expansion*). A 30-observer synthetic network does not stand in for the real record or the
   published methods, so this is a judgement call, not a measurement.

---

## 7. Three readings this document does not reconcile

The results doc and its verification **deliberately disagree** on three points and were never
reconciled — "nothing in this document was edited to match". Naming them is more useful than silently
picking a side.

| | The disagreement | Where it stands |
|---|---|---|
| **F2** | A14's earliest year. The results doc reports **1682** and scores A14 a miss by 22 yr; that is **S3's** median. On the scenario-balanced S2–S4 pool the whole rest of the report uses, it is **1660**, and A14 **passes** both halves | The verification's reading looks right — 1682 is a single scenario's number used where a pooled one belongs — but the documents were left disagreeing and no re-score was run |
| **F3** | A17's anchor sensitivity. The whole-record means agree to **2.55%**, which is what the results doc reports. Resolved **by era**, which is what A17 actually asks for, the spread is about **five times larger** | The criterion asks for the per-era number and the doc tabulates the whole-record one. The per-era table exists in the verification |
| **F6** | f43's cycle-amplitude slopes. The prose quotes **+0.055** / **+0.136** (medians over all 51 worlds); the figure pools S2–S4 and takes the **mean**, giving **+0.043** / **+0.111** | The qualitative claim is unaffected — NetCal sits near zero, clear of the four non-parametric methods at −0.23 to −0.42 — but it is the same prose-median/figure-mean mismatch the Step 2 pooling unification was written to eliminate |

---

## Provenance

| | |
|---|---|
| Branch | `step-3-marginal-scale` |
| Environment | `gn-next-gen`, JAX 0.12.1, float64 enabled; the fits behind §2 on CPU (`JAX_PLATFORMS=cpu`, `taskset`-pinned), §3's six arms refitted 2026-12-03 on two A100 80GB cards (16 cores pinned per shard), the §4 re-score on four. §3's arms carry their device and code digest in `step3_sensitivity_ordering.csv`; the same arm's mean moves **6.7%** between CPU and GPU (`step3_device_probe.csv`), so a comparison must not mix them |
| Sources | the eleven Step 3 reports under `docs/results/`, cited inline; the roadmap's claim ledger |
| Tables | `docs/results/data/step3_{coverage_diagnosis,coverage_with_drift,covdrift_coverage,covdrift_cost,sensitivity_ordering,runs,era_errors}.csv` |
| Figures | f70 and f71 rendered by `scripts/make_step3_results_figures.py` from those tables; every other figure is re-embedded from the report that first published it |
| Re-score | 102 NetCal cells re-fitted on GPUs 1-3, 2026-12-02 21:34 to 2026-12-03 01:12 (217.9 min), by `scripts/run_covdrift_rescore.py`; scored by `scripts/score_benchmark.py --tag covdrift`. The eleven baselines were neither re-fitted nor rewritten |
| Raw data / legacy | untouched; `git status -- data/raw legacy` clean |
| Firewall | ADR-002 respected: no isotope, aurora or proxy input anywhere. No SILSO in any calibration path (ADR-003) |
| ADR-007 | no method is called better than another except where a benchmark score including coverage supports it, and §4 reports the scores that disagree rather than the one that flatters |
