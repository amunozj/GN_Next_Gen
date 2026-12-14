# Step 3, out-of-band: asking the benchmark whether the truth is a mode

*Renumbered 2026-12-13 — this report was **07**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 08 of 13 in the Step 3 sequence.** The ridge removal
> ([07](step-3-07-ridge-removal.md)) had the drift block descending without reaching a mode, which
> left the question that mattered — is the block **misspecified**, or merely **unconverged**? —
> unanswerable from curvature, because every curvature statement needs the stationary point it was
> meant to establish. This asked the sealed truth instead: on two worlds whose observers have a
> fixed acuity for life, it compared the free fit against a **re-maximized** zero-drift null, and
> read the pre-committed rule as **misspecification** — 775× and 4,289× what a noise-absorbing drift
> block should gain. **That verdict was withdrawn on 2026-11-29** by
> [10](step-3-10-where-the-gain-lives.md), which measured the same statistic at a genuine mode and
> got 4.94×; the three dated banners below record the stages of its withdrawal. What survives is
> §3's negative result — the invented drift tracks none of the generator's per-observer parameters
> once career length is held fixed — and §5's benchmark caveats, including S8's retirement. Start
> from [the reading guide](step-3-00-reading-guide.md) or
> [the surviving claims](step-3-02-results.md); this is the detailed record behind the sealed-truth
> excess-fit measurement.

> **Corrected 2026-12-03 — two items the three banners below did not reach.** §1 argued that "the
> world where both arms report clean convergence has the *larger* gap … points away from the
> optimizer reading". That inference is **backwards** and the paragraph now says so:
> [09](step-3-09-drift-recovery.md) §4 shows L-BFGS-B's `CONVERGENCE` is a statement about step size,
> and that the seed which reported it is *further* from a mode on all four indicators. f55's caption
> gave 4,294× where its own table gives 4,289×, the common-map arm against the profiled one,
> unlabelled; it now names both and the 0.1% between them. The `Δ` values and the 775×/4,289×
> ratios are unchanged. See [the audit](step-3-14-logical-audit.md) I1, C2.

**Plan:** [`docs/plans/step-3-08-benchmark-truth.md`](../plans/step-3-08-benchmark-truth.md)
**Branch:** `step-3-drift-identifiability` · **Date:** 2026-11-28

> **Verdict — the pre-committed rule lands on *misspecification*.** On two worlds generated with the
> observers' acuity **fixed for life**, the drift-fitting model still beats a *re-maximized*
> zero-drift null by **775×** and **4,289×** what a noise-absorbing drift block should gain. The
> rule's other row — "the residual failure is the optimizer" — required ≤ 10× and is excluded by
> more than an order of magnitude even after the most aggressive discount this objective admits.
> **`trust-constr` and further optimizer work are not the next move.**

> **Correction, 2026-11-29.** §2 names the Godambe `tr(J (H+P)⁻¹)` as the quantity that would
> sharpen the verdict below, and offers 18.3× — the composite likelihood's reuse of each
> observation — as "the heaviest defensible discount". **Both statements are superseded.** The
> correction was built and measured, and it is not estimable at these fits: on the two S7 seeds it
> reads 75× and 201,510×, stable across resample counts, because `tr(J)` itself differs 2,700-fold
> between two worlds differing only in seed. The disparity tracks how far each fit is from a
> stationary point. So the verdict below is **neither confirmed nor overturned**: its denominator
> `d_eff / 2` assumes a genuine likelihood at a mode, and neither condition holds. The 42×/237×
> figures in §2 should not be quoted as a corrected reading — they were an order-of-magnitude bound
> under a premise that the measurement did not support. See
> [step-3-09-drift-recovery.md](step-3-09-drift-recovery.md) §4.
>
> §3's negative result is unaffected, and §1's `Δ` values are unaffected as measurements; what is in
> question is only what they should be divided by. A separate finding qualifies §6: the drift block
> **does** recover real drift on a world that has some — partial ρ = 0.32, attenuation 0.35 — so
> "the drift prior is the lever" stands, but "removal is on the table" does not.

> **Correction, 2026-11-29 (second).** The misspecification verdict below is **withdrawn**. Measured
> on ten 30-observer worlds with no true drift, where the fit reaches a genuine mode -- drift-block
> gradient under 0.54, no non-positive curvature directions -- the same statistic reads **4.94x**
> against the 775x and 4,289x recorded here, which were taken at gradients of 22,242 and 39,749 with
> 344 and 807 non-positive directions. The gap itself also decomposes: drift alone is negative on
> all four worlds and levels alone on three of the four, and on all four the gain lives
> overwhelmingly in their interaction, which is a ridge rather than drift. See
> [step-3-10-where-the-gain-lives.md](step-3-10-where-the-gain-lives.md) §1-3.
>
> The `Delta` values here stand as measurements; what does not stand is reading them as evidence
> about the model rather than about the optimizer.

Everything before this was curvature diagnostics at a point the fit had not reached, and the
argument about what to do next turned on whether `ABNORMAL` meant the optimizer or the model. This
measurement needs neither a curvature argument nor a convergence precondition: it compares two
re-maximized fits on a world whose answer is sealed and known to be zero.

Nothing here re-releases a series, and Step 4 stays held.

---

## 1. The measurement

S7 is the null arm of the benchmark: `drift_scale = 0`, so every one of its 355 fitted observers has a
true log-acuity range of **exactly 0.0000** and no career carries a break. Three points were
evaluated on one objective per world:

| point | what it is |
|---|---|
| `θ̂_free` | the ordinary fit, drift block free |
| `θ̂_pinned` | the same fit with `ζ` pinned to zero throughout — **the re-maximized null**, which on S7 is also the truth's drift block |
| `θ_truth` | the sealed truth projected into the model's parameter vector (§4) |

`Δ = logL(θ̂_free) − logL(θ̂_pinned)` is the quantity the rule was written against. A drift block
absorbing nothing but sampling noise gains `d_eff / 2` nats in expectation.

![Left: the gain of the free fit over the re-maximized null for each of two S7 worlds, in units of what noise absorption predicts, on a log axis, with the pre-committed 10x and 100x thresholds drawn as dashed lines; both worlds sit far above the upper line. Right: the objective ladder in nats relative to the re-maximized null, with the free fit above it, the projected truth far below, and a green dash marking the gain a noise-absorbing drift block would have produced.](figures/step-3/f55_truth_comparison_light.png)

**Figure f55** — the left panel is the decision rule being read: both bars sit between 775× and
**4,289×** the noise expectation — the profiled arm; the common-map arm reads 4,294×, which is the
same comparison to 0.1% — against a misspecification floor of 100× fixed before the measurement.
The two colours are the same comparison scored under each arm's own re-estimated activity map and
under a common one, and they agree to within 0.6%, so the result is not an artifact of which
nuisance map is used. On the right, the green dash is what the drift block *should* have gained; it
is three orders of magnitude below where the free fit actually sits.

| world | `d_eff` | expected gain | `Δ` (profiled) | `Δ` (common map) | ratio | both arms' exit |
|---|---:|---:|---:|---:|---:|---|
| 20268122 | 2,942.5 | 1,471.2 | 1,140,401 | 1,146,762 | **775×** | `ABNORMAL` |
| 20268123 | 2,392.3 | 1,196.2 | 5,130,671 | 5,136,892 | **4,289×** | `CONVERGENCE` |

**The world where both arms report clean convergence has the *larger* gap**, by a factor of 5.5.
That was read here as pointing *away* from the optimizer reading, on the reasoning that the gap
should be largest where the optimizer struggled.

**That inference is refuted in its direction, not merely in its strength, and does not stand.**
[09](step-3-09-drift-recovery.md) §4, consequence 3, shows that
`CONVERGENCE: RELATIVE REDUCTION OF F` is a statement about step size and not about the gradient, so
"clean convergence" is not what the exit status was taken to mean — and seed 20268123, the one that
reported it, is *further* from a mode on all four indicators. The world with the larger gap is the
world where the optimizer did worse, which is what the optimizer reading predicts. 09 states the
consequence plainly: it removes this observation's force as evidence against that reading. The
hedge this paragraph carried — n = 2, different realizations — was the right instinct and did not go
far enough.

The penalized objective — what each arm actually maximized — gives the same answer: `Δ` on the
penalized scale is 1,146,309 and 5,136,816, within 0.05% and 0.002% of the likelihood-only numbers.
**The smoothness penalty is not doing the work.** This was worth checking separately, because
`composite_loglik` is `pairwise + occupancy + smoothness + prior` and the smoothness term is a
data-dependent penalty on the fitted activity path rather than a prior; the existing
`drift_excess_fit` folds it into its "likelihood-only" figure, which is part of why its `Z` reads
10⁴–10⁵.

## 2. The caveat that does the most to the number

`d_eff / 2` is a **Wilks** expectation, and Wilks assumes a genuine likelihood. This objective is a
*pairwise composite* likelihood: every observer-day is scored once per co-observing partner, so each
datum is counted **18.3 times** on average across the two worlds — seed 20268122 reuses each of its
890,028 observer-days across 16,424,451 pair observations, a multiplicity of 18.45, read from the
fits' own `meta.json` and `slots.parquet`. A composite likelihood ratio is inflated relative to χ² accordingly,
and the correct expectation is the Godambe `tr(H⁻¹J)`, which needs the variability matrix `J` and
**has not been computed here**.

The reuse count is the natural upper bound on that correction — if every pair term carrying a given
datum moved together the inflation would be exactly this factor, and if they were independent it
would be 1 — so deflating by it is the most aggressive defensible discount. Applied **post hoc**,
and not as part of the pre-committed rule:

| world | raw ratio | ÷ its own multiplicity | lands |
|---|---:|---:|---|
| 20268122 | 775× | **42×** | above the 10× optimizer ceiling; below the 100× floor → the rule's "re-plan" band |
| 20268123 | 4,289× | **237×** | still misspecification |

So: the **optimizer reading is excluded on both worlds under every treatment** (the smallest number
anywhere in this report is 42×, against a ceiling of 10×). The misspecification reading holds on the
rule as written and on one of two worlds after the heaviest discount available. Computing `J` by a
jackknife over observers would settle the second column; it is the one cheap thing that would sharpen
this result, and it is not done here.

## 3. What the drift block is absorbing: nothing the model is missing

On S7 every wiggle in a recovered acuity trajectory is error by construction, so the question "what
does the drift soak up" is answerable here in a way it never is on the real record. The candidates
are the per-observer properties the generator draws and the fit has no parameter for — plus the
split rate, which the model *has* as `log_split` and pins at zero, making it a declared assumption
rather than an omission.

![Left: a histogram of per-observer recovered acuity range across 705 observers on worlds with no true drift, peaking near zero with a long tail out to 1.77 in log, with a green line marking the truth at exactly zero. Middle: median invented range rising monotonically across five career-length bands from 0.08 to 0.41, annotated with a log-log slope of 0.60 against 0.5 for a random walk and 0.0 for per-year noise. Right: Spearman correlations of invented drift against each predictor, raw and net of career length; career length dominates at 0.82, observing density falls from 0.36 to -0.03 once career length is controlled, and every candidate predictor sits below 0.11 in both forms.](figures/step-3/f56_drift_absorption_light.png)

**Figure f56** — the fit invents a median acuity swing of **0.137 in log** (15%) over a career that
truly has none, reaching **1.77** (a factor of 5.9) at the extreme. The middle panel is the
mechanism: the invented drift **accumulates with career length** with a log-log slope of **0.60**,
close to the 0.5 of a random walk and far from the 0 of independent per-year error. The right panel
is the negative result that matters: once career length is controlled, **no candidate explains
anything** — `p_split` 0.10, `base_threshold_msh` 0.09, `softness` 0.03, `mnar_omega` −0.04,
`seeing_sigma` −0.002, all on n = 705.

Two readings follow, and the second is the consequential one.

1. Observing density's raw correlation of **+0.36** collapses to **−0.03** once career length is
   held fixed; it was entirely inherited (career length and density rank-correlate at 0.46). So the
   invented drift is **not** ordinary sampling error in a weakly-constrained parameter — more data
   per year does not reduce it.
2. **The drift is not standing in for a missing per-observer parameter.** Adding one — a split rate,
   a seeing term, an MNAR parameter — would not address this, because the error tracks none of them.
   What it tracks is the number of steps the random walk was allowed to take.

Magnitudes for scale: a 15% invented acuity swing is the median, and the longest careers (23–103
years) show a median of **0.41 in log**, a 50% swing. For a series whose whole construction rests on
per-observer acuity, that is first-order, not a rounding error.

**How much of the prior's allowance is that?** `DRIFT_SIGMA` is a declared constant, `exp(−2) =
0.1353` per year, and a Gaussian random walk of `n` steps has expected range `√(8/π)·σ√n`. Measured
against that scale, the fit uses a strikingly steady fraction of what the prior alone would permit:

| career length (median years) | 4 | 7 | 11 | 19 | 32 |
|---|---:|---:|---:|---:|---:|
| invented range (median, log) | 0.084 | 0.135 | 0.224 | 0.245 | 0.408 |
| prior's expected range | 0.432 | 0.571 | 0.716 | 0.941 | 1.222 |
| **share used** | **19%** | **24%** | **31%** | **26%** | **33%** |

The data does constrain the drift — by a factor of three to five below free wandering — but it does
not pull it toward zero, which is the correct answer on this world. The likelihood **settles** on
roughly a quarter to a third of the allowance at every career length. That is what makes the prior,
rather than a missing likelihood term, the lever.

## 4. What is *not* readable here, stated plainly

**The projected-truth point is confounded and should not be quoted.** `theta_from_truth` places the
truth exactly where it can: the round trip through the model's own `log_rate_ratio` reproduces every
slot target to **4.4e-16**, zero slots are clipped, within-year spread is identically zero (S7's
truth is flat), and the projected `ζ` comes back at 6.6e-15 — a check the inversion cannot pass by
accident, since nothing in it knows S7 is the null arm. The projection itself is sound.

What is not sound is the objective evaluated there. The truth's **activity map** was never projected
— the truth point is scored against a map re-estimated jointly with a *different* set of thresholds —
and the one parameter with no sealed counterpart, `log_kappa0`, **railed at the top of its profile
grid (8.0, the grid's edge)**, which is what a model does when it is inflating variance to tolerate a
mismatched mean. The resulting "truth is 22M / 71M nats below the null" is therefore a statement
about the mismatch, not about the truth, and it is drawn with an amber ring in f55 for that reason.
Making it readable needs the activity block re-maximized at fixed truth thresholds; that was not in
this plan's scope.

**`Δ` does not depend on any of that.** It compares two re-maximized fits, on the same slot grid,
under both activity maps, with agreeing answers.

## 5. The supporting work, and one finding from it

| | what |
|---|---|
| `theta_from_truth` | new, general: any benchmark world's sealed truth → a full `θ`, with a representability report. Verified by S7's flat truth returning no drift and by an exact round trip. |
| `freeze_drift` | the pin, applied inside `_unpack` so the vector keeps full width and every layout, bound and checkpoint keeps its meaning — the precedent `SPLIT_LOG_FROZEN` set. `log_prior`'s `ζ` term and `drift_block_indices` honour it. |
| **S8 is not a valid monotonicity arm** | at 4× drift its truth leaves the model's own acuity clip of [1, 500] MSH (the clip these fits were done at; the default ceiling moved to 200 MSH on 2026-12-13, [ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md); at 200 MSH S8 reads 12.4%) on **5.0%** and **7.4%** of station-days (36 and 43 of 374 stations). The earlier question "does `d_eff` rise when the drift quadruples" was being asked on worlds where part of the truth cannot be represented at all. |
| **S9**, replacing it | 1.75× drift, the largest scale measured to stay inside the declared 1% tolerance (0.88%). Generated; **not fitted** — that is gated. |
| a generation-time guard | every scenario's sealed truth is now checked against the clip at build time. Demonstrated to **fail on S8** and pass on S9, because a check that cannot fail on the known-bad case has not been shown to check anything. |

### A side-finding from running the slow suite: the ridge removal fixed threshold identifiability

`pytest -m slow` had **not been run since `aa83c6b`** (the ridge removal, 2026-11-28), and one test
fails from that commit onward:
`test_the_threshold_is_weakly_identified_and_shrinks_to_its_prior`. Bisected with `PYTHONPATH`
pointed at each commit's own `src` — the editable install otherwise silently imports the working
tree, which makes a naive bisect return the same number at every commit.

**It is a stale test, not a regression — the behaviour it asserts was fixed.** On the matched
synthetic network it fits, the threshold now comes back at a mean error of **+0.04 in log** with an
sd of **0.06**, and a fitted spread of 0.95 against a true 0.91 — a slight *expansion*. The test
asserted shrinkage toward the prior (correlation < −0.4); it measures +0.66. Pinning `log_split` is
the likely mechanism: `log r = log k(T) + log(1+s)` let a threshold trade against a split no term in
the objective could see, and that trade was what pulled the threshold to its prior.

The test is rewritten to assert the slope of the error against the true threshold (|slope| < 0.25,
measured +0.04), which still catches a collapse back to the prior. The correlation is no longer a
meaningful statistic here: the residual scatter has become small enough that a 4% tilt dominates it.

**For the PI:** this does *not* retire the caveat beside Step 2's f23, which concerns the real record
and the published methods, neither of which a 30-observer synthetic network stands in for. What it
retires is the claim that *this* estimator must shrink. Whether f23's caption should change is a
call for you, not a side effect of a test fix.

The guard's measurement turned up a pre-existing property that was not recorded anywhere: **every
drifting benchmark world has some unrepresentable truth**, at the 0.3–1% level (S2 0.96%, S3 0.86%).
A hard zero-tolerance assertion would have refused to generate the production benchmark, which is why
the plan's assertion became a declared tolerance (deviation D1) and why this is now carried as a Step
2 caveat in the roadmap.

## 6. What this changes

- **Optimizer work stops.** `trust-constr`, a gate redesign and further curvature diagnostics do not
  address a likelihood that prefers a drifting explanation of a drift-free world. They were the
  default next move before this measurement and are no longer.
- **The drift prior is the lever the evidence points at.** §3 rules out the *per-observer* "add the
  term the model lacks" fixes it tested — the invented drift tracks none of `p_split`,
  `mnar_omega`, `seeing_sigma`, `softness` or `base_threshold_msh` once career length is held fixed.
  It does not rule out every possible missing term (a day-level mechanism, or structure in the
  activity map, would not show up in a per-observer regression), so this is a strong negative on one
  family of fixes rather than a positive identification of the cause. What points at the prior is
  the shape: the error accumulates like a random walk and settles at a steady ~19–33% of the
  allowance `DRIFT_SIGMA` grants, at every career length, on a world where zero is correct.
- **The calibration gate's `Z` is not interpretable as a test statistic** in its present form. It
  divides by a Wilks expectation on a composite likelihood (§2) and folds a data-dependent penalty
  into its likelihood term (§1). Both are now measured; neither has been corrected.
- **Step 2's benchmark carries a new caveat** (unrepresentable truth in every drifting world), and
  S8 should not be cited as a drift-monotonicity result.

Deliberately **not** concluded: nothing here says anything about the real 1610–2010 record, and
nothing here is a claim about the GN series. S7 is a synthetic world; what it establishes is a
property of the *model and objective*, which is where the problem had to be localized before any
statement about data could be made.

## 7. Reproducing

```bash
conda activate gn-next-gen
python scripts/run_benchmark_truth.py --scenario S7 --detach   # ~2 h, two worlds, CPU
python scripts/run_benchmark_truth.py --scenario S7 --report   # re-summarize from disk
python scripts/analyse_drift_absorption.py
python scripts/make_step3_truth_figures.py
```

Committed numbers: [`step3_benchmark_truth.csv`](data/step3_benchmark_truth.csv),
[`step3_drift_absorption.csv`](data/step3_drift_absorption.csv),
[`step3_drift_absorption_scores.csv`](data/step3_drift_absorption_scores.csv),
[`step3_drift_absorption_walk.csv`](data/step3_drift_absorption_walk.csv). Per-world objective
ladders, fitted slots and Hessians stay in git-ignored `outputs/step3/benchmark_truth/`.

**Lineage.** Sunspot-only. No isotope, aurora or proxy input anywhere (ADR-002); no SILSO in any
calibration path (ADR-003). The sealed truth is read only by `benchmark/projection.py`, which
`tests/test_benchmark_blindness.py` now asserts is unreachable from `models | inference | baselines |
graph`.
