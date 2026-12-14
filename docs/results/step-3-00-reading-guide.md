# Step 3 — reading guide

Step 3 built the project's calibration method: **one concurrent fit of every observer's detection
parameters against a single reference**, replacing the chained, pairwise approach the published GN
series use. It was verified **Fail** on 2026-11-26 and the verdict has not changed. It is a Fail
with a substantial residue — the Maunder level, the activity confound, the overlap graph and the
detection model are all established — and a single unresolved blocker: **no fit at benchmark scale
has reached a mode**, and five routes to one have closed.

Twelve reports stand behind that sentence — **02 to 13** — written over three weeks in the order the
work happened. Several headline claims in them were **withdrawn by later ones in the same folder**.
This guide is the map; the numbers in the filenames are the reading order, and
[01, the explainer](step-3-01-how-netcal-works.md) comes before all of them.

**[14, the logical audit](step-3-14-logical-audit.md)** read all twelve against their
own tables on 2026-12-03 and found eighteen defects. **They have been corrected in place**, so each
report now says what it means; every affected report carries a dated banner naming what changed, and
the audit's status table says where each finding landed. Two of the audit's own findings were wrong
and are recorded in [its corrections](step-3-14-logical-audit.md#corrections-to-this-audit).

**[15, the drift scale](step-3-15-the-drift-scale.md)** was written on 2026-12-04 and is the
only one that *adds* a measurement rather than re-reading one. The twelve left the drift scale
declared and the audit's refit made that declaration worth 68% of the series; 15 measures the scale
itself from overlapping observer pairs — `μ_σ = −3.42` against a declared −2 — and shows that the
68% is the span of a sweep into a value the cited source rejects. The declared default moved to
**−3.4** that day, so every number in the thirteen reports before it was fitted at the **old** value;
their lineage digests are what tell the two apart.

**That declaration was withdrawn on units later the same day.** 15's estimator measures drift in
**log count**; `DRIFT_LOG_SIGMA_MEAN` is in **log threshold**, and the conversion between them was
never applied. The constant is now **−2.5** (report 18). The measurement itself is unaffected.

**[16, the drift shape](step-3-16-the-drift-shape.md)** was written the same day and is the
first to fit anything **at** the new declared value. It answers whether −3.4 is usable (it is),
re-reads the 3× ordering gate at the new centre (still not met), and fits the model's directional
drift alternative for the first time in the project's history. Read 15 before it: 15 §11 is where
the question *"does observer drift happen at all?"* is settled, and 16 assumes it.

**[18, the drift conversion](step-3-18-the-drift-conversion.md)** was written the same day
and repairs 15. 15's measurement is in **log count** and the constant it was declared into is in
**log acuity threshold**; the factor between them — the detection table's own slope — was never
applied. Computed, it moves `DRIFT_LOG_SIGMA_MEAN` to **−2.5**. At −3.4 the model barely drifts at all.
Read 15 and then 18: 15's §4 measurement stands and its §8 declaration does not.

**[17, the Godambe correction](step-3-17-the-godambe-correction.md)** was written the same day
and is not about drift at all. It closes one of the two criteria Step 3 left **unmeasured**: the
`NetCal-H` arm, the same fit read through the plain inverse Hessian, which had existed in code since
Step 3 was written and had never been run on a single world. It has now been run on 51, against a
co-fitted `NetCal`, and the correction turns out to be worth 0.66 of coverage at the 90% level.

**[19, the all-method scorecard](step-3-19-the-all-method-scorecard.md)** was written on
2026-12-05 and *adds a reading rather than a measurement*: it re-runs no fit. f51 scores Step 3's
acceptance criteria for `NetCal`; all thirteen methods were fitted on the same 51 worlds by the same
scorer, so the same card can be read for every one of them. **No method clears it.** Two results cut
against the step: **nobody at all clears the point-error bar**, which is `HoSc98`'s own score, and
**A18 — concurrent beats chained — is passed by `HoSc98` at 24 of 30** against `NetCal`'s 9, which
says the criterion measures "beats `Pathfinding`" rather than the thesis it was written for.

**[20, the period card](step-3-20-the-period-card.md)** was written on 2026-12-07 and cuts
19's eleven criteria on connectivity rather than pooling them over 1610–2026. **The pool was
averaging a win and a loss.** `NetCal`'s point error is 0.436 on connected years and **0.430** on
disconnected ones; the raw-median floor goes 0.295 → 0.459, and five of the seven published methods
return **nothing at all** past the wall. `NetCal` beats the raw median in **4** of 30 worlds where
the network is dense and **16** of 30 where it is broken — the step's thesis, which A18 cannot
express because its chained reference is absent there.

**[21, the covariance pair](step-3-21-the-covariance-pair.md)** was written on 2026-12-07 and
is a **repair of a comparison, not a new question**. 02 §4 attributes a coverage and width change to
one flag and says "same code otherwise"; its two columns were fitted three weeks and one ridge
removal apart, on different devices. Both arms refitted in one job at the live `μ_σ = −2.5` say the
**same thing**: 90% coverage 0.792 → 0.910, width 5.05 → 8.34, paired t = 6.7 and 5.5 over 30
worlds. The defect was real; the conclusion it carried was not wrong. What the repair *does* change
is what a point estimate may be asked: the two arms cannot differ there and differ on 30 of 30
worlds, so the fit's own run-to-run spread — **0.247 of cRMSE per world at −2.5, 4.6× its spread at
−3.4** — is the scale any single-fit number carries.

## The route in

1. **Start at [01, the explainer](step-3-01-how-netcal-works.md).** It is the only report in the
   folder that describes the estimator rather than a result: the pipeline end to end, what the 7,510
   entries of θ are, what each of the four likelihood terms is a likelihood of, and the one line that
   makes NetCal-M different from NetCal. Everything below assumes it.
2. **Then read [02, the results](step-3-02-results.md).** It states the surviving claim per topic,
   says in one line where a claim was retracted, and is the only document that is current
   throughout.
3. **For what Step 4 inherits**, read [03](step-3-03-global-network-calibration.md) §2 and §12 —
   the graph, the detection model, the activity map, the emission module. Everything there was
   measured *without fitting the network model* and carries no convergence caveat.
4. **For the verdict criterion by criterion**, read [05, the verification](step-3-05-verification.md).

**Everything from 06 onwards is the mode hunt.** Those eight reports exist to explain why the five
routes in [02 §1](step-3-02-results.md) are closed. Read them only if you need to know why a route
is closed rather than that it is — and read them **in order**, because each one retracts or
qualifies its predecessor.

## The twenty-two

**22** post-dates the narrative above and is summarised only in its row here. No report carries
**23**: that number stays reserved for the trust-region batch, whose
[plan](../plans/step-3-23-trust-region-optimizer.md) is the only document it has.

| # | Report | The question it was asked | Status at 2026-12-07 (**01** at 2026-12-13) |
|---|---|---|---|
| **01** | [How NetCal and NetCal-M work](step-3-01-how-netcal-works.md) | Twenty-one reports assume the machine. What *is* it? | **Current.** Measures nothing new about accuracy: 56 figures over the pipeline, the two kernels, the four terms, the fixed point, the sandwich and the arms, on a ten-observer toy network and the `tr-control-refit` real fit. Carries the step's **Fail** in §12 with the gradient in it — no fit at any size reaches a mode, the toy stopping between 1.90 and 2,335 and the 33 real arms between 7,619 and 3.3 million. **Found two defects in deployed code** (§13), reported here and not fixed here: `reference_autocorrelation` was off by one, so **27.0%** of real pair rows got the wrong ρ and **9.7%** were scored as exactly simultaneous; and the activity-conditional count prior was indexed on a scale its bins do not reach, so **63–80%** of years got one pooled row. **Both fixed 2026-12-12** under [the correction plan](../plans/step-3-24-two-corrections.md); report 24 reads the arms and has not shipped. Two further corrections to this report: §13.2 first called the two defects interacting (**corrected 2026-12-12** — they touch disjoint terms, ρ reaching Kernel A only and the count prior reaching Kernel B and occupancy only), and f111b called the Godambe bootstrap a *day*-block one (**corrected 2026-12-13** — the block is a calendar year, and the f111 frames were re-rendered). **Linked to the code 2026-12-13**: every section now points at the lines it describes, and §13 is written as history |
| **02** | [Results](step-3-02-results.md) | Eleven reports disagree — what is still true? | **Current**, and corrected 2026-12-03 for L1, L2 and M1. **§3 is rewritten**: the ordering was refitted at one code state (A1) and the 112× did not survive — it is 1.6× |
| **03** | [Global network calibration](step-3-03-global-network-calibration.md) | Can every observer be fitted concurrently against one reference? | Everything measured **without fitting** stands. §8's real-data numbers come from an unconverged fit |
| **04** | [The mode was not a mode](step-3-04-weak-mode-experiment.md) | Why does the released fit carry 271 non-positive curvature directions? | **Stands.** f48's caption and arm table corrected (N6). The PI decision it raises is still open (02 §6 item 1) |
| **05** | [Verification](step-3-05-verification.md) | Does the step clear its own criteria? | **Fail** stands: 6 pass, 7 fail, **2** unmeasured. F5 withdrawn 2026-12-02; A18b since measured and passes; the CPU-vs-GPU criterion [measured 2026-12-03](step-3-05-verification.md#cpu-vs-gpu--measured-2026-12-03) — GPU 20.2× faster, and the same fit's mean 6.7% device-dependent |
| **06** | [Drift spectrum](step-3-06-drift-spectrum.md) | How many drift degrees of freedom does the record support? | **Conclusions superseded by 07.** The machinery and the acuity-clip finding survive; the number does not |
| **07** | [Ridge removal](step-3-07-ridge-removal.md) | Were three unidentifiable ridges making the statistic unreadable? | **Stands as a mechanism.** Its level comparison and parameter counts are **corrected** (D1, D2, E1, E2): the removal's own effect on the level is **+15%**, not a doubling, and the arithmetic now closes at 1,560 parameters |
| **08** | [Benchmark truth](step-3-08-benchmark-truth.md) | Misspecified, or merely unconverged? | **Verdict withdrawn by 10**, and §1's convergence argument withdrawn too (I1) — 09 §4 refutes its direction. §3's negative result and §5's caveats stand |
| **09** | [Drift recovery](step-3-09-drift-recovery.md) | Does the drift block carry information, or only over-fit? | **Stands.** The 35% attenuation is a convergence artifact per 10; §5's implication is retracted in place; the **58/42 share is withdrawn** (F1) and the slope and residual reported in their own units |
| **10** | [Where the gain lives](step-3-10-where-the-gain-lives.md) | Where do a million nats come from? | **Stands, and is the current reading:** the gain is a level↔drift ridge, not drift. Its summary sentence (B1) and its KS bars (G1, G2) are corrected |
| **11** | [The ridge](step-3-11-the-ridge.md) | Where does the ridge run, and what flattens it? | The **11×** stands *as measured at 30 observers*. Refuted at scale by 12. §4's third criterion is **reclassified as a criterion defect**, not a failure of the arm (J1 → ADR-012) |
| **12** | [The ridge at scale](step-3-12-the-ridge-at-scale.md) | Does the 11× carry to ~355 observers? | **Stands.** It does not carry; the coordinates route closes. §3's "misspecification" is marked as the withdrawn reading it is (H1) |
| **13** | [The marginal scale](step-3-13-the-marginal-scale.md) | Can the marginal likelihood identify a drift scale? | **Stands, was never wrong, and now matters more:** the scale stays declared and the marginal likelihood is confident and wrong about it — and A1's refit shows that scale moves the series mean **68%** (qualified by [15](step-3-15-the-drift-scale.md): a bound of 9.71% inside `[−3, −1.5]`). T2's 3× was not expressible on its grid (K1 → ADR-012), and the audit's K2 against this report is **withdrawn** |
| **14** | [Logical audit](step-3-14-logical-audit.md) | Do the twelve say what they mean, and agree with their own tables? | **2026-12-03, applied the same day.** Nineteen findings, of which **eighteen stand**: K2 was wrong and is withdrawn, K1 restated, and a new D2 found while applying D1. All fixed in place; A1 needed a refit and **cost a headline** |
| **15** | [The drift scale](step-3-15-the-drift-scale.md) | What *is* the drift scale — and does observer drift happen at all? | **Measured, not declared, and the signal is real:** 1,506 overlapping pairs put `μ_σ` at **−3.42** (95% CI [−3.46, −3.38]) with no model fit in the estimator, 4.1× below the declared −2 — **and that comparison is withdrawn 2026-12-04 as a units error**: the pairs measure drift in **log count**, the declared constant is in **log threshold**, and the two differ by the detection table's elasticity. Read its `μ_σ` as `μ_count`; the measurement stands, the declaration does not. §11 (added 2026-12-04) answers the PI's challenge: the drift survives two composition-free estimators, `0 of 2,400` bootstrap draws gave a non-positive slope, and where the confound can act the correction moves drift **up**. §3's "a bound" is **narrowed** by 16 to the range it was measured over |
| **16** | [The drift shape](step-3-16-the-drift-shape.md) | Is the declared −3.4 usable, and is drift directional? | **Every reading here is at `μ = −3.4`, which was superseded by −2.5 the same day** (see 15, 18) — they stand as readings at that value (ADR-013 rule 5) and gain a third reading when these arms are refit. **G1 passes** — `d_eff` 2,805 against a bar of 2,701 — and the "cliff" between −3 and −5 was an artifact of having no arms in it. **G2 fails again**: the 3× rule reads 2.27× at μ = −3.4 against 1.56× at μ = −2, so it is not met at either value. The directional `linear` model was fitted for the **first time ever** and moves the series **101%**, more than the scale does — but its block is 8× smaller, so it bounds rather than settles |
| **17** | [The Godambe correction](step-3-17-the-godambe-correction.md) | Is the sandwich covariance necessary, or would `H⁻¹` do? | **Necessary, and not close.** 51 worlds, both arms co-fitted (102 cells, one code state, one device, one core count): `H⁻¹` covers **0.098** at the 90% level against the sandwich's **0.761**, on an interval **38×** narrower, and under-covers in **all 20** scenario × level cells. Its own pre-committed bar was underspecified and is recorded as a **criterion defect** — met under two readings of "spread", not under the third — so the conclusion rests on the project's standing 0.10 deviation bar instead. **Neither arm is calibrated**: the mode is still not a mode |
| **18** | [The drift conversion](step-3-18-the-drift-conversion.md) | 15 measured drift in log *count* and declared it in log *threshold*. What is the factor, and what does the measurement say once it is applied? | **`DRIFT_LOG_SIGMA_MEAN` moves −3.4 → −2.5, and at −3.4 the model barely drifts at all**: the record's variogram rises **2.82×** over 13 years, a walk at −3.4 rises **1.22×**, a drift-free world **1.07×**. The factor `∂log k/∂log T` is computed by differentiating the deployed interpolant — median **0.253** over 508 observers, but running 0.03 to 1.2 across the table, so no scalar conversion is possible. Four of five readings sit within 0.045 of −2.5. **15's §4 measurement is unaffected; its §8 declaration is withdrawn.** Also kills a claim this report's own first draft made: a walk through the table curves the variogram **up**, so 15 §4's saturation is *not* a map artifact. **The −2.5 is provisional: both routes' gates fail.** G-C1, the inverse route's, fails **7 of 8 arms** — the top rung is recovered to 0.03 and the middle rungs to 0.1–0.5, and no single conversion factor fits the ladder. G-F1, the forward route's — the route that actually produced −2.5 — fails **3 of 8 rungs**, after its noise model was found wrong twice and repaired. **That repair is the third finding.** The matcher drew the pair's counting noise as two independent Poisson terms, which overstates the real floor by **2.8–3.1×** on the planted worlds and **3.8× on the real record**, and it had no term at all for the white year-level variance that is **71%** of the record's own intercept. Repaired, the ladder goes 0 → 3 of 8 with its null restored, and **the real record returns −2.500 unchanged** — the Poisson excess had been standing in for the missing term. What is left of the failure splits by *realization*, not by rung: the pooled variogram the forward route matches has no composition control, and on one of the two seeds its slope is flat while the planted drift quadruples. **§4's claim** that the route is biased toward too little drift is **withdrawn** |
| **19** | [The all-method scorecard](step-3-19-the-all-method-scorecard.md) | Step 3's card scores one method. What do the other twelve score on it? | **Stands, and takes the authority off two of the criteria.** No refit: all thirteen methods were already scored on the identical 51 worlds. **No method clears the card.** Of the four posed all eleven transferable criteria, `NetCal` passes **5**, `NetCal-M` 3, `GRP` 1, `UEA21` **0**. **Point error: 0 of 12** — the bar is `HoSc98`'s own pooled score and nothing beats it, so the criterion measures the bar. **A18 is passed by `HoSc98`, 24 of 30**, against `NetCal`'s 9 and `naive-median`'s 18: read across the benchmark it measures "beats `Pathfinding`", not "concurrent beats chained". A15 and A16 stay `NetCal`'s outright, with the naive floors tying it on the Maunder level. Drawn on one shared ratio axis, the misses also **reorder**: the benchmark's deepest are in **interval calibration**, not point error — the worst coverage miss among the nine real methods is **5.45×** against the worst point-error miss's **3.33×**. The card is pooled, so [03 §9's f44](step-3-03-global-network-calibration.md) must be read beside it |
| **20** | [The period card](step-3-20-the-period-card.md) | 19 pools 1610–2026. What do the same criteria say on each side of the overlap graph's wall? | **Stands, and the pooling was hiding the step's own thesis.** No refit; the partition is measured per world from that world's own graph, never the real record's. 28 of 30 worlds wall at **1774**, as the real record does; two at 1841. **`NetCal`'s point error is flat across the wall** — 0.436 connected, **0.430** disconnected — while `naive-median` goes 0.295 → **0.459** and five of seven published methods return **nothing**. So the floor-comparison **reverses**: `NetCal` beats the raw median in **4** of 30 connected worlds and **16** of 30 disconnected ones, which is the thesis A18 was written for and cannot test, since `Pathfinding` reaches no disconnected year. Two bars become per-period **frontier** bars, and the connected ones turn out to be the published ones: `HoSc98`'s connected cRMSE is **0.335196**, its pooled headline value to every digit, so Step 3's field-derived bars were connected-period bars all along. **A weaker bar is not a stronger method**: `NetCal`'s disconnected point-error pass is against `UEA21` on 83% of the period, and `naive-median` clears the same bar. A16 **cannot be asked** past the wall — 18 of 4 500 case-study observer rows sit there. The 2011–2026 block is a withheld-KMAS artifact and is labelled one |
| **21** | [The covariance pair](step-3-21-the-covariance-pair.md) | 02 §4 says "same code otherwise", and it was not. Does its reading survive a controlled contrast? | **It does, and the control it was missing is now measured.** Both arms refitted in one job, 60 cells at `μ_σ = −2.5`: 90% coverage **0.792 → 0.910** and 90% width **5.05 → 8.34**, paired **t = 6.7** and **5.5** over 30 worlds, against 02 §4's 0.801 → 0.909 and 4.20 → 7.70. Every one of the six interval changes resolves on both readings and agrees in sign. **The point estimate resolves on neither**: no covariance block can move a mode, and the two arms differ on 30 of 30 worlds at **t = −1.16**, the cross-job columns at **t = −0.47**. So 02 §4's straddle is a defect in kind that its own numbers cannot size — and the plan's 0.01 bar, taken from the `netcalh` job's 0.001 pooled agreement, was **30 per-world differences cancelling**, not a floor; recorded as the fourth Step 3 criterion defect. The spread itself is the Step 4 finding: **sd 0.247 per world at −2.5 against 0.0542 at −3.4**, F = 20.9 on 29, 29 df |
| **22** | [The OU prior](step-3-22-the-ou-prior.md) | Does an Ornstein–Uhlenbeck drift prior fix the conditioning the walk cannot? | **Fitted and closed on 2026-12-08; OU is not adopted.** Ten arms, one batch, one code state. **G-OU-1 fails**: the candidate ℓ = 20 yr reaches `mode_grad_max` 190,305 against a bar of 19,853 — **9.59×** — and the best arm, ℓ = 40, misses by 0.02%, well inside the batch's own 2.700× OU refit spread. **G-OU-0 passes** at scale (`ou-inf` reproduces the walk to 0.773%) and **G-OU-4 passes** (the 95% CI for ℓ̂ excludes ≤ 10 yr under both activity controls). **G-OU-3 is a bound**: ℓ moves the series mean 44.92%, which the amplitude-matched control puts down to shape rather than amount. **G-OU-2 stays blocked** on generalizing `run_benchmark_truth.py`. The recommendation reverts to the KL/DCT rank-truncation route, which needs its own plan |
| **24** | [The two corrections](step-3-24-the-two-corrections.md) | 01 §13 found two one-line defects inside the likelihood. What was fixing them worth? | **One halved the record; the other moves nothing; the card sees neither.** Four arms, one `source_sha256`, each reaching the old behaviour through a flag. The count prior's activity scale took the fitted GN mean **8.124 → 3.864** and the median threshold **100.3 → 50.4 MSH**; the lag off-by-one, which hit **27.0%** of pair rows but only **10.2%** of pair observations (the table is collapsed, and the lag-0 rows most of all), is worth **+0.300** alone and **+0.005** after the first. **The interaction is −0.295**, 7% of the main effect — which replaces 01 §13.2's assertion that the defects interact: `pair_rho` reaches Kernel A only and `slot_count_pmf` Kernel B and occupancy only, so the terms are **disjoint**. The corrected series is **less** certain, not more: ensemble sd 15% → **42%** of the level. Noise-free recovery passes the 1% bar on the fully corrected arm **only** (|bias| 0.0069 against 0.0599). Across 51 refitted worlds, **1 of 18 sign tests** clears p = 0.05 and the two methods move in **opposite** directions, so **no card criterion moves distinguishably**. Every pre-fix reading is **retained, not withdrawn** (ADR-013 rule 5). **The day-tolerance sweep was refitted 2026-12-14 and its slope was the defect**: fitted through it the series rose **+7.5%** from tolerance 2 to 10, corrected it is flat at **−0.9%**. Step 2's `{0,1,2,3,5}` cells were *not* affected — they hold no NetCal cell — which corrects this report's own first draft. Its one-code-state guard was also **reading a key that does not exist**, so it passed without checking; the claim held, the check did not |
| **25** | [The linear step](step-3-25-the-linear-step.md) | Is proportional drift the wrong step law, and is the 500 MSH ceiling doing anything? | **Lower the ceiling; hold the step law.** Six arms, 55 min. The clip 500 → 200 MSH moves the series **0.2%** and puts 47 of 5985 slots on it, so it is nearly free. Linear-step drift does what ADR-016 claimed — median career move in log threshold **0.103 → 0.029**, and the share past each observer's own prior p95 **10.7% → 1.8%** against 5% for a correct prior — but its recovery gate **fails** and `DRIFT_LINEAR_SIGMA_MSH = 4.48` stays barred from a released run. **Two retractions of this branch's own claims.** The drift-vs-threshold slope that looked like it favoured one step law was measured in log *count* and declared in log *threshold*; recomputed from `slots.parquet` the linear arms' sign **flips**, and on planted worlds with **zero** drift the same estimator returns **+0.401**, larger than the record's own +0.314 — it is an artifact. And the PI's "+68% of base" objection is a **ratio** (0.519 in log units, not 0.68), measured against a career **span** where the bar is an **endpoint**; read correctly the walk's own prior is **too loose**, and the tail observers are the **best** constrained, not the worst |

## The retraction graph

Five claims in this folder were overturned by later work in this folder. Nothing was rewritten to
hide it, which is why the graph has to be read rather than inferred:

- **06 → 07.** The drift-spectrum number (`d_eff ≈ 4,905`) failed its own calibration gate; the
  cause was three likelihood ridges, removed in 07. *Nothing in 06 about the record stands.*
- **08 → 10.** The misspecification verdict (775×, 4,289×) was measured at points no fit had
  reached. At a genuine mode the same statistic reads 4.94×. *The verdict is withdrawn; the
  measurements stand as measurements.*
- **11 → 12.** The 11× condition-number repair was fitted at benchmark scale and returned 0.33× and
  1.70×. *The 11× stands at 30 observers and does not transfer.*
- **05 F5 → withdrawn.** A18b's producer did not exist when the verification ran. It landed the next
  day, and A18b passes (slope +0.063/decade).
- **14 → 02.** The audit's A1 found that §3's **112×** sensitivity ordering compared arms fitted
  either side of the ridge removal. The refit at one code state did not repair the ordering — it
  reversed it: the drift spread is **68%**, not 0.96%, against the fingerprint weight's 106%, a
  ratio of **1.6×**. *The 112× and "`w` is the most consequential open choice" are withdrawn; the
  declared drift scale becomes a first-order decision for Step 4.*
- **15 → 16.** 15 §3 read the declared scale's effect as "a bound, not a measurement" from four
  arms spanning `[−3, −1.5]`. Arms at −4 and −3.5 now exist and the refit noise is resolved into its
  parts: at a **fixed core count** a refit moves an arm ≤ 3.24%, and against that `[−3, −1.5]`
  (5.09%) is still a bound while `[−4, −3]` (17.51%) is **resolvable**. *The claim holds where it
  was measured and does not extend to the low end, where the declaration now sits.*
- **16 → 16.** The plan for 16 described a "cliff" in `d_eff` between −3 and −5 and built a gate
  around it. *There is no cliff — the decline is smooth and the appearance came from a two-log-unit
  gap with no arms in it.* The gate still did its job: it said the declared value is usable.
- **02 → 15.** The 68% is the span of a sweep across `μ_σ ∈ {−5, −2, 0}`, and the source it traces
  to rejects both endpoints: the −5 vs −2 leg is **4.01%** and the −2 vs 0 leg is **68.06%**. Four
  arms inside `[−3, −1.5]` span **9.71%** against a plain refit's **9.28%**. *The 68% stands as
  published and is now qualified: inside the defensible range the scale's effect is a bound, and
  the scale itself is measured rather than declared from essay-rater psychometrics — at −3.42 in
  log count, which [18](step-3-18-the-drift-conversion.md) converts to a declared −2.5.*
- **14 → 14.** The audit retracted one of its own findings. **K2 was wrong** — it called "0.8
  log-units" a point that names no grid node, on the assumption that 13's grid is uniformly spaced
  0.5; the grid is `[-6, -5, -4, -3, -2.5, -2, -1.5, -1.2]` and −1.2 is a node. *13's sentence was
  correct and the audit's banner was the error.* K1 survives for a different reason: the grid's
  ceiling, not its spacing.

## How this folder is organized

- **00–02** orientation — the guide, the explainer, the surviving claims; **03–05** the step as
  delivered and judged; **06–13** the investigation in the order the retractions happened; **14**
  the audit; **15–22** the measurements and readings taken after it.
- **The plan for each report is the same number in [`docs/plans/`](../plans/).** 04, 05, 14, 17 and
  18 have no plan — the weak-mode diagnosis came out of the implementation session, the verification
  follows the standing protocol, and the audit and the two same-day corrections were written against
  the reports already on disk. Plan **23** has no report: its arms ran, and the gradients they
  reached are read in [01 §12](step-3-01-how-netcal-works.md).
- The step's **specification** is [`docs/05_roadmap/step-3-global-network-calibration.md`](../05_roadmap/step-3-global-network-calibration.md)
  and carries no secondary number, because there is only one of it.
- The roadmap's [claim ledger](../05_roadmap/README.md) is the other front door: it records each
  Step 3 claim with the report it came from and the date it was qualified.
- Every number in these reports traces to a committed CSV under [`data/`](data/) and the figure
  beside it; the figures are in [`figures/step-3/`](figures/step-3/).

## The renumbering (2026-12-13)

The explainer was written last and numbered 23. On 2026-12-13 the PI made it the **second document
in the folder and report 01**, because nothing else in the sequence is readable without it. Every
report after it moved up one, and each carries a one-line note saying what it used to be. Plans were
renumbered in step, so plan N still belongs to report N.

| was | is | report |
|---|---|---|
| 23 | **01** | [How NetCal and NetCal-M work](step-3-01-how-netcal-works.md) |
| 01 | **02** | [Results](step-3-02-results.md) |
| 02 | **03** | [Global network calibration](step-3-03-global-network-calibration.md) |
| 03 | **04** | [The mode was not a mode](step-3-04-weak-mode-experiment.md) |
| 04 | **05** | [Verification](step-3-05-verification.md) |
| 05 | **06** | [Drift spectrum](step-3-06-drift-spectrum.md) |
| 06 | **07** | [Ridge removal](step-3-07-ridge-removal.md) |
| 07 | **08** | [Benchmark truth](step-3-08-benchmark-truth.md) |
| 08 | **09** | [Drift recovery](step-3-09-drift-recovery.md) |
| 09 | **10** | [Where the gain lives](step-3-10-where-the-gain-lives.md) |
| 10 | **11** | [The ridge](step-3-11-the-ridge.md) |
| 11 | **12** | [The ridge at scale](step-3-12-the-ridge-at-scale.md) |
| 12 | **13** | [The marginal scale](step-3-13-the-marginal-scale.md) |
| 13 | **14** | [Logical audit](step-3-14-logical-audit.md) |
| 14 | **15** | [The drift scale](step-3-15-the-drift-scale.md) |
| 15 | **16** | [The drift shape](step-3-16-the-drift-shape.md) |
| 16 | **17** | [The Godambe correction](step-3-17-the-godambe-correction.md) |
| 17 | **18** | [The drift conversion](step-3-18-the-drift-conversion.md) |
| 18 | **19** | [The all-method scorecard](step-3-19-the-all-method-scorecard.md) |
| 19 | **20** | [The period card](step-3-20-the-period-card.md) |
| 20 | **21** | [The covariance pair](step-3-21-the-covariance-pair.md) |
| 21 | **22** | [The OU prior](step-3-22-the-ou-prior.md) |
| 22 | **23** | *reserved* — the trust-region batch, [plan only](../plans/step-3-23-trust-region-optimizer.md) |
| 24 | **24** | [The two corrections](step-3-24-the-two-corrections.md) — unchanged |
| 25 | **25** | [The linear step](step-3-25-the-linear-step.md) — unchanged |

**Anything written before that date uses the old numbers**, including commit messages, run logs and
the `meta.json` of every fit. The filename is the thing to trust: it moved with the report.
