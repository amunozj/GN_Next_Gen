# Roadmap

Six steps from the assessment ([../01_assessment/assessment.md §5](../01_assessment/assessment.md)). Each step has a
spec here; a Claude Code session turns a spec into a plan (`/plan-step N` → `docs/plans/step-N-plan.md`), the PI
approves it, then `/implement-step N` builds it and `/verify-step N` checks it (`docs/results/step-N-verification.md`).

```
Step 1  Data foundation + viability checks
   │      (loaders, data issues, data refresh, birth-death/thinning check, area-distribution stationarity)
   ▼
Step 2  Blind benchmark  ──────────────────────────────┐ (scores every later method)
   │      (synthetic observers on the real graph; legacy baselines)
   ▼                                                    │
Step 3  Global network calibration (Approach 2)         │
   │      (concurrent fit, graph diagnostics, initializer)
   ▼                                                    │
Step 4  Joint latent-population model (Approach 1)  ◄───┘
   │      (exact forward filter, FFBS ensemble → sunspot-only series v0)
   ├──────────────► Step 5  Neural emission calibrator (only if Step 4 PPCs fail for some observers)
   └──────────────► Step 6  Proxy-informed variant (behind the firewall)
```

## Status

Update this table at the end of every `/implement-step` and `/verify-step`.

| Step | Spec | Plan | Status | Verification |
|---|---|---|---|---|
| 0 | Clean slate (this repository's initial content) | — | Done (2026-10-28) | — |
| 1 | [step-1-data-foundation-and-viability.md](step-1-data-foundation-and-viability.md) | [step-1-plan.md](../plans/step-1-plan.md) | **Pass with caveats** (verified 2026-11-22) | [results](../results/step-1-data-foundation.md) · [verification](../results/step-1-verification.md) |
| 2 | [step-2-blind-benchmark.md](step-2-blind-benchmark.md) | [step-2-plan.md](../plans/step-2-plan.md) | **Pass with caveats** (verified 2026-11-22) | **[reading guide](../results/step-2-00-reading-guide.md)** · [how a world is built](../results/step-2-01-world-construction.md) · [how an observer is built](../results/step-2-02-observer-construction.md) · [results](../results/step-2-03-blind-benchmark.md) · [verification](../results/step-2-04-verification.md) |
| 3 | [step-3-global-network-calibration.md](step-3-global-network-calibration.md) | [step-3-03-plan.md](../plans/step-3-03-plan.md) · [drift-identifiability](../plans/step-3-06-drift-identifiability.md) | **Fail** (verified 2026-11-26) — 6 criteria pass, 7 fail, 3 unmeasured; A18b since measured and **passes**, and the CPU-vs-GPU criterion measured on 2026-12-03 (GPU **20.2× faster** on the full network, and the same arm's mean **6.7%** device-dependent), leaving 2 unmeasured. The re-run is blocked on the drift parameterization, and the measurement meant to settle it **failed its own gate** (2026-11-27): the measurement built to settle it failed its own calibration gate and its number is void. The three ridges behind it are now removed (2026-11-28) and the block descends, but the fit still does not reach a mode and the gate stays unread. The sealed truth appeared (2026-11-28) to answer the question directly — the drift block **misspecified** rather than unconverged — and **that verdict was withdrawn on 2026-11-29**: the statistic it rests on is not interpretable away from a stationary point, and at a genuine mode on 30-observer worlds it reads 4.94× rather than 775×/4,289×. The block **does** recover real drift (S9), at ~35% of amplitude at benchmark scale but **92% at 30 observers where the fit converges**, so the attenuation is itself read as a convergence artifact. The parameterization route to that mode is now closed (2026-12-01): the 11× ridge repair does not carry from 30 observers to ~355. The marginalization route is closed too (2026-12-02): a fitted drift scale is identified but uninformative — the marginal likelihood peaks at the declared scale on a drift-free world, T2 = 1.00× against 3× — a bar its own grid could not express, whose ceiling caps the ratio at 2.23×, so the gate is recorded as a criterion defect and the route closes on the coinciding peaks instead. The scale stays declared — and the refit below shows what that declaration costs. **Audited 2026-12-03** (18 findings; the audit itself corrected on two of them) and the findings applied, with the rule-design lessons fixed in [ADR-012](../06_decisions/ADR-012-gate-design.md). The six sensitivity-ordering arms were **refitted at one code state and one device** on 2026-12-03, the comparison the 112× was read off having been fitted across a commit that changed the model, and **the ordering did not survive**: the drift spread is **68%**, not 0.96%, against the fingerprint weight's 106% — a ratio of **1.6×**, so the pre-committed 3× rule is not met. The 68% is ~10× the device floor now measured on that same fit, while the 0.96% it replaced sat *below* it and the declared drift scale is a first-order choice for Step 4 rather than a footnote. **The scale was then measured rather than declared** (2026-12-04): 1,506 overlapping observer pairs give `μ_σ = −3.42` with no model fit in the estimator, 4.1× below the declared −2, and the 68% is qualified — it is the span of a sweep whose endpoints the cited source rejects, while inside `[−3, −1.5]` the spread is 9.71%, the size of a plain refit, so a bound. **Both followed up 2026-12-04**: the drift signal survives two composition-free estimators and a planted-artifact control (0 of 2,400 bootstrap draws non-positive), the declared −3.4 clears its G1 bar at `d_eff` 2,805, the 3× rule re-read at the new centre gives **2.27× — still not met**, and the never-before-fitted directional `linear` model moves the series **101%**, more than the scale does. **The declaration was then withdrawn on units the same day**: the variogram measures drift in log *count*, `DRIFT_LOG_SIGMA_MEAN` is in log *threshold*, and the detection table's elasticity between them was never applied — found by running the estimator through the full pipeline on worlds whose drift was planted, where it recovers 0.31–0.44 of the truth. The measurement stands as a count-space number. **The conversion was then derived the same day**: the factor is the detection table's own slope, median **0.253** over 508 observers but running 0.03 to 1.2 across the table, so no scalar conversion exists; `DRIFT_LOG_SIGMA_MEAN` **moves to −2.5**, with four of five readings across four fits within 0.045 of it. At −3.4 the model's variogram rises **1.22×** over 13 years against the record's **2.82×** and a drift-free world's **1.07×**. The bracket's width is the convergence problem arriving through the thresholds the conversion is evaluated at: the declared scale moves the answer 0.045, which fit is asked moves it 0.46. The rule that would have caught the error is [ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md) (accepted 2026-12-04). **That conversion is now provisional** (2026-12-05): the drift ladder — five planted scales on one world, S7/S11/S12/S13/S9 — **fails its pre-committed gate G-C1 in 7 of 8 arms**, recovering the top rung to 0.03 in `μ` and the middle rungs to 0.1–0.5, with an implied conversion factor that varies up to 3× *within* one arm. G-C2 passes 8 of 8, so the estimator detects and orders the planted drift but does not scale with it. The failure is the **inverse** route's and −2.5 came from the **forward** route. **That route was then run on the same ladder, the same day, and failed too** — and the failure turned out to be the matcher's own noise model. Its first reading was **0 of 8 rungs**, with 7 of the 8 returning a value at or below their own resolvable floor: "no drift resolvable" on a world that has some. The model drew the pair's counting noise as two **independent** Poisson terms, and measured on the days that overstates the real floor by **2.8–3.1×** on the planted worlds and **3.8× on the real record**; it also had no term at all for the white year-level variance that is **71%** of the record's own variogram intercept (the floor is **0.0048** against an intercept of **0.0167**). **Repaired in both halves, the ladder goes to 3 of 8 with its null restored, and the real record returns −2.500 unchanged** — the Poisson excess had been standing in for the missing term, so correcting both leaves the slope where it was. This **withdraws report 18 §4's claim** that the route is biased toward too little drift. What remains of the failure splits by *realization* rather than by rung — one seed recovers 3 of 4, the other 0 of 4 — because the forward route matches a pooled variogram with **no composition control**, and on that seed its observed slope is flat while the planted drift quadruples. So −2.5 stands as the released value, now on a repaired route, with G-F1 still failed and the next fix named. [ADR-015](../06_decisions/ADR-015-per-observer-drift-scale.md) is written as the PI pre-committed, proposing a per-observer `σ_T` — and the repair weakened its case, since it moved the route without touching the parameterization. Separately, the **`NetCal-H` criterion was measured** the same day on 51 worlds with both arms co-fitted: the plain inverse Hessian covers **0.098** at the 90% level against the Godambe sandwich's **0.761**, on an interval **38×** narrower, leaving **1** criterion unmeasured. **That last one, A21, was measured 2026-12-05** and the tally closes at **0 unmeasured**: the break detections never reached the scorer, and with both links fixed and 102 cells refitted the columns are finite in 100 of 102 (the 2 are S5, which plants no breaks). The criterion is **Pass** — its bar is finiteness — and the number it reports is that the detector has **almost no skill**: pooled over S2–S4, POD **0.024**, FAR **0.987**, Heidke **0.0027**, raising about twice as many detections as there are breaks and agreeing with the truth on 9 of 40 stations in a worked cell. **The card was then read for every method** (2026-12-05), with no refit: **no method clears it**, **point error is 0 of 12** because its bar is `HoSc98`'s own score, and **A18 is passed by `HoSc98` at 24 of 30** against NetCal's 9 — so two of the bars measure the bar rather than the thesis, while A15 and A16 stay NetCal's outright. The Fail verdict is undisturbed | **[reading guide](../results/step-3-00-reading-guide.md)** · **[the explainer](../results/step-3-01-how-netcal-works.md)** · **[surviving claims](../results/step-3-02-results.md)** · [results](../results/step-3-03-global-network-calibration.md) · [weak-mode](../results/step-3-04-weak-mode-experiment.md) · [drift spectrum](../results/step-3-06-drift-spectrum.md) · [ridge removal](../results/step-3-07-ridge-removal.md) · [benchmark truth](../results/step-3-08-benchmark-truth.md) · [drift recovery](../results/step-3-09-drift-recovery.md) · [the ridge](../results/step-3-11-the-ridge.md) · [the ridge at scale](../results/step-3-12-the-ridge-at-scale.md) · [the marginal scale](../results/step-3-13-the-marginal-scale.md) · [the drift scale](../results/step-3-15-the-drift-scale.md) · [the drift shape](../results/step-3-16-the-drift-shape.md) · [the Godambe correction](../results/step-3-17-the-godambe-correction.md) · [the drift conversion](../results/step-3-18-the-drift-conversion.md) · [the all-method scorecard](../results/step-3-19-the-all-method-scorecard.md) · [verification](../results/step-3-05-verification.md) · [logical audit](../results/step-3-14-logical-audit.md) |
| 4 | [step-4-joint-latent-population-model.md](step-4-joint-latent-population-model.md) | — | Not started | — |
| 5 | [step-5-neural-emission-calibrator.md](step-5-neural-emission-calibrator.md) | — | Not started (conditional) | — |
| 6 | [step-6-proxy-informed-variant.md](step-6-proxy-informed-variant.md) | — | Not started | — |

Status values: Not started → Planned (plan approved) → In progress → Implemented → Verified (or Not needed, for Step 5).

### Out-of-band work already landed

| Work | Plan | Status | Results |
|---|---|---|---|
| Raw-data renovation (2026-10) | [raw-data-renovation-plan.md](../plans/raw-data-renovation-plan.md) | Done (2026-10-29) | [raw-data-renovation.md](../results/raw-data-renovation.md) |
| OU drift prior (2026-12) | [step-3-22-ou-drift-prior.md](../plans/step-3-22-ou-drift-prior.md) · [results](../results/step-3-22-the-ou-prior.md) | **Fitted and closed; OU not adopted** (2026-12-08). Ten arms, one batch, one code state. **G-OU-1 fails**: the candidate ell=20 is 9.59x the bar and the best arm ell=40 misses by 0.02%, far inside the batch's own 2.700x OU refit spread. **G-OU-0 passes** at scale (ou-inf reproduces the walk to 0.77%) and **G-OU-4 passes** (95% CI for ell excludes <= 10 yr under both activity controls). **G-OU-3 is a bound**: ell moves the series mean 44.92%, and the amplitude-matched control puts that down to shape, not amount. **G-OU-2 stays blocked** on generalizing `run_benchmark_truth.py`, which is centred-arm-specific. Recommendation reverts to the KL/DCT rank-truncation route, which needs its own plan. | closed |
| Trust-region optimizer (2026-12) | [step-3-23-trust-region-optimizer.md](../plans/step-3-23-trust-region-optimizer.md) | **Approved, run and closed; the route does not reach a mode** (2026-12-08). Nine arms, one batch, one `source_sha256`, zero failures. **G-TR-1 fails**: the bar is 0 of 40 probed negative-curvature directions still improving, and the best arm reaches 29. The gate is also unreadable as posed — every trust arm sits 442,650-593,335 nats *below* the co-fitted control, so its invariance clause does not hold and the probe compares points that are not the same point. Every arm terminated on an iteration limit, not at a stationary point. **G-TR-2 fails on every arm**: the bar is control/10 = 3,383 free `grad_max` against a best of 7,619, and the control pair's own refit spread is 4.350x (not the 2.700x the bar was derived from), so `tr-constr`'s apparent 4.4x gain is inside refit noise. **G-TR-3 is not readable**: the series moves -54%, but that reading was conditional on G-TR-1, and a -54% move at an objective half a million nats worse is a point the fit never reached. **G-TR-4 passes**: every arm under 0.84 h against a 2 h bar. The budget route is closed by `tr-constr-long`: 5x the iterations bought 28,660 nats of a 471,310-nat deficit (6%), so closing it needs ~37,000 iterations (~10.4 h), past the cost bar. Recommendation moves to **marginalizing zeta with a stochastic log-determinant**, which needs its own plan. **No report**: the numbers are in [`step3_trust_region.csv`](../results/data/step3_trust_region.csv) and [`step3_trust_region_objective.csv`](../results/data/step3_trust_region_objective.csv), and the gradients those arms reached are read in [report 01 §12](../results/step-3-01-how-netcal-works.md). | closed |
| NetCal explainer (2026-12) | [step-3-01-netcal-explainer.md](../plans/step-3-01-netcal-explainer.md) | **Built and delivered** (2026-12-12). The one Step 3 report that describes the estimator rather than a result: pipeline, the two kernels, the four likelihood terms, the outer fixed point, the Godambe sandwich and the arms, in 56 figures on a ten-observer toy network and the `tr-control-refit` real fit. **Measures nothing new about accuracy** and carries the step's Fail with the gradient in it. **Found two defects in deployed code, reported not fixed here:** `reference_autocorrelation` was off by one, so 27.0% of real pair rows got the wrong rho and 9.7% were scored as exactly simultaneous -- 10.2% and 3.4% of pair *observations*, since the table is collapsed and the lag-0 rows most of all; and the activity-conditional count prior was indexed on a scale its bins do not reach, so 63-80% of years got one pooled row. **Both were fixed 2026-12-12** under the [correction plan](../plans/step-3-24-two-corrections.md) -- the lag index shifted with an 0.0 fallback for an unmeasurable lag, and `empirical_count_pmf`'s weighting default moved from emergence to instantaneous -- each with the guard that would have caught it, and each old behaviour reachable behind a `legacy_*` flag so the 2x2 arms ran at one `source_sha256` (**both flags removed 2026-12-14**, once report 24 shipped). [Report 24](../results/step-3-24-the-two-corrections.md) reads those arms and **has shipped** (2026-12-14). The report called the two defects interacting; **corrected 2026-12-12** -- they touch disjoint terms (rho reaches Kernel A only; the count prior reaches Kernel B and occupancy only), so the 2x2 measures the interaction instead of assuming it. **Corrected again 2026-12-13**: f111b called the Godambe bootstrap a *day*-block one when the block is a calendar year, so the f111 frames were re-rendered and `composite_loglik`'s docstring fixed. **Linked to the code 2026-12-13**, every section pointing at the lines it describes, with Section 13 rewritten as history. | [results](../results/step-3-01-how-netcal-works.md) |
| Two likelihood corrections (2026-12) | [step-3-24-two-corrections.md](../plans/step-3-24-two-corrections.md) | **Fixed, measured and shipped** (2026-12-14). Four arms at one `source_sha256`, each reaching the old behaviour through a flag. The count prior's activity scale was worth **8.124 -> 3.864** on the fitted GN mean and **100.3 -> 50.4 MSH** on the median threshold; the lag off-by-one is worth **+0.300** alone and **+0.005** after it. **The two do not interact**: the cross term is **-0.295**, 7% of the main effect, which confirms report 01 §13.2's correction. Noise-free recovery clears the 1% bar on the fully corrected arm **only** (|bias| 0.0069 against 0.0599). **The blind card does not move**: across 51 refitted worlds (both arms co-fitted, never against the released grid) 1 of 18 sign tests reaches p = 0.05 and the two methods move in opposite directions, so no accuracy claim is made under ADR-007. Pre-fix readings are **retained, not withdrawn** (ADR-013 rule 5). **Follow-up closed 2026-12-14**: both `legacy_*` flags removed, at the cost of the re-runnability of batches A and B -- `git checkout 58b2f43` reproduces them, and both scripts refuse with that instruction rather than failing three frames down. **Follow-up closed 2026-12-14**: the day-tolerance sweep was refitted, three arms at one `source_sha256`, 90.5 min. **Its slope was the defect** -- fitted through it the series rose **+7.5%** from tolerance 2 to 10, corrected it is flat at **-0.9%**, and the threshold slope shrank 3.7x. Two corrections to report 24 fell out of it: Step 2's `{0,1,2,3,5}` cells were never affected (eleven baselines, no NetCal cell), and the one-code-state guard was reading `source_sha256` from the wrong level of `lineage.json`, so it passed vacuously in this batch and in batch A -- the claim held, the check did not. | [results](../results/step-3-24-the-two-corrections.md) |
| Linear-step drift and a run-parameter clip (2026-12) | [step-3-25-linear-step-drift.md](../plans/step-3-25-linear-step-drift.md) · [ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md) | **Run and reported; ceiling adopted, step law held** (2026-12-14). Six arms, 55 min, none failed. Lowering the acuity clip 500 -> 200 MSH moves the series **0.2%** and puts 47 of 5985 slots on it, so it is nearly free; the clip is now a run parameter. Linear-step drift cuts the median career move in log threshold **0.103 -> 0.029** and the share past each observer's own prior p95 **10.7% -> 1.8%**, but its recovery gate **fails**, so `DRIFT_LINEAR_SIGMA_MSH = 4.48` stays barred from a released run and **ADR-016 stays Proposed**. **Two of this branch's own claims were retracted**: the drift-vs-threshold slope was measured in log *count* and declared in log *threshold* (recomputed, the linear arms' sign flips, and planted zero-drift worlds return +0.401 from the same estimator, so it is an artifact); and the "+68% of base" objection is a ratio compared against a career span, which read correctly says the walk's prior is **too loose**. Also fixed: `prior_information_share` reported a 1e303 sentinel wherever the curvature trace is negative, and now reports NaN with the trace beside it. | [results](../results/step-3-25-the-linear-step.md) |

**The OU arms were a pre-committed batch, and the gate that would have adopted them failed.** Plan
step-3-21 fixed all five gates and their bars before any arm ran, and the PI decided at approval that a
passing G-OU-1 would **adopt OU officially**. G-OU-1 failed, so that branch never opened: **nothing is
superseded**, the released model stays the random walk, and every existing Step 3 number stands as it is
([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 5). No benchmark scores were
run, so no claim is made that either shape scores better
([ADR-007](../06_decisions/ADR-007-benchmark-first-limiting-cases.md)). What the batch does leave behind
is a measured floor under the drift correlation length and a walk-nesting test any future drift shape can
reuse.

**Step 1 starts from renovated data, not from the clean-slate snapshot.** The reference survey is now
five per-survey, per-group catalogues covering 1825–2026 with group lifetimes
(`data/raw/reference_groups_2026-10/`), the observation database is v1.3 (1610–2010), and
`gn_observer_extension_2026-10/` carries daily counts to 2026. [ADR-009](../06_decisions/ADR-009-reference-survey-and-anchored-epochs.md)
settles the reference and the two anchored epochs that ADR-003 had deferred to Step 1, so the spec's
first two open questions are already answered.

Four issues are open and bite in Step 1 — **D16** (do not key on `(date, station)`), **D17** (size K
from a robust quantile, not `max(GROUPS)`), **D22** (exclude the colliding KMAS groups from lifetime
work) and the **KMAS single-use rule** (documentation-only today). All four are in `CLAUDE.md`'s
data-gotchas section and in the Step 1 spec.

## Conventions for all steps

- Read `CLAUDE.md` first; each spec lists its **Required reading**.
- Suggested package layout (refine in the Step 1 plan): `gn_next_gen.io` (loaders), `.reference` (area tables,
  thresholding, emission tables), `.graph` (overlap graph, diagnostics), `.benchmark` (generator, scenarios, scoring),
  `.baselines` (legacy-method ports), `.models` (network calibration, joint model), `.inference` (filters, samplers),
  `.proxies` (Step 6), `.viz`. Scripts that produce results go in `scripts/`; exploratory notebooks in `notebooks/` as
  py:percent text (jupytext) so they diff cleanly.
- Large outputs go to `outputs/` (git-ignored). Commit only code, configs, small summary tables/figures and results docs.
- Every result must be reproducible from a committed config + seed.
- Respect the hard rules in `CLAUDE.md` (immutable `data/raw` and `legacy/`, firewall, estimand, no SILSO in calibration).

## Methods-paper narrative (keep updated)

Existing methods are limiting cases of the joint model: ADF = hard threshold, binary emissions, missing at random;
backbone = single-path chained linking with the backbone treated as exact; probability-distribution matrices = pairwise
Dawid-Skene against a stand-in for truth. The benchmark shows what each generalization adds. Identifiability is reported
as first-class output: reference-equivalent scale, era-wide drift (prior sensitivity), effective resistance to the
reference, per-year prior→posterior contraction.

Running list of paper items (add as steps produce them):
- [x] The group-area law: Weibull + log-normal, and its log-normal component's activity
      dependence reproducing the published power laws (Step 1, ADR-011)
- [x] Area-law stationarity at matched activity — RGO and Debrecen agree to 0.05 a century
      apart, while the cycle moves the law more than the century does (Step 1)
- [x] Forward-filter cost measured on CPU and GPU, replacing the research report's estimates (Step 1)
- [x] Data provenance table and known-issue resolutions — delivered by the 2026-10 renovation
      ([results](../results/raw-data-renovation.md), ADR-009, `data/raw/MANIFEST.csv`) and completed in
      Step 1: **D1–D23 all carry a status**, with D16–D20 largely resolved by release v1.3_4
      ([ADR-010](../06_decisions/ADR-010-in-place-release-supersession.md)), D22 and D23 handled in
      `gn_next_gen.io`, and the KMAS single-use rule and the ADR-002 firewall now **enforced in code**
- [ ] Anchor-sensitivity comparison: the series under both ADR-009 anchorings (Steps 3–4) — both runs
      completed (R1 Debrecen 21–23, R2 RGO 15–19, R3 the 12–19 extension), but on unconverged fits, so the
      2.55% whole-record agreement is not yet a measurement ([verification](../results/step-3-05-verification.md) F3)
- [x] Birth-death + thinning validation against reference statistics (Step 1) — [results](../results/step-1-data-foundation.md), figures f06–f09
- [x] Benchmark design figure and baseline scores (Step 2) — [results](../results/step-2-03-blind-benchmark.md), figures f13-f27
- [ ] **New caveat on every scored world (found 2026-11-28, Step 3 work):** the generator drifts each
      observer as an unbounded random walk while the fitting model clips acuity to a finite band, so a
      share of each world's truth is **unreachable by any parameter vector**. At the `[1, 500] MSH`
      clip these worlds were generated under, the worst seed per scenario was S1 0.44%, S2 0.96%,
      S3 0.86%, S3p 0.32%, S4 0.47% (S5 and S7 0.00%, having no drift). **The ceiling moved to
      200 MSH on 2026-12-13 ([ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md))
      and those shares roughly tripled** — S1 3.77%, S2 3.05%, S3 3.31%, S3p 2.69%, S4 3.73%, S9
      4.51% — so the generator's tolerance went from 1% to 5% with it. What this bounds is how well
      *any* method can score on those observer-years, so it belongs beside the
      floors rather than in a method's column. Measured and enforced from now on by
      `benchmark.scenarios.representability` and `REPRESENTABILITY_TOLERANCE`
      ([plan D1](../plans/step-3-08-benchmark-truth.md)). **S8 is the exception and is not small:** at
      4x drift its truth leaves the clip on **5.0%** and **7.4%** of station-days (36 and 43 of 374
      stations), so S8 must not be cited as a drift-monotonicity result — any such test run on it
      was partly measuring the clip. **S9** (1.75x, 0.88% outside) replaces it as the representable
      arm; it is generated but not yet fitted
      ([benchmark truth](../results/step-3-08-benchmark-truth.md) §5)
- [x] Positioned against Chatzistergos et al. (2025, A&A 699, A157): all five of their
      methods ported and reproducing their Fig. 3b sign pattern, then extended to the
      real overlap graph, to daisy-chaining they did not evaluate, and to interval
      coverage they did not score (Step 2 §2-§3)
- [x] Six of seven baselines are overconfident: 0.090-0.591 empirical against a nominal
      50%, pooled over S2-S4, CEA17 alone close to calibrated (Step 2 §6) — the evidence ADR-007
      asks for. Resolved by era, CEA17 runs 0.888 inside the anchor epoch and 0.224 after it,
      and the chained scalings get steadily less honest toward the present (Step 2 §5)
- [x] **Five of seven published methods cannot reach the Maunder Minimum at all** — every
      overlap-based method stops at 1774 and covers 46% of the record — and the two that
      do reach it overestimate the Maunder level 23-25x (Step 2 §7)
- [x] Four of seven score worse than a random segmentation of the same data in most worlds, and
      **four of seven never once beat the median of the raw counts** in the 30 pooled worlds
      (Step 2 §4); **exactly one era of eight — the anchor epoch — has any method beating that
      median** (Step 2 §5, f41)
- [x] One pooling convention across Steps 2-3 (2026-11-26): scenario-balanced over S2-S4, with
      S1 and S5 reported but never pooled and S2/S3 also reported alone as the realism pair.
      It changed a rank — VHS24's +0.014 bias was S1 cancelling S2-S4, and is +0.161 on the pool
      (Step 2 §13.11, f49/f50)
- [x] Overlap-graph diagnostics through time (Step 3) — [results](../results/step-3-03-global-network-calibration.md) §2, figures f29, f30, f39: the two ADR-009 anchors are **tied** (resistance 5.6e-06 through KMAS), overlap reaches **1774 and no earlier** for both, **83 of 509** observers float, **120 of 393** years are severed, and 3,586 loops close only to a median **0.060** in log
- [ ] Benchmark comparison of all methods incl. coverage (Steps 3–4) — the grid **ran** (2026-11-25/26, 102 cells,
      13 methods × 51 worlds), so the comparison exists, and the sandwich defect has since been **re-scored
      away**: all 102 NetCal cells were re-fitted with the drift block in the covariance (2026-12-02/03,
      [results](../results/step-3-02-results.md) §4, f71). It does not rescue the intervals — NetCal passes
      the same **2 of 4** coverage levels as before, over-covering the centre instead of under-covering
      the tails, at **1.8× the width** and **1.45× the CRPS**. Step 3's two methods are still fitted with
      the unconverged mode of [verification](../results/step-3-05-verification.md) F4, so no coverage *level*
      here is quotable. Three arms are still unrun: the structural ensemble, `NetCal-H`, and break skill
- [x] Concurrent calibration wins where the graph is sparse and loses where it is dense (Step 3) —
      best of thirteen methods in the Maunder window (0.396 against the raw-median floor's 0.534) and in
      three other sparse eras, beaten by that floor in the five dense ones; pooled it loses, 0.500 against
      HoSc98's 0.335 ([verification](../results/step-3-05-verification.md) F1)
- [x] The Maunder level and the activity confound are both fixed by an activity-conditioned emission model
      (Step 3) — **0.94×** the true level on S3 against 24.1× (GRP) and 25.9× (UEA21), and Spearman ρ
      between recovered acuity and the era's activity falls from −0.62/−0.73 to **+0.129**
- [x] Concurrent calibration's advantage **grows with effective resistance** (Step 3, A18b) —
      slope +0.063 per decade over 11,850 observer-worlds, ρ = +0.388, and the win rate rises from
      3% nearest the anchor to 46% farthest. The mechanism the step assumed is real; it starts
      behind and catches up ([results](../results/step-3-03-global-network-calibration.md) f30)
- [ ] How many drift degrees of freedom the record supports — **still open**. The first attempt
      (2026-11-27) built the statistic, the machinery checks out, and it **failed its own
      pre-committed calibration gate**: on a world with no drift at all it returns half its block,
      quadrupling the drift makes it smaller, and per observer it is uncorrelated with the drift
      the truth gave. It tracks observing density. The next attempt needs a statistic that can tell
      a drifting world from a still one ([drift spectrum](../results/step-3-06-drift-spectrum.md)).
      The second attempt (2026-11-28) removed the three likelihood ridges behind it — **1,560** free
      parameters the objective could not separate, taking the drift block from 6,492 to 5,439 and the
      level block from 1,015 to 508 — and the drift block went from moving nothing to
      gaining 49,894 nats, with the benchmark's acuity clip no longer saturating. It still does not
      reach a mode: 143 non-positive directions remain, traced to **151 locally non-convex
      observer-years across 44 of 440 stations**, amplified because the cumulative drift makes every
      year inherit the curvature of every later one. The gate stays unread, 0 of 4 worlds readable.
      `d_eff` still reads backwards on the benchmark pair; the likelihood-ratio statistic `Z` reads
      forwards, and a redesigned gate should be built on it
      ([ridge removal](../results/step-3-07-ridge-removal.md)).
      **A side effect of that removal was found on 2026-11-28 and is a good one:** the fitted
      threshold no longer shrinks to its prior on a matched synthetic network (mean error +0.04 in
      log, sd 0.06, a slight *expansion* rather than shrinkage), almost certainly because pinning
      `log_split` closed the trade between a threshold and a split the objective could not see. The
      slow test that asserted shrinkage had been failing since `aa83c6b` and is rewritten. **Whether
      Step 2's f23 caveat should change is a PI call** — a 30-observer synthetic network does not
      stand in for the real record or the published methods
      ([benchmark truth](../results/step-3-08-benchmark-truth.md) §5).
      The third attempt (2026-11-28) stopped asking the curvature and asked the sealed truth instead,
      and **it answers the question the first two could not**: see the finding below.
- [x] **The drift block is misspecified, not merely hard to optimize** (Step 3, 2026-11-28) — on the
      benchmark's null worlds, where every observer's acuity is **fixed for life**, the drift-fitting
      fit still beats a *re-maximized* zero-drift null by **775×** and **4,289×** what a
      noise-absorbing block should gain. The pre-committed rule required ≤ 10× to blame the
      optimizer; even after deflating by the composite likelihood's 18.3× reuse of each observation
      — the heaviest defensible discount, since `d_eff/2` is a Wilks expectation applied to a
      *pairwise* objective — the smallest number is 42×. **`trust-constr` and further optimizer work
      are not the next move.** The fit invents a median **0.137 in log** of acuity drift (15%) where
      the truth has exactly none, reaching 0.41 over the longest careers; it **accumulates with
      career length** (log-log slope 0.60, against 0.5 for a random walk and 0 for per-year noise)
      and, once career length is controlled, tracks **none** of the per-observer properties the model
      omits (`p_split` 0.10, `base_threshold_msh` 0.09, all others below 0.04, n = 705). So adding a
      missing per-observer term does not address it; the drift prior does
      ([benchmark truth](../results/step-3-08-benchmark-truth.md))
- [x] **The gate's expectation cannot be corrected until the fit reaches a mode** (Step 3,
      2026-11-29) — the Godambe `tr(J (H+P)⁻¹)` was built and measured. On two seeds of the *same*
      scenario it reads **75×** and **201,510×** the Wilks `d_eff`, stable to a few percent across
      200 and 800 resamples, because `tr(J)` itself differs 2,700-fold (4.54e11 against 1.67e8).
      Every distance-from-a-mode indicator is worse on the runaway seed — `grad_max` 39,749 against
      22,242, clamp work 1,288 against 357, non-positive directions 807 against 344 — but by only
      2–4×, so the correction *amplifies* rather than measures it. **Neither expectation is defined
      at a non-stationary point**; Wilks only looks well-behaved because `d_eff` is a dimension and
      is bounded by construction. Consequences: the 2026-11-28 misspecification verdict is neither
      confirmed nor overturned, its denominator being unsound for a second independent reason; and
      `CONVERGENCE` from L-BFGS-B does not mean stationary — the seed that reported it is the one
      further from a mode on all four indicators
      ([drift recovery](../results/step-3-09-drift-recovery.md) §4)
- [x] **The drift block recovers about a third of real drift, and invents nearly as much again**
      (Step 3, 2026-11-29) — S9 (`drift_scale` 1.75) fitted and paired against S7 (0.0) on the same
      two seeds, same observers, same days. Partial Spearman of recovered against true per-observer
      drift, net of career length, is **0.322** (n = 705, null sd 0.038): the block tracks the
      realized walk, not merely its average scale. But the attenuation slope is **0.347** (intercept
      0.080) and the invented residual scatter has a median of **0.090**, against a recovered median
      of **0.172** and a true median of **0.363** — each in its own units, and not combined into a
      real-vs-invented share, which would not follow from them. The pre-committed rule
      (≥ 0.40 signal / ≤ 0.10 none) lands in its **middle band: report and re-plan**. Two things do
      follow: *removing* the drift block is no longer supported by the evidence, and neither is
      leaving it as it is. Unforced extra: Δ **falls** 35–37% when the drift is real, on both seeds
      ([drift recovery](../results/step-3-09-drift-recovery.md) §1–3)
- [x] **Interval coverage fails on predictive *shape*, not on missing variance** (Step 3,
      2026-11-29) — read from `pit_ks` and `crps_yearly`, computed for all 663 scored cells and never
      looked at. NetCal's `pit_ks` is **0.324** against its own 0.074 critical value (n = 341.6
      years; the bar is `1.36/√n` and differs by method); **CEA17 reaches 0.136
      on the same worlds** with the *same* CRPS (0.434 against 0.436) at **1.7× less width**. So a
      calibrated predictive is achievable here and NetCal is paying 70% more width for no gain in
      predictive quality. This **supersedes** the entry below: `draw_parameters` emits Gaussian draws
      by construction, and no choice of covariance block or weak-mode policy corrects a wrong shape
      ([where the gain lives](../results/step-3-10-where-the-gain-lives.md) §4)
- [x] **The released ensemble's covariance omits the drift block** — measurement stands, implication
      superseded by the entry above (Step 3, 2026-11-29) — `calibrate_network` builds its sandwich over
      `level_block_indices` alone, leaving all ~4,170 drift parameters outside the covariance the
      ensemble is drawn from. Measured on two worlds with everything else held fixed, adding the
      block moves 68/90/95% coverage from failing by 0.26–0.53 to **passing** on both (S7 90%:
      0.549 → 0.863; S9 90%: 0.379 → 0.922), with the two worlds agreeing to within 0.06 at every
      level. Intervals widen ~4×. It **over-corrects at 50%** (+0.14 on both), which is a
      wrong-*shape* defect rather than a wrong-scale one and is not addressed. A diagnosis on two
      worlds and one method, **not** a re-scoring: it does not say what the pooled criterion would
      become. The fix is one index set, at ~40 min of Hessian per world
      ([drift recovery](../results/step-3-09-drift-recovery.md) §5).
      **Re-scored at grid scale 2026-12-03** — the diagnosis held and the implication did not: across
      51 worlds the fix moves 90% coverage 0.801 → **0.909** and 95% 0.831 → **0.926**, and moves 50%
      0.610 → **0.808**, so the same two of four levels miss the ±0.10 bar in the other direction. The
      over-correction at 50% is **+0.31**, twice what the two diagnosed worlds showed. Width 4.203 →
      7.697 (3.1× CEA17's, 77% of the prior-only null's), CRPS 0.436 → 0.633, PIT KS 0.324 → 0.345.
      It is **not** made the default ([results](../results/step-3-02-results.md) §4, f71).
      **Refitted as a controlled contrast 2026-12-07** — that re-score's two columns straddled commit
      `aa83c6b` and a CPU-to-GPU move, so they measured the flag *and* a code state. Both arms refitted
      in one job at the live `μ_σ = −2.5`, 60 cells over the pooled 30 worlds: 90% coverage
      0.792 → **0.910**, 50% 0.634 → **0.814**, width 5.05 → **8.34**, CRPS 0.514 → 0.675, PIT KS
      0.337 → 0.347 — the same six changes, same directions, paired **t = 6.7** on 90% coverage and
      **5.5** on width over 30 worlds. **The conclusion above is unchanged and is now controlled.**
      Two things the repair adds: the *point-error* gap between the old columns is **t = −0.47**, the
      fit's own run-to-run noise rather than a code-state shift, so it must not be read as one; and
      two runs of the identical fit differ by a per-world sd of **0.247** in cRMSE at `μ_σ = −2.5`
      against **0.054** at −3.4 (F = 20.9 on 29, 29 df), which is the scale every single-fit number
      carries into Step 4. `NetCal-M`'s two columns are **unrepaired**
      ([the covariance pair](../results/step-3-21-the-covariance-pair.md), f89)
- [x] **The drift block's over-fit is an artifact of never reaching a mode** (Step 3, 2026-11-29) —
      on ten 30-observer worlds with no true drift, where the fit genuinely converges (drift-block
      gradient ≤ **0.54**, **0** non-positive directions, against 22,242–39,749 and 344–807 on the
      benchmark), the drift block gains **4.94×** what noise absorption predicts (range 3.45–6.17,
      10 of 10 seeds) against the benchmark's **775×** and **4,289×**. The pre-committed rule's
      ≤ 10× row. The statistic also *works* at a mode: it rises to **14.35×** when there is real
      drift to find, the response the benchmark's version never gave. **The misspecification verdict
      of 2026-11-28 is withdrawn** ([where the gain lives](../results/step-3-10-where-the-gain-lives.md) §2–3)
- [x] **And the gain is a ridge between the level and drift blocks, not drift** (Step 3, 2026-11-29)
      — an exact 2×2 factorial on the two persisted fits: **drift alone is negative on all four
      benchmark worlds and levels alone on three of the four** (levels alone −445,040, drift alone
      −2,048,411 on S7 20268122; levels alone gains +3,783,553 on S7 20268123), and on all four the
      gain lives overwhelmingly in their interaction (+3,640,120 on S7 20268122).
      Zero clipped slots at any corner. The occupancy term — the standing suspect, 890,028
      observer-days at weight one — contributes **209 nats of 1,146,669**. And the drift leg rests on
      almost nobody: **half the gain from 1–3 observers of ~355**, station 769 alone at 36.4%
      ([where the gain lives](../results/step-3-10-where-the-gain-lives.md) §1)
- [x] **The ridge is measured, and one repair is demonstrated** (Step 3, 2026-11-30) — canonical
      correlations between the level and drift blocks, at a genuine mode on 30-observer worlds
      (zero curvature excluded, zero movement across three decades of floor). The walk's worst
      section has **ρ = 0.9941, condition 339**. It is **single-observer level against single-career
      drift**, not the latent-activity channel: `log_kappa0` carries **0.0%** of the level side and
      the effective width is **1.8 thresholds**. 98.5% of the drift side sits on 3 of 30 careers,
      agreeing in kind with the gain decomposition's independent 63% on its top 3.
      **Re-centring the walk on each career's mean cuts the condition number to 31 — 11× — at
      identical free parameter count and no loss of drift recovery** (91.8% against the walk's
      91.7%); a spectral prior composes with it to 36×. `ramp_fraction` = 0.61 landed in the rule's
      middle band, so the arm settled it rather than the rule
      ([the ridge](../results/step-3-11-the-ridge.md))
- [x] **The ridge repair does not carry to benchmark scale** (Step 3, 2026-12-01) — the centred arm
      fitted on all four benchmark worlds, with the pinned null *proved* shared between the two drift
      models (frozen `zeta` makes them the same function) rather than refitted. The pre-committed rule,
      read on the S7 null pair: `mode_grad_max` **22,242 → 66,677** (0.33×, worse) and **39,749 →
      23,429** (1.70×, inside the 2× no-effect band). Joint reading **worse**; nothing is 10×. Not a
      budget artefact — the centred arm ran 1.8–29× longer and on S7/20268122 reached a higher
      gradient *and* a 21% lower Δ. Not a flattened block — the anti-trap passes with room (partial
      Spearman **0.376** vs 0.322, attenuation **0.394** vs 0.347, floor 0.25). On the null world,
      where the truth is exactly zero, it invents **70% more** drift (median 0.233 vs 0.137) at every
      career length. **The coordinates route closes**; the 11× at 30 observers stands as measured and
      simply does not transfer ([the ridge at scale](../results/step-3-12-the-ridge-at-scale.md))
- [ ] Reach a mode on the benchmark fits — still the only thing on the critical path, and now without
      the parameterization route. Three curvature instruments have failed on the same missing
      precondition (Godambe expectation, the 2×2 factorial's identity, the canonical correlations),
      and the fourth route, a change of coordinates, has now been fitted and refuted at scale. What
      is left does not go through geometry: a trust-region/preconditioned optimizer. The spectral
      prior (3.9× alone, 36× composed on the small worlds) is untouched by this result but is
      likewise untested at ~355 observers, and this result is the reason to test it there before
      believing the small-world number
      ([the ridge at scale](../results/step-3-12-the-ridge-at-scale.md) §6).
      **Marginalizing `ζ` is no longer among the options** — see the finding below.
- [x] **A fitted drift scale is not available by any route** (Step 3, 2026-12-02) — marginalizing `ζ`
      does break the `(σ, ζ) → (cσ, ζ/c)` invariance that forced `DRIFT_SIGMA` to be declared, and the
      marginal likelihood acquires a sharp, well-resolved maximum in σ. **But the maximum lands at
      log σ = −2.0 on a world with no drift just as firmly as on one generated at `exp(-2)`**, so
      T2's monotonicity gate measures **1.00× against a required 3×** — from two oppositely-biased
      base arms, on a 1-D grid with no optimizer involved, with `H` positive definite at all 96
      points. Three routes to a fitted scale have now closed: joint MAP (invariant by construction),
      the per-observer marginal, and the shared marginal. The scale stays **declared**, and Step 4's
      drift-sensitivity analysis is therefore the only available treatment rather than an optional
      robustness check. Two by-products: `parameter_bounds` never narrowed `log_drift_sigma` for the
      marginal arm, so it inherited `(-60, 2)` and fits ran to `σ = e²` where the expansion is
      undefined (recorded, deliberately not fixed, since no result depends on it); and the marginal
      likelihood is an **actively misleading** instrument here — confident and wrong — which is a
      caution for Step 4's tempered-SMC model comparison
      ([the marginal scale](../results/step-3-13-the-marginal-scale.md))
- [x] **The declared drift scale moves the series mean by 68%** (Step 3, 2026-12-03) — across five
      e-folds of `μ_σ` (−5 / −2 / 0) the mean GN reads 7.3841 / 7.6800 / 4.5699, against 106% across
      the fingerprint weight `w` = 0 / 0.5 / 1 / 2. Six arms, **one code state, one device**,
      `maxiter 600`, sharing their centre fit; every row of `step3_sensitivity_ordering.csv` carries
      its source digest and backend. The pre-committed rule asked the drift spread to be smallest by
      at least 3×; it is smaller by **1.6×**, so the rule is **not met**. This **replaces a
      withdrawn 112×** read off arms fitted either side of the ridge removal — the removal pins
      `log σ_o` at `μ_σ`, so what was a prior the fit slid along is now the model
      ([surviving claims](../results/step-3-02-results.md) §3,
      [the audit](../results/step-3-14-logical-audit.md) A1). **Consequence for Step 4:** the drift
      scale is a first-order declaration, not a footnote, and it must be carried as a reported
      sensitivity on the ensemble. **Qualified 2026-12-04** — the 68% is the span of a sweep whose
      two endpoints the cited source rejects (−5 vs −2 is 4.01%, −2 vs 0 is 68.06%); inside the
      defensible range `[−3, −1.5]` four arms span **9.71%** against a plain refit's **9.28%**, so
      there it is a bound ([the drift scale](../results/step-3-15-the-drift-scale.md))
- [x] **The drift scale is measured on the real record — in the wrong units** (Step 3, 2026-12-04,
      **corrected the same day**) — 1,506 overlapping observer pairs over 40,299 edge-years give
      `μ_count = −3.42` (95% CI [−3.46, −3.38]; σ = 0.0327 per √year), from the slope
      of the pairwise log-ratio variogram: noise sets the intercept and drift sets the slope, so no
      model, optimizer or Hessian enters. Two activity controls sharing no inputs agree to 0.004 in
      `μ_count`, and all 48 cut-off variants land in [−3.83, −3.24]. **The declaration that followed
      is withdrawn on units:** the variogram measures drift in **log count**, while
      `DRIFT_LOG_SIGMA_MEAN` is the innovation sd of **log acuity threshold**; the two differ by the
      detection table's elasticity `∂log k/∂log T`, which was never applied. Found by running the
      estimator through the full pipeline on worlds whose drift was planted — on S9 it recovers
      0.31–0.44 of the truth. **The conversion was then derived the same day** ([the drift
      conversion](../results/step-3-18-the-drift-conversion.md)): the factor is the detection
      table's own slope, median **0.253** over 508 observers but running 0.03 to 1.2 across the
      table, so no scalar conversion exists. Two independent routes put `μ_σ` between **−2.50**
      and **−2.03**. **What it does not cover:**
      era-wide *common-mode* drift cancels in a pair ratio and stays unidentified from sunspot data
      alone (ADR-002 forbids the proxies that would break it)
      ([the drift scale](../results/step-3-15-the-drift-scale.md))
- [x] **Observer drift is real, and not an artifact of which edges reach which lag** (Step 3,
      2026-12-04) — if observers did not drift the pairwise variogram would be flat; it nearly
      triples over 13 years from an intercept matching the Poisson floor. The confound that could
      fake that — the edge population changing with the lag, 37,410 → 20,298 pairs inside the
      fitted range — is now **tested rather than assumed**, with two composition-free estimators and
      a planted drift-free world that fools the pooled one (σ = 0.0125 from nothing) and does not
      fool them. On the record **0 of 2,400** bootstrap draws gave a non-positive slope; at the
      headline cut-off the filter removes nothing because every edge already reaches every lag, and
      at the looser one it removes 43% of edges and drift reads **higher**
      ([the drift scale](../results/step-3-15-the-drift-scale.md) §11)
- [x] **The declared −3.4 is usable, and the `d_eff` cliff was an unmeasured gap** (Step 3,
      2026-12-04; **read at a value since withdrawn on units — the reading stands, ADR-013 rule 5**)
      — filling −4 and −3.5 turns the apparent 3,376 → 778 cliff into a smooth decline.
      At the declared value the record constrains **2,805 of 5,985** drift slots, clearing the
      pre-committed G1 bar (0.80 × `d_eff(−3)` = 2,701) by 4%
      ([the drift shape](../results/step-3-16-the-drift-shape.md) §1)
- [x] **The 3× ordering rule fails at both declared values** (Step 3, 2026-12-04) — re-read at
      μ = −3.4 on thirteen arms at one code state it gives **2.27×** (drift 59.90%, fingerprint
      136.05%), against **1.56×** at μ = −2. Both readings are retained; the new one governs the
      released configuration ([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md)
      rule 5). **Nothing turned on the choice, which is luck rather than design.** A third reading
      is due once the units correction lands
- [x] **At the declared drift scale the model barely drifts at all** (Step 3, 2026-12-04) — the
      factor between a count-space measurement and the threshold-space constant it was declared
      into is `∂log k/∂log T`, the detection table's own slope, which
      [`network.py:195`](../../src/gn_next_gen/models/network.py) had quoted as `~0.22` in a comment
      with **nothing in the package computing it**. Differentiating the deployed interpolant gives a
      median of **0.253** over 508 observers — and a range of **0.03 at 5 MSH to 1.2 at 350**, so a
      scalar conversion does not exist and the division has to be done per observer. Two independent
      routes — a per-observer decomposition of the 1,506 edge slopes and a forward simulation
      matched to the observed variogram — put the scale at **−2.5**, which is **declared
      provisionally** (see the ladder below); four of five readings across four fits sit within
      0.045 of it. The sharpest form of the
      error: the record's variogram **rises 2.82×** over thirteen years, a walk at −3.4 rises
      **1.22×**, and a world with no drift at all rises **1.07×** — −3.4 sat on a plateau the data
      cannot tell apart from zero drift
      ([the drift conversion](../results/step-3-18-the-drift-conversion.md))
- [x] **The drift estimator detects a planted scale but does not scale with it** (Step 3,
      2026-12-05) — a ladder of five planted drift scales on one world (S7 at zero, S11/S12/S13 at
      0.25×/0.5×/1×, S9 at 1.75×, the same 54 breaks on every non-zero rung so contamination is a
      constant) **fails its pre-committed gate G-C1 in 7 of 8 arms**: the top rung is recovered to
      within **0.03** in `μ` in every arm, the rungs below it are missed by **0.1 to 0.52**, and the
      conversion factor the rungs imply varies by up to **3× within a single arm** against the
      generator's own analytic 0.273. G-C2 passes 8 of 8 — the slope is positive everywhere and the
      recovery is monotone in 7 of 8 — so the signal is seen and ordered, not scaled. The gate ran
      on the **inverse** route; the **forward** route that set −2.5 has never been run on a planted
      world, which is the open half of [ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md)
      rule 4 ([the drift conversion](../results/step-3-18-the-drift-conversion.md) §5)
- [x] **The forward drift matcher's noise model was wrong twice, and repairing it leaves the
      declared constant where it was** (Step 3, 2026-12-05) — run on the ladder as it stood, the
      forward route **recovered 0 of 8 rungs**, with **7 of the 8** returning a value at or below
      their own resolvable floor: "no drift here" on a world that has some. The cause was not the
      estimator. `forward_variogram` added counting noise as two **independent** Poisson draws, and
      two observers of one Sun on the same days are two thinnings of one group population — measured
      on the days, Poisson overstates the real pair floor by **2.8–3.1×** on the planted worlds and
      **3.8×** on the real record. Correcting that broke the null (**−3.0 on a drift-free world**)
      by removing what had been hiding a second defect: the model had **no term** for the white
      year-level variance that is **71%** of the record's intercept — **0.0048 of counting floor
      against an intercept of 0.0167** — against 16–32% on the planted worlds. **With both halves
      repaired the ladder reads 3 of 8, the null is restored, and the real record returns −2.500
      unchanged**, because the Poisson excess had been standing in for the missing term. The one
      assumption the new estimator makes is measured rather than caveated: day-to-day serial
      correlation is **0.99–1.04** on the planted worlds and **1.70** on the record, itself a
      benchmark-against-record difference. What is left of the failure splits by **realization**,
      not by rung — one seed recovers 3 of 4, the other 0 of 4, and on that seed the pooled observed
      slope is flat while the planted drift quadruples — so the next defect is the forward route's
      missing **composition control**, not its noise
      ([the drift conversion](../results/step-3-18-the-drift-conversion.md) §6)
- [x] **A measurement that sets a model constant must be reported in that constant's space**
      (Step 3, [ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md), accepted
      2026-12-04) — four rules, each aimed at one thing that let a count-space measurement pass for
      a threshold-space constant at every point it appeared: the space is named **in the name**, the
      conversion is **code with a test** rather than a comment and is derived from the object the
      fit actually calls, a **scalar** conversion is justified against its own spread or abandoned,
      and synthetic recovery runs through the **whole pipeline** against a null as well as a signal.
      The last would have caught it: report 15's recovery tests used a toy reproducing the
      estimator's own algebra, and the estimator recovered 0.31–0.44 of the truth the first time it
      saw a planted world. **Two follow-ups are open and recorded in the ADR**: renaming
      `sigma_rms` → `sigma_count_rms` across the committed CSVs, and auditing the other model
      constants set from measurements against rule 1
- [x] **The variogram's saturation is not an artifact of the detection map** (Step 3, 2026-12-04) —
      asserted the other way round in the morning's correction banner and **measured the same
      afternoon**: a pure unbounded walk pushed through the real table returns a curvature share of
      **+0.11** while the record reads **−0.23**, so the map bends the variogram *super*-linear and
      the observed sub-linearity is a stronger statement about observers, not a weaker one.
      [15](../results/step-3-15-the-drift-scale.md) §4's reading stands. Still unresolved: the
      *whole* generator pipeline does produce the negative sign on a planted walk (S9 reads −0.64 to
      +0.09), so something between the threshold and the reported count bends it
- [x] **The Godambe correction is necessary, and by a wide margin** (Step 3, 2026-12-04) — the
      `NetCal-H` arm, registered in code since Step 3 was written and **never run on a single
      world**, was fitted on all 51 with a co-fitted `NetCal` beside it (102 cells, one code state,
      one device, one core count — the released `NetCal` cells are three weeks old, CPU-pinned and
      carry no `ensemble` key, so comparing against them would have confounded the covariance with a
      device change). The plain inverse Hessian covers **0.098** at the 90% level against the
      sandwich's **0.761**, on an interval **38×** narrower, and under-covers in **all 20** scenario
      × level cells. It scores *better* on CRPS, because CRPS rewards sharpness — which is why the
      figure has two panels. **Neither arm is calibrated**: the mode is still not a mode, so this is
      a contrast between two covariances at one point, not a coverage claim. The criterion's own bar
      was underspecified and is recorded as a **criterion defect**
      ([the Godambe correction](../results/step-3-17-the-godambe-correction.md))
- [x] **The drift *shape* moves the series more than the drift *scale* does** (Step 3, 2026-12-04) —
      `drift_model="linear"`, the model's own directional hypothesis, had **never been fitted** (14
      `walk`, 4 `centred`, 0 `linear` across every `meta.json`). At one declared scale it moves the
      mean **101%** against the scale's 59.90%. **It bounds rather than settles**: its block is ~8×
      smaller and largely prior-dominated (`d_eff` 283 against 2,805), the benchmark generator draws
      only zero-mean walks, and `projection.py` cannot invert a directional truth — so no synthetic
      recovery exists for it ([the drift shape](../results/step-3-16-the-drift-shape.md) §3)
- [x] **No method in the benchmark clears Step 3's acceptance card, and two of its bars do not
      measure what they were written to** (Step 3, 2026-12-05) — the card was scored for all
      thirteen methods with **no refit**: they were already fitted on the identical 51 worlds by the
      same scorer. Of the four that can be asked all eleven transferable criteria, `NetCal` passes
      **5**, `NetCal-M` 3, `GRP` 1, `UEA21` **0**; the rest are posed fewer questions, so their
      counts do not compare. **Point error is 0 of 12** — the bar is `HoSc98`'s own pooled cRMSE, so
      clearing it means beating the best published method and nothing does, including four methods
      published after it. **A18 is passed by `HoSc98` at 24 of 30** against `NetCal`'s 9 and
      `naive-median`'s 18, so read across the benchmark it measures "beats `Pathfinding`" rather
      than "concurrent beats chained" and should be restated against a named alternative. A15 and
      A16 remain `NetCal`'s outright, the naive floors tying it on the Maunder level for the reason
      03 §9 already gives. The card is **pooled**, so 03 §9's f44 must be read beside it, and the
      two NetCal arms' coverage and width cells carry the sandwich defect. 05's verdict is
      undisturbed ([the all-method scorecard](../results/step-3-19-the-all-method-scorecard.md))
- [x] **The card cut on connectivity** (2026-12-07). The pooled card averages the years the overlap
      graph reaches the anchor and the years it does not, and those are different problems. The
      partition is measured **per world from that world's own graph**: 28 of 30 wall at **1774** as
      the real record does, two at 1841, and 2011–2026 is severed in all 30 by withheld KMAS — a
      construction artifact, labelled one. On that cut **`NetCal`'s point error is flat across the
      wall**, 0.436 connected against **0.430** disconnected, while `naive-median` goes 0.295 →
      **0.459** and five of the seven published methods return **nothing**. The floor comparison
      therefore **reverses**: `NetCal` beats the raw median in **4** of 30 connected worlds and
      **16** of 30 disconnected ones — the step's thesis, which **A18 cannot test**, since
      `Pathfinding` reaches no disconnected year. Point error and 90% width become per-period
      **frontier** bars (best eligible published score, ≥ 80% of the period, and the width bar
      requires 90% coverage so narrowest-wins cannot reward overconfidence); the connected ones come
      back as the published bars — `HoSc98`'s connected cRMSE is **0.335196**, its pooled headline
      value to every digit. **A weaker bar is not a stronger method**: `NetCal`'s disconnected pass
      is against `UEA21` on 83% of the period, and `naive-median` clears the same bar. **A16 cannot
      be asked** past the wall, 18 of 4,500 case-study observer rows sitting there. Scored with one
      all-years period the code reproduces all **663** cells of `scores.csv` exactly. 05's verdict is
      undisturbed ([the period card](../results/step-3-20-the-period-card.md))
- [ ] GN posterior ensemble 1610–present, sunspot-only (Step 4)
- [ ] Maunder Minimum: blanket-statement and MNAR sensitivity, contraction map (Step 4)
- [ ] Proxy-informed variant and leave-one-proxy-type-out comparison (Step 6)
