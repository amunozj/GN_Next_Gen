# Step 3 — The drift scale: measured on the Sun, not borrowed from essay raters

> **Report 14 of 14 in the Step 3 sequence.** [12](step-3-12-the-marginal-scale.md) closed the last
> route to *fitting* the drift scale and concluded that it must be declared. This asks the question
> that leaves open and nobody had asked: **what is it?** The answer does not come from the
> calibration likelihood — it comes from pairs of observers who watched the same Sun on the same
> days, through an estimator that writes down no model at all. Start from
> [the reading guide](step-3-00-reading-guide.md) or [the surviving claims](step-3-01-results.md).

> ### ⚠ Correction, 2026-12-04 — this report's number is in the wrong units
>
> **The measurement in §4 is correct. Its label, and the declaration in §8 that follows from it,
> are not.** The model's `σ_o` is the innovation sd of **log acuity threshold** — `log_T =
> log_threshold + drift`, which reaches a count only through
> `log_k = bilinear(..., log_T, activity)` ([`network.py:787-798`](../../src/gn_next_gen/models/network.py)).
> The variogram here measures `log(Σcount_a) − log(Σcount_b)`: **log count**. The two differ by
> `∂log k/∂log T`, the elasticity of the detection table, and this report never applied it.
>
> Read every `μ_σ` below as **`μ_count`**. σ = 0.0327 per √year, the two controls agreeing to
> 0.004, the intercept at the Poisson floor and the 48-variant span are all unaffected — they are
> count-space quantities compared to count-space quantities. **Withdrawn until re-derived:** the
> "4.1× below the declared −2" comparison (§4, §8, and the verdict line below), which compares two
> different spaces.
>
> **§4's "acuity is bounded or mean-reverting" is *not* withdrawn** — this banner said it was when
> first written, on the reasoning that a concave `log k(log T)` bends a variogram down on its own.
> Measured, it bends it the other way: a pure unbounded walk pushed through the real detection table
> at the record's own thresholds returns a curvature share of **+0.113**, against the record's
> **−0.226**. The map makes the variogram *super*-linear, so the observed saturation is a stronger
> statement about observers than §4 made, not a weaker one. What is still open is the rest of the
> pipeline: on S9, whose planted truth is an unbounded walk, the full generator returns curvature
> between −0.64 and +0.09, so something between the threshold and the reported count can produce the
> sign. §4's reading stands as the leading explanation and is no longer the only one.
>
> Found by [`scripts/validate_drift_on_known_worlds.py`](../../scripts/validate_drift_on_known_worlds.py),
> which ran the estimator through the full pipeline on two worlds whose drift was planted: on S9 it
> recovers **0.31–0.44** of the planted truth. Scoping says the corrected value is near **−2.3**,
> so the −2.0 this report replaced is close to right. `DRIFT_LOG_SIGMA_MEAN` **stays at −3.4** until
> the conversion is derived properly (PI, 2026-12-04); report 16 derives it. §11 — whether drift
> happens at all — is a sign test and is **unaffected**.

**Verdict: the scale is `μ_σ = −3.42` (95% CI [−3.46, −3.38]), 4.1× below the declared −2, and the
default moves to −3.4. The 68% that made this a first-order decision is the span of a sweep whose
two endpoints the cited source rejects; inside the defensible range the number is a bound.**

> **Added 2026-12-04 — §11 answers the question this report should have asked first: *does observer
> drift happen at all?*** It does. §4 asserted away the one confound that could manufacture its
> slope — the edge population changing with the lag — and §11 tests it instead, with two
> composition-free estimators and a planted artifact that proves they can detect a fake. The
> headline number was never exposed to the confound (at this cut-off every edge already reaches
> every lag), and where the confound *can* act the correction moves drift **up**. `0 of 2,400`
> bootstrap draws gave a non-positive slope.

Two findings, in the order they were reached:

| | finding |
|---|---|
| **1** | The published **68%** decomposes into a **4.01%** leg from −5 to −2 and a **68.06%** leg from −2 to 0. Both endpoints are values the cited source calls failure modes. Four arms fitted inside `[−3, −1.5]` span **9.71%** — and a plain refit of one arm, nothing changed but the core count, moves it **9.28%**. Inside the defensible range the declared scale's effect is an **upper bound**, not a measurement |
| **2** | The scale itself, measured from **1,506 overlapping observer pairs** over **40,299 edge-years** with no optimizer, mode or Hessian anywhere in the estimator, is **`μ_σ = −3.42`**, σ = **0.0327** per √year. Two activity controls sharing no inputs agree to **0.004**. All 48 cut-off variants land in **[−3.83, −3.24]** |

---

## 1. What was wrong with −2

[network.py:144](../../src/gn_next_gen/models/network.py#L144) records the whole provenance of the
value that was declared until 2026-12-04, and it is one sentence: it *"came entirely from Uto
(2023), a psychometrics simulation on essay raters, which recommends −2 and calls −5 and 0 its two
failure modes."* (Before this report rewrote it, the same comment read *"Uto (2023) recommends −2;
−5 over-shrinks real change and 0 is unstable"* — the provenance is unchanged, only the tense.)

Uto (2023) is a many-facet Rasch model of **essay raters**. The benchmark worlds' own truth,
`drift_sigma ~ |N(0.08, 0.04)|`, has no stated basis in real data either. **Every drift number in
this project with a known truth was synthetic**, and nothing had measured the quantity on the Sun.

That was tolerable while `μ_σ` was a prior mean on a free `log σ_o` — the fit could slide along the
`(σ, ζ) → (cσ, ζ/c)` ridge and the declaration cost little. The ridge removal ended that: `_unpack`
now pins `log σ_o` at the declared value, so **the declaration is the model**. [12](step-3-12-the-marginal-scale.md)
then closed the three routes to recovering it from the calibration likelihood (joint MAP by
construction, the per-observer marginal, the shared marginal — T2 = 1.00× against a 3× gate).

One quantity on the real record looked like evidence and is not. `increment_sd` runs **0.0325 →
0.1404** across weak-mode policies *at the same declared scale* (`step3_weak_mode_arms.csv`), so it
measures where the optimizer stopped, not how fast observers drift.

**One coincidence, offered as a coincidence.** Five of those ten arms report `increment_sd` of
exactly **0.0325**, and the pairs measure **0.0327** — 0.6% apart, against a declared scale of
0.1353. That is not independent evidence: it is the same record seen through the fit, and the other
five arms run to 0.1404, which is why the column cannot settle anything on its own. But it does say
that where the fit is best behaved it uses about a quarter of the drift it was allowed, and a
quarter is what the pairs find.

## 2. The 68% is the span of a sweep, not of a defensible range

[01](step-3-01-results.md) §3's headline — the declared scale moves the series mean **68%** —
stands exactly as published. But the sweep's arms are `μ_σ ∈ {−5, −2, 0}`: the recommended centre
and **both of the source's named failure modes**. Decomposed on the same convention the spread uses
(the gap over the smaller arm):

| leg | arms | mean GN | spread |
|---|---|---|---:|
| the defensible leg | −5 → −2 | 7.3841 → 7.6800 | **4.01%** |
| the leg into the rejected endpoint | −2 → 0 | 7.6800 → 4.5699 | **68.06%** |

**The 68% *is* the second leg** — the two arms it spans contain both the maximum and the minimum, so
the sweep's whole spread is the distance to a value the source rejects.

How absurd that endpoint is, in units a reader can feel. `μ_σ` is the log of the annual innovation
sd, so over a forty-year career an observer's threshold random-walks by `exp(σ·√40)`:

| `μ_σ` | σ per √year | career-length factor |
|---:|---:|---:|
| −5 | 0.0067 | ×1.04 |
| **−3.4** (declared since 2026-12-04) | **0.0334** | **×1.24** |
| −2 (declared before) | 0.1353 | ×2.35 |
| 0 | 1.0000 | **×558** |

An observer whose acuity moves by a factor of 558 over a career is not an observer. That is the arm
carrying the 68%.

## 3. Inside the defensible range, the number is a bound

Three arms were added at −3, −2.5 and −1.5 and fitted beside −2, all four at **one code state**
(`source_sha256 b2f9bb11e6`), **one device** (`gpu`) and one `n_slots` (5,439). They span **9.71%**.

Then the question that decides how to read that: **how far does an arm move when nothing changes?**
The same four arms had been fitted once before with nothing different but the cores per shard
(16 against 12):

| arm | `μ_σ` | run 1 | run 2 | moved |
|---|---:|---:|---:|---:|
| mu-3 | −3.0 | 7.3857 | 8.0710 | **9.28%** |
| mu-2.5 | −2.5 | 8.0692 | 8.3674 | 3.69% |
| **repaired-settled** (null) | −2.0 | 7.6800 | 7.6809 | **0.013%** |
| mu-1.5 | −1.5 | 7.2774 | 7.6268 | 4.80% |

*(`docs/results/data/step3_drift_reproducibility.csv`, written by
`scripts/make_step3_drift_reproducibility.py`.)*

**The null row is what makes the rest readable.** Run 1's three new arms recorded three *different*
`source_sha256`, because an analysis module was written under `src/gn_next_gen` while they ran —
see §6. The `μ_σ = −2` arm was fitted at `20c592e950` and again at `b2f9bb11e6` and moved **0.013%**:
the digest change could not move a number, so the other three arms' movement is **run-to-run
variation and not a model difference**.

Run-to-run therefore moves one arm up to **9.28%**, against a spread across the whole defensible
range of **9.71%**. They are the same size.

> **Narrowed 2026-12-04 by [15](step-3-15-the-drift-shape.md) §4, and the direction matters.** Two
> things were learned after this section was written. The **core count** is the binding term: the
> 9.28% pair changed cores per shard 16 → 12, while a second pair at a *fixed* core count moves at
> most **3.24%**. And arms at **−4 and −3.5** now exist, which this section's range did not reach.
> Against the fixed-core figure the span `[−3, −1.5]` measured here is 5.09%, **1.6×** the noise —
> still a bound, as claimed. But `[−4, −3]` spans **17.51%**, **5.4×** the noise and therefore
> **resolvable**. So "a bound, not a measurement" holds for the range it was measured over and
> **does not extend to the low end**, which is where the declared −3.4 now sits. The claim below is
> correct as scoped and was read more widely than it should have been — including by me, in the
> plan for report 15.

![Two panels. Left: mean reference-equivalent group count against the declared drift scale at -3, -2.5, -2 and -1.5, reading 8.07, 8.37, 7.68 and 7.63, with a shaded horizontal band as tall as the whole spread marking how far a plain refit moves one arm. Right: a number line in mu-sigma from -3.75 to -1.15 with the four fitted arms as markers at -3, -2.5, -2 and -1.5, a solid green line at the measured -3.42 to the left of all of them, and a dashed red line at the declared -2.](figures/step-3/f73_drift_scale_range_light.png)

**Figure f73** — the left panel's band is the point: it is as tall as the spread it contains, so the
line through the four arms is not a curve. Inside `[−3, −1.5]` the declared scale's effect on the
series is **at most ~10%**, and the arms cannot order it. The right panel shows the measurement
landing **outside** the arms that were fitted — the defensible range was chosen before the
measurement, not around it.

**What this does not touch.** The 1.6× ratio between the two sensitivity axes, the withdrawal of the
112×, and the **failure** of the pre-committed 3× rule are all read off the published three-point
sweep, which is unchanged. [ADR-012](../06_decisions/ADR-012-gate-design.md) is explicit that
loosening a gate after seeing the answer "cannot be told apart from fitting the bar to the answer",
and nothing here re-reads that gate.

## 4. Measuring the scale from pairs

**The estimator.** Two observers who watch the same Sun on the same days give a ratio that cancels
the Sun. If `y_a ~ k_a·N` and `y_b ~ k_b·N`, then the yearly log ratio

```
R_e(y) = log( Σ count_a / Σ count_b )
```

estimates `log k_a − log k_b`, free of the latent count. Under the model each `log k` is a random
walk, so `R` is the difference of two independent walks plus one year's sampling noise, and its
**variogram is linear in the lag with an intercept**:

```
V(τ) = E[ (R(y+τ) − R(y))² ] = 2·σ²_white + 2·σ²·τ
```

**Noise sets the intercept and drift sets the slope.** That is the whole argument. Sampling error,
however large, contributes only to the intercept, so it cannot be mistaken for drift; and drift
cannot hide inside it. `σ_rms = √(slope/2)` is directly comparable to `exp(μ_σ)`. No optimizer, no
mode, no Hessian — and nothing the identifiability ridge can touch, because the ridge is a property
of the joint objective and this never writes one down.
[`graph/drift_variogram.py`](../../src/gn_next_gen/graph/drift_variogram.py) imports no model, no
layout and no objective.

**The step that could have sunk it.** Two observers with different thresholds respond differently to
activity, because the group-area law moves with the cycle (ADR-011), so their ratio carries an
~11-year periodic signal that a variogram would read as a walk at exactly the lags that matter.
Three covariates are therefore run and **all three reported**: none, the record's own yearly median
daily count, and a model-free activity level built from the reference surveys' areas. The two
controls share no inputs.

**Synthetic recovery before the real record.**
[`tests/test_drift_variogram.py`](../../tests/test_drift_variogram.py) requires the estimator to
return a known σ to within 10%, to read a doubling as a doubling, to return σ < 0.01 from pure white
noise, and to reduce a planted 11-year cycle by more than 3× to a residual below 0.01 once
controlled.

![Two panels. Left: the variogram of the pair log ratio against year lag from 1 to 30, for three activity controls, rising linearly from about 0.017 at lag 1 to 0.046 at lag 13 inside a shaded band marked "fitted to lag 15", then flattening across 14 to 20 and becoming non-monotone beyond, with a dotted horizontal line at the Poisson noise floor of 0.018 that the curves start at. Right: the recovered mu-sigma for each of the three controls, at -3.38, -3.42 and -3.42 with narrow bootstrap intervals, against a dotted line at the benchmark worlds' own truth of 0.08 and a dashed red line at the declared -2, both well to the right.](figures/step-3/f72_overlap_drift_light.png)

**Figure f72** — left, the discrimination the whole measurement rests on: the curves **start at the
Poisson noise floor** and **rise**, so there is real drift and the sampling noise is where it
belongs. Right, the three controls land on top of each other and far from the declared −2 — the
control is the step that could have manufactured a slope, and the agreement is the evidence that it
did not.

### The headline

| control | edges | edge-years | σ per √year | `μ_σ` | 95% CI on `μ_σ` | intercept | Poisson floor |
|---|---:|---:|---:|---:|---|---:|---:|
| none | 1,506 | 40,307 | 0.0342 | −3.375 | — | 0.0216 | 0.0182 |
| network median count | 1,506 | 40,307 | 0.0326 | −3.425 | [−3.46, −3.38] | 0.0167 | 0.0182 |
| **reference-survey areas** | **1,506** | **40,299** | **0.0327** | **−3.420** | **[−3.46, −3.38]** | 0.0167 | 0.0183 |

*(`docs/results/data/step3_overlap_drift.csv`, written by
`scripts/measure_observer_overlap_drift.py`; `min_years = 20`, `max_lag = 15`, 200 bootstrap draws
over edges. Re-derived by `scripts/check_step3_claims.py`.)*

Three things to read off it:

- **The two controls agree to 0.004 in `μ_σ`** while sharing no inputs — one is the observation
  database's own counts, the other the reference surveys' per-group areas. Dropping the control
  entirely moves the answer by only 0.05, so the activity signal was a real worry and a small one.
- **The intercept sits at or just below the Poisson floor** predicted from counting statistics alone
  (0.0167 against 0.0182). An intercept far *above* the floor would mean the yearly ratio is
  overdispersed; far *below* would mean the years are not independent and the estimator's premise is
  wrong. Neither happens.
- **The declared −2 is 4.14× larger** than what the pairs support — a factor of **17 in variance**.

### Neither cut-off chose the answer

`min_years` (how long an overlap must be to enter) and `max_lag` (how far the fit reads) are the two
judgement calls. Both were swept and the whole grid is committed:

| `min_years` \ `max_lag` | 10 | 15 | 20 | 30 |
|---|---:|---:|---:|---:|
| 10 | −3.48 | −3.46 | −3.54 | −3.62 |
| 15 | −3.42 | −3.40 | −3.46 | −3.55 |
| **20** | −3.40 | **−3.42** | −3.51 | −3.59 |
| 30 | −3.52 | −3.55 | −3.69 | −3.83 |

Across all 48 covariate × cut-off variants `μ_σ` stays in **[−3.83, −3.24]**. Every one of them is
below −3.2 and every one is far from −2.

**Why the fit stops at lag 15, and why that is not the flattering choice.** `V(τ)` is strikingly
linear from lag 1 to about 13 — 0.0165 rising evenly to 0.0459 — and then flattens, running
0.045–0.049 across 14–20. **A pure random walk's variogram is linear forever**, so observer acuity is
*not* an unbounded walk at career length; it is bounded or mean-reverting. That is a finding about
the model's drift prior, not a blemish, and it is why the points past the fitted band are drawn
rather than cropped. Beyond lag 20 the curve is non-monotone and the contributing edges are a
selected population — only the longest-lived pairs reach those lags, and the pair count has fallen
from 20,298 at lag 13 to 2,777 at lag 30 — so the far tail is read as a diagnostic. Fitting *through*
the saturation **lowers** the slope (−3.59 at lag 30 against −3.42 at 15), so stopping at 15 is the
conservative end of the choice, not the convenient one.

## 5. What the measurement does not cover

Stated here rather than at the end, because the number will be quoted without the report.

- **Common-mode drift is invisible to it.** A pair ratio cancels anything both observers share, so a
  drift common to the whole network leaves no trace in `V(τ)`. This is *not* a bias in `σ_o`: the
  model has no common-mode drift term, and `σ_o` names exactly the per-observer independent walk
  this measures. It is a gap in the model, and
  [the raters note](../02_research/notes/raters_linking_ratings.md) is explicit that era-wide
  common-mode drift "is not identified from data and must come from priors, physical constraints or
  external proxies" — which ADR-002 forbids the sunspot-only variant.
- **It is a modern measurement, and the span understates how modern.** The kept edge-years run
  1841–2018, but their **interquartile range is 1983–2000** and only **2.3%** fall before 1900.
  Declaring this value for 1610–present is an **extrapolation**. An 18th-century observer working
  without any standard of practice may well drift faster than a 1990s one, and nothing here measures
  that. This is the reason `drift_prior` stays a released sensitivity rather than being retired by
  the measurement.
- **It measures the record, not the truth.** `log k_a − log k_b` is what two *reported* count series
  do. If both observers' reporting conventions changed together — a change in what counts as a group
  — that is common mode again and cancels.

## 6. What it cost to get right

**The provenance defect recurred, from my own hand, within a day of the audit that named it.**
Writing `drift_variogram.py` while the four range arms were running gave them **three different**
`source_sha256` — `c705a954f9`, `20c592e950`, `dbf4c8f860`. `_FIT_PATH_ROOTS` takes
`src/gn_next_gen` **wholesale**, so merely *creating* a module under it changes every subsequent
fit's digest, even though nothing in the fit can import it. One comparison, split across three
recorded code states, for an analysis file.

Fixed three ways, because once is not enough for a defect that has now happened three times:

1. The module is in `_FIT_PATH_EXCLUDED`, proved by moving it aside and showing the digest
   **identical**.
2. `test_a_measurement_module_is_not_part_of_the_fit` pins that proof, and additionally walks every
   fit-path file's AST to assert none of them imports it.
3. The general hazard is written into
   [`lineage.py`](../../src/gn_next_gen/config/lineage.py): **write the module first, or fit first;
   do not interleave.**

All four arms were then refitted at one settled digest, and the `μ = −2` null test above is what
says the refit was a no-op on the model.

## 7. Three code defects found while scoping, all fixed

| defect | what it did |
|---|---|
| [`network.py`](../../src/gn_next_gen/models/network.py)'s `linear` drift branch read the **module constant** `DRIFT_SIGMA` rather than `static["drift_sigma"]` | a declared-scale sweep was a **silent no-op** on that arm: every value of `drift_log_sigma_mean` fitted the same model, and the arms would have differed only by run-to-run noise. The walk branch beside it already read `static` |
| [`benchmark/projection.py`](../../src/gn_next_gen/benchmark/projection.py) read the same module constant when inverting truth into `zeta` | the round trip is exact only if both sides use one number; a run declaring a non-default scale would have had its projection and its fit disagree |
| [`run_network_calibration.py`](../../scripts/run_network_calibration.py) exposed neither `--drift-model` nor `--freeze-drift` | three of the four drift models, and the null the drift block is tested against, were reachable from the experiment scripts and **not from the production runner**. The `choices` list now reads `nw.DRIFT_MODELS`, so a fifth model cannot be added and left unreachable |

A fourth, unrelated: `--help` on the production runner **crashed** (`TypeError: %c requires int or
char`) on an unescaped `%` in a help string.

## 8. The declaration

**`DRIFT_LOG_SIGMA_MEAN` moves from −2.0 to −3.4**, in
[`models/network.py`](../../src/gn_next_gen/models/network.py#L156) and in
[`configs/step3_network.yaml`](../../configs/step3_network.yaml). The measured value is recorded
beside it as `DRIFT_LOG_SIGMA_MEASURED = −3.42`; the default is rounded to −3.4 because the cut-off
sweep does not deliver two digits, and −3.4 is inside the 95% interval.

**Nothing is retro-fitted.** Every number published in Step 3 was fitted at −2, and a run's
`lineage.json` carries the digest that tells the two apart. The new default takes effect at the Step
3 re-run and in Step 4.

Three consequences:

- **The declaration now has an empirical basis**, which is the thing [12](step-3-12-the-marginal-scale.md)
  had to conclude without. It is still a declaration — the calibration likelihood cannot choose it —
  but it is no longer borrowed from a different field.
- **The sweep brackets it.** `drift_prior` gains −3.5 and −2.0 as explicit arms, so the declared
  −3.4 sits between two fitted points rather than outside the range. −3.5 is **not yet fitted**.
- **`repaired-settled` stopped meaning `μ_σ = −2` the moment the default moved**, and several tuples
  in `run_drift_spectrum_experiment.py` used it as a sweep's −2 point. An explicit `mu-2` arm now
  exists, and `DEFENSIBLE_ARMS` — which names four *values* that were fitted and compared — uses it.
  `SENSITIVITY_ORDERING` and `PRIOR_ARMS` deliberately do **not**: both sweeps of the ordering cross
  at the default fit, and freezing one sweep's centre at a literal while the other's follows the
  default would leave the two axes crossing at different points, which is the property the single
  shared centre exists to guarantee. A re-run therefore re-measures the ordering at −5 / −3.4 / 0,
  which is a new reading and does not touch the published one.

### What is still the PI's

**Whether to declare a single value or carry a range into the ensemble.** The measurement supports
−3.4 for the modern record and says nothing about 1610–1800. The ADR-009 anchor pattern — carrying
co-equal members rather than one choice — is the alternative, and §3 is the argument that it may not
be worth its compute: inside `[−3, −1.5]` the arms cannot be ordered against a plain refit. Whether
that holds at the *measured* value, which is outside the fitted arms, is not known; `−3.5` is in the
config and unfitted for exactly that reason.

## 9. Firewall and provenance

- **Inputs read:** the observation database `gn_database_v1.3`, the observer extension
  `gn_observer_extension_2026-10` (counts), and `reference_groups_2026-10` (areas, for the activity
  control only). `lineage_overlap_drift.json` lists the run config's **whole** dataset set with each
  one's role — so `silso_2026-11` appears there as `"role": "comparison"` and `area_law_2026-11` as
  `"role": "diagnostic"`; the estimator opens neither. The record's statement is
  `"No isotope, aurora, proxy or SILSO input entered calibration."`
- **KMAS is used once.** It supplies **observer counts** here, so the area covariate is built from
  Schwabe, Spörer, RGO and Debrecen only — `"kmas_role": "observer_counts"` in the lineage, as
  ADR-009 requires.
- **No published series anywhere.** The estimator reads raw counts and areas; it has no `GN`, no
  `SN`, and no fitted quantity of any kind as an input.
- **Code state:** `source_sha256 b2f9bb11e6`, branch `step-3-marginal-scale`, dirty tree recorded as
  dirty.

## 10. Reproducing this

```bash
# the four defensible-range arms, one code state, one device
python scripts/run_drift_spectrum_experiment.py \
  --arms mu-3 mu-2.5 mu-2 mu-1.5 --force --gpus 1 2 --cores-per-shard 12 \
  --out outputs/step3/drift_scale_range
python scripts/summarize_step3_runs.py --roots outputs/step3/drift_scale_range \
  --out docs/results/data/step3_drift_scale_range.csv
python scripts/make_step3_drift_reproducibility.py

# the measurement (~11 min on 16 pinned cores; no GPU)
taskset -c 40-55 env JAX_PLATFORMS=cpu python scripts/measure_observer_overlap_drift.py

# the figures and the arithmetic
python scripts/make_step3_overlap_drift_figure.py
python scripts/make_step3_drift_scale_range_figure.py
python scripts/check_step3_claims.py
```

| file | what |
|---|---|
| `docs/results/data/step3_overlap_drift.csv` | 48 variants: covariate × `min_years` × `max_lag`, with the epoch span of each |
| `docs/results/data/step3_overlap_drift_points.csv` | the variogram curves behind f72, out to lag 30 |
| `docs/results/data/step3_drift_scale_range.csv` | the four arms, with digest, device and `n_slots` |
| `docs/results/data/step3_drift_reproducibility.csv` | the same four, refitted |
| `outputs/step3/overlap_drift/lineage_overlap_drift.json` | the firewall record (git-ignored) |

---

## 11. Does observer drift happen at all? (added 2026-12-04)

> **PI challenge:** *"We have spent a lot of energy on this drift. Do we have observational evidence
> that it happens?"* The honest first answer was: one piece, and §4 asserted its main confound away
> rather than testing it. This is the test. **Drift happens.** The evidence survives controlling for
> the confound, the control is shown to have the power to detect a fake, and the correction moves
> the answer *up*, not down.

### What would have to be true if observers did not drift

If every observer's acuity were fixed for life, the pairwise log ratio `R_e(y)` would be a constant
plus counting noise, and the variogram would be **flat** at `2σ²_white` for every lag. It is not
flat: it rises 0.0165 → 0.0459 across lags 1–13, nearly tripling, from an intercept (0.0167) that
matches the Poisson floor predicted independently from the counts (0.0182).

### The confound this report originally assumed away

`V(τ)` pools over `(edge, year)` pairs, and the pair count falls **37,410 → 20,298 inside the fitted
range**. So the *population of edges changes with the lag* — long lags are reachable only by
long-lived pairs. If those pairs carry higher ratio variance for any reason unrelated to drift, `V`
rises and the slope measures composition instead. §4 flagged this past lag 20 and treated 1–13 as
safe without testing it.

Two composition-free estimators now run beside the pooled one, controlling for the same thing by
different means so that agreement between them is informative:

- **`fixed`** — only edges contributing at every lag, pooled with **equal weight per edge**, so
  neither the membership nor the weighting can move with the lag.
- **`peredge`** — a slope fitted *within* each edge, then pooled. No two edges are ever compared.

### The control: the test can detect a fake

`simulate_composition_artifact` plants a world with **no drift anywhere** — every edge is stationary
white noise whose level rises with the edge's lifetime, so quiet edges are present only at short
lags and loud ones dominate the long lags. Exactly the exposure the record has.

| estimator | σ recovered from a world with σ = 0 | from a world with σ = 0.05 |
|---|---:|---:|
| pooled | **0.0125** | 0.0516 |
| fixed cohort | 0.0031 | 0.0515 |
| per-edge | 0.0033 | 0.0516 |

*(`docs/results/data/step3_drift_cohort_synthetic.csv`.)* The pooled estimator reports a drift scale
comparable to the real-record measurement **from a world with no drift**. Both composition-free
estimators collapse it ~4×, and neither loses real drift when there is some — a conservative
estimator that returned zero everywhere would pass the first column and be useless.

### The record

| `min_years` | covariate | pooled | fixed | per-edge | edges kept by `fixed` |
|---|---|---:|---:|---:|---|
| **20** (headline) | survey areas | −3.420 | −3.402 | −3.415 | **1,506 of 1,506** |
| 20 | network count | −3.425 | −3.407 | −3.420 | 1,506 of 1,506 |
| 20 | none | −3.375 | −3.366 | −3.365 | 1,506 of 1,506 |
| 10 | survey areas | −3.464 | **−3.304** | **−3.341** | 3,203 of 5,598 |
| 10 | network count | −3.470 | −3.313 | −3.347 | 3,203 of 5,598 |
| 10 | none | −3.410 | −3.219 | −3.208 | 3,203 of 5,598 |

*(`docs/results/data/step3_overlap_drift_cohort.csv`, written by `scripts/measure_drift_cohort.py`.)*

Three things to read off it.

- **At the headline cut-off the confound has no room to act.** Requiring 20 usable years already
  produces edges dense enough that **every one of them reaches every lag** — the `fixed` filter
  removes nothing, and the three estimators agree to **0.019** in `μ_σ`. The headline number was
  never exposed to the confound.
- **At the looser cut-off it does act, and in the opposite direction to the worry.** There the
  filter drops 43% of edges, and both composition-free estimators read drift **higher** than pooled
  — −3.30 and −3.34 against −3.46. Composition was biasing the measurement **down**. Correcting it
  strengthens the drift claim rather than weakening it.
- **`0 of 2,400` bootstrap draws produced a non-positive slope.** This is the direct form of "the
  interval excludes zero": a draw with a non-positive slope yields no σ at all and would silently
  drop out of a percentile, so the count is the test and the endpoint only summarises it.

![Two panels. Left, a bar chart on two synthetic worlds: on a planted world with no drift the pooled estimator recovers sigma 0.0125 while the fixed-cohort and per-edge estimators recover about 0.003, and on a world with true sigma 0.05 all three recover 0.0516 against a dashed red line marking the planted truth. Right, the real record at the headline cut-off: for each of three activity controls the three estimators give mu-sigma between -3.43 and -3.36 with overlapping bootstrap intervals.](figures/step-3/f74_drift_cohort_light.png)

**Figure f74** — the left panel is the control and has to be read first: it shows the test could have
caught a composition artifact, because on a planted one it does. The right panel is the answer: on
the record the three estimators land on top of each other. Without the left panel the right one
would be an agreement between instruments nobody had shown could disagree.

### Two negatives, recorded because they belong beside the claim

- **The one independent real-record check in this project points the other way.**
  [raw-data-renovation.md](raw-data-renovation.md) gives KMAS/network **0.825 ± 0.062** and
  SWPC/network **0.734 ± 0.100** over a 15-year overlap, calling the relationship *"a near-constant
  multiplicative offset, stable through a complete solar cycle."* That is a stability finding. At
  σ = 0.033/√yr a 15-year walk is ~13%, comfortably inside that scatter, so it does not refute the
  measurement — but it is not support either, and it was not cited anywhere near the drift claim.
- **The record carries no break metadata at all, so the mechanism the field's evidence most supports
  has never been switched on.** The strongest historical evidence in sunspot work is for *abrupt*
  discontinuities — Wolf→Wolfer, the Waldmeier jump — and the model has `BREAK_SCALE` for exactly
  that. It has **never fired on a real run**: `build_inputs(metadata=None)` is the default and
  `run_network_calibration.py` never passes it, so `documented_breaks` is all-`False` everywhere.
  And it cannot be fixed from what we hold — `data/raw/gn_database_v1.3/gn_v13_observers.parquet` is
  776 rows of `STATION, INITIAL, FINAL, TOT_OBS, OBSERVER, changed_in_v13`, with no instrument or
  break column. **Feeding that mechanism needs new raw data.** Step 4 should inherit this as a known
  gap rather than discover it.

### Verdict

**Observer drift is a real, measured feature of the record**, not an artifact of which edges reach
which lag. The scale stands at `μ_σ = −3.42`; the composition-free estimators put it between −3.37
and −3.42 at the headline cut-off and, if anything, slightly higher at the looser one. What remains
unaddressed is unchanged and stated in §5: common-mode drift cancels in a pair ratio, and the
measurement is overwhelmingly modern.
