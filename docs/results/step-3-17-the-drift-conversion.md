# Step 3 — The drift scale, converted into the units the model declares it in

> **Report 17 of 17 in the Step 3 sequence.** [14](step-3-14-the-drift-scale.md) measured observer
> drift from 1,506 overlapping pairs and moved `DRIFT_LOG_SIGMA_MEAN` from −2.0 to −3.4. The
> measurement is in **log count**; the constant is in **log acuity threshold**. This report computes
> the factor between them and re-reads the measurement through it. Start from
> [the reading guide](step-3-00-reading-guide.md).

**Verdict: `DRIFT_LOG_SIGMA_MEAN` moves from −3.4 to −2.5, provisionally. At −3.4 the model barely
drifts — its variogram rises 1.22× over thirteen years against the record's 2.82×, and a drift-free
world's 1.07×.**

**Provisionally, because both validation gates fail.** G-C1, committed before any rung was read,
asked the *inverse* route to recover a planted drift scale to within 0.20 in `μ`. It recovers **1 of
8 arms** (§5). G-F1 asked the same of the *forward* route — the one that actually produced −2.5 —
and it recovers **0 of 8**, reading "no drift resolvable" on 7 of them (§6). Neither gate refutes
−2.5; what they do is leave it with no passed validation behind either route.

**§6 also withdraws a sentence of §4's.** The forward matcher models the pair's counting noise as
two independent Poisson draws. Measured on the days themselves, that overstates the real floor by
**2.8–3.1×** on the planted worlds and by **3.8×** on the real record. §4 argued from the record's
variogram intercept sitting just below Poisson that the route is biased toward *too little* drift;
that intercept is not the counting floor — the floor is 0.0048 and the intercept 0.0167 — so the
argument does not hold and the direction of the bias is undetermined.

Five readings, from two conversion routes across four fits:

| reading | `μ_σ` | 95% CI | `\|s\|` median | slots on the acuity clip |
|---|---:|---|---:|---:|
| forward route on `R1` (released fit) | **−2.500** | [−2.60, −2.40] | 0.253 | **0.00%** |
| inverse route on the `μ = −2.5` refit | −2.536 | [−2.568, −2.463] | 0.498 | 3.66% |
| inverse route on the `μ = −3` refit | −2.508 | [−2.540, −2.434] | 0.494 | 3.71% |
| inverse route on the `μ = −2` refit | −2.491 | [−2.524, −2.418] | 0.451 | 5.08% |
| inverse route on `R1` | −2.034 | [−2.078, −1.947] | 0.253 | 0.00% |

**−2.5 is the declaration because four of the five sit within 0.045 of it.** The fifth is `R1`'s
inverse route, and §4 says why it is the outlier. §5 and §6 then weigh that agreement down: three of
those four are inverse-route readings, which the ladder finds unreliable at the record's own
magnitude, and the fourth is the forward route, whose noise model §6 measures as wrong by about
threefold. The spread is not the conversion's: it is Step 3's
convergence problem, arriving through the thresholds the conversion is evaluated at.

The count-space measurement is unchanged: `μ_count = −3.425`, σ = 0.0326 per √year, 1,506 edges.

---

## 1. What went wrong, in one line of the model

The model's `σ_o` is the annual innovation sd of an observer's **log acuity threshold**:

```python
log_T = clip(log_threshold[station] + drift, log(1), log(500))  # network.py:787
log_k = bilinear(log_threshold_grid, activity_grid, log_k_table, log_T, slot_activity)
```

`drift` is the cumulative sum of `σ_o · ζ · √gap`, so `σ_o` lives on the first line. The variogram of
[14](step-3-14-the-drift-scale.md) §4 measures `log(Σcount_a) − log(Σcount_b)` — a quantity on the
**second** line. Between them sits `∂log k/∂log T`, and report 14 did not apply it.

**The repo already knew the factor.** [`network.py:195`](../../src/gn_next_gen/models/network.py)
has carried `|d log k / d log T| ~ 0.22` in a comment since before any of this — used there to size a
threshold shift — with nothing in `src/` or `scripts/` computing it. §2 computes it; the comment was
close.

**The error was found by the test report 14 should have run.** Its synthetic checks used
`simulate_pairs`, a toy that generates pair ratios directly and bypasses detection, splitting, MNAR
omission, day matching and graph construction. Run on two worlds whose drift the generator planted,
the estimator recovered **0.31–0.44** of the truth on S9 and raised a false positive on one S7 seed.
A ~3× shortfall in the direction nobody expected is what sent me looking at the units.

## 2. The factor, differentiated from the interpolant the fit actually calls

`log_k_table` is **not** a closed form. The deployed default is `source="empirical"`
([`emissions.py:373`](../../src/gn_next_gen/models/emissions.py)): the counted ratio
`#{area > T} / #{area > T_ref}` in the reference catalogue, binned by activity. A derivative taken
from the Weibull+lognormal area law would be the derivative of a *different* table — the parametric
one, which mis-predicts the empirical by 4% at 40 MSH rising to 13% at 200
(`step3_detection_ratio.csv`). So
[`detection_elasticity.py`](../../src/gn_next_gen/models/detection_elasticity.py) takes `jax.grad`
of the same `bilinear` call `log_rate_ratio` makes, and a test pins it against a central difference
of that call's own output.

![Two panels. Left: the absolute elasticity against observer threshold on a log x-axis from 3 to 400 MSH, drawn for three activity levels (0.29, 1.54 and 2.74 mHem). All three rise from about 0.03 at 4 MSH through 0.2 near 30 MSH to between 1.1 and 1.5 at 400 MSH, the lowest-activity curve highest throughout. A dashed horizontal line at 0.22 is labelled as the value the code commented and nothing computed; a shaded vertical band marks the interquartile range of the record's observers, 38 to 74 MSH, with individual observer thresholds drawn as short vertical bars along the bottom. Right: a scatter of 90 observers, count-space drift on the x-axis against converted threshold-space drift on the y-axis, points coloured by their own elasticity from 0.18 to 0.72 and sized by edge count. The points rise roughly linearly but with visible scatter about a dashed line showing what one pooled division by the median 0.282 would have given, several points falling well below it.](figures/step-3/f77_drift_elasticity_light.png)

**Figure f77** — left, why a scalar conversion is not a conversion: the factor spans **0.03 at 5 MSH
to 1.2 at 350**, across a population whose own interquartile range is 38–74 MSH. The 0.22 in the
comment is a fair description of the middle of that population and of nothing else. Right, each
observer divided by its own slope; the dashed line is the pooled division, and the points are not on
it.

**Where the inputs come from, and why none of them is a refit.** `R1` is the released real-record
fit; its `slots.parquet` carries `threshold_msh`, which is where each observer actually sat. Its
per-year activity is not written out but is recoverable **exactly**: `log_split` is pinned at −50, so
`log_r = log_k` identically, and one activity per year inverts the table against every slot of that
year at once. The residual of that inversion is **0.0124** in `log k` (median over 382 years), which
is the table's own grid resolution. The autodiff slope and a six-cell central difference give pooled
values **1.01%** apart.

**One circularity, named and then measured.** `R1` was fitted at `μ = −2`, so the thresholds the
factor is evaluated at come from a fit that declared a drift scale. Repeating the whole conversion on
the three drift-spectrum arms fitted at `μ = −2`, `−2.5` and `−3` moves the answer by **0.045** —
−2.491, −2.536, −2.508 — across a full log-unit of declared scale. **The circularity is real and
small**, which is what §2's argument predicted: where an observer sits on the table is set by their
counts.

**What is not small is which fit you ask.** Those three arms agree with each other and disagree with
`R1` by **0.46**, because they are not describing the same population: their median recovered
threshold is 96–102 MSH against `R1`'s 46, and **3.7–5.1% of their observer-years sit on the acuity
clip at 500 MSH**, where `R1` has none. The elasticity out there is four to five times what it is in
the middle, so those fits report `|s| ≈ 0.45–0.50` against `R1`'s 0.253. A fit that has pushed a
twentieth of its slots onto a hard bound is not saying where observers are; and those arms' own
`mode_grad_max` runs 3×10⁴ to 6×10⁴, against a small-world bar of 1.0. §4 reads the consequence.

## 3. Two routes, run on four fits

**The inverse route.** An edge's variogram slope is `σ²_a + σ²_b` in count space, so the 1,506 edge
slopes are a linear system in the per-observer variances. Solve it (non-negative, lightly ridged),
divide each observer by its own `|s_o|`, pool:

| summary | `μ_σ` | 95% CI | what declares it |
|---|---:|---|---|
| `log rms(σ_T,o)` | **−2.034** | [−2.078, −1.947] | the walk model's single declared scalar |
| `mean(log σ_T,o)` | −2.399 | [−2.507, −2.304] | the `marginal` arm's prior centre |

*(90 observers — those carried by an edge that survives the `min_years = 20` cut; 1,506 edges; 400
bootstrap resamples **of edges**, pushed through the whole chain.)*

The two summaries differ because the population is skewed, and both are reported because the repo
declares the scale in both places. **The walk model takes the rms**, because that is the single
scalar that matches total drift variance across a heterogeneous population.

**The forward route.** The inverse one linearizes a map that is not linear. So: plant a walk of a
candidate scale in log threshold on the record's own calendar and gaps, push every observer-year
through the detection table (clip included), add counting noise at the record's own year totals, and
run the **unmodified** variogram. Scan the scale.

![Two panels. Left: the pair-ratio variogram against year lag 1 to 15. The record rises from 0.016 to 0.046, concave, flattening after lag 13. Three simulated walks are drawn: mu = -3.0 stays almost flat near 0.018 to 0.028, mu = -2.5 tracks the record closely but straight rather than concave and ends slightly above it, and mu = -2.0 rises steeply and convexly to 0.13. A note gives the curvature shares: record -0.23, walk +0.11. Right: the weighted sum of squares against declared mu on a log y-axis, from -4.5 to -1.0. The curve is flat near 2.5e-4 from -4.5 to about -3.3, falls steeply to a sharp minimum of 4.3e-6 at -2.5, then rises steeply to 0.17 at -1.0. Dashed vertical lines mark -3.4 as briefly declared and withdrawn, -2.5 as the forward match and the value now declared, and -2.03 as the inverse route coinciding with the old declared -2.0. The flat left region is marked as a plateau where every scale produces no drift at all.](figures/step-3/f78_drift_forward_match_light.png)

**Figure f78** — right, the scan floors at **−2.5**, with 45× lower SSE than at −3.4;
and left of about −3.3 it is a **plateau**, because every scale there produces no drift and the
simulated curve is just the noise floor. **−3.4 is not merely low: it is inside the
region the data cannot tell apart from zero drift.** Left, why that number is a range and not a
point — the matched walk tracks the record's level and curves the *wrong way*.

| what rises, over 13 years | factor |
|---|---:|
| the record | **2.82×** |
| a walk at `μ = −2.5` | 2.23× |
| a walk at `μ = −3.4` | **1.22×** |
| no drift at all | 1.07× |

## 4. Where the readings disagree, and why

Four readings, and they do not scatter at random: **three of them sit within 0.045 of −2.5**, and the
one that does not is the inverse route on `R1`. Two separate reasons are at work and both are
measured rather than argued.

**The thresholds.** §2's table says it: `R1` and the refit family disagree about where observers
sit, by a factor of two in the median, with 3.7–5.1% of the refit family's slots on the acuity clip.
That alone moves the conversion by 0.46 — **ten times** what the declared drift scale moves it. This
is not a defect of the conversion. It is [Step 3's standing verdict](step-3-04-verification.md)
arriving by a new route: no fit of this model reaches a mode, so no fit's recovered thresholds can be
taken as settled, and anything evaluated at them inherits that.

**The two routes' own biases**, whose **direction is known** even where their size is not:

- ~~**The forward route is biased toward too little drift.** Its noise floor is the Poisson one, and
  the record's intercept sits *below* Poisson (0.0167 against 0.0182 — a fact
  [14](step-3-14-the-drift-scale.md) §4 reported and read as reassuring). The simulator's floor is
  therefore ~9% too high at `V(1)` — 0.0205 simulated against 0.0163 observed — and the excess has to
  be paid for by supplying less drift.~~
  **Withdrawn 2026-12-05 (§6).** The step from "the intercept sits below Poisson" to "the floor is
  9% too high" treats the record's intercept as its counting-noise floor. Measured on the days, the
  floor is **0.0048** and the intercept is **0.0167**: the simulator is 3.76× too loud in the term
  it has *and* missing a year-level term worth 0.0119 that it does not have. The two errors nearly
  cancel at `V(1)`, which is why this looked like a 9% discrepancy. Which way the net bias runs is
  not determined by anything measured.
- **The inverse route carries a Jensen bias it cannot see.** It divides a measured variance by a
  linearization of a concave map, and the sign of that bias is not fixed by anything simple.

**So −2.5 is declared, and the bracket `[−2.54, −2.03]` is reported beside it.** The record cannot
currently resolve the scale finer than that bracket, and every endpoint is 0.9 to 1.4 log-units above
−3.4.

**This does not restore −2.0.** One reading of five is near it — `R1`'s inverse route, whose interval
[−2.078, −1.947] reaches it while the point estimate stops 0.034 short. The other four put the scale
at about two-thirds of `exp(−2)`. −2.0 came from a psychometrics simulation on essay raters and still
has no solar basis; what changed is that the measurement no longer contradicts it by a factor of
four.

## 5. The ladder: the gate fails

**G-C1 asked that the estimator recover a planted drift scale to within 0.20 in `μ`. It recovers
1 of 8 arms.** The bar and its derivation were committed in `3f7581c`, before any rung was
generated.

![Left: the conversion factor each rung implies once its own floor is removed, against the planted
scale, for eight estimator arms; a single factor would be one flat line and the arms wander between
0.10 and 0.56 around the generator's own 0.273. Right: each rung's recovered scale minus its planted
scale in mu, against the committed ±0.20 band; the top rung sits inside it in every arm and the
middle rungs fall outside.](figures/step-3/f79_drift_ladder_light.png)

**Figure f79** — five planted scales on one world, eight estimator arms. The right panel is the gate:
only the top rung is recovered, and only one arm keeps every rung inside the bar. The left panel is
why — the conversion factor the rungs imply is not one number.

| rung | planted `σ_T` | arms that resolve it | error in `μ` | median `\|error\|` |
|---|---:|---:|---|---:|
| S11 (0.25×) | 0.0235 | 4 of 8 | −0.53 to +0.15 | 0.15 |
| S12 (0.5×) | 0.0469 | 7 of 8 | +0.01 to +0.33 | 0.19 |
| S13 (1×) | 0.0937 | 8 of 8 | −0.52 to −0.09 | 0.20 |
| S9 (1.75×) | 0.1640 | 8 of 8 | **+0.01 to +0.03** | **0.01** |

**S9 is recovered almost exactly, and it is the only rung that is.** The error is not an offset that
a better constant would absorb: S13 reads low in all eight arms, S12 reads high in seven, and the
top rung is right. A regression through all five rungs has `R²` between 0.92 and 0.99, which looks
like a calibration and is not one — S9 carries most of the variance and pins the line.

**The conversion factor the ladder implies is not a constant.** Removing each arm's own floor and
dividing, the implied `|s|` runs from 0.10 to 0.56; *within a single arm* it varies by 1.3× to 3.0×
across the rungs. (One further rung gives exactly 0, where the recovered `σ_c` falls below its own
arm's floor.) The generator's own detection law — a logistic with seeing noise, differentiated
analytically over the world's real group areas — gives 0.270 and 0.276 on the two seeds. The
ladder's pooled slope gives 0.313 to 0.406, which is 1.16× to 1.47× the analytic value. This is
[ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md) rule 3 answering its own
question: on this ladder a scalar conversion is to be abandoned, not justified.

**G-C2 passes, 8 of 8.** Every arm's regression slope is above zero, and the recovered `σ_c` is
monotone in the planted scale in 7 of the 8 (the eighth inverts S7 and S11, which sit 0.0006 apart
at the floor). The estimator *detects* planted drift and *orders* it correctly. It does not scale
with it.

### What this does to the declaration

**The ladder tests the inverse route. It does not test the forward route, and −2.5 came from the
forward route.** `validate_drift_on_known_worlds.py` runs the count-space variogram estimator and
the ladder's own pooled conversion — route C2 of the plan. The forward matcher was never run on a
planted world; the plan said to run C1–C3 on every rung and only C1–C2 were built. That gap is this
report's, not the ladder's.

So the gate does not refute −2.5 directly. What it removes is the corroboration:

| reading in the verdict's table | route | what the ladder says about it |
|---|---|---|
| forward on `R1`, **−2.500** | forward | untested on planted truth |
| inverse on `μ = −2.5`, −2.536 | inverse | carries 0.1–0.5 of unmodelled error at this magnitude |
| inverse on `μ = −3`, −2.508 | inverse | same |
| inverse on `μ = −2`, −2.491 | inverse | same |
| inverse on `R1`, −2.034 | inverse | same |

Three of the four readings that agreed with −2.500 to within 0.045 are inverse-route readings, and
the record's count-space `σ_c = 0.0326` is a **middle-rung** magnitude — inside S12's 0.0056–0.0365
and S13's 0.0096–0.0427, below every one of S9's eight readings (0.0510–0.0719), and S9 is the one
rung the estimator gets right. The agreement of four readings was the verdict's main support, and the ladder says three of
them are not independent evidence at the scale the record sits at.

**−2.5 therefore stands as the released value and is reopened as a declaration.** It stands because
nothing measured supports −3.4 — at −3.4 the model's variogram rises 1.22× against the record's
2.82× — and because −2.0 has no solar basis. It is reopened because the only validation committed to
test it has failed, and the route that produced it has not been tested at all.

**That last sentence has since been acted on, and it did not close it.** §6 runs the forward matcher
on the same ladder. It recovers 0 of 8 rungs, and the reason turns out to be upstream of the
detection law this section pointed at: the matcher's counting-noise model is wrong by about
threefold on these worlds **and on the real record**.

## 6. The forward route: the gate fails, and this ladder cannot close it

**G-F1 asked the forward matcher to recover a planted drift scale to within 0.20 in `μ`. It recovers
0 of 8 rungs, and on 7 of the 8 it answers "no drift resolvable" on a world that has some.** The bar
and the floor each rung is scored against were committed in `2bc97fd`, before any rung was scanned.

![Left: the weighted sum of squares each scan minimises, against the declared scale, one line per
world; seven of the eight rungs fall away to the grid's low edge with no minimum in them, and the planted
truth of each rung is marked on its own curve well to the right of where the scan ends up. Middle:
recovered against planted scale, with the identity line and the band below every world's own
resolvable floor; every rung but one sits inside that band. Right: on the planted null S7 the
simulated zero-drift variogram sits far above the observed one, while on the real record the
corresponding pair of curves nearly coincide; two dotted lines mark the counting-noise floor
measured on the days, which sits about three times below the simulated one in both
cases.](figures/step-3/f81_forward_ladder_light.png)

**Figure f81** — the forward matcher on five planted worlds. The left panel is the shape of a
measurement that was not made: no interior minimum, so the scan reports the smallest scale it can
express. The right panel is why — and the dotted lines are why the real record's apparent agreement
is not a validation, because there too the simulated floor is about three times the one measured on
the days.

| rung | seed | planted `μ_true` | recovered `μ̂` | profile interval | its own floor | error |
|---|---|---:|---:|---|---:|---:|
| S7 (0×) | …22 | — | −4.3 | [−4.5, −4.2] | −4.2 | — |
| S7 (0×) | …23 | — | −4.4 | [−4.5, −4.0] | −4.3 | — |
| S11 (0.25×) | …22 | −3.754 | −4.3 | [−4.4, −3.9] | −3.9 | **−0.546** |
| S11 (0.25×) | …23 | −3.751 | −4.5 | [−4.5, −4.3] | −4.3 | **−0.749** |
| S12 (0.5×) | …22 | −3.060 | −4.5 | [−4.5, −4.4] | −4.4 | **−1.440** |
| S12 (0.5×) | …23 | −3.058 | −4.4 | [−4.5, −4.1] | −4.1 | **−1.342** |
| S13 (1×) | …22 | −2.367 | −4.5 | [−4.5, −3.9] | −3.9 | **−2.133** |
| S13 (1×) | …23 | −2.364 | −4.4 | [−4.5, −4.2] | −4.3 | **−2.036** |
| S9 (1.75×) | …22 | −1.808 | −4.3 | [−4.5, −4.2] | −4.2 | **−2.492** |
| S9 (1.75×) | …23 | −1.805 | **−2.3** | [−2.4, −2.2] | −4.3 | **−0.495** |

**G-F3 passes.** S7 plants no drift and no breaks, and its two seeds return −4.3 and −4.4 against
their own floors of −4.2 and −4.3 — at or below, which is "none resolvable", and on S7 that is the
right answer.

**G-F2 is what makes every rung scorable rather than excusable.** The resolvable floor runs −4.4 to
−3.9 over the ten world-seeds and the lowest rung sits at −3.75, above all of them. The floor is
measured with the instrument that is about to be read: hand each world's own zero-drift simulated
variogram to `match_scale` as if it were an observation and take the upper end of the interval it
returns. Every `μ` at or below that produced a curve the scan could not separate from no drift, so a
rung planted there would be unrecoverable however good the estimator is. It was committed before any
rung was scanned and the full run reproduced the file byte-identically.

**The errors are all negative and they grow with the planted scale** — from −0.50 to −2.49. That is
not an offset a constant would absorb. It is what a fixed excess in the simulated noise floor does:
the floor has to be paid for out of the drift budget, and the more drift a world actually has, the
more of it the scan must refuse to see to keep its own curve down. The one scan that does turn over is S9's
second seed — and the thing that distinguishes it is not that it is the top rung, because S9's first
seed does not turn over. It is the only one of the ten whose simulated zero-drift curve sits
*below* the observed one (0.75× its level, against 1.19–2.77× everywhere else). It still misses by
0.495.

**The acuity clip is not the cause.** The matcher clips `log T` to the model's `[1, 500]` MSH bounds
and the generator does not clip at all, so the two could in principle be simulating different walks.
They are not: the share of the planted trajectory outside those bounds is **0.00%** on S7, S11 and
S12, 0.24% on S13's second seed and 0.86–0.88% on S9's two.

### Why: the noise floor, measured instead of assumed

`forward_variogram` adds counting noise as two **independent** Poisson draws, which makes its
variogram floor `2·mean(1/Σa + 1/Σb)` — the same `expected_white` the estimator reports. Two
observers of the same Sun on the same days are not independent: they are two thinnings of one shared
group population, and the shared fluctuation cancels in their log ratio. Against that, each
observer's own counts are over-dispersed relative to Poisson. Which effect wins was never measured.

It is measured now, from the days themselves. Within one edge-year, with `c = Σa/Σb`, the variance
of `log Σa − log Σb` is `n·Var_d(y_a − c·y_b)/Σa²` to first order — no Poisson assumption and no
independence assumption — and `V(τ)` inherits twice that.

| | floor measured on the days | independent Poisson | Poisson ÷ measured | observed intercept | measured ÷ intercept |
|---|---:|---:|---:|---:|---:|
| S7 (0× drift) | 0.03464 | 0.10192 | **2.94×** | 0.04622 | 75% |
| S11 (0.25×) | 0.03562 | 0.10594 | **2.97×** | 0.04906 | 73% |
| S12 (0.5×) | 0.03317 | 0.10310 | **3.11×** | 0.04139 | 80% |
| S13 (1×) | 0.03814 | 0.10700 | **2.81×** | 0.05392 | 71% |
| S9 (1.75×) | 0.03907 | 0.10763 | **2.75×** | 0.05116 | 76% |
| **the real record** | 0.00483 | 0.01815 | **3.76×** | 0.01667 | 29% |

**Poisson overstates the pair's true counting noise by about three times, on the real record as much
as on the planted worlds.** What differs is what each record carries *on top* of that floor at year
level. On the planted worlds the measured floor is 71–80% of the observed variogram's own intercept,
so the simulator's threefold excess has nothing to hide behind: on the two null worlds, where the
observed curve *is* the floor, its zero-drift curve sits at **2.1× and 2.8×** the whole observed
curve. On the real record the measured floor is **29%** of the
intercept: nearly three quarters of what the record's variogram shows at `τ → 0` is year-to-year
observer variance that is not counting noise at all, and it happens to make up almost exactly the
difference. The simulator's floor lands within 9% of the record's intercept **by cancellation of two
errors**, not because its noise model is right.

### What this withdraws, and what it does to −2.5

**§4's directional claim is withdrawn.** It reads: *"The forward route is biased toward too little
drift. Its noise floor is the Poisson one, and the record's intercept sits below Poisson (0.0167
against 0.0182)."* The arithmetic is right and the inference is not: the record's intercept is not
its counting-noise floor. The floor is **0.0048** and the intercept is **0.0167**, so the simulator
is simultaneously **3.76× too loud** in the term it has and missing a term worth 0.0119 that it does
not have. Which way the net bias runs is not determined by anything measured here, and the sentence
that said it runs downward should not be relied on.

**−2.5 stands as the released value, still provisional, and the route §5 named to close it is now
closed off.** §5 ended: *"Closing it needs the forward matcher run on the ladder."* It has been run.
The answer is that **this ladder cannot close it** — not because the estimator failed a fair test,
but because on these worlds the instrument has no resolving power to test. Scoring a route on worlds
where its own noise model is off by a factor that swamps the signal measures the worlds, not the
route.

So the position is now worse than §5 left it, in a specific way. Before, the forward route was
*untested*. Now it is untested **and** its noise model is known to be wrong by about threefold on
the record itself. −2.5 is still the best available value — nothing measured supports −3.4, and −2.0
has no solar basis — but both of its routes now have a measured defect, and
[ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md) rule 4 is **unreachable by this
ladder** rather than merely open.

**What would close it** is a forward matcher whose floor is the measured one rather than the Poisson
one — the estimator of this section, used as the simulator's noise model instead of
`1/sqrt(total)` — re-run on the same ladder. That is a change to `forward_variogram`, not a re-run,
and it belongs to Step 4 rather than here.

## 7. What is still open

- **The shape.** The matched walk curves the wrong way: curvature share **+0.11** simulated against
  **−0.23** observed. A pure walk through the real detection table makes the variogram
  *super*-linear, so the record's saturation is **not** an artifact of the map — which is the
  opposite of what this report's author first assumed, and it means
  [14](step-3-14-the-drift-scale.md) §4's reading of the saturation as bounded or mean-reverting
  acuity **stands**. What muddies it is that the *whole* generator pipeline does produce the negative
  sign: S9's planted truth is an unbounded walk and reads `c` between −0.64 and +0.09. Something
  between the threshold and the reported count bends the curve, and the detection table is not it.
- **Which fit's thresholds.** The 0.46 between `R1` and the refit family is the largest term in
  the answer and it is not resolvable here: it is the convergence problem. A fit that reaches a mode
  would collapse the bracket, and nothing else will.
- **The 90.** The inverse route converts the 90 observers carried by a surviving edge, not all 508.
  Those 90 are the long-lived modern subset, which is the same population
  [14](step-3-14-the-drift-scale.md) §5 already warned the measurement describes.
- **What the conversion does not fix.** Common-mode drift still cancels in a pair ratio; the
  measurement is still modern (interquartile edge-years 1983–2000); and it still measures the record
  rather than the truth. Converting the units changes none of that.

## 8. What this does and does not disturb

**Unaffected.** [14](step-3-14-the-drift-scale.md) §11 — whether observer drift happens at all — is a
sign test on the slope and is unit-free, and this report reproduces its count-space number to four
decimals (`−3.4248` against `−3.4205` at a slightly different cut-off). The composition work, the
two activity controls agreeing to 0.004, the intercept sitting at the Poisson floor, the 48-variant
span, and `MAX_LAG = 15`'s justification are all count-space quantities compared to count-space
quantities. The refit-noise figures and [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md)
are about the optimizer.

**Withdrawn — this report's own.** §4's bullet *"the forward route is biased toward too little
drift"*. The record's variogram intercept is not its counting-noise floor, and the two differ by
3.5× (§6). The direction of the forward route's bias is not determined by anything measured.

**Withdrawn.** The *"4.1× below the declared −2"* comparison, in
[14](step-3-14-the-drift-scale.md)'s verdict, §4 and §8 and in
[01](step-3-01-results.md) — it compares two different spaces. `DRIFT_LOG_SIGMA_MEASURED = −3.42` is
a count-space number sitting in a threshold-space constant.

**Re-read, not withdrawn.** Every reading in [15](step-3-15-the-drift-shape.md) was taken at
`μ = −3.4` and stands as a reading at that value
([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 5). They gain a third
reading when the declaration moves.

## 9. The rule this earns

[ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md), accepted today, is the durable
half. Four rules, each pointing at one thing that made this invisible: the space is named **in the
name**; the conversion is **code with a test**, not a comment, and derived from the object the fit
actually calls; a scalar conversion is **justified or abandoned** against its own spread; and
synthetic recovery runs through the **whole pipeline**, against a null as well as a signal.

The last is the one that would have caught it. Report 14's recovery tests used a toy that reproduces
the estimator's own algebra and bypasses every stage where the units change; the estimator passed
all of them and then recovered 0.31–0.44 of the truth the first time it saw a world the generator
had drifted.

## 10. Firewall and provenance

- **Inputs read:** the observation database `gn_database_v1.3`, the observer extension
  `gn_observer_extension_2026-10` (counts), `reference_groups_2026-10` (areas, via the detection
  table and the activity map), and the released fit `outputs/step3/runs/R1`. No isotope, aurora or
  proxy data; no SILSO; no published series. ADR-002's firewall holds and ADR-003's exclusion of SN
  from calibration is untouched. KMAS is read as **observer counts only**, so it supplies no areas
  (ADR-009's single-use rule).
- **No fit was run.** The elasticity differentiates a table; the inverse route solves a linear
  system; the forward route simulates. Nothing here calls an optimizer.

## 11. Reproducing this

```bash
# the conversion on the released fit, both routes (~25 min on 16 pinned cores; no GPU)
taskset -c 0-15 env JAX_PLATFORMS=cpu python scripts/measure_drift_conversion.py \
    --n-boot 400 --n-replicates 200 --label R1

# and on the three drift-spectrum arms, to price the circularity (~2 min each)
for a in mu-2:-2.0 mu-2.5:-2.5 mu-3:-3.0; do
  n=${a%%:*}; v=${a##*:}
  python scripts/measure_drift_conversion.py --append --label "$n" --skip-forward \
    --run "outputs/step3/drift_scale_v2/$n/S-drift_prior-drift_log_sigma_mean=$v"
done

# the figures
python scripts/make_step3_conversion_figures.py

# the forward route on the ladder: the floor first, committed, then the rungs (~25 min)
taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py \
    --forward --floor-only
taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py --forward

# the pair's true counting-noise floor, measured on the days (~15 min)
taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/measure_pair_noise_floor.py
python scripts/make_step3_forward_figure.py

# every number above, re-derived from the committed CSVs
python scripts/check_step3_claims.py
```
