# Step 3 — The drift scale, converted into the units the model declares it in

*Renumbered 2026-12-13 — this report was **17**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 18 of 18 in the Step 3 sequence.** [15](step-3-15-the-drift-scale.md) measured observer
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
and it recovers **3 of 8** (§6). Neither gate refutes −2.5; what they do is leave it with no passed
validation behind either route.

**That 3 of 8 is after repairing the forward matcher's noise model, which was wrong twice.** It drew
the pair's counting noise as two independent Poisson terms, which overstates the real floor —
measured on the days — by **2.8–3.1×** on the planted worlds and **3.8×** on the record; and it had
no term at all for the white year-level variance that is **71%** of the record's own variogram
intercept. Repaired, the route goes from 0 of 8 to 3 of 8 with its null restored, and **on the real
record it returns −2.500 unchanged** (§6). The Poisson excess had been standing in for the missing
term, so correcting both leaves the slope — and the answer — where it was.

**§4's directional claim is withdrawn.** It argued from the record's variogram intercept sitting just
below Poisson that the route is biased toward *too little* drift. That intercept is not the counting
floor: the floor is **0.0048** and the intercept **0.0167**.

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
[15](step-3-15-the-drift-scale.md) §4 measures `log(Σcount_a) − log(Σcount_b)` — a quantity on the
**second** line. Between them sits `∂log k/∂log T`, and report 15 did not apply it.

**The repo already knew the factor.** [`network.py:195`](../../src/gn_next_gen/models/network.py)
has carried `|d log k / d log T| ~ 0.22` in a comment since before any of this — used there to size a
threshold shift — with nothing in `src/` or `scripts/` computing it. §2 computes it; the comment was
close.

**The error was found by the test report 15 should have run.** Its synthetic checks used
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
clip at 500 MSH**, where `R1` has none (the clip these fits were done at; the default ceiling moved to 200 MSH on 2026-12-13, [ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md)). The elasticity out there is four to five times what it is in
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
is not a defect of the conversion. It is [Step 3's standing verdict](step-3-05-verification.md)
arriving by a new route: no fit of this model reaches a mode, so no fit's recovered thresholds can be
taken as settled, and anything evaluated at them inherits that.

**The two routes' own biases**, whose **direction is known** even where their size is not:

- ~~**The forward route is biased toward too little drift.** Its noise floor is the Poisson one, and
  the record's intercept sits *below* Poisson (0.0167 against 0.0182 — a fact
  [15](step-3-15-the-drift-scale.md) §4 reported and read as reassuring). The simulator's floor is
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

**That last sentence has since been acted on.** §6 runs the forward matcher on the same ladder.
Its first answer was 0 of 8 rungs, and the reason turned out to be upstream of the detection law
this section pointed at: the matcher's counting-noise model was wrong by about threefold, on these
worlds and on the real record. Repaired, it recovers **3 of 8** — so the forward route is now
measured rather than unmeasurable, and still not passed.

## 6. The forward route: the noise model was wrong twice, and repairing it leaves −2.5 standing

**Run as it stood, the forward matcher recovered 0 of 8 planted rungs. Its counting-noise model was
wrong by about threefold; repairing that and the second defect it exposed takes it to 3 of 8, with
the null restored — and on the real record the declared value does not move.** The gates and the
floor each rung is scored against were committed before any rung was scanned, and re-committed each
time the model under them moved ([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md)
rule 5).

![Left: on the planted null S7, the observed variogram against the zero-drift curve each of three
noise models simulates; independent Poisson sits at roughly two and a half times the observed curve,
the counting floor measured on the days sits just below it, and the two components together land on
it. Middle: recovered against planted scale under each model, with the identity line and the ±0.20
band; the Poisson points all lie on the grid's bottom edge, the repaired ones scatter about the
identity with three inside the band. Right: the slope of each world's own observed variogram against
the planted drift scale, one line per realization; one rises steadily with the planted scale and the
other stays near zero until the top rung.](figures/step-3/f81_forward_ladder_light.png)

**Figure f81** — what the repair was worth. The left panel is the defect: a noise model two and a
half times too loud, sitting above the whole curve it was supposed to underlie. The right panel is
what is left after it, and it is not noise — one realization's pooled variogram barely responds to
the drift planted in it.

### The model, in two components, both measured

`forward_variogram` added counting noise as two **independent** Poisson draws, so its floor was
`2·mean(1/Σa + 1/Σb)`. Two observers of the same Sun on the same days are two thinnings of one group
population: the shared fluctuation cancels in their log ratio, while each observer's own counts are
over-dispersed. Which effect wins was never measured. Measured on the days — within an edge-year,
with `c = Σa/Σb`, `Var[log Σa − log Σb] ≈ n·Var_d(y_a − c·y_b)/Σa²`, which assumes no Poisson law and
no independence between the two observers — the first wins by **2.8–3.1×** on the planted worlds and
**3.8×** on the real record.

**That estimator makes one assumption, and it is now measured rather than caveated.** It treats
matched days within a year as independent of each other. A Bartlett sum over the day-ordered
disagreement gives **0.99** on S7 and **1.04** on S9 at a ten-day bandwidth, so on the planted worlds
the assumption holds and the ladder runs uncorrected. On the real record it is **1.70** — the
record's observers disagree in ways that persist from day to day and the generator's do not, which
is a difference between the benchmark and the record worth having on its own.

**Correcting the counting floor exposed the second defect by removing what had been hiding it.** The
null failed: S7's second seed, a world with no drift and no breaks, came back at **−3.0** against its
own floor of −4.3. The counting estimator reads the variance *within* a year, so anything that moves
an observer's whole year at once sits in that year's own mean and is invisible to it — and it is not
drift either, because it does not accumulate. The observed variogram separates them for free: a walk
contributes nothing to the intercept, so the white year-level term is whatever is left once the
counting floor is taken out of it. It runs **0.0030 to 0.0086** across the ten worlds — **16% to
32%** of each world's intercept — and **0.0059** on the record, which is **71%** of the record's.

Adding it **spends the intercept as evidence** and makes the forward route a slope matcher. That is
the point: a drift-free world then has a curve the simulator reproduces exactly, so a scan that still
reports drift there is reporting its own defect. It is off by default and asked for by name.

### The three readings, on the ladder

| noise model | G-F1 (bar ±0.20) | \|error\| | rungs reading at or below their own floor | G-F3, the null |
|---|---:|---|---:|---|
| independent Poisson | **0 of 8** | 0.50–2.49 | 7 of 8 | pass |
| counting floor, measured | **3 of 8** | 0.04–0.75 | 0 of 8 | **fail** (−3.0 on a drift-free world) |
| counting floor **+ year-level** | **3 of 8** | 0.04–1.53 | 2 of 8 | pass |

> **Update, 2026-12-13 — G-F1 now scores on the fourth column, and these numbers do not move.**
> The gate asked one question of every rung: is `mu_hat` inside the bar? That counted a scan
> reading *at or below its own floor* — the fourth column, which this table already carried — as a
> large estimator error, when what it reports is no measurement at all. §6 says so in those words
> about the Poisson arm and then scores it anyway.
>
> G-F1 now asks the question only of the rungs a scan actually resolved, and reports the rest
> separately, with a second bar requiring **more than half** the rungs resolved so that resolving
> nothing cannot read as a pass ([ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md)).
> Re-scored from this table's own committed CSV, with nothing re-run:
>
> | noise model | resolved | within bar, of resolved | worst \|error\| over resolved | verdict |
> |---|---:|---:|---:|---|
> | independent Poisson | 1 of 8 | 0 of 1 | 0.50 | **fail** — too little resolved to say anything |
> | counting floor, measured | 8 of 8 | 3 of 8 | 0.75 | **fail** |
> | counting floor **+ year-level** | 5 of 8 | 3 of 5 | **0.34** | **fail** |
>
> The last row's worst error is 0.34, not the 1.53 in the table above it: the rung carrying 1.53
> returned an interval reaching below its own floor, so it measured nothing and is not scored.
>
> **Every arm still fails, and `3 of 8` stays this report's published number**, checked by
> `check_step3_claims.py` against the unchanged `passes_gf1` column. What changes is the
> description: the Poisson arm's real defect is that it resolved one rung of eight, which is a
> sharper verdict than the 0-of-8 pass count it had. Reproduce with
> `python scripts/validate_drift_on_known_worlds.py --rescore docs/results/data/step3_forward_ladder.csv`.

**G-F1 still fails, and the reason is no longer the noise.** Under the repaired model the eight
errors split cleanly by realization:

| realization | errors at 0.25× / 0.5× / 1× / 1.75× | inside the bar |
|---|---|---:|
| seed …23 | −0.149, −0.042, −0.336, −0.195 | **3 of 4** |
| seed …22 | −0.546, −1.340, −1.533, −0.292 | 0 of 4 |

The right panel of f81 says why, and it is a property of the **observed** curve rather than of the
simulator. The slope of seed …23's pooled variogram rises steadily with the planted scale, as a
drift measurement must. Seed …22's is **−0.0009, −0.0005, 0.0000, +0.0003** across the first four
worlds — flat or falling while the planted drift quadruples — and only responds at the top rung.
That is composition: the pooled `all` cohort's edge set changes with lag, which is the artifact
`cohort="fixed"` and `cohort="peredge"` exist to remove and which §5's inverse route controls for.
**The forward matcher has no such control**, because it matches `Variogram.value` and only the
`fixed` cohort changes that curve — and the simulator would then have to produce the same per-edge
statistic, which it does not. That is a change to `forward_variogram`, not a re-run.

### What it does to −2.5: nothing, and now for a better reason

The same four scans on the real record, from one build of its inputs so that **only the noise model
differs** ([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 3):

| noise model | `μ̂` | interval | simulated floor | against an observed intercept of |
|---|---:|---|---:|---:|
| independent Poisson (as released) | **−2.500** | [−2.60, −2.40] | 0.01815 | 0.01667 |
| counting floor, measured | −2.300 | [−2.40, −2.20] | 0.00483 | 0.01667 |
| …with the record's own 1.70 serial correction | −2.400 | [−2.50, −2.30] | 0.00820 | 0.01667 |
| counting floor **+ year-level** | **−2.500** | [−2.60, −2.40] | 0.01667 | 0.01667 |

**The repaired model returns the released value exactly.** Poisson's threefold excess had been
standing in for the white year-level term the model did not have; correct both and the total white
level is the same, so the slope the scan reads is the same. The half-corrected readings in the middle
two rows are the size of that substitution, not a better estimate — correcting one half of a
two-component model and stopping is worse than either end.

So **−2.5 stands, and the forward route behind it is in better standing than it was this morning**:
the number no longer rests on a noise model that is wrong by threefold, and the intercept is no
longer doing work it was not entitled to do. What has not changed is that G-F1 is failed — 3 of 8 —
so [ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md) rule 4 is **still open** for
this route, now against a named and much narrower obstacle.

### What this section withdraws, including its own first draft

§6 was first written this morning against the Poisson model only, and three of its statements do not
survive the repair. They are listed rather than edited away, because the reasoning that produced
them is the reasoning a reader should be able to check.

| first draft said | now |
|---|---|
| "this ladder cannot close it … the instrument has no resolving power to test" | **Withdrawn.** It was the noise model, not the ladder. Repaired, the ladder resolves eight rungs and places three inside the bar |
| "rule 4 is unreachable by this ladder rather than merely open" | **Withdrawn.** It is open, and reachable; the remaining obstacle is the cohort control, which is a known and bounded change |
| "which way the net bias runs is not determined by anything measured here" | **Superseded.** It is determined now: correcting the counting half alone moves the record from −2.500 to −2.300, and correcting both returns it to −2.500 |
| "the agreement that produced −2.5 is a cancellation of two errors, not a validation" | **Stands as a description, and its implication is withdrawn.** It was a cancellation; repairing both errors gives the same answer, so the cancellation was benign for the point estimate |

**§4's directional claim stays withdrawn.** It reasoned from the record's variogram intercept as if
that were its counting-noise floor, and the two differ by 3.5× (0.0048 against 0.0167). That the
direction it named happens to be the direction of the *half*-correction does not make the reasoning
sound, and the full correction moves nothing at all.

## 7. What is still open

- **The shape.** The matched walk curves the wrong way: curvature share **+0.11** simulated against
  **−0.23** observed. A pure walk through the real detection table makes the variogram
  *super*-linear, so the record's saturation is **not** an artifact of the map — which is the
  opposite of what this report's author first assumed, and it means
  [15](step-3-15-the-drift-scale.md) §4's reading of the saturation as bounded or mean-reverting
  acuity **stands**. What muddies it is that the *whole* generator pipeline does produce the negative
  sign: S9's planted truth is an unbounded walk and reads `c` between −0.64 and +0.09. Something
  between the threshold and the reported count bends the curve, and the detection table is not it.
- **Which fit's thresholds.** The 0.46 between `R1` and the refit family is the largest term in
  the answer and it is not resolvable here: it is the convergence problem. A fit that reaches a mode
  would collapse the bracket, and nothing else will.
- **The 90.** The inverse route converts the 90 observers carried by a surviving edge, not all 508.
  Those 90 are the long-lived modern subset, which is the same population
  [15](step-3-15-the-drift-scale.md) §5 already warned the measurement describes.
- **The forward route has no composition control.** The inverse route reads its slope under
  `cohort="fixed"` or `"peredge"`, which hold the edge set or the per-edge weighting constant across
  lags. The forward matcher matches `Variogram.value`, and only the `fixed` cohort changes that
  curve — and matching it would mean the simulator producing the same per-edge statistic, which it
  does not. On one of the ladder's two realizations the uncontrolled pooled slope is flat or falling
  while the planted drift quadruples, and that realization fails all four rungs (§6). **This is the
  next thing to fix on this route**, and it is a change to `forward_variogram` rather than a re-run.
- **The year-level term is added, not explained.** §6 measures it as whatever the counting floor
  does not account for in the intercept, and adds it to every observer equally. Nothing here says
  which observers carry it or whether it is really white; if it is partly a slow process, some of it
  belongs in the slope and the repaired route is reading a little low.
- **What the conversion does not fix.** Common-mode drift still cancels in a pair ratio; the
  measurement is still modern (interquartile edge-years 1983–2000); and it still measures the record
  rather than the truth. Converting the units changes none of that.

## 8. What this does and does not disturb

**Unaffected.** [15](step-3-15-the-drift-scale.md) §11 — whether observer drift happens at all — is a
sign test on the slope and is unit-free, and this report reproduces its count-space number to four
decimals (`−3.4248` against `−3.4205` at a slightly different cut-off). The composition work, the
two activity controls agreeing to 0.004, the 48-variant span, and `MAX_LAG = 15`'s justification are
all count-space quantities compared to count-space quantities. **One item moves off this list**:
15 §4's reading of *the intercept sitting at the Poisson floor* as reassuring. The intercept is
**3.5× the counting-noise floor** measured on the days, and that it lands near Poisson is a
coincidence of two unrelated terms (§6), not a check that passed. The refit-noise figures and [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md)
are about the optimizer.

**Withdrawn — this report's own.** §4's bullet *"the forward route is biased toward too little
drift"*, and three statements from §6's own first draft, listed with their replacements at the end
of §6. §4's reasoning treated the record's variogram intercept as its counting-noise floor and the
two differ by 3.5×; the bias it named is in fact what a *half*-correction produces, and the full
correction moves the answer not at all.

**Withdrawn.** The *"4.1× below the declared −2"* comparison, in
[15](step-3-15-the-drift-scale.md)'s verdict, §4 and §8 and in
[02](step-3-02-results.md) — it compares two different spaces. `DRIFT_LOG_SIGMA_MEASURED = −3.42` is
a count-space number sitting in a threshold-space constant.

**Re-read, not withdrawn.** Every reading in [16](step-3-16-the-drift-shape.md) was taken at
`μ = −3.4` and stands as a reading at that value
([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 5). They gain a third
reading when the declaration moves.

## 9. The rule this earns

[ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md), accepted today, is the durable
half. Four rules, each pointing at one thing that made this invisible: the space is named **in the
name**; the conversion is **code with a test**, not a comment, and derived from the object the fit
actually calls; a scalar conversion is **justified or abandoned** against its own spread; and
synthetic recovery runs through the **whole pipeline**, against a null as well as a signal.

The last is the one that would have caught it. Report 15's recovery tests used a toy that reproduces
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
# --noise poisson is the released reading, and --noise-sweep adds the other three
# from the same inputs, so their spread is the noise model's own contribution.
taskset -c 0-15 env JAX_PLATFORMS=cpu python scripts/measure_drift_conversion.py \
    --n-boot 400 --n-replicates 200 --label R1 --noise poisson --noise-sweep

# and on the three drift-spectrum arms, to price the circularity (~2 min each)
for a in mu-2:-2.0 mu-2.5:-2.5 mu-3:-3.0; do
  n=${a%%:*}; v=${a##*:}
  python scripts/measure_drift_conversion.py --append --label "$n" --skip-forward \
    --run "outputs/step3/drift_scale_v2/$n/S-drift_prior-drift_log_sigma_mean=$v"
done

# the figures
python scripts/make_step3_conversion_figures.py

# the forward route on the ladder, under each noise model. The floor is a gate and
# is committed before the rungs it scores, every time the model under it moves.
for arm in "--noise poisson" "--noise measured" "--noise measured --white intercept"; do
  taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py \
      --forward --floor-only $arm                                  # ~9 min
  taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/validate_drift_on_known_worlds.py \
      --forward $arm                                               # ~18 min
done

# the pair's true counting-noise floor, and the one assumption it makes (~20 min)
taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/measure_pair_noise_floor.py
taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/measure_serial_inflation.py
python scripts/make_step3_forward_figure.py

# every number above, re-derived from the committed CSVs
python scripts/check_step3_claims.py
```
