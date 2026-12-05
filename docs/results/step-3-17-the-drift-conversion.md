# Step 3 — The drift scale, converted into the units the model declares it in

> **Report 17 of 17 in the Step 3 sequence.** [14](step-3-14-the-drift-scale.md) measured observer
> drift from 1,506 overlapping pairs and moved `DRIFT_LOG_SIGMA_MEAN` from −2.0 to −3.4. The
> measurement is in **log count**; the constant is in **log acuity threshold**. This report computes
> the factor between them and re-reads the measurement through it. Start from
> [the reading guide](step-3-00-reading-guide.md).

**Verdict: the declared −3.4 is about a log-unit too small, and it is wrong in a specific and
checkable way — at −3.4 the model produces almost no drift at all. The record's pair variogram rises
2.82× over thirteen years; a walk at the declared scale, pushed through the real detection table at
the record's own thresholds, rises 1.22×, against 1.07× for a world with no drift whatever. Four
readings put `μ_σ` in `[−2.54, −2.03]`, three of them clustered at **−2.5**. The spread is not the
conversion's: it is Step 3's convergence problem arriving through the thresholds the conversion is
evaluated at.**

| reading | `μ_σ` | 95% CI | `\|s\|` median | slots on the acuity clip |
|---|---:|---|---:|---:|
| inverse route on `R1` (released fit) | **−2.034** | [−2.078, −1.947] | 0.253 | **0.00%** |
| forward route on `R1` | **−2.500** | [−2.60, −2.40] | — | 0.00% |
| inverse route on the `μ = −2` refit | −2.491 | [−2.524, −2.418] | 0.451 | 5.08% |
| inverse route on the `μ = −2.5` refit | −2.536 | [−2.568, −2.463] | 0.498 | 3.66% |
| inverse route on the `μ = −3` refit | −2.508 | [−2.540, −2.434] | 0.494 | 3.71% |
| | | | | |
| the measurement, unchanged | `μ_count = −3.425`, σ = 0.0326 per √year, 1,506 edges | | | |
| **currently declared** | **−3.4** | | | |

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

![Two panels. Left: the pair-ratio variogram against year lag 1 to 15. The record rises from 0.016 to 0.046, concave, flattening after lag 13. Three simulated walks are drawn: mu = -3.0 stays almost flat near 0.018 to 0.028, mu = -2.5 tracks the record closely but straight rather than concave and ends slightly above it, and mu = -2.0 rises steeply and convexly to 0.13. A note gives the curvature shares: record -0.23, walk +0.11. Right: the weighted sum of squares against declared mu on a log y-axis, from -4.5 to -1.0. The curve is flat near 2.5e-4 from -4.5 to about -3.3, falls steeply to a sharp minimum of 4.3e-6 at -2.5, then rises steeply to 0.17 at -1.0. Dashed vertical lines mark -3.4 as declared on 2026-12-04, -2.5 as the forward match, and -2.03 as the inverse route coinciding with the old declared -2.0. The flat left region is marked as a plateau where every scale produces no drift at all.](figures/step-3/f78_drift_forward_match_light.png)

**Figure f78** — right, the scan floors at **−2.5**, with 45× lower SSE than at the declared −3.4;
and left of about −3.3 it is a **plateau**, because every scale there produces no drift and the
simulated curve is just the noise floor. **The declared −3.4 is not merely low: it is inside the
region the data cannot tell apart from zero drift.** Left, why that number is a range and not a
point — the matched walk tracks the record's level and curves the *wrong way*.

| what rises, over 13 years | factor |
|---|---:|
| the record | **2.82×** |
| a walk at `μ = −2.5` | 2.23× |
| a walk at the declared `μ = −3.4` | **1.22×** |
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

- **The forward route is biased toward too little drift.** Its noise floor is the Poisson one, and
  the record's intercept sits *below* Poisson (0.0167 against 0.0182 — a fact
  [14](step-3-14-the-drift-scale.md) §4 reported and read as reassuring). The simulator's floor is
  therefore ~9% too high at `V(1)` — 0.0205 simulated against 0.0163 observed — and the excess has to
  be paid for by supplying less drift.
- **The inverse route carries a Jensen bias it cannot see.** It divides a measured variance by a
  linearization of a concave map, and the sign of that bias is not fixed by anything simple.

So the result is a **bracket, `μ_σ ∈ [−2.54, −2.03]`, with three of four readings at −2.5**, and the
honest statement is that the record cannot currently resolve the scale finer than that. Every endpoint
is 0.9 to 1.4 log-units above the declared −3.4.

**On whether this restores −2.0: no.** Only one of the four readings is near it, and that reading —
the inverse route on `R1` — is the one whose 95% interval, [−2.078, −1.947], happens to reach it; the
bracket of point estimates stops 0.034 short. The other three put the scale at about **two-thirds**
of `exp(−2)`. −2.0 came from a psychometrics simulation on essay raters and still has no solar basis.
What has changed is that the measurement no longer contradicts it by a factor of four.

## 5. What is still open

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

## 6. What this does and does not disturb

**Unaffected.** [14](step-3-14-the-drift-scale.md) §11 — whether observer drift happens at all — is a
sign test on the slope and is unit-free, and this report reproduces its count-space number to four
decimals (`−3.4248` against `−3.4205` at a slightly different cut-off). The composition work, the
two activity controls agreeing to 0.004, the intercept sitting at the Poisson floor, the 48-variant
span, and `MAX_LAG = 15`'s justification are all count-space quantities compared to count-space
quantities. The refit-noise figures and [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md)
are about the optimizer.

**Withdrawn.** The *"4.1× below the declared −2"* comparison, in
[14](step-3-14-the-drift-scale.md)'s verdict, §4 and §8 and in
[01](step-3-01-results.md) — it compares two different spaces. `DRIFT_LOG_SIGMA_MEASURED = −3.42` is
a count-space number sitting in a threshold-space constant.

**Re-read, not withdrawn.** Every reading in [15](step-3-15-the-drift-shape.md) was taken at
`μ = −3.4` and stands as a reading at that value
([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 5). They gain a third
reading when the declaration moves.

## 7. The rule this earns

[ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md), accepted today, is the durable
half. Four rules, each pointing at one thing that made this invisible: the space is named **in the
name**; the conversion is **code with a test**, not a comment, and derived from the object the fit
actually calls; a scalar conversion is **justified or abandoned** against its own spread; and
synthetic recovery runs through the **whole pipeline**, against a null as well as a signal.

The last is the one that would have caught it. Report 14's recovery tests used a toy that reproduces
the estimator's own algebra and bypasses every stage where the units change; the estimator passed
all of them and then recovered 0.31–0.44 of the truth the first time it saw a world the generator
had drifted.

## 8. Firewall and provenance

- **Inputs read:** the observation database `gn_database_v1.3`, the observer extension
  `gn_observer_extension_2026-10` (counts), `reference_groups_2026-10` (areas, via the detection
  table and the activity map), and the released fit `outputs/step3/runs/R1`. No isotope, aurora or
  proxy data; no SILSO; no published series. ADR-002's firewall holds and ADR-003's exclusion of SN
  from calibration is untouched. KMAS is read as **observer counts only**, so it supplies no areas
  (ADR-009's single-use rule).
- **No fit was run.** The elasticity differentiates a table; the inverse route solves a linear
  system; the forward route simulates. Nothing here calls an optimizer.

## 9. Reproducing this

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

# every number above, re-derived from the committed CSVs
python scripts/check_step3_claims.py
```
