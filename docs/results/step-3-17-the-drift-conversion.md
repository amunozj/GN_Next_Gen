# Step 3 — The drift scale, converted into the units the model declares it in

> **Report 17 of 17 in the Step 3 sequence.** [14](step-3-14-the-drift-scale.md) measured observer
> drift from 1,506 overlapping pairs and moved `DRIFT_LOG_SIGMA_MEAN` from −2.0 to −3.4. The
> measurement is in **log count**; the constant is in **log acuity threshold**. This report computes
> the factor between them and re-reads the measurement through it. Start from
> [the reading guide](step-3-00-reading-guide.md).

**Verdict: the declared −3.4 is wrong by about 1.4 log-units, and it is wrong in a specific and
checkable way — at −3.4 the model produces almost no drift at all. The record's pair variogram rises
2.82× over thirteen years; a walk at the declared scale, pushed through the real detection table at
the record's own thresholds, rises 1.22×, against 1.07× for a world with no drift whatever. Two
independent conversions bracket the value at `μ_σ ∈ [−2.50, −2.03]` — which stops 0.034 short of
the −2.0 report 14 replaced, though the inverse route's own interval reaches it.**

| | |
|---|---|
| the measurement, unchanged | `μ_count = −3.425`, σ = 0.0326 per √year, 1,506 edges |
| the factor, over 508 observers | `\|s\| = ∂log k/∂log T`: median **0.253**, IQR 0.217–0.328 |
| inverse route (per-observer division) | `μ_σ = −2.034` [−2.078, −1.947] |
| forward route (simulate and match) | `μ_σ = −2.50` [−2.60, −2.40] |
| **currently declared** | **−3.4** |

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

**One circularity, named rather than argued away:** `R1` was fitted at `μ = −2`, so the thresholds
the factor is evaluated at come from a fit that declared a drift scale. It is weak — where an
observer sits on the table is set by their counts, not by the declared drift — and §5 says how it
will be measured rather than asserted.

## 3. Two routes, and they do not quite agree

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

## 4. Where they disagree, and which way each is biased

The two routes differ by 0.47 in `μ` — a factor of 1.6 in σ. Neither is adopted as authoritative,
because each has a bias whose **direction is known**:

- **The forward route is biased toward too little drift.** Its noise floor is the Poisson one, and
  the record's intercept sits *below* Poisson (0.0167 against 0.0182 — a fact
  [14](step-3-14-the-drift-scale.md) §4 reported and read as reassuring). The simulator's floor is
  therefore ~9% too high at `V(1)` — 0.0205 simulated against 0.0163 observed — and the excess has to
  be paid for by supplying less drift.
- **The inverse route carries a Jensen bias it cannot see.** It divides a measured variance by a
  linearization of a concave map, and the sign of that bias is not fixed by anything simple.

So the result is a **bracket, `μ_σ ∈ [−2.50, −2.03]`**, and the honest statement is that the record
cannot currently resolve the scale finer than that. Both endpoints are 0.9 and 1.4 log-units above
the declared −3.4.

**On whether this restores −2.0: not quite, and the distinction is worth keeping.** The bracket of
point estimates ends at −2.034, which is 0.034 *below* −2.0 — so the old value sits just outside it.
The inverse route's own 95% interval, [−2.078, −1.947], does contain −2.0. The defensible reading is
that the record puts the scale within a few hundredths of the value report 14 discarded, **not** that
the old value has been vindicated: −2.0 came from a psychometrics simulation on essay raters and
still has no solar basis. What has changed is that the measurement no longer contradicts it.

## 5. What is still open

- **The shape.** The matched walk curves the wrong way: curvature share **+0.11** simulated against
  **−0.23** observed. A pure walk through the real detection table makes the variogram
  *super*-linear, so the record's saturation is **not** an artifact of the map — which is the
  opposite of what this report's author first assumed, and it means
  [14](step-3-14-the-drift-scale.md) §4's reading of the saturation as bounded or mean-reverting
  acuity **stands**. What muddies it is that the *whole* generator pipeline does produce the negative
  sign: S9's planted truth is an unbounded walk and reads `c` between −0.64 and +0.09. Something
  between the threshold and the reported count bends the curve, and the detection table is not it.
- **The circularity.** `R1` was fitted at `μ = −2`. Refitting at the corrected scale and recomputing
  `|s_o|` at the new thresholds is one arm and about four minutes; it is not done here.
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

## 7. Firewall and provenance

- **Inputs read:** the observation database `gn_database_v1.3`, the observer extension
  `gn_observer_extension_2026-10` (counts), `reference_groups_2026-10` (areas, via the detection
  table and the activity map), and the released fit `outputs/step3/runs/R1`. No isotope, aurora or
  proxy data; no SILSO; no published series. ADR-002's firewall holds and ADR-003's exclusion of SN
  from calibration is untouched. KMAS is read as **observer counts only**, so it supplies no areas
  (ADR-009's single-use rule).
- **No fit was run.** The elasticity differentiates a table; the inverse route solves a linear
  system; the forward route simulates. Nothing here calls an optimizer.

## 8. Reproducing this

```bash
# the conversion, both routes (~25 min on 16 pinned cores; no GPU)
taskset -c 0-15 env JAX_PLATFORMS=cpu python scripts/measure_drift_conversion.py \
    --n-boot 400 --n-replicates 200

# the figures
python scripts/make_step3_conversion_figures.py

# every number above, re-derived from the committed CSVs
python scripts/check_step3_claims.py
```
