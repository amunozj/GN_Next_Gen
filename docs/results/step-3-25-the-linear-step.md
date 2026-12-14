# Step 3-25 — The linear step, and a configurable acuity ceiling

**The acuity ceiling should come down; the step law should not change yet.** Lowering the clip from
500 to 200 MSH moves the GN series by **0.2%** and puts 47 of 5985 slots on the clip, so it is
nearly free and it removes room the optimizer was only wandering in. Linear-step drift does what
ADR-016 claimed — it cuts the median career move in acuity by **3.3×**, from 0.103 to 0.029 in log
threshold, and the share of observers drifting past their own prior's p95 from 10.7% to 1.8% — but
its recovery gate **fails**, and the comparison that looked like it favoured one step law over the
other turned out to be an artifact. `DRIFT_LINEAR_SIGMA_MSH = 4.48` stays barred
from a released run.

Six arms, 55 minutes, none failed. Everything below is read off
`outputs/step3/runs/A-*` and the CSVs named beside each claim.

---

## What was built

`drift_model="linear_step"` writes a step that is constant in MSH as a state-dependent innovation
scale in log coordinates, `σ_o = σ_lin / max(T_o, 20 MSH)`. The state, the clip, the detection table
and the prior are untouched; only the step changes. It gives per-observer drift scales with **zero
new parameters**, which is the heterogeneity [ADR-015](../06_decisions/ADR-015-per-observer-drift-scale.md)
asks for without the ~355 free scales that block it. ADR-015 stays Proposed and stays blocked — a
*derived* `σ_o` does not clear the obstacle to a *fitted* one.

The acuity clip became a run parameter the same day. Before that it was two module constants, so no
run could vary it and none recorded it.

## The ceiling is nearly free, and the cost lands on the benchmark

| arm | slots on ceiling | share on clip | GN median rel. delta |
|---|---:|---:|---:|
| A-walk-500 | 1 | 0.37% | — (baseline) |
| A-walk-200 | 47 | 1.14% | **+0.20%** |
| A-linear-500 | 0 | 0.00% | −0.91% |
| A-linear-200 | 19 | 0.32% | −1.04% |

`docs/results/data/step3_adr016_arms.csv`, `step3_adr016_gn_delta.csv`

On the record the ceiling binds on almost nothing. The cost is on the **benchmark**: at 200 MSH, 59
of 73 worlds breach the generator's 1% representability bar and the scored worlds sit near 3%. The
bar moved 1% → 5% by PI decision, and every score on those worlds now carries that share. That is a
real cost, taken deliberately, not a free lunch.

## The objection is answered, and the prior turns out to be too loose

![Left: fitted career span against each observer's own prior-implied span on log axes, with nearly every point below the 1:1 line. Right: cumulative distribution of where each fitted span sits in its own prior, both curves far above the uniform diagonal, with 10.7% of walk observers and 1.8% of linear observers in the shaded top-5% band.](figures/step-3/f116_span_against_prior_light.png)

**Figure f116** — the fitted career move against what each observer's **own** prior allows,
simulated over their own slot years at their own `σ_o`. Almost every observer is fitted *below* the
prior: the median sits at the **7th percentile** of its own prior under the walk and the **0.2nd**
under the linear step, and 47% (walk) / 77% (linear) fall below their own p5. The declared drift
scale is much larger than the record supports, in both parameterizations.

The over-dispersed minority is where the objection actually bites, and the linear step fixes it:
**10.7% of walk observers exceed their own p95, against 1.8% under the linear step** — 5% is what a
correct prior gives. It overshoots, into a prior looser still.

**An earlier version of this report said the p95 tail "still fails". That was wrong, twice over.**
The objection was "+68% of base", a **ratio**: `exp(0.0821·√40) = 1.68`, so in log threshold the bar
is **0.519**, not 0.68 — reading 0.68 as log units asserts +97%, a different claim. And a career
*span* (max − min) is not a career-end *move*: over the same 40-year walk the span averages **1.78×**
the absolute endpoint displacement, so a span compared against an endpoint bar fails by
construction. The walk's fitted span p95 of 1.10 is in fact *below* the 1.21 its own prior produces.
Comparing each observer to their own prior, as above, is free of both confusions.

One further trap, because this report fell into it once: `observers.parquet`'s `drift_log_range` is
the span of `log_r`, the log **rate** ratio — count space. Converting it to threshold space means
subtracting the detection table's elasticity, itself a rising function of threshold
(+0.663 ± 0.009). Every span here is read from `slots.parquet`'s `threshold_msh` instead.

`docs/results/data/step3_adr016_prior_quantile.csv`

## The scale was measured, and it carries its space

`DRIFT_LINEAR_SIGMA_MSH = 4.48 MSH/√yr [4.06, 4.95]`, from the 1,506-pair variogram's forward route
on R1 under report 18's own noise model (`--noise measured --white intercept`). The same route
reproduces both published log-space readings exactly at those flags — inverse −2.0340, forward
−2.500 [−2.60, −2.40] — which is the regression check that the refactor moved no published number.

[ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md) rule 3 asks for the divisor's
spread before a pooled conversion: **1.86** (p95/p5, in 1/MSH) against **3.05** dimensionless. The
linear parameterization divides by a tighter quantity, which is the measured form of its claim.

`docs/results/data/step3_drift_conversion_linear.csv`

## G-25-5 fails: the instrument cannot measure this scale

![Planted against recovered scale for eight ladder rungs with intervals; three green inside a shaded band, three orange outside it, two pink sitting far below with intervals reaching down past the floor.](figures/step-3/f117_g25_5_ladder_light.png)

**Figure f117** — four planted linear-step worlds at two seeds. Of the 6 rungs the scan resolved,
**3 land inside the pre-committed ±0.20 bar**; 2 of 8 resolved nothing at all, and G-F3's null fails
on one of two seeds. The gate does not pass.

**The log ladder fails the same way**, which makes this a verdict on the pair variogram as an
instrument, not on the parameterization. Report 18 has carried that failure since it was written.
A claim that the linear parameterization "measures 4× tighter" was made and **withdrawn**: it rested
on a point test that classed one log rung as resolved while it carried an error of 1.533. Scored on
whether the interval clears the floor, the two ladders are indistinguishable — log 5/8 resolved with
worst error 0.336, linear 6/8 with worst 0.387.

## What the 2×2 cannot settle

![Eight points with error bars: four planted-null worlds left of a divider scattering from -0.05 to +0.40 inside a shaded band, four record arms right of it reading +0.71, +0.31, -0.41, -0.43.](figures/step-3/f118_slope_against_null_light.png)

**Figure f118** — regressing each observer's career span on their own threshold was going to say
which step law the record prefers: the walk imposes a slope of 0, the linear step −1 above its
floor. It cannot. On planted worlds whose true slope is **zero** — S7 plants no drift at all, S9
plants drift drawn independently of threshold — the same estimator returns **−0.05 to +0.40**. The
record's arms read −0.43 to +0.72. The reading is not separable from the estimator's own bias.

This bears on **every** arm's drift estimates, released R1–R3 included. A per-observer drift span is
not a free measurement, and structure read across observers needs a null first.

`docs/results/data/step3_threshold_drift_slope.csv`

## A defect the arms exposed, which is not theirs

![Four horizontal bars of the curvature trace with error bars: two green and positive, two orange and negative, the negative pair annotated "share read 1e+303".](figures/step-3/f119_curvature_trace_light.png)

**Figure f119** — two arms wrote `correction_prior_information_share = 2.6e+303`. That is a clamp
firing, not a measurement: the correction computed `trace(H_prior) / max(trace(H), 1e-300)`, and the
clamp only ever binds when `trace(H)` is non-positive. What it hid is real — a non-positive trace
means the negative directions outweigh every positive one, so the point is not a mode in aggregate
whatever `grad_max` reads.

**It is not an ADR-016 problem.** Three of the twenty runs on disk carry a sentinel and the third is
`S-smoothness-lambda_penalty=80.0`, a **walk** run predating this work; on that axis the approach is
monotone (λ=5 → 1.17e-04, λ=20 → 2.31e-04, λ=80 → negative). The sign follows neither the drift law
nor the ceiling: `A-linear-200` is positive at the same σ where `A-linear-500` is negative. **No
released run is affected.** The cause is not identified. `godambe_correction` now records both
traces and returns `NaN` where the share is undefined.

`docs/results/data/step3_curvature_trace.csv`

## Where the gates stand

| gate | verdict |
|---|---|
| G-25-1 the new model is the old one at a known point | **pass** — slot `log_T` agrees to 1e-10 |
| G-25-2 the ceiling is a parameter, not a redefinition | **pass** — R1 reproduces at `threshold_hi_msh: 500` |
| G-25-3 the 200 MSH clip's cost | **measured, and larger than the pooled figure** — 59 of 73 worlds breach 1%; bar raised to 5% by PI decision |
| G-25-4 the conversion carries its space | **pass** — divisor spread 1.86 against 3.05 |
| G-25-5 recovery against a null | **FAILS** — 3 of 6 resolved rungs inside the bar; the log ladder fails the same way |
| G-25-6 the objection is answered | **pass** — median career move falls 3.3×, and the share exceeding its own prior p95 falls 10.7% → 1.8% |
| G-25-7 what it costs | **reported, with one leg missing** — see below |

## What is not here

- **No arm is declared a better fit.** Every arm sits at `mode_grad_max` 7.9e3–1.6e5, which
  `network.py` already documents as the state of every Step 3 arm, so the objectives are **not
  comparable between arms**. Under [ADR-007](../06_decisions/ADR-007-benchmark-before-claims.md) no
  "better" claim is available from this grid.
- **`d_eff` is not reported.** It is not in any arm's `meta.json`, so the G-25-7 leg that asks what
  the parameterization costs in effective sample size is a gap, not a number.
- **The variogram rise is not per-arm.** The record rises **2.759×** over fifteen lags and the
  declared walk at μ=−2.5 reproduces **2.488×** against **1.08×** for effectively no drift
  (`step3_drift_forward_curves.csv`), but that comparison was never re-run per 2×2 arm.
- **The negative curvature trace is diagnosed, not explained.** One mechanism was tested and
  rejected: the base-scaled step makes `∂log_T/∂log_threshold = 1 − drift`, which inverts where
  drift exceeds 1, but the two negative arms have zero such slots.

## Reproducing this

```
python scripts/run_network_calibration.py --config configs/step3_network.yaml --only 'A-*' --jobs 6
python scripts/compare_adr016_arms.py
python scripts/diagnose_threshold_drift_slope.py
python scripts/diagnose_curvature_trace.py --arms A-walk-500 A-linear-500 A-linear-200-sigma2.24 A-linear-200
python scripts/make_step3_linear_step_figures.py
```

Cap cores with `taskset` — this is a shared machine and the OMP/XLA environment variables do not
bind. The six arms take ~55 minutes at `--jobs 6`; the curvature traces ~45 minutes.
