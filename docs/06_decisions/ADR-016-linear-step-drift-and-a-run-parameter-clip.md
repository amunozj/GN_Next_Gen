# ADR-016: The drift step is declared in MSH, not in log MSH; and the acuity clip is a run parameter

- Status: **Proposed** (2026-12-13). The code is in, behind `drift_model: linear_step`; the default
  is still the walk. Acceptance waits on the measurement and the 2×2 that
  [the plan](../plans/step-3-25-linear-step-drift.md) commits to.
- Relates to: [ADR-015](ADR-015-per-observer-drift-scale.md) (same goal, different mechanism; this
  does **not** unblock it), [ADR-014](ADR-014-measurements-carry-their-space.md) (whose rules govern
  the new constant's measurement), [ADR-003](ADR-003-reference-equivalent-target.md) (the anchor
  stays pinned and driftless under the new model), [ADR-007](ADR-007-benchmark-first-limiting-cases.md)
  (no "better" claim without scores)

## Context

### The step is proportional, and that is too large

`log_rate_ratio` walks acuity in log threshold with one declared scale, so **every step is
proportional**. At `DRIFT_SIGMA = exp(−2.5) = 0.082/√yr` the 1-sd career-end move over forty years
is **68% of the base threshold for every observer alike**:

| observer at | log walk, 1 sd over 40 yr | linear step at 4.48 MSH/√yr |
|---:|---:|---:|
| 20 MSH | ±13.6 MSH (68%) | ±28.3 MSH (142%) |
| 35 MSH | ±23.8 MSH (68%) | ±28.3 MSH (81%) |
| 100 MSH | ±68.1 MSH (68%) | ±28.3 MSH (28%) |
| 200 MSH | ±136.1 MSH (68%) | ±28.3 MSH (14%) |

*(Derived 2026-12-13 from `outputs/step3/runs/R1/observers.parquet` and the committed detection
table.)*

**Read the right column for its shape, not its level.** The linear step does not drift *less*; it
drifts by the same number of MSH everywhere, so the proportional move falls as the observer coarsens
— 142% at 20 MSH down to 14% at 200. That is the decision: the ±136 MSH on a 200 MSH observer, which
is what prompted this, becomes ±28. A sharp observer moves proportionally more, and the floor
(`DRIFT_LINEAR_T_FLOOR_MSH`) is there to stop that running away below 20 MSH.

A proportional step is a claim about the world — that an observer's acuity changes by a *fraction*
per year — and it is a defensible one for a telescope swap or a change in seeing. It is much less
defensible at the coarse end, where it hands a 200 MSH observer a ±136 MSH wander that no record
supports.

### This is ADR-015's heterogeneity, obtained without ADR-015's cost

[ADR-015](ADR-015-per-observer-drift-scale.md) argues the single declared `σ_T` asserts a
homogeneity the detection table makes unlikely, and proposes a **hierarchical** per-observer `σ_o`.
It is blocked, and rightly: ~355 free scales against an identifiability ridge that is *exact* in the
scalar case is a worse problem than the one it fixes.

A step declared in MSH gives per-observer scales that cost nothing:

```
sigma_o = DRIFT_LINEAR_SIGMA_MSH / max(T_o, DRIFT_LINEAR_T_FLOOR_MSH)
```

`T_o` is **already in the parameter vector**. So `σ_o` is a deterministic function of a fitted
quantity, not a new parameter: one declared scalar as before, nothing added to fit, and the
`(σ, ζ) → (c·σ, ζ/c)` ridge stays closed because the scalar is still declared. ADR-015 considered
four alternatives and none of them was this one.

### It also shrinks the ADR-014 problem

The pair variogram measures drift in **log count**. Converting it needs the Jacobian to whatever
space the constant is declared in. For the walk that is `∂log k/∂log T`, which runs **0.03 to 1.2**
across the deployed table — the range that makes a pooled division inadmissible under ADR-014 rule 3
and that produced the unit error ADR-014 was written for.

For a step in MSH the Jacobian is `∂log k/∂T = s/T`. Because `k(T)` flattens at both ends, dividing
by `T` undoes most of the variation: the spread over R1's fitted observers is **2.2×** against
**4.4×** for `|s|` alone *(derived 2026-12-13)*. That does not make a pooled division automatically
admissible — rule 3 still asks for the spread to be reported, and
`scripts/measure_drift_conversion.py` now prints and records it in both modes — but it moves the
question from "certainly not" to "measure it and see".

### The ceiling is too high, and could not be varied

`THRESHOLD_HI_MSH = 500.0` was two module constants read inside `log_rate_ratio`. No run could set
it and no `meta.json` recorded it, so an arm that moved it was not expressible and two runs with
different clips were indistinguishable in the record.

It also binds on almost nothing: R1 has **one** observer above 200 MSH, R2 four, R3 five. At 500 it
mostly gave the optimizer room to wander into a region where the objective is flat.

Lowering it is **not** free, and the first measurement of how unfree understated it. Pooled across
all 73 benchmark worlds, 1.66% of station-days plant a threshold above 200 MSH against 0.144% above
500. Pooling hides the thing that matters. Per world, against the generator's own 1% tolerance:

| ceiling | worlds breaching, of 73 | worst scored world (S2 / S3 / S4) |
|---:|---:|---|
| 500 MSH | **2** — only S8, by design | 0.96% / 0.86% / 0.33% |
| 300 MSH | 11 | 1.47% / 2.21% / 1.49% |
| 250 MSH | 29 | 2.04% / 2.68% / 2.29% |
| 200 MSH | **59** | **3.05% / 3.31% / 3.73%** |

*(Derived 2026-12-13 from `outputs/benchmark/*/seed-*/sealed/observer_thresholds.parquet`.)*

`scenarios.representability` and its 1% bar exist because the last time this was ignored — the
4×-drift arm, at 5–7% outside support — `d_eff` *fell*. At 200 MSH that bar refuses to generate 59
of the 73 worlds, including every scored one.

## Decision

**1. The model offers a second drift space, `drift_model="linear_step"`,** in which the declared
scale is a step in MSH per √year and the per-observer innovation scale is `σ_lin / max(T_o, floor)`.
The state remains `log T`; the clip, the detection table, the prior on the level, `log_prior` and
`drift_block_indices` are the walk's, unchanged. The arm **is** the walk exactly when every observer
shares a threshold, which is the test that catches a branch that fell through.

`T_o` is the **career base** threshold, not the running one. Scaling by the running threshold makes
the innovation depend on the accumulated drift, which is a `scan` rather than the `cumsum` every
other arm uses — and the run-start pin, which subtracts `cumulative[run_start]`, is only valid
because the innovations do not depend on the trajectory. The approximation's error is the career's
own drift range: R1 reports median 0.065, p95 0.25 in log acuity.

**2. The floor is part of the decision, not an implementation detail.** Without it `σ_o` diverges as
`T → 0`, and it diverges exactly where `|∂log k/∂log T|` is smallest (0.045 at 5 MSH), so nothing in
the likelihood objects. 20 MSH is where `|∂log k/∂T|` peaks; R1's 5th-percentile observer sits at
28.6 MSH, so on the record it binds on nothing. It is the *prior*, reaching down to 6.8 MSH at p5,
that makes it necessary.

**3. The acuity clip is a run parameter**, carried on `ParameterLayout` beside
`reference_threshold_msh`, recorded in `meta.json`, and swept by a `clip_ceiling` sensitivity.
`parameter_bounds` builds the `log_threshold` box from the layout rather than from
`PARAMETER_BOUNDS`, so the bound and the clip cannot come apart — they must agree, because outside
the clip the objective is exactly flat and a wider bound manufactures a null curvature direction out
of the optimizer wandering rather than out of the data.

**4. The default ceiling is 200 MSH.** 500 stays reachable, so R1–R3 and the scored benchmark cells
reproduce exactly and the change is an arm rather than a redefinition.

**5. The benchmark's representability tolerance rises from 1% to 5%, and that is part of this
decision rather than a consequence of it.** At a 200 MSH ceiling the production worlds sit at up to
4.51% (S9's worst seed) where they sat at up to 0.99% before, so the old bar would refuse to
generate the benchmark this project reports. The PI took the ceiling knowing the cost, stated below.

**6. A run that moves the ceiling reports `representability` beside the fit.** The share of planted
station-days outside the clip is a number the reader sees, and an arm above **5%** — where the
4×-drift arm failed, and where the new bar now sits — is not run.

## Alternatives considered

- **Keep the walk and lower `DRIFT_LOG_SIGMA_MEAN`.** Shrinks every observer's drift together, which
  is not the complaint: the complaint is that one scale means ±136 MSH for a coarse observer and
  ±13.6 for a sharp one. Still available, and the existing `drift_prior` sweep is how.
- **A hard cap on the per-year step, or on total career drift.** A genuine bound rather than a
  shrinkage, and considered. Rejected for now by the PI: it introduces a second saturation that would
  need its own counter beside `count_clipped_slots`, and the thing actually wanted is a different
  *process*, not a clamp on a process that is wrong.
- **Scale by the running threshold (`lax.scan`).** Exact, and out of scope: it changes the gradient
  structure the block-coordinate optimizer and `drift_block_indices` assume, against an open
  convergence problem, for an error the career drift range bounds at a few percent.
- **Move the level, not just the step, to linear acuity space.** Rejected on the arithmetic: Fisher
  information transforms as `I_T = I_log T / T²`, so `sd(T) = T·sd(log T)` either way and no
  precision is gained. What would change is the prior — and on R1, 28% of observers sit within 5% of
  the prior mean and 57% within 25%, so changing the prior's space would change a large part of the
  answer by assertion rather than by measurement.
- **Redefine `THRESHOLD_HI_MSH` to 200 and move on.** Rejected: it silently re-defines every past run
  and every committed figure and report that quotes `[1, 500] MSH`, and it makes the benchmark's cost
  invisible instead of measured.
- **A 300 MSH ceiling instead**, which keeps 62 of 73 worlds inside the old 1% bar and still binds on
  nothing in the record (R1's coarsest observer is 205 MSH). Put to the PI with the table above and
  **declined**: the ceiling wanted is 200, and the benchmark's bar moves to accommodate it rather
  than the other way round.
- **Fit the record at 200 and keep generating the benchmark at 500.** Rejected: the guard asks
  whether the fitting model can hold the world's truth, so scoring a method at one clip on worlds
  vetted at another makes the benchmark answer a question about a model nobody fits.
- **Adopt ADR-015's hierarchical `σ_o` instead.** Not this ADR's call, and not unblocked by it. The
  obstacle there is identifiability of ~355 fitted scales; nothing here bears on it.

## G-F1 separates an unresolved scan from a wrong one

**Decided 2026-12-13, after seeing the linear ladder's result.** That ordering is the objection to
it, so it is stated first and the mitigations are stated with it.

G-F1 asked one question of every rung whose planted truth sat above its world's resolvable floor:
is `mu_hat` inside the ±0.20 bar? A scan that returns a reading *at or below its own floor* has not
measured the drift wrongly — it has reported that it cannot see any. Scoring that as an error of
1.8 reads as estimator bias when it is the estimator correctly declining to answer.

The gate now sorts a rung into three outcomes — **pass**, **fail**, **unresolved** — and reports
the pass rate over the resolved rungs with the unresolved count beside it. A second bar,
`RESOLVED_MIN_SHARE = 0.5`, requires more than half the rungs resolved, because otherwise the
separation is a loophole: a ladder that resolved one rung and got it right would read as 1 of 1.

Four things keep this from being a gate fitted to its result.

1. **The quantity is not new, and neither is the reading of it.** Report 18 already published the
   per-arm count of "rungs reading at or below their own floor", and already described those rungs
   as "no measurement at all". The gate simply scores on a column that was already there. Re-scored,
   the counts come back 7 / 0 / 2 — exactly what that report published.
2. **It is applied to every ladder on disk, not only the new one.** `--rescore` re-scores a stored
   ladder from its own committed columns. On report 18's log ladder it reclassifies three published
   rungs as unresolved and makes the superseded Poisson arm look *worse* — 1 of 8 resolved, against
   the 0 of 8 passing it had.
3. **It changes no verdict, including the one that prompted it.** All three log arms still fail and
   so does the linear ladder, at 3 of 6.
4. **The test is `mu_lo > mu_floor`, the scan's interval against the floor.** Both are interval
   endpoints, so this compares like with like. It was `mu_hat > mu_floor` for one commit, chosen as
   the stricter of the two because the interval test flips a failing null to a pass — a reason
   about optics, not correctness, and it cost accuracy: the point test left one log rung resolved
   carrying an error of 1.533, which was then the whole of a claim that the linear parameterization
   measures four times tighter. **That claim is withdrawn.** Corrected, the log ladder's worst
   resolved error is 0.336 against the linear ladder's 0.387.

### What this gate can and cannot settle

G-F1 asks whether the pair variogram can *measure* a drift scale. It fails in **both** spaces and
has since report 18, which is a verdict on the instrument, not on the parameterization. It is not
the gate on whether linear-step drift is the better model of observer acuity; the 2×2 refit on the
record is, and that refit does not need this constant pinned — `drift_linear_sigma` is already a
sensitivity axis in the config.

Published numbers do not move: `passes_gf1` keeps its meaning and `check_step3_claims.py` keeps
checking report 18 against it.

## The 2×2 does not settle the drift exponent either

**The record does not say which way drift scales with an observer's own threshold.** The six arms
read anywhere from −0.43 to +0.72, and on planted worlds whose true slope is **zero** the same
estimator returns −0.05 to +0.40. The reading is not separable from the estimator's own bias, so
neither the walk's assumption of 0 nor the linear step's −1 is contradicted by the data.

This retracts a claim made in commit `0e51e31` ("the linear step assumes the wrong sign", "19 to 22
standard errors from their own prior"). That reading was wrong twice over, and both errors are
ADR-014's subject.

**Wrong space.** It regressed `drift_log_range` from `observers.parquet`, which is the range of
`log_r` — the log *rate ratio*, count space — against a prior that is declared in log *threshold*.
The two differ by the detection table's elasticity, and that elasticity **rises** with threshold
(`+0.663 ± 0.009`, Spearman `+0.993`, n=90 on the deployed table), so a count-space slope carries
`≈ +0.66` whether or not any observer drifts. In threshold space, read from `slots.parquet`:

| arm | count space (what was reported) | threshold space (the prior's space) | its prior |
|---|---:|---:|---:|
| A-walk-500 | +1.264 ± 0.217 | **+0.715 ± 0.241** | 0 |
| A-walk-200 | +0.907 ± 0.095 | **+0.314 ± 0.150** | 0 |
| A-linear-500 | +0.781 ± 0.086 | **−0.407 ± 0.126** | −1 |
| A-linear-200 | +0.736 ± 0.096 | **−0.433 ± 0.130** | −1 |

The sign flips for the linear arms. The commit's "+0.81 to +1.47 in every one of the six arms" is a
count-space number compared against a threshold-space prior.

**No null.** The sign was asserted without asking what the estimator returns when the answer is
known to be zero. S7 plants `drift_sigma = 0` for every observer and no breaks; S9 plants drift
drawn independently of threshold. Both have a true slope of 0:

| planted world | true slope | fitted |
|---|---:|---:|
| S7 / seed 20268122 | 0 | −0.053 ± 0.063 |
| S7 / seed 20268123 | 0 | **+0.401 ± 0.142** |
| S9 / seed 20268122 | 0 | +0.233 ± 0.161 |
| S9 / seed 20268123 | 0 | +0.279 ± 0.051 |

On a world with **no drift planted at all**, one seed returns +0.401 — larger than the record's own
+0.314 under the same ceiling. The seed-to-seed spread on S7 alone is 0.454, wider than any arm's
error bar. `scripts/diagnose_threshold_drift_slope.py` writes
`docs/results/data/step3_threshold_drift_slope.csv`.

**What this does and does not reach.** It does not reopen the ADR-016 decision: the choice of step
law was never resting on this slope, and the arms' GN series sit within 1–3% of the released
configuration either way. It does bear on **every** arm's drift estimates, released R1–R3 included —
a per-observer drift span is not a free measurement, and reading structure in how it varies across
observers needs a null first. The one thing the 2×2 does settle cleanly is the ceiling: 500 → 200
MSH moves GN by 0.2% under the walk and puts 47 of 5985 slots on the clip.

The convergence caveat stands and is not the explanation: every arm sits at `mode_grad_max`
7.9e3–1.6e5, so objectives are not comparable between arms and no arm is declared a better fit.

## The objection's bar is 0.519, and a span is not an endpoint move

The motivating objection was that a 1-sd career-end move is **+68% of base**. That is a *ratio*:
`exp(exp(-2.5)·√40) = 1.68`. In log threshold the bar is therefore **0.519**, and reading `0.68` as
log units asserts +97% — a different and larger claim. Separately, a career **span** (max − min) is
not a career-end **move**: over the same 40-year walk the span averages **1.78×** the absolute
endpoint displacement.

Report step-3-25 compared a population p95 of spans against 0.68 and concluded the tail still
failed. It does not: the walk's fitted span p95 of 1.10 is below the 1.21 its own prior produces.
The well-posed comparison is each observer against their own prior, simulated over their own slot
years at their own `σ_o` — free of both units and career length. Read that way the record says the
declared scale is **too loose**, not too tight: the median observer sits at the 7th percentile of
its own prior under the walk and the 0.2nd under the linear step. What the linear step fixes is the
over-dispersed minority, **10.7% → 1.8%** against the 5% a correct prior gives.

This is the third unit error on this branch, after the noise model in the forward measurement and
count space in the drift slope. All three were caught by asking what space a number is written in
before comparing it to anything — which is ADR-014's whole content, and is evidently not yet a
reflex.

## Two arms reported a sentinel where a share should be

**`correction_prior_information_share` read 2.6e+303 and 3.2e+303 on two arms.**
That is not a measurement and not an overflow: it is a clamp firing. The correction computed
`trace(H_prior) / max(trace(H), 1e-300)`, and the clamp only ever binds when `trace(H)` is
non-positive, so it turned a sign failure into a number that looks like data. A share and a sentinel
are both floats, so nothing downstream could tell them apart.

**What it was hiding is real.** The trace of the penalized curvature is the sum of its eigenvalues,
so a non-positive one says the negative directions outweigh every positive one — the point is not a
mode in aggregate, whatever `grad_max` reads. Measured directly at each arm's saved `theta`
(`scripts/diagnose_curvature_trace.py`, Hutchinson probes, `docs/results/data/step3_curvature_trace.csv`):

| arm | trace(H) | from zero | released share |
|---|---:|---:|---:|
| A-walk-500 | **+5.63e+07** | +8.5σ | 6.85e-05 |
| A-linear-200 | **+2.66e+07** | +2.6σ | 8.31e-05 |
| A-linear-200-σ2.24 | **−6.38e+07** | −6.3σ | 3.17e+303 |
| A-linear-500 | **−1.71e+08** | −5.3σ | 2.60e+303 |

The prior's own trace is stable across all four (8263 to 8869), so the arms differ in the
denominator, not the numerator.

**This is not something the linear step introduced.** Three of the twenty runs on disk carry a
sentinel, and the third is `S-smoothness-lambda_penalty=80.0` — a **walk** run from before this
branch. On that axis the approach is monotone: λ=5 reads 1.17e-04, λ=20 (R1) reads 2.31e-04, λ=80 is
negative. Nor does the sign follow the parameterization here: `A-linear-200` is positive and
`A-linear-500` is negative at the same σ, while `A-linear-200-σ2.24` is negative at the same
ceiling. **No released run is affected** — R1, R2 and R3 read 2.31e-04, 1.50e-06 and 1.70e-05.

**The cause is not identified.** One mechanism was tested and rejected: the base-scaled step makes
`∂log_T/∂log_threshold = 1 − drift`, which inverts where drift exceeds 1, but the two negative arms
have **zero** such slots (max drift 0.93 and 0.56). What remains consistent with every reading is
that the trace tracks the documented unconverged state rather than the drift law — which is what the
λ=80 walk arm says too.

**Fixed, and the fix moves no published number.** `godambe_correction` now records `trace_curvature`
and `trace_prior_curvature` as numbers and returns `NaN` for the share when the denominator is
non-positive. The one committed negative share (the toy's −0.001005) came from a negative *prior*
trace over a positive denominator, so the clamp never bound there and it is unchanged.

**One related defect is left standing, deliberately.** The ridge is scaled by `np.trace(curvature)`,
so on a negative trace it subtracts from the diagonal instead of adding — wrong in sign, 1e-8 in
magnitude. Correcting it would move every published covariance by an invisible amount, so it is
commented in place with `abs()` named as the fix rather than applied.

## Consequences

- **ADR-015 stays Proposed and stays blocked.** This ADR must not be cited as having satisfied it. It
  delivers per-observer scales; it does not show that a *fitted* per-observer scale is identified,
  which is what ADR-015 asks for.
- **A new constant under ADR-014's rules, measured but not yet validated.**
  `DRIFT_LINEAR_SIGMA_MSH` is **4.48 MSH/√yr**, the 1,506-pair variogram's forward route on R1
  converted through `slope_msh`: `μ̂` 1.500 [1.400, 1.600]. It is the same route, record and noise
  model that set `DRIFT_LOG_SIGMA_MEAN` to −2.5 (report 18 §6), and run under that noise model the
  log route reproduces **−2.500 [−2.60, −2.40]** exactly — which is the check that the conversion in
  MSH reads the same thing in different units. Rule 3's divisor spread is **1.86** (p95/p5, in
  1/MSH) against **3.05** dimensionless, the measured form of this parameterization's claim.
  **Rule 4 was run on 2026-12-13 and did not pass.** On the linear-step ladder (L1–L4, null S7),
  **3 of the 6 resolved rungs** sit inside the 0.20 bar, 2 of 8 resolved nothing, and G-F3's null
  fails on one of its two seeds. **No released run may carry the number.** The declared value's
  own rung recovers on both seeds (+0.000, −0.200). **The linear ladder does not measure better
  than the log one**: 6 of 8 resolved against 5 of 8, worst resolved error 0.387 against 0.336.
  The two are indistinguishable on this evidence. The inverse route reads 2.0028 (7.41
  MSH/√yr); the routes differ by 0.503 in log units against the log space's own 0.466, so the gap
  belongs to the method, not to the space.
- **The level and drift blocks are now coupled in the likelihood.** `log_threshold` has a gradient
  path through the innovation scale. The prior is untouched — `ζ` is still standard normal — but the
  optimizer's block structure treats the two as separable, and the 2×2 refit prices that.
- **Everything that quotes `[1, 500] MSH` is now wrong** and is resynced: reports
  [01](../results/step-3-01-how-netcal-works.md), 06, 08, 18, [2-02](../results/step-2-02-observer-construction.md),
  the roadmap, and figures f98 and f104c, whose constants now read the model's rather than restating
  them.
- **The benchmark now measures something slightly different, and says so.** About **3%** of planted
  station-days in the scored worlds S2, S3 and S4 have no parameter vector that reaches them, against
  about 1% before. A score on those worlds is to that extent a score against the clip rather than
  against the method, and every report that quotes one carries the share. S8 keeps its explicit full
  exemption, and the raised bar still catches it: 12.4% at 200 MSH.
- **Nothing is claimed about which model is better** until the 2×2 is scored (ADR-007). The gate is
  the record's own variogram rise — 2.82× over thirteen years, against a drift-free world's 1.07×
  and the current −2.5 walk's 1.22×.
