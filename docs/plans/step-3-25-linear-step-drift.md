# Step 3 — plan: walk acuity in linear steps, and make the acuity ceiling a run parameter

- Raised: 2026-12-13, out of band against Step 3 (**Fail**, verified 2026-11-26)
- Status: **Approved** — PI, 2026-12-13. The decisions taken at approval are in the section below.
- Deliverables: a `linear_step` drift model and a configurable acuity clip in `src/`, their tests,
  a re-run of the drift conversion in the new units, a 2×2 refit on the record, **ADR-016**, and
  `docs/results/step-3-25-the-linear-step.md`
- Raised by: the PI, from [report 18](../results/step-3-18-the-drift-conversion.md)'s elasticity range
- Governed by: **ADR-014** (a measurement carries its space — rules 1–4 all bind here),
  **ADR-015** (Proposed; this plan is a different mechanism for its goal and does not unblock it),
  **ADR-003** (the anchor stays pinned and driftless), **ADR-007** (no "better" claim without scores)

## Decided at approval (PI, 2026-12-13)

| | |
|---|---|
| step scaling | **base-scaled only** — `σ_o = σ_lin / exp(log_threshold[station])`, which keeps `drift = cumsum(σ·ζ)`. The exact running-threshold form is out of scope. |
| `σ_lin` | **re-run the variogram conversion** through `∂log k/∂T`, as report 18 does for the log walk. Not a matched guess. |
| ceiling | **config-driven, default 200 MSH**, with 500 still reachable so R1–R3 and the scored benchmark cells reproduce. |
| drift limit | **a smaller declared scale only.** No per-year cap and no career-total cap. |

---

## Context

The model walks observer acuity in **log** threshold
([network.py:911](../../src/gn_next_gen/models/network.py#L911)):

```python
log_T = clip(log_threshold[station] + drift, log(1), log(500))
drift = cumsum(sigma * zeta * sqrt(gap))  # sigma = exp(-2.5) = 0.082 / sqrt-yr
```

Every step is therefore **proportional**, and the PI's objection is that the resulting degradation is
too large. The 1-sd career-end move is 68% of the base threshold for *every* observer, whatever that
threshold is:

| observer at | log walk, 1 sd over 40 yr | linear-step walk, 1 sd over 40 yr |
|---:|---:|---:|
| 20 MSH | ±13.6 MSH (68%) | ±20.2 MSH (101%) |
| 35 MSH | ±23.8 MSH (68%) | ±20.2 MSH (58%) |
| 100 MSH | ±68.1 MSH (68%) | ±20.2 MSH (20%) |
| 200 MSH | ±136.1 MSH (68%) | ±20.2 MSH (10%) |

*(Derived this session from `outputs/step3/runs/R1/observers.parquet` and the committed detection
table; `σ_lin` matched at R1's median observer, 38.9 MSH, for the comparison only.)*

**A linear step is expressible in log coordinates.** `ΔT = σ_lin·ζ·√gap` is, in log coordinates,
`Δ log T = (σ_lin/T)·ζ·√gap` — a state-dependent innovation scale. The state stays in log space, so
the clip, the detection table (log-uniform, 0.5–600 MSH, `emissions.py:563`) and the log-normal
prior on the level are all untouched. Only the *step* changes.

### Three things this buys, and one it does not

1. **It is the heterogeneity [ADR-015](../06_decisions/ADR-015-per-observer-drift-scale.md) asks
   for, with no new parameters.** That ADR argues the single declared `σ_T` asserts a homogeneity
   the detection table makes unlikely, and it is blocked because a hierarchical `σ_o` would add
   ~355 free scales against an identifiability ridge that is *exact* in the scalar case.
   `σ_o = σ_lin/T_o` gives per-observer scales that are a **deterministic function of a parameter
   already in the vector**: one declared scalar, zero new parameters, and the
   `(σ, ζ) → (c·σ, ζ/c)` ridge stays closed because `σ_lin` is still declared rather than fitted.
   This is a mechanism ADR-015 did not consider.

2. **It shrinks the ADR-014 conversion problem.** The Jacobian between the pair variogram's log
   count and the declared scale becomes `∂log k/∂T = |s|/T`. Its spread across R1's fitted
   observers is **2.2×**, against **4.4×** for `|s|` alone, so a pooled division has a chance of
   surviving [ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md) rule 3 where it
   currently cannot. The rule still requires the spread be *measured*, which Task 3 does.

3. **It makes the declared constant physical.** `σ_lin` is in MSH per √year — a quantity about which
   one can hold an opinion — rather than a log-space rate.

**It does not unblock ADR-015.** A hierarchical, fitted `σ_o` remains Proposed and remains blocked
by identifiability. This plan must not be read as having cleared that obstacle.

### The ceiling, separately

`THRESHOLD_HI_MSH = 500.0` is too high. On the record it binds on almost nothing — R1 has **one**
observer above 200 MSH, R2 four, R3 five — so it mostly gives the optimizer room to wander.

It is not free to lower, and the first measurement of how unfree understated it. Pooled across the
73 benchmark worlds, 1.66% of station-days plant a threshold above 200 MSH against 0.144% above 500.
**Pooling hid the thing that matters.** Per world, against the generator's own 1% tolerance:

| ceiling | worlds breaching, of 73 | worst scored world (S2 / S3 / S4) |
|---:|---:|---|
| 500 MSH | **2** — only S8, by design | 0.96% / 0.86% / 0.33% |
| 300 MSH | 11 | 1.47% / 2.21% / 1.49% |
| 200 MSH | **59** | **3.05% / 3.31% / 3.73%** |

*(Derived 2026-12-13.)* `scenarios.representability` exists because the last time this was ignored —
the 4×-drift arm, with 5–7% of observer-days outside support — `d_eff` *fell*, and its 1% bar refuses
to generate 59 of the 73 worlds at a 200 MSH ceiling.

**Put to the PI mid-implementation, with the table above, and decided: 200 MSH, with the benchmark's
tolerance raised from 1% to 5%.** A 300 MSH ceiling was offered and declined. The cost is stated
rather than absorbed: ~3% of planted station-days in the scored worlds are now out of reach against
~1% before, so a score on those worlds is to that extent a score against the clip. ADR-016 records
it; S8 keeps its explicit exemption and the raised bar still catches its 12.4%.

Hence the ceiling becomes a run parameter rather than a redefinition: the default moves to 200 and
500 stays reachable, so every published run reproduces and the two effects can be separated.

## Scope

**In scope.** A `linear_step` drift model; the acuity clip as a layout/config parameter with a new
default of 200 MSH; `∂log k/∂T` as tested code; the conversion re-run in the new units; config and
CLI plumbing with both values recorded in `meta.json`; a 2×2 refit on the record; ADR-016; the
report and the figure/report resync for `[1, 500] MSH`.

**Out of scope.**

- A **hierarchical, fitted** `σ_o`. That is ADR-015, and it stays Proposed and blocked.
- The **exact** running-threshold scaling (`lax.scan`). The base-scaled approximation's error is
  bounded by the career's own drift range, which R1 reports as median 0.065, p95 0.25; the exact
  form would change the gradient structure that the block-coordinate optimizer and
  `drift_block_indices` assume, against an open convergence problem.
- Moving the **level** to linear acuity space. It buys no precision — `I_T = I_logT / T²`, so
  `sd(T) = T·sd(log T)` either way — and would mostly amount to restating the prior.
- Raising the **1 MSH floor** of the clip. Worth a later look (R1's p5 is 28.6 MSH, the prior's
  6.8) but a separate question, and nothing measured here bears on it.
- **Re-scoring the released benchmark cells.** They reproduce at 500 MSH by config. A re-score is a
  separate decision under ADR-007 and ADR-013 rule 3 (one code state, one device, both arms
  co-fitted).

## Design

### Task 1 — the acuity clip becomes a run parameter

The clip is read from module constants *inside* the likelihood, so today it cannot vary per run.

- `ParameterLayout` gains `threshold_lo_msh` and `threshold_hi_msh`, defaulting to the module
  constants. It already carries `reference_threshold_msh`, so the box the parameters live in belongs
  beside it. `layout_for(...)` gains the two kwargs.
- `log_rate_ratio` reads them instead of the constants (network.py:911-915).
- `parameter_bounds(layout)` builds the `log_threshold` pair from the layout (network.py:2406-2412);
  the other four entries keep reading `PARAMETER_BOUNDS`. **The bound must keep agreeing with the
  clip** — outside the clip the objective is exactly flat, and that agreement is what stops a null
  curvature direction being manufactured by the optimizer wandering out of the grid.
- `count_clipped_slots(log_threshold, layout=None)` — layout optional, so `scripts/localize_gain.py`
  and the existing tests keep working; passed at network.py:2784 and 2813.
- `scenarios.representability` gains optional bounds, so a world is assessed against the clip a run
  will actually use instead of importing the constants.
- **The default moves**: `THRESHOLD_HI_MSH = 200.0`, with the docstring naming the 1.66% cost.
- Left alone: the detection grid (`emissions.py:563`, 0.5–600 MSH) and the baseline's padded
  `THRESHOLD_GRID` (`baselines/netcal.py:58-66`), both defined wider than or relative to the clip.

### Task 2 — `drift_model="linear_step"`

- `"linear_step"` joins `DRIFT_MODELS`; `__post_init__` already refuses anything else, which is what
  catches a typo that would otherwise fit the walk and be reported under the wrong arm's name.
- Two new constants beside `DRIFT_SIGMA`, each naming its space in its name (ADR-014 rule 1):
  - `DRIFT_LINEAR_SIGMA_MSH` — the declared step scale, **MSH per √year**. Seeded at 3.20, the
    value matching the log walk at R1's median observer; Task 3 measured it at **4.48**
    [4.06, 4.95] and the constant now carries that, still barred from a released run until the
    rule 4 recovery passes.
  - `DRIFT_LINEAR_T_FLOOR_MSH = 20.0` — the floor in `σ_o = σ_lin / max(T_o, floor)`. Without it a
    sharp observer's scale diverges: at 5 MSH, `σ_o` is 0.64/√yr, a factor of 55 over 40 years.
    R1's thresholds bottom out at 28.6 MSH so the corner is empty in practice, but the prior reaches
    6.8 MSH at p5. 20 MSH is also where `|∂log k/∂T|` peaks.
- `log_rate_ratio` gains a branch beside `marginal`:
  `per_station = σ_lin / maximum(exp(log_threshold), floor)[slot_station_row]`. Everything
  downstream is unchanged — `√gap` scaling, `BREAK_SCALE` at documented breaks, the run-start pin,
  and the anchor's forced-zero innovation (network.py:815), which is how ADR-003 survives.
- `_unpack`: the `log_drift_sigma` slice stays pinned and unread, as under `"walk"`. The new scale is
  **derived, not a parameter**, and must not be routed through that slice.
- `make_static` carries `drift_linear_sigma_msh` and the floor beside `drift_ell` and `drift_sigma`.

**The structural change, to be checked and not assumed.** `log_threshold` now has a gradient path
through the innovation scale, coupling the level block to the drift block. The **prior** is
unaffected: `ζ` stays standard normal, so `log_prior` and `drift_block_indices` keep the identity
curvature every downstream Godambe assumption rests on. The coupling is in the likelihood, and the
2×2 refit prices it.

### Task 3 — measure `σ_lin`, through the whole pipeline

ADR-014 rules 2 and 4 govern: the Jacobian is code with a test, and recovery runs through the
pipeline against a null.

- `models/detection_elasticity.py` gains `slope_msh` — `∂log k/∂T` **per MSH**, which is
  `elasticity(...)/T`, differentiated through the same `bilinear` call the likelihood makes — and
  `observer_slope_msh`, day-weighted exactly as `observer_elasticity` is.
- `graph/drift_conversion.py`:
  - `convert(..., mode="log" | "linear_step")`. Linear-step computes
    `σ_lin_o = σ_count_o · T_o / |s_o|`, keeping the **drop-not-clip** rule for observers on a flat
    part of the table, now applied to the new slope.
  - `_simulate_log_k` takes `sigma` as a per-slot array rather than a scalar, so the forward route
    can plant `σ_lin / T_base[station]`; `forward_variogram` and `match_scale` thread the mode.
- `scripts/measure_drift_conversion.py` gains `--drift-model {walk,linear_step}` and writes
  `step3_drift_conversion_linear.csv` and `..._observers_linear.csv` beside the existing pair.
- The spread of `T/|s|` over the population is **reported** (ADR-014 rule 3), not assumed. It is
  2.2× on R1, so a pooled division is expected to survive — but expectation is not measurement.

### Task 4 — the declared scale

A declaration change only; no caps. Under `linear_step` the scale is `DRIFT_LINEAR_SIGMA_MSH`, set
from Task 3. Under `"walk"`, `DRIFT_LOG_SIGMA_MEAN` stays at −2.5 and its existing sweep stands. A
`drift_linear_sigma` sweep brackets the measured value as `drift_prior` brackets −2.5.

### Task 5 — config and CLI

`configs/step3_network.yaml` gains `drift_model`, `threshold_lo_msh`, `threshold_hi_msh: 200.0`,
`drift_linear_sigma_msh` and `drift_linear_t_floor_msh` under `params.model`, each with a comment
saying what moved the number; and two sensitivities, `clip_ceiling: [500.0, 200.0, 150.0]` and the
`drift_linear_sigma` sweep. `scripts/run_network_calibration.py` passes them through the
`calibrate_network` call and gains CLI overrides mirroring `--drift-model`. **Both values must land
in `meta.json` and `lineage.json`**: a run whose clip is not recorded is a run that cannot be
compared.

### Task 6 — decide, document, resync

- **ADR-016**, proposing the linear-step drift and the configurable ceiling, stating its relation to
  ADR-015 explicitly: same motivation, different mechanism, and no claim to have unblocked it.
- The `[1, 500] MSH` resync across `docs/results/step-3-01-how-netcal-works.md` (§ and the f104c
  caption), `step-3-06`, `step-3-08`, `step-3-18`, `step-2-02`, `docs/05_roadmap/README.md` and the
  plans that quote it. f98 and f104c regenerate from `viz/observerbuild.py` (`CLIP_LO_MSH`,
  `CLIP_HI_MSH`, and the captions at lines 986 and 1005).
- `docs/results/step-3-25-the-linear-step.md`, figure-first, carrying the 2×2.

## Files

| Path | Change |
|---|---|
| `src/gn_next_gen/models/network.py` | the clip on `ParameterLayout`; `linear_step` branch; two new constants; `make_static`; `parameter_bounds`; `count_clipped_slots` |
| `src/gn_next_gen/models/detection_elasticity.py` | `slope_msh`, `observer_slope_msh` |
| `src/gn_next_gen/graph/drift_conversion.py` | `convert(mode=...)`; per-slot `sigma` through `_simulate_log_k`, `forward_variogram`, `match_scale` |
| `src/gn_next_gen/benchmark/scenarios.py` | `representability` takes optional bounds |
| `src/gn_next_gen/viz/observerbuild.py` | `CLIP_*` read the model's constants; captions follow |
| `scripts/measure_drift_conversion.py` | `--drift-model` |
| `scripts/run_network_calibration.py` | plumb the new keys and CLI overrides |
| `configs/step3_network.yaml` | the five new keys and two sensitivities |
| `tests/test_network_model.py`, `tests/test_drift_conversion.py` | the cases below |
| `docs/06_decisions/ADR-016-*.md` | new |
| `docs/results/step-3-25-the-linear-step.md` | new |

## Tests

- **`linear_step` reproduces `"walk"` exactly** when `σ_lin` is set per-observer to `σ_log · T_o`.
  The two models coincide by construction at that point, which is what catches a wrong branch.
- A layout-set ceiling is respected by `log_rate_ratio`, `parameter_bounds` and
  `count_clipped_slots`; the floor binds below `DRIFT_LINEAR_T_FLOOR_MSH`.
- `slope_msh` against finite differences on the deployed grid, in the style of
  `test_the_elasticity_is_the_derivative_of_the_interpolant_the_fit_calls`.
- `convert(mode="linear_step")` inverts a known slope exactly; an observer on a flat part of the
  table is dropped rather than divided.
- `tests/test_benchmark_projection.py:211` and `tests/test_baselines.py:417` pass **unchanged** —
  both read the constants symbolically, so they are the check that nothing hard-coded 500.
- **Synthetic recovery through the pipeline** (ADR-014 rule 4): plant linear-step drift in the
  generator, run the conversion end to end, score against a **null** world as well as a signal. A
  toy that reproduces the estimator's own algebra tests the algebra and nothing else.

## Acceptance criteria

| Criterion | Measurement | Pass condition |
|---|---|---|
| G-25-1 the new model is the old one at a known point | `linear_step` with `σ_lin = σ_log·T_o` against `"walk"` | slot `log_T` agrees to 1e-10 |
| G-25-2 the ceiling is a parameter, not a redefinition | R1 refit at `threshold_hi_msh: 500` | GN series reproduces the released R1 within float tolerance |
| G-25-3 the 200 MSH clip's cost is on the record | `representability` over the 73 worlds at 200 MSH | per-world shares reported, not pooled; **stop if > 5%** — measured, worst non-exempt world is S9 at 4.51% |
| G-25-4 the conversion carries its space | `T/\|s\|` spread over the record | reported; pooled division used only if it survives ADR-014 rule 3 |
| G-25-5 recovery, against a null | planted linear-step worlds, through the pipeline | signal recovered and the null not, both stated |
| G-25-6 the objection is answered | career-end drift sd by threshold decile, `linear_step` vs `walk` | the ±68%-of-base pattern is gone; figure `f110` |
| G-25-7 what it costs | variogram rise, `n_clipped_slots`, `d_eff`, GN delta, across the 2×2 | all four reported against R1; no "better" claim without them (ADR-007) |

Figures: `f110` the career-end drift by decile (G-25-6), `f111` the 2×2 variogram rise against the
record's 2.82× and a drift-free world's 1.07× (G-25-7), `f112` the representability cost of the
ceiling (G-25-3). Each embedded and captioned in the report, light variant, per CLAUDE.md.

## Compute and data

No new raw data. The unit work is CPU-seconds. The conversion re-run is the cost of
`measure_drift_conversion.py` (~400 bootstrap replicates). The 2×2 is four record fits — R1 took
541 s wall — plus their uncertainty passes. Cap cores with `taskset`; this is a shared machine and
the OMP/XLA environment variables do not bind.

## Risks

- **~~The 1.66%.~~ Realized, and larger than the pooled figure suggested.** At 200 MSH, 59 of 73
  worlds breach the generator's 1% bar and the scored worlds sit at ~3%. The bar moved to 5% by PI
  decision; what remains is that every score on those worlds carries the share.
- **The level–drift coupling.** `σ_o` depending on `log_threshold` is a new path between two blocks
  the optimizer treats as separable. It does not reopen the `(σ, ζ)` ridge — `σ_lin` is declared —
  but a near-invariance of another shape is possible, and is checked rather than assumed.
- **A provisional `σ_lin` reaching a release.** The seed value is a placeholder matched to the log
  walk. The constant's docstring and the config comment both say so until Task 3 lands.
- **The base-scaled approximation.** It ignores that `T` moves during a career. The error is bounded
  by `drift_log_range` (R1: median 0.065, p95 0.25) and is reported, not waved through.

## Open questions for the PI

None outstanding; the four decisions above were taken at approval.

## Status, 2026-12-13

| task | state |
|---|---|
| 1 — the clip as a run parameter, default 200 MSH | **done**, with tests |
| 2 — `drift_model="linear_step"` | **done**, with tests, including the identity with the walk |
| 3 — `slope_msh`, the conversion in MSH, the script flag | **done**; under report 18's own noise model the log route reproduces both published readings exactly — inverse −2.0340 against −2.034, forward **−2.500 [−2.60, −2.40]** against −2.500 |
| 4 — the declared scale | **measured**: 4.48 MSH/√yr [4.06, 4.95], config sweep re-centred. Still barred from a released run until G-25-5 passes |
| — | generator support for planting the linear-step walk: **done**, with tests |
| 5 (G-25-5) — the planted recovery | **run, and failed**: 3 of 6 resolved rungs inside the bar, 2 of 8 resolved nothing. The log ladder fails the same way. See below |
| 5 — config and CLI | **done** |
| 6 — ADR-016, the doc resync, the report | **done** — `docs/results/step-3-25-the-linear-step.md`, figures f116–f119 |
| 7 (G-25-7) — the 2×2 on the record | **run**; the ceiling is nearly free, the step law is not decided, see ADR-016 |

**One decision was taken mid-implementation** and is recorded in the Context above and in ADR-016:
the 1.66% benchmark cost quoted at approval was a pooled figure, and per world a 200 MSH ceiling
breaches the generator's 1% bar on **59 of 73** worlds. The PI chose 200 MSH with the bar raised to
5%, declining a 300 MSH alternative.

### What is left, and why it is not done here

- **G-25-5, the planted recovery (ADR-014 rule 4): run 2026-12-13, and it does not pass.**
  Four ladder rungs (L1–L4 at 1.12, 2.24, 4.48, 5.60 MSH/√yr) sharing S7's seed offset, with S7 as
  the null. Score: **3 of the 6 resolved rungs inside the 0.20 bar**, 2 of 8 resolving nothing, and
  **G-F3's null fails on one of two seeds**. `DRIFT_LINEAR_SIGMA_MSH` therefore stays barred from a
  released run. Detail in the section below.
- **The 2×2 refit on the record: run 2026-12-13, six arms, 55 minutes, none failed.** It settles
  the ceiling — 500 → 200 MSH moves GN by 0.2% under the walk and puts 47 of 5985 slots on the clip
  — and it does **not** settle which step law the record prefers. Every arm's GN sits within 1–3% of
  the released configuration, every arm is unconverged at `mode_grad_max` 7.9e3–1.6e5 so objectives
  are not comparable, and the drift-vs-threshold slope that looked decisive is not: see ADR-016,
  *The 2×2 does not settle the drift exponent either*. `scripts/compare_adr016_arms.py` and
  `scripts/diagnose_threshold_drift_slope.py` carry it.
- ~~**`docs/results/step-3-25-the-linear-step.md`** and its figures.~~ **Written**, with figures
  `f116`–`f119` — the codes `f110`–`f112` the plan reserved were taken by step-3-23 before this
  branch landed. Three gaps are stated in the report rather than filled: `d_eff` is in no arm's
  `meta.json`, the variogram rise was never re-run per arm, and the negative curvature trace is
  diagnosed but not explained.

## G-25-5: what the ladder measured

**The gate does not pass.** Of the 6 rungs the scan resolved, 3 sit inside the pre-committed 0.20
bar; 2 of 8 resolved nothing at all; and G-F3's null reads above its own floor on one of its two
seeds. That is the verdict; everything below is structure inside it, not a reason to discount it.

| rung | σ_lin planted | seed …122 error | seed …123 error |
|---|---:|---:|---:|
| L1 | 1.12 | **−1.613** | +0.387 |
| L2 | 2.24 | **−1.806** | −0.006 |
| L3 | **4.48** (declared) | **+0.000** | **−0.200** |
| L4 | 5.60 | −0.223 | +0.277 |

Three things the table shows.

**Two rungs reported no measurement, and G-F1 now says so.** L1/…122 and L2/…122 returned
intervals of width 1.2 and 1.6 — against 0.2, the narrowest the grid can express — with `mu_hat` at
or below their own resolvable floor. Under the old scoring they were the two largest errors, −1.61
and −1.81, which reads as estimator bias when it is the estimator correctly declining to answer.
G-F1 was changed on the PI's instruction to sort rungs into **pass / fail / unresolved**, with a
second bar requiring more than half resolved so that resolving nothing cannot read as a pass.

I had argued against amending a gate after seeing which rungs it failed, and that objection is
recorded in [ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md)
together with what keeps the change honest: the quantity is one report 18 already published and
already called "no measurement at all"; the rule is applied to every ladder on disk, where it makes
the superseded Poisson arm look *worse*; **no verdict changes, including this one**; and G-F3, the
null, is deliberately left alone, because the laxer definition that would have fixed it would also
have flipped this ladder's failing null to a pass.

**The two ladders measure about equally well — an earlier claim here said otherwise and is
withdrawn.** Linear resolves 6 of 8 against log's 5 of 8, and the worst error over resolved rungs
is **0.387** against **0.336**: the log ladder is marginally tighter. The withdrawn claim (0.387
against 1.533, "four times tighter") came from scoring `resolved` on the point estimate rather than
the scan's interval, which left one log rung carrying a 1.533 error classed as a measurement when
it was not one. The linear step does not buy a better *measurement* of the drift scale. Whether it
buys a better *model* is a different question, and this ladder does not answer it.

**The declared value's own rung recovers on both seeds**, at +0.000 and −0.200. That is the point
the constant depends on, and it is the one place the ladder is unambiguous — but one rung passing
is not the gate.

A cross-check the gate does not ask for: scanning L3 — a linear-step world — with the **log**
parameterization gives errors −0.166 and −0.569, a seed-to-seed spread of 0.40 against the linear
scan's 0.20 on the same two worlds. The two walks are distinguishable on these worlds, which is
what makes the ladder worth having.

### What would have to change for it to pass

Not a decision for this plan. The candidates, in the order I would try them:

1. ~~Separate "unresolved" from "wrong" in G-F1.~~ **Done 2026-12-13**, and it does not rescue the
   gate: the ladder reads 3 of 6 resolved rather than 3 of 8, and still fails.
2. **More replicates at the low rungs.** The two failures are both low rungs on one seed, where the
   planted signal is closest to the floor; 200 replicates may simply not resolve them.
3. **A third seed.** Two seeds cannot separate a scan that is unstable from a world that is hard.

## Approval

Approved 2026-12-13 — PI, with the four decisions recorded above, and the ceiling decision taken
mid-implementation and recorded in Context.
