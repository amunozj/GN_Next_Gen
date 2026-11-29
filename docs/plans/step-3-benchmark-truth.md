# Step 3, out-of-band: ask the benchmark whether the truth is a mode

- Spec: out-of-band work on `docs/05_roadmap/step-3-global-network-calibration.md`
- Author: Claude Code session, 2026-11-28
- Status: **Approved 2026-11-28** (PI, in session)
- Supersedes the stopping point of [`step-3-drift-identifiability-2.md`](step-3-drift-identifiability-2.md)

## Context

The previous plan removed three likelihood ridges and ended at its own stopping point: the drift
block now descends (49,894 nats where it used to move nothing) but the fit still does not reach a
mode, so the calibration gate stayed unread — 0 of 4 worlds readable
([`docs/results/step-3-ridge-removal.md`](../../../d0/amunozj/git_repos/GN_Next_Gen/docs/results/step-3-ridge-removal.md)).
Everything since has been curvature diagnostics **at an unknown point**, and the argument about what
to do next turned on whether `ABNORMAL` meant the optimizer or the model.

Looking at the sealed truth settles the question of *what to measure*, and it reframes the problem.

**S7's true drift is exactly zero.** Not small — `drift_sigma = 0.0` for all 374 stations, true
log-threshold range `0.0000` for every one, zero breaks. So on the null worlds the truth's drift
block is the zero vector, which is where the gate already evaluates `loglik_gain`:

| S7 world | `2 × loglik_gain` | expected if drift absorbed only noise | ratio |
|---|---:|---:|---:|
| 20268122 | 3,183,832 | 2,942 ± 230 | **1,082×** |
| 20268123 | 2,707,011 | 2,392 ± 208 | **1,132×** |

**The fit beats the zero-drift truth by three orders of magnitude more than a well-behaved drift
block should absorb.** That number is an upper bound — the other parameters sit at their
drift-fitted values, the unmaximized-null defect already recorded — but no plausible correction
closes 1,000×. If it survives a properly re-maximized null, the likelihood prefers a drifting
explanation of a drift-free world, and neither `trust-constr` nor a gate redesign addresses that.

**And S8 is not a valid monotonicity arm.** Quadrupling the drift pushes the truth outside the
model's own support: 36 and 45 of 374 stations drift beyond the hard clip of [1, 500] MSH, covering
5.0% and 7.4% of station-days, with a true per-station log range reaching 11.6 against a clip span
of 6.215. G4 has been asking whether `d_eff` rises when drift quadruples, on worlds where part of
the truth is unrepresentable.

**Intended outcome:** a truth-referenced measurement that needs no curvature argument and no
convergence precondition, plus the machinery to repeat it on any benchmark world.

## The missing instrument

Nothing in the repo projects a benchmark world's sealed truth into the model's parameter vector, so
"is the truth a mode?" has never been askable. Confirmed by search: the only constructor of a
`theta` is `initial_parameters` (`models/network.py:516`), which sets every block to its prior mean.
Truth reaches a comparison only after being pushed through `detection(...)` into `log r` space
(`tests/test_network_model.py:81-85`).

That projection is the centrepiece of this plan. It is exactly invertible, because the fit's drift
is a cumulative sum:

```
log_threshold_o  = log T*  at the career's run-start slot      (drift == 0 there by construction)
drift_oy         = log T*_oy − log_threshold_o
innovation_oy    = drift_oy − drift_o,y−1
zeta_oy          = innovation_oy / sigma_oy,
                   sigma_oy = BREAK_SCALE if documented else DRIFT_SIGMA · slot_gap_sqrt
```

`log T*_oy` is the per-slot target: the `n_days`-weighted mean of the truth's log threshold within
that station-year, read from the sealed `observer_thresholds.parquet` (`station, date_ord,
threshold_msh`, one row per observer per observing day). The weighting matches how `observer_table`
already aggregates slots (`network.py:1115-1123`), so the projection and the fit summarise the same
way.

**Three things the projection cannot represent, declared rather than hidden:**

1. **Within-year variation.** The annual grid holds one threshold per station-year; the truth drifts
   daily. The residual is computable and must be reported — it bounds how close `logL(θ_truth)` can
   get, and a comparison is only readable when it is small against the gap being measured.
2. **The split.** The fit pins `log_split` at 0; the truth carries `p_split` (mean 0.020, max 0.048).
   Declared assumption from the previous plan (R2), with an analytic sensitivity.
3. **Anything outside the clip**, which is the S8 finding and is why the projection reports its own
   clipped share.

`log_kappa0` has no truth counterpart; profile it by a 1-D optimization holding everything else at
the projection.

**Firewall.** The projection reads *sealed* data, so it lives in `benchmark/` and must never be
reachable from `models | inference | baselines | graph`. `tests/test_benchmark_blindness.py` is
extended to assert that.

## Scope

Committed here: A–G below. **Gated on the decision rule**, and deliberately not started: fitting the
new monotonicity arm, recalibrating `Z` over many seeds, and `trust-constr`.

### A. `theta_from_truth` — the general projection

New `src/gn_next_gen/benchmark/projection.py`. Given a scenario/seed and a `NetworkFit`'s
`inputs`/`layout`/`static`, return a full `theta` plus a report: per-slot representability residual,
clipped share, and the stations it could not place. Reuses `read_sealed_thresholds` /
`read_sealed_parameters` / `read_sealed_breaks` (`benchmark/store.py:154-186`).

### B. A pinned-drift switch

`zeta` pinned to zero for a whole fit, following the precedent of `SPLIT_LOG_FROZEN`
(`network.py:559`) exactly: pin **inside `_unpack`** so the vector keeps full width and every
layout, bound and checkpoint keeps its meaning. `_unpack` sees only `theta` and `layout`, so the
flag is a new field on the frozen `ParameterLayout`, set at its single construction site
(`network.py:1820`). Three companions, each with a precedent in the comment block at
`network.py:552-558`:

- `log_prior`: `zeta_term` → 0, or a pinned entry gets zero gradient against non-zero curvature.
- `drift_block_indices`: returns empty; the spectrum and `drift_excess_fit` are skipped.
- `calibrate_netcal`: the keyword must be added to **both** the signature and the explicit forward
  (`baselines/netcal.py:175-216`) — its `**_kwargs` silently swallows unknown keys.

### C. Persist benchmark fits

`run_drift_calibration_gate.py` saves only `spectrum_meta.json` and `drift_shares.parquet`; the
checkpoints hold the drift block alone, so the slots cannot be recovered without refitting.
Transplant the slot/series/observer dump from `run_network_calibration.py:292-307` (it needs
`fit.inputs`, `fit.theta`, `fit.layout`, `fit.static`, which `calibrate_netcal` does not return — so
call `nw.calibrate_network` directly, as that script does).

### D. The S7 experiment — three points, one comparison

Per S7 seed, all on the same objective:

| point | how |
|---|---|
| `θ̂_free` | refit as now, with C's persistence |
| `θ̂_pinned` | refit with B — the **re-maximized** null, which is also the truth |
| `θ_truth` | A's projection — on S7 this must come back with `zeta` exactly 0 |

Report likelihood-only and penalized values at each, and `n_clipped_slots` at each. `θ̂_pinned` and
`θ_truth` differ only in the level block, so their gap prices the level fit alone.

Also: **the Hessian at `θ_truth`**. If non-positive directions appear there, the non-convexity is a
property of the model at the truth rather than of where the optimizer stopped, and
`n_nonpositive == 0` is an unmeetable precondition rather than a bar the fit keeps missing.

### E. What drift absorbs on a flat world

On S7 the recovered per-slot drift is **pure error by construction**. Regress per-observer invented
drift (range and sd of recovered `log_r` within a career) on the truth's `p_split`, `mnar_omega`,
`seeing_sigma`, `softness`, `blanket` and observing density. This is the question "what is the drift
block soaking up", asked where the answer is checkable.

### F. A representable monotonicity arm — defined, not fitted

Add **S9** to `benchmark/scenarios.py` at the largest `drift_scale` whose truth stays inside the
clip (≈2.0; the mechanism is the existing `_scale_drift`, `scenarios.py:227-240`), paired to S7's
seed offset as S8 is, and added to `DIAGNOSTIC_SCENARIOS` (`scoring.py:144`). Add a generation-time
assertion that a scenario's sealed truth lies inside `[THRESHOLD_LO_MSH, THRESHOLD_HI_MSH]`, so an
arm cannot again be silently testing the clip. Generate the worlds (cheap, ~8 MB/cell); **do not fit
them** — that is gated.

### G. Report and figures

`docs/results/step-3-benchmark-truth.md`, figure-first, with the pre-committed rule's outcome stated
plainly. Figures `f55` (the three-point objective comparison per seed, plus the representability
residual that bounds it) and `f56` (E's absorption regression). CSVs under `docs/results/data/`.

## The decision rule, pre-committed

Let `Δ = logL(θ̂_free) − logL(θ̂_pinned)` on S7, likelihood-only, per seed. A drift block absorbing
noise alone gives `Δ ≈ d_eff/2` with sd `sqrt(d_eff/2)`.

| `Δ` | reading | next |
|---|---|---|
| `≤ 10 × d_eff/2` | the block absorbs about what noise absorption predicts | the residual failure is the optimizer → `trust-constr` |
| `> 100 × d_eff/2` | the likelihood prefers drift on a drift-free world | **misspecification**; stop optimizer work, E becomes the main line |
| in between | neither | report and re-plan; do not pick afterwards |

The current unmaximized-null bound is 1,082× and 1,132×, so the experiment is specifically about
whether re-maximizing collapses it.

## Files

| Path | Change |
|---|---|
| `src/gn_next_gen/benchmark/projection.py` | **new** — `theta_from_truth` and its representability report |
| `src/gn_next_gen/models/network.py` | `ParameterLayout` gains the pin flag; `_unpack`, `log_prior`, `drift_block_indices`, and the `drift_spectrum` block honour it |
| `src/gn_next_gen/baselines/netcal.py` | thread the new keyword through signature **and** explicit forward |
| `src/gn_next_gen/benchmark/scenarios.py` | **S9**; generation-time representability assertion |
| `src/gn_next_gen/benchmark/scoring.py` | S9 into `DIAGNOSTIC_SCENARIOS` |
| `scripts/run_benchmark_truth.py` | **new** — D's three points per seed, detached and checkpointed |
| `scripts/run_drift_calibration_gate.py` | persist slots/series/observers (C) |
| `src/gn_next_gen/viz/network.py`, `scripts/make_step3_truth_figures.py` | f55, f56 |
| `tests/test_benchmark_projection.py` | **new** |
| `tests/test_network_model.py`, `tests/test_benchmark_blindness.py` | the pin's behaviour; the firewall assertion |
| `docs/plans/step-3-benchmark-truth.md`, `docs/results/step-3-benchmark-truth.md` | this plan, then its outcome |

## Verification

1. `pytest` green near its current ~85 s; `pytest -m slow` green; `ruff check . && ruff format --check .`.
2. **The projection is exact where it can be.** Project a truth, push it through `log_rate_ratio`,
   and the resulting `log_T` matches the per-slot target to ~1e-10 on every unclipped slot. On S7
   the projected `zeta` is **exactly 0**, which is an independent check that the inversion is right
   — the truth is flat there and the projection must say so without being told.
3. **The pin does what it claims**: `drift` identically 0, `zeta_term` 0, `drift_block_indices`
   empty, and the objective's gradient on the `zeta` slice exactly 0.
4. **The representability residual is reported before the comparison is read.** If within-year
   variation is not small against `Δ`, the comparison is not readable and the plan says so rather
   than quoting a number.
5. The decision rule above is applied to the measured `Δ` and the outcome recorded, whichever row it
   lands on.
6. The generation-time assertion **fails on S8** and passes on S9 — demonstrated, since a check that
   cannot fail on the known-bad case has not been shown to check anything.
7. Firewall: the AST audit still finds 0 SILSO/proxy imports under `models|inference|baselines|graph`,
   and `test_benchmark_blindness.py` now also fails if any of those imports `benchmark.projection`.
   `git diff main -- data/raw legacy` adds nothing. Every run writes `lineage.json`.
8. Long runs launched detached via `setsid`, checkpointed, pinned to disjoint cores.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | The projection is wrong and silently plausible | S7's `zeta == 0` is a check it cannot pass by accident, and the round-trip through `log_rate_ratio` is exact arithmetic |
| R2 | Within-year variation is large enough that `logL(θ_truth)` is not interpretable | measured and reported first (verification 4); on S7 it is identically zero, so the null arm is clean regardless |
| R3 | `Δ` lands between the two thresholds | the rule says report and re-plan; the thresholds are fixed now, before the measurement, so they cannot be chosen afterwards |
| R4 | The pinned fit has its own convergence trouble | it is a far smaller problem — the whole drift block is gone — and its exit status is reported beside `Δ` rather than assumed |
| R5 | S9 at 2.0 still clips | the generation-time assertion is what decides the scale; if 2.0 fails, the scale drops until it passes, and the chosen value is reported |
| R6 | Scope creep into the gated work | the gate is the decision rule, and `trust-constr` is explicitly not started |

## Out of scope

Fitting S9; recalibrating `Z` empirically over many seeds; `trust-constr` or any other optimizer
change; re-releasing a series; Step 4, which stays held. De-duplicating `_implied_factors`, which is
copied in `scripts/score_benchmark.py:180` and `scripts/make_concurrent_vs_chained.py:71` — noted,
not fixed here.

## Deviations

Recorded during implementation, because each changes something the approved plan asserted.

### D1 — the clip check is a tolerance, not a proof

The plan said to "add a generation-time assertion that a scenario's sealed truth lies inside
`[THRESHOLD_LO_MSH, THRESHOLD_HI_MSH]`". **That is unachievable, and measuring it is the finding.**
The generator drifts each observer as an unbounded random walk while `log_rate_ratio` clips acuity to
a finite interval, so an excursion over a long career is a tail event rather than a defect — and
*every* drifting world already on disk has one. Worst seed per scenario, as a share of station-days:

| S1 | S2 | S3 | S3p | S4 | S5 | S7 | S8 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.44% | 0.96% | 0.86% | 0.32% | 0.47% | 0.00% | 0.00% | 7.40% |

S2, S3 and S4 are the pooled, scored worlds, so a hard zero would have refused to generate the
benchmark this project reports. `REPRESENTABILITY_TOLERANCE = 0.01` is therefore set where the
production worlds already sit: loose enough to pass them, tight enough to have caught S8. **This is
also a pre-existing finding about Step 2's worlds** that was not previously recorded anywhere, and it
is carried to the roadmap rather than left in this plan.

### D2 — S9 is 1.75x, not 2.0x, and the scale is measured rather than derived

The approved scale came from a derivation of mine that was wrong. I argued that scaling
`drift_sigma` scales the same drawn steps linearly, so the out-of-clip share could be computed from
S8 without generating anything. The steps *do* scale — but `observe` keeps drawing from the same
generator after the thresholds, and those draws depend on what each observer detected, so the stream
diverges between scales after the first observer whose counts differ. The prediction for 2.0x was
0.94%; the generated world came back at **2.30%**, and the generation check refused it.

Generating a world takes about three seconds, so the scan was redone by generating. Worst seed of two:

| 1.0x | 1.25x | 1.5x | 1.75x | 2.0x |
|---:|---:|---:|---:|---:|
| 0.24% | 0.68% | 0.59% | **0.88%** | 2.30% |

1.75x is the largest scale inside the approved 1% tolerance and the nearest achievable to the 2.0x
chosen. The sequence is not monotone in scale, which is the stream divergence showing itself, and the
margin at 1.75x is thin — 0.88% against 1%, on two seeds whose spread is wide. **If a future seed
trips the check, the scale drops to 1.5 rather than the tolerance rising**; the arm's job is to differ
from a world with exactly no drift, which 1.5x does as well.

### D3 — `fit_netcal` extracted so a benchmark fit can be looked at

`calibrate_netcal` returns a `CalibrationResult`, which carries `series`, `observers` and `meta` and
drops `inputs`, `theta`, `layout` and `static`. Those are exactly what is needed to evaluate the
objective again, dump a per-slot acuity table, or compare against a projected truth. The signature now
lives on `fit_netcal`, which returns the whole `NetworkFit`; `calibrate_netcal` is a thin wrapper over
it. No behaviour changes, and `tests/test_baselines.py` is unchanged and green.

## Approval

Approved 2026-11-28 (PI, in session). Deviations D1-D3 above were raised and D1/D2 decided in session;
D3 is a refactor with no behavioural change.
