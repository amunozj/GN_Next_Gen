# Plan: does re-centring break the ridge at benchmark scale?

## Context

The last plan measured the level↔drift ridge and demonstrated a repair. On 30-observer worlds at a
genuine mode, the walk's worst section has `ρ = 0.9941`, condition **339**; re-centring the walk on
each career's mean drops it to **31** — 11× at identical free parameter count and no loss of drift
recovery (91.8% against 91.7%). The ridge is **single-observer level against single-career drift**,
not the latent-activity channel, which is what makes a change of coordinates the right instrument.

It also established what *cannot* be done next. The same curvature measurement on the four benchmark
fits is **not estimable**: ρ comes back at 3.60–5.28, with ~99% of each block's curvature non-positive
on three of four cells and the floor sweep moving by up to 3.67 where the small worlds moved by
exactly zero. That is the **third** instrument to fail on one missing precondition — a stationary
point — after the Godambe expectation and the 2×2 factorial's curvature identity.

So the open question is whether 11× at 30 observers is 11× at ~355, where the ridge is longer and the
overlap graph sparser, and the only remaining route is the one the report named: **fit the centred arm
on the benchmark worlds and read the indicators that need no mode.** That is what this plan does.

**Intended outcome:** a pre-committed verdict on whether re-centring moves the benchmark fit toward a
mode, read on diagnostics that are defined at a non-stationary point, with the arm held to still
recovering real drift. On a pass the plan **stops and reports**; shipping and re-scoring are a
separate decision.

## The baseline this is measured against

All four cells are already fitted, persisted and committed. Nothing below is refitted.

| cell | `mode_grad_max` | drift `gradient_max` | `n_nonpositive` | `d_eff` | `ratio_profiled` |
|---|---:|---:|---:|---:|---:|
| S7 / 20268122 | **22,242** | 2,842 | 344 | 2,942 | **775×** |
| S7 / 20268123 | **39,749** | 5,371 | 807 | 2,392 | **4,289×** |
| S9 / 20268122 | 13,410 | 45,419 | 361 | 2,947 | 486× |
| S9 / 20268123 | 619,287 | 175,825 | 963 | 2,237 | 2,996× |

From `outputs/step3/benchmark_truth/*/seed-*/free/meta.json` and
`docs/results/data/step3_benchmark_truth.csv`. Beside them, the two direct readouts that need no
expectation at all:

- **invented drift, S7** — `drift_scale = 0`, so every observer's acuity is fixed for life and the
  truth's per-station range is exactly 0.0000. The walk invents a median **0.137 in log**, growing
  with career length at a log-log slope of **0.603** (`step3_drift_recovery.csv`,
  `step3_drift_absorption_walk.csv`).
- **real-drift recovery, S9** — partial Spearman of recovered against true per-observer drift, net of
  career length, **0.322**; attenuation slope **0.347**; invented residual median **0.090**.

## Scope

### A. The centred arm, fitted on all four benchmark cells

One `fit_netcal` per cell with `drift_model="centred"` and otherwise the production configuration
`run_benchmark_truth._arm_config` already fixes — `bounded`, `settle`, `ftol=0.0`, `n_outer=3`,
`maxiter=4000`, `drift_spectrum=True`, `drift_settle=True` — so a difference between the arms cannot
be a difference of budget. Persisted with the existing `_persist` helper to `<cell>/centred/`,
which keeps `slots.parquet` and therefore every downstream readout.

**The pinned arm is reused, not refitted, and the reuse is proved rather than assumed.** Under
`freeze_drift=True` `_unpack` zeroes `zeta`, so `innovation` is zero, `cumsum` is zero, and both
`− cumsum[run_start]` and `− career_mean(cumsum)` return zero: the two drift models are the *same
function*, with the same bounds, the same starting vector and the same (empty) `drift_block_indices`.
That saves four ~40-minute fits. It is checked two ways:

- a unit test pinning bit-identity of `log_rate_ratio`, `log_prior`, `composite_loglik`,
  `parameter_bounds`, `initial_parameters` and `drift_block_indices` across the two drift models when
  `freeze_drift=True`;
- a hard run-time check that the saved pinned `theta` gives **exactly** the same objective under the
  frozen walk layout and the frozen centred layout, plus the existing grid check — `(slot_station,
  slot_year)` from the centred fit against `pinned/slots.parquet`. Either failing stops the script.

`pinned__under_pinned` then comes straight out of the committed `<cell>/comparison.json`.

### B. The truth projection, which needs one line

`projection.theta_from_truth` inverts a target trajectory with `level = own[0]` and
`drift = own − own[0]` — the walk's run-start pinning, hardcoded. The centred inversion differs in
exactly one place: `level = own.mean()`. The innovations are unchanged, because `np.diff` is
translation-invariant and the global `cumsum` offset cancels in the career mean. The function's own
round-trip assertion — it evaluates `log_rate_ratio` and compares against the target — is what proves
it, so this is a one-line change with the proof already in place. It keeps the centred comparison
structurally identical to the walk's, column for column.

### C. The readouts

Three families, none of which assumes a stationary point.

**Distance from a mode.** `mode_grad_max` (taken before `drift_settle`, so the two arms are compared
at the same stage), the drift block's own `gradient_max`, `n_nonpositive`, `n_clipped_slots`, the
post-`drift_settle` gradient from the `passes` record, the optimizer's message and iteration count,
and the penalized objective reached.

**The excess-fit statistic.** Δ profiled and common, `d_eff`, and the ratio — through
`run_benchmark_truth`'s existing machinery and its existing `verdict` rule, unchanged.

**What the block does with the freedom.** `analyse_drift_absorption.py`, pointed at the centred
slots: invented drift on S7 against a truth of exactly zero, its log-log growth slope, and on S9 the
partial Spearman, attenuation and residual.

### D. Report and figures

`docs/results/step-3-11-the-ridge-at-scale.md`, figure-first and self-contained.

- **f64** — distance from a mode, walk against centred, four cells: `mode_grad_max`, drift-block
  gradient, `n_nonpositive`, clipped slots, with the walk's own cell-to-cell spread drawn as the
  no-effect band.
- **f65** — Δ, `d_eff` and the ratio side by side, with `OPTIMIZER_CEILING = 10` and
  `MISSPECIFICATION_FLOOR = 100` drawn. Δ and `d_eff` appear separately because the ratio moves when
  either does.
- **f66** — what the drift block invented: the S7 distribution of per-observer range against a truth
  of zero, walk and centred; and the S9 recovered-against-true scatter with both attenuation slopes.

## Decision rules, pre-committed

**Primary, on `mode_grad_max`, read on the S7 pair.** S7 is the null world — the truth's drift block
is the zero vector — and its two seeds are the 22,242/39,749 plateau the report named. The S9 pair
cannot carry the rule: its walk values are 13,410 and 619,287, a 46× spread, which is stated here in
advance rather than discovered afterwards.

| `mode_grad_max`, **both** S7 seeds | reading | consequence |
|---|---|---|
| falls **≥ 10×** | the ridge was the obstruction at scale | the next plan ships it and re-scores |
| falls **2–10×** | partial — one obstruction among others | report and re-plan |
| **within 2×** | the ridge is not the obstruction at scale | the coordinates route closes; plan the optimizer / marginalization route |

The 2× no-effect band is not arbitrary: it is inside the walk arm's own 1.8× seed-to-seed spread on
these two cells, so anything smaller cannot be distinguished from which seed was drawn.

**Confirmatory, reported whatever the primary says.** `ratio_profiled` on S7 against
`run_benchmark_truth.verdict`'s existing ≤ 10× / > 100× rule, applied unchanged; and the invented
drift on S7, where the truth is exactly zero so any fall is a direct improvement needing no
expectation.

**Anti-trap, and it can veto.** On S9 the centred arm must keep partial Spearman **≥ 0.25** (walk
0.322) and attenuation **≥ 0.25** (walk 0.347). A centred arm that flattens everything by making the
drift block unable to express drift has fixed nothing — the trap `drift_excess_fit`'s own docstring
names — and is reported as failing whatever it did to `grad_max`.

**Honesty clause, fixed in advance.** `d_eff` is **not invariant** under re-centring: it fell 4.30% on
the small worlds while Δ moved +0.06%, which is the whole reason the small-world arm failed half its
criterion. So Δ and `d_eff` are reported separately in every row and no statement about the ratio is
made without both beside it. Per ADR-007 nothing here is a claim that the method is better; it is a
diagnosis on four worlds.

**On a pass, this plan stops and reports.** Shipping `drift_model="centred"` and re-scoring are a
separate decision with their own cost.

## Files

| Path | Change |
|---|---|
| `scripts/run_benchmark_truth.py` | `--drift-model {walk,centred}`; the centred free arm persisted to `<cell>/centred/`; the pinned arm read from disk with the exact-equality reuse check and the grid check; `<cell>/comparison_centred.json` and `docs/results/data/step3_centred_arm.csv`, never touching `step3_benchmark_truth.csv` |
| `src/gn_next_gen/benchmark/projection.py` | one line — the centred inversion anchors the level at the career mean; the existing round-trip assertion is the proof |
| `scripts/analyse_drift_absorption.py` | `--arm` (default `free`), so `world_rows` reads `<cell>/<arm>/slots.parquet` and the four CSVs take an arm suffix when the arm is not `free`; no change at the default |
| `src/gn_next_gen/viz/network.py`, `scripts/make_step3_scale_figures.py` | f64, f65, f66, via `viz.style.save_both_modes` |
| `tests/test_network_model.py` | the freeze-drift bit-identity pin that licenses the pinned-arm reuse |
| `tests/test_benchmark_projection.py` | `theta_from_truth` round-trips under `drift_model="centred"`, and the recovered level is the career mean |
| `docs/plans/step-3-11-the-ridge-at-scale.md`, `docs/results/step-3-11-the-ridge-at-scale.md` | this plan, then its outcome |
| `docs/05_roadmap/README.md` | the outcome on the open "break the ridge at benchmark scale" item |

## Verification

1. `pytest` green (~90 s), `pytest -m slow` green, `ruff check . && ruff format --check .`.
2. **The two new pins**: freeze-drift bit-identity across drift models, and the centred truth
   projection's round trip to float accuracy.
3. **The walk arm is unchanged, demonstrated not asserted.** `run_benchmark_truth.py --report` at the
   default `--drift-model walk` reproduces the committed `step3_benchmark_truth.csv` unchanged, and
   `analyse_drift_absorption.py` with no `--arm` reproduces its four committed CSVs byte-identical.
   That is the proof these changes are additive.
4. **The reuse and grid checks are hard failures**, not warnings, and are exercised by a test that
   feeds them a mismatched grid.
5. Both readings of Δ — profiled and common — are reported for every cell, and a conclusion is drawn
   only where they agree, the convention `run_benchmark_truth` already uses.
6. **A smoke fit before the grid.** One cell at `maxiter=50`, confirming the centred arm reaches a
   finite objective and a moving gradient at 5,649 parameters, before ~6 CPU-hours are committed. It
   has only ever run at 161.
7. The decision rule is applied to the measured values and the outcome recorded on whichever row it
   lands, including a failing one.
8. Firewall: `git diff main -- data/raw legacy` adds nothing; no SILSO in any calibration path.
9. Figures render in both modes, stay under 400 kB, and are embedded with real captions;
   `tests/test_viz.py` green.
10. Long runs detached via `setsid`, waited on **by the measured process's own PID** — `pgrep -f` has
    fired a false completion in this work and `pkill -f` has killed the issuing shell twice.

## Compute

| | cost |
|---|---|
| smoke fit, one cell at `maxiter=50` | ~10 min |
| four centred fits, one cell per process | **~2–3 h wall** (the walk's own four took 83, 56, 10 and 7 min; budget 90 min each) |
| pinned and truth arms | **zero** — reused from disk |
| readouts, figures | minutes |

CPU only, `JAX_PLATFORMS=cpu`, 64 cores.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | The centred arm fails or diverges at 5,649 parameters, having only run at 161 | the smoke fit (verification 6) spends 10 minutes before 6 CPU-hours |
| R2 | The pinned-arm reuse is wrong and every Δ is silently against the wrong null | proved by exact equality at run time and by a unit test; the script stops rather than reporting |
| R3 | The two arms' activity maps differ, so Δ is not like-for-like | the existing profiled/common double reading, both reported, agreement required |
| R4 | `grad_max` moves because the centred arm simply stopped earlier | the optimizer message, iteration count and objective reached are reported beside it, and the objective must not be materially worse |
| R5 | S9's walk `grad_max` spans 46×, so it reads as noise | stated in advance: the primary rule is read on the S7 pair only |
| R6 | The ratio moves only because `d_eff` moved | Δ and `d_eff` reported separately in every row; this is the honesty clause, not a discovery |
| R7 | Scope creep into shipping | out of scope by the PI's own choice; a pass produces a report, not a default change |

## Out of scope

Shipping `drift_model="centred"` to production. Re-scoring the benchmark grid. The spectral prior
(route 2) as model code — priced at 3.9× alone and 36× composed on the small worlds, but it is a new
prior in `log_prior` and `drift_block_indices`, not a change of coordinates. Trust-region Newton-CG,
Hessian preconditioning, a hierarchical drift prior, marginalizing `ζ` with a stochastic
log-determinant. Changing the production covariance index set. Re-releasing a series. Step 4.

## Approval

*(for the PI to mark)*
