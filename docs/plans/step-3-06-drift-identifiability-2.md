# Step 3 out-of-band plan 2: remove the ridges, then re-measure

- Supersedes: [`step-3-05-drift-identifiability.md`](step-3-05-drift-identifiability.md), which ran to
  completion and returned a negative result about its own instrument
- Results it retracts: [`step-3-05-drift-spectrum.md`](../results/step-3-05-drift-spectrum.md)
- Author: Claude Code session, 2026-11-27
- Status: **Draft** <!-- Draft -> Approved (by PI, with date) -> Superseded -->


## Context

The previous plan ran to completion and returned a negative result about its own instrument.
`d_eff` — the drift block's effective degrees of freedom — **failed its pre-committed calibration
gate** on all three tests: on a world with no drift at all it returned 49–58% of its block,
quadrupling the drift made it *smaller*, and per observer it was uncorrelated with the drift the
truth gave (ρ = −0.026, −0.003). The measurement is void and the question it was built to answer is
still open. [`docs/results/step-3-05-drift-spectrum.md`](../results/step-3-05-drift-spectrum.md)
carries the retraction.

The root cause is now identified, and it is not the optimizer. **The model contains likelihood
ridges — parameters the likelihood cannot separate — and they are why nothing converges and why the
statistic cannot tell a drifting world from a still one.** Three of them, two measured and one found
during this planning session:

| # | ridge | evidence |
|---|---|---|
| **R-drift** | `innovation = σ_o · ζ_oy`; the likelihood sees only the product, so `(σ, ζ) → (cσ, ζ/c)` is exactly invariant | across a factor of **150** in the prior's σ, realized increment sd is 0.142 / 0.129 / 0.134 — unchanged |
| **R-split** | `log r = log k(T) + log(1+s)`; Kernel A sees only `r` | noise-free fit puts `s` at its prior (0.0288 vs centre 0.03, truth 0) with acuity bent −0.096 to compensate |
| **R-start** | `drift` at each career's first slot **is** that slot's own innovation, so `ζ[start]` is exactly collinear with `log_threshold_o` | 507 exact flat directions, ~11% of the ζ block's `d_eff`, counted as information |

`R-split` is worse than measured: `models/emissions.py:828` builds the emission library with
`split_values=np.array([0.0])`, so **Kernel B and the occupancy term see `s` only through `r` too**.
The module docstring's claim that the shape terms separate `k` from `s` is false as implemented —
`s_o` is informed by nothing but its prior, in every term of the objective.

**The intended outcome is a model whose parameters the data can actually separate, and then a
re-measurement that the gate can pass or fail meaningfully.**

## The fix is *not* a centred reparameterization

That was this plan's first proposal and a design review refuted it with worked analysis. Recorded
because the refutation is the reason for the actual design:

- Profile the centred joint MAP over `log σ_o` and the collapsed branch is worth `~n_o²/2` nats
  while killing the drift costs at most `0.5·n_o·A`. **The global maximizer is `σ_o = exp(μ − n_o)`
  whenever `A < ~n_o`** — 8×10⁻⁷ at the record's mean career, pinned on the `−60` bound past
  `n_o ≥ 58`. Centring would pass T1 by switching the drift block off.
- Nearly half this record's careers have **≤4 increments** (24% have 0–1, median 5), so a
  per-observer variance is being estimated from almost nothing for half the population.
- And `d_eff` is **invariant** under any reparameterization that preserves the prior — which centring
  is — so at a stationary point the centred and non-centred numbers are identical to the bit.
  Centring could only have changed the answer through non-convergence artifacts.

## The fix: remove the free parameters the likelihood cannot see

Three ridges, removed by deleting the unidentified parameter rather than re-expressing it. Order
matters — each is independently correct and the cheap ones come first.

### Stage 1 — `R-start`: pin the first slot (cheapest, strictly correct)

In `log_rate_ratio` (`models/network.py:531-533`), force `drift = 0` at each career's first slot, and
drop those 507 `ζ` from `drift_block_indices` and from any per-observer increment count. Removes 507
*exact* flat directions that the conditional spectrum cannot see and the marginal one cannot reach
(the level block is not positive definite, §R5 of the last run).

### Stage 2 — `R-split`: freeze the split rate at 0

`s_o` is identified by no term in the objective. Pin `log_split` in `_unpack` the way the anchor rows
already are, rather than resizing the vector — `level_block_indices`, the Godambe block and every
committed checkpoint stay readable. 507 parameters removed.

**At 0, not at the prior centre.** `log(1.03) = 0.0296` has to be absorbed by `log T`, and at
`|d log k / d log T| ≈ 0.22` that is a **0.135 shift in every recovered threshold — a 14%
systematic**, comparable to the drift amplitudes being measured. At 0, `log r = log k` exactly and
`T_o` is a well-defined estimand.

This should **help** the step's clearest win rather than threaten it. With `s` free, `T_o` is
identified only through the activity-*shape* channel (amplitude ≈0.07); with `s` frozen it is
identified through the full offset channel (≈0.22). That is a factor of ~10 in acuity information,
and the activity conditioning behind criterion A16 is untouched, because a per-observer constant
never had activity structure to take. The sensitivity becomes **analytic and free**: changing the
frozen `s` translates every free observer's `log T` by `log(1+s)/|d log k/d log T|`, one number, no
refit — reported in the A20 style.

### Stage 3 — `R-drift`: fix `σ_o` to a declared constant, in non-centred coordinates

Drop `log_drift_sigma` as a fitted parameter; set `σ_o = σ*`, gap-scaled by `√g_i` so a 10-year
career interruption is not priced as one year (the generator already draws
`N(0, σ√Δyears)`, `benchmark/observers.py:184`, so annual coarse-graining is exact rather than an
approximation). 506 more parameters removed.

**Staying in non-centred coordinates is the point**: the prior curvature on the block remains
*exactly* `1.0`, so `prior_whitened_spectrum`'s supplied-diagonal whitening stays exact, the
bit-exact identity test survives, and the conditioning does not get worse — `eigen_max` is already
2×10⁹ and centring would span `e^120` across observers.

The ridge is then removed **exactly**, not weakly broken: there is no parameter left to slide along.
`d_eff(σ*)` becomes a one-dimensional reported curve, which is the A20 prior-sensitivity frame the
project already publishes. The three points already run (`μ_σ` = −5/−2/0 → 4920/4905/4943) become
meaningful, and **must stop being flat** — that is the test that the ridge is gone.

A per-observer `σ_o`, if ever wanted, must come from the **marginal** likelihood (an outer EM step
using the drift-block Hessian diagonal `hessian_by_chunks` already builds), never joint MAP. Out of
scope here; recorded so the option is not lost.

### Stage 4 — the zero-gradient plateaus

Two constants independently encode the same interval and **both** must move or the fix is cosmetic:
`THRESHOLD_LO/HI_MSH` (`network.py:110-115`) feeds the hard clip, and `baselines/netcal.py:43`
rebuilds `THRESHOLD_GRID = exp(linspace(log 1, log 500, 120))` separately — and `emissions.bilinear`
clamps *index and fraction*, so outside the grid the gradient is identically zero regardless of what
the clip does. A test fixture using the default `[0.5, 600]` grid can show gradient recovery a
production run will not have.

Minimal, sufficient change: **single-source the bounds**, and widen the detection grid strictly
beyond the clip so the clip is the binding constraint and the interpolation never saturates. Keep
the hard clip and `count_clipped_slots`, now as a **gate precondition** rather than a diagnostic —
the last run's T2 "failure" was 76% of slots clipped in one world, i.e. the clip eating the block,
not the prior dominating.

## The redesigned gate

T1 is retired. It tested `σ_o`'s estimator, not drift identifiability, and was passable by breaking
the model. The replacement is parameterization-free:

```
Z = ( 2·[ logL(δ̂) − logL(0) ] − d_eff_drift ) / sqrt( 2 · d_eff_drift )
```

On a null world the drift block absorbs noise worth exactly `d_eff/2` nats in expectation, so
**`Z ≈ 0` regardless of σ, of the parameterization, or of how much the prior is doing**. On a
drifting world `Z` grows. Two extra objective evaluations on top of the Hessian already computed.

| gate | what it asks | pass |
|---|---|---|
| **G0** ridge identity (unit, seconds) | rescaling `σ_o` by `c` and `ζ` by `1/c` must change the likelihood-only objective | currently **exactly invariant** — this assertion *is* the defect, pinned; the fix must make it impossible |
| **G1** funnel toy (unit, <1 s) | one observer, known `σ_true`, grid-search `log σ` over the shipped `log_prior` | the recovered `σ` is within 0.2 in log at `n_o ∈ {3, 10, 58, 300}` |
| **G2** convergence precondition | `n_nonpositive == 0` on the drift block, and `n_clipped_slots` below a stated share | no world's result is read unless it passes |
| **G3** null | `Z` on S7 (drift off) | `\|Z\| ≲ 3` |
| **G4** monotonicity | `Z` on S8 (4× drift) vs S7 | materially larger |
| **G5** attribution | per-observer share vs the truth's `drift_sigma` | positive rank correlation |

**G0 and G1 run in seconds and would have saved the ten hours.** They are the first thing built, and
they gate everything after.

## Files

| Path | Change |
|---|---|
| `src/gn_next_gen/models/network.py` | `log_rate_ratio` (pin first slot, drop `σ·ζ` for `σ*·√g·ζ`, pin `log_split`); `log_prior`; `_unpack`; `drift_block_indices`; `PARAMETER_BOUNDS`; `make_static` (per-slot gap and run-start masks) |
| `src/gn_next_gen/models/emissions.py` | widen the detection grid beyond the clip; single-source the threshold bounds |
| `src/gn_next_gen/baselines/netcal.py` | `THRESHOLD_GRID` stops being an independent literal |
| `scripts/run_drift_calibration_gate.py` | T1 → `Z`; add the G2 precondition |
| `scripts/run_drift_spectrum_experiment.py` | `d_eff(σ*)` replaces the `μ_σ` arms as the sensitivity curve |
| `tests/test_network_model.py` | G0, G1; rewrite the tests that pin the old form (listed below) |
| `docs/plans/step-3-06-drift-identifiability-2.md` | this plan, for PI approval before code |
| `docs/results/step-3-05-drift-spectrum.md` | superseded-by note |

**Tests that must be rewritten rather than repaired** (they pin the parameterization being removed):
`test_the_drift_priors_curvature_is_exactly_the_identity` (~656), `test_the_drift_block_excludes_…`
(~630), `test_the_objective_goes_non_finite_where_the_bounds_forbid` (~491, `log_drift_sigma` leaves
the likelihood), the two documented-break tests (~308, ~331, they index `slices["zeta"].start`), and
`test_the_bounds_cover_every_entry…` (~530). `test_the_anchor_is_pinned_exactly` (~93) is the one
that catches a missed anchor pin.

**Wire-format caution:** `"kind": "zeta"` in `_drift_spectrum_frame` is written to
`drift_shares.parquet` and read by three scripts and two tests. Keep the literal even if the
parameter is renamed, or migrate all five together.

## Verification

1. `pytest` green and near its current ~86 s; `pytest -m slow` green; `ruff check . && ruff format --check .`.
2. **G0 and G1 pass** — and G0 must *fail* on the pre-fix code, demonstrated by running it on the
   current commit first. A test that cannot fail on the broken version has not been shown to test
   anything.
3. The **A22 noise-free bias** is re-measured. It is currently `xfail(strict)` at −0.067, decomposing
   into `s` at its prior (+0.028) and acuity bent (−0.096). With `s` frozen that decomposition is
   gone; the xfail either flips to a pass or the residual is a new, different finding. Either way the
   strict xfail forces the note to be rewritten rather than silently passing.
4. **Convergence, the thing none of this has yet achieved**: refit R1 and report `gradient_max`,
   `n_nonpositive` and `n_clipped_slots`. With ~1,520 unidentified parameters removed, the
   expectation is orders of magnitude on the first and zero on the second. **If they do not move, the
   diagnosis is wrong and the plan stops there** rather than proceeding to a gate it cannot pass.
5. The gate: G2 precondition, then G3/G4/G5 on the S7/S8 worlds, which are already generated.
6. `d_eff(σ*)` across at least three values — **it must not be flat**, which is the direct test that
   `R-drift` is gone.
7. Hard rules: `git diff main -- data/raw legacy` adds nothing outside a new raw folder with manifest
   rows; the firewall AST audit still finds 0 SILSO/proxy imports under
   `models|inference|baselines|graph`; every run writes `lineage.json` with `variant: sunspot_only`.
8. Long runs are launched detached via `setsid` and checkpointed, as the last round established, and
   pinned to disjoint cores — JAX's CPU pool ignores `OMP_NUM_THREADS`.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | Removing 1,520 parameters moves the released series, and the series is already unverified | that is expected and is the point; the series is not re-released in this plan, and Step 3's re-run stays blocked until the gate passes |
| R2 | Freezing `s` at 0 is a modelling assumption, not a measurement | it is declared, and the sensitivity is analytic and reported; the alternative is 507 parameters informed only by their prior |
| R3 | `σ*` becomes a chosen number | reported as a curve, in the A20 frame the project already uses, and the curve not being flat is itself an acceptance criterion |
| R4 | The fits still do not converge after the ridges are removed | verification step 4 is the stopping point: if `gradient_max` and `n_nonpositive` do not move, the diagnosis is wrong and a different cause is sought before any gate is run |
| R5 | The clip fix is cosmetic if the two threshold constants drift apart again | single-sourced, and a test asserts the grid strictly contains the clip |
| R6 | G0/G1 are written to pass the new code rather than to catch the old defect | G0 is demonstrated failing on the current commit before the fix lands |

## Out of scope

The per-observer `σ_o` via marginal/EM; the bundled benchmark re-run; re-releasing the series;
Step 4, which stays held. Those wait on this gate passing.

## Approval

<!-- PI writes: "Approved <date>" or requested changes. -->
