# Plan: price the drift block correctly, and ask whether it recovers drift that is there

## Context

The last plan measured the drift block against the sealed truth and landed on **misspecification**: on
S7, whose observers have a true log-acuity range of exactly 0.0000, the fit beats a re-maximized
zero-drift null by **775×** and **4,289×** what a noise-absorbing block should gain
([`docs/results/step-3-07-benchmark-truth.md`](../results/step-3-07-benchmark-truth.md)).
It left two things open, and they are the two halves of this plan.

**1. The expectation that verdict was read against is the wrong one.** `d_eff/2` is a Wilks
expectation and the objective is a *pairwise composite* likelihood that scores each observer-day 18.3
times. Deflating by that reuse count — the heaviest defensible discount, applied post hoc — gives
42× and 237×. The real quantity is the Godambe `tr(J·(H+P)⁻¹)`, which was not computed.

**2. We have never tested the block on a world where drift is real and representable.** S8 was
invalid (5–7% of its truth outside the model's clip). **S9 exists, is representable (0.88%), carries
the same two seeds as S7, and is unfitted.** S7 says the block *over-fits on a null world*; it does
not say the block *carries no information*. Only S9 separates those, and the answer decides whether
drift is removed, shrunk, or re-estimated.

A third thing fell out of the exploration and is worth doing in the same pass:

**3. The released ensemble's covariance excludes the entire drift block.**
`network.py:2063` sets `indices = level_block_indices(layout)`, so all 4,170 drift parameters sit
outside the sandwich. Interval coverage is a **currently failing** Step 3 criterion —
0.610 / 0.698 / 0.801 / 0.831 against a ≤ 0.10 deviation tolerance, too wide at 50% and too narrow at
90% and 95% ([verification](../results/step-3-04-verification.md) line 70).
An omitted block is a concrete candidate explanation for the tail miss.

This plan closes Step 3 spec open questions **2 (drift prior and its sensitivity)** and **3
(correction method for the composite likelihood)**.

**Intended outcome:** a correctly priced drift statistic, a truth-referenced answer to "does the
drift block recover drift that is actually there", and a measured answer to whether the omitted block
explains the coverage miss.

## What already exists — this is mostly wiring

Confirmed by reading, not assumed:

| Piece | Where | State |
|---|---|---|
| Sandwich `H⁻¹(G + H_prior)H⁻¹` | `inference/composite.py:433` `godambe_correction` | production, `correct=True` by default |
| Per-cluster scores | `inference/composite.py:588-597`; `models/network.py:1741` `_year_block_score` | **year-block multinomial bootstrap, jitted once** (`multiplicity` is a traced arg) |
| `J` itself | `composite.py:597` `score_variance = np.cov(scores, rowvar=False)` | **computed and then discarded** — only `meat = score_variance + prior_curvature` survives |
| Prior-whitened spectrum, `d_eff` | `composite.py:737` | `d_eff = Σ max(0, 1 − 1/μ) = tr(H_data(H+P)⁻¹)` |
| Checkpointed Hessians | `outputs/step3/benchmark_truth/S7/seed-*/free/checkpoint/hessian.dat` | **already on disk for both S7 worlds** |
| Reading a checkpointed Hessian | `scripts/extract_drift_curvature.py` | the pattern to copy |
| Truth → station-year aggregation | `benchmark/projection.py:89` `slot_targets` | already `n_days`-weighted, already a declared `TRUTH_READER` |

Two gaps: `Spectrum` does **not** retain eigenvectors (recompute `eigh` from the checkpoint), and
`drift_marginal` exists on `calibrate_network` but is **not** in `fit_netcal`/`calibrate_netcal`'s
signatures, so their `**_kwargs` swallows it.

## The statistics

**Corrected expectation.** With `J` the variability of the likelihood score and `(H+P)` the
prior-penalized sensitivity, the composite LRT has mean `tr(J(H+P)⁻¹)`. In the drift block's whitened
basis — where whitening is the identity, because `drift_block_indices` returns `prior_diagonal = 1` —

```
d_eff_godambe = Σ_k (vₖᵀ J vₖ) / μₖ      over μₖ > 0, the same clamp d_eff uses
```

It reduces to `d_eff` exactly when `J = H_data`. If the objective were `m` independent copies of a
true likelihood, `H_c = m·H` and `J_c = m²·J`, giving `d_eff_godambe = m·d_eff` — which is why the
18.3× reuse count was the right *order* and is now replaced by a computed number.

Computation is cheap: `vₖᵀJvₖ = (1/(B−1))·Σ_b ((s_b − s̄)·vₖ)²`, one `B × n` matmul.

**The smoothness defect is fixed in the same place.** `drift_excess_fit` calls
`composite_loglik − log_prior`, which still contains `activity_spline_penalty` — a data-dependent
penalty on the profiled activity path. `scripts/run_benchmark_truth.py:131` `_objectives` already does
the right decomposition (`likelihood = penalized − prior − smoothness`); that becomes the shared one.

## Scope

### A. The variability matrix and the corrected expectation

- `inference/composite.py`: new `clustered_score_variance(block_score, *, n_blocks, n_bootstrap, seed)`
  returning `J` and the raw scores. Refactor `godambe_correction` to call it, so there is **one**
  bootstrap implementation and the existing `Correction` behaviour is unchanged.
- `inference/composite.py`: new `godambe_effective_dimension(eigenvalues, eigenvectors, variability)`
  → `{d_eff_godambe, ratio, n_dropped, per_direction}`.
- `models/network.py`: `drift_excess_fit` gains an optional corrected expectation and stops counting
  the smoothness penalty as likelihood. The uncorrected fields stay, so nothing already committed
  silently changes meaning.
- `baselines/netcal.py`: plumb `drift_marginal` through signature **and** explicit forward (needed by D).

### B. Re-read S7 — no refitting

New `scripts/godambe_drift.py`: reads a run directory's checkpointed Hessian and `theta.npy`,
recomputes `eigh`, runs the bootstrap for `J` over the drift indices, writes `d_eff_godambe` and the
corrected ratio. Applied to both committed S7 worlds. **The pre-committed 10×/100× thresholds are
re-read against the corrected number, and whatever row it lands on is the verdict** (PI decision, this
session). `docs/results/step-3-07-benchmark-truth.md` gets a correction note stating the raw ratio, the
corrected ratio, and which reading now stands.

### C. S9, paired against S7

**First, stop the clobbering.** `run_benchmark_truth.py` writes a single fixed
`docs/results/data/step3_benchmark_truth.csv` and a single `ROOT/run.log`; `--scenario S9` would
overwrite the committed S7 table. Both become per-scenario, and `--report` learns to read several
scenarios so the paired table exists.

Then fit S9 (both arms, both seeds) and compare. Extend `analyse_drift_absorption.py` with the one
missing join: `read_sealed_thresholds` → `slot_targets` aggregation → per-station **true** drift range,
like-for-like with the recovered per-year range.

Three things to declare rather than discover:
- S9's projection is **expected to report unreadable** (`n_clipped > 0`), and `within_year_sd_max` is
  non-zero where S7's is exactly 0. Both are reported beside any truth-referenced number.
- **S7 and S9 differ in two ways, not one.** `_scale_drift` clears breaks at factor 0 and keeps them
  at 1.75, so S7 has no breaks and S9 does. Break and non-break slots are reported separately, since
  `theta_from_truth` already routes them through different σ branches.
- `verdict()`'s S7 rule **does not transfer**: on S9 a large Δ is partly correct recovery. S9 is read
  by the recovery rule below, not by the misspecification rule.

### D. Coverage: does the omitted drift block explain the miss?

On the four fits we are producing anyway, compute interval coverage against sealed truth twice — with
the current levels-only covariance, and with levels + drift. The second needs the joint Hessian, which
is exactly what `_marginal_drift_block` already assembles, so S9's free arm runs with
`drift_marginal=True` and S7's is recomputed at its saved `theta` (Hessian only, no refit).

This is a **diagnosis on four worlds, not a re-scoring of the benchmark**, and the report says so.

### E. Report and figures

`docs/results/step-3-08-drift-recovery.md`, figure-first. **f57** — the paired S7/S9 picture: recovered
vs true per-observer drift, with S7's zero-truth column beside S9's, and the decision rule's threshold
drawn. **f58** — the corrected expectation: `d_eff` vs `d_eff_godambe` per world, the ratio against the
18.3× multiplicity bound, and the re-read verdict. Coverage goes in a table, not a figure.

## The decision rules, pre-committed

**Drift recovery on S9.** Primary statistic: partial Spearman of recovered against true per-observer
drift range, controlling for career length, pooled over both seeds (n ≈ 700, null sd ≈ 0.038).
Partialling is essential and is the discrimination itself: both quantities grow with career length, so
a block that invents drift at the right *average* scale but uncorrelated with the realized path scores
≈ 0, while one that tracks the actual walk does not.

| partial ρ | reading | what follows |
|---|---|---|
| **≥ 0.40** | the block tracks the realized drift | keep drift; fix the estimator (marginalize ζ rather than profile it) |
| **≤ 0.10** | no usable per-observer signal | **removal is on the table**; fall back to drift only at documented breaks |
| between | partial recovery | report the attenuation slope and re-plan; do not choose afterwards |

Secondary, reported but not decisive: Δ_S9 / Δ_S7 per seed, and S9's invented component (residual
after regressing out true drift) against S7's median of 0.137.

**S7's verdict.** The same 10× / 100× thresholds, applied to `Δ / (d_eff_godambe / 2)`.

## Files

| Path | Change |
|---|---|
| `src/gn_next_gen/inference/composite.py` | `clustered_score_variance`; `godambe_effective_dimension`; `godambe_correction` refactored onto the former |
| `src/gn_next_gen/models/network.py` | `drift_excess_fit` takes a corrected expectation and drops smoothness from its likelihood |
| `src/gn_next_gen/baselines/netcal.py` | plumb `drift_marginal` through signature and explicit forward |
| `scripts/godambe_drift.py` | **new** — corrected expectation from a checkpointed Hessian, no refit |
| `scripts/run_benchmark_truth.py` | per-scenario outputs and log; multi-scenario `--report`; S9-aware verdict semantics |
| `scripts/analyse_drift_absorption.py` | the truth-side join; per-scenario outputs; recovered-vs-true scoring |
| `scripts/coverage_with_drift.py` | **new** — D's two-covariance coverage comparison |
| `src/gn_next_gen/viz/network.py`, `scripts/make_step3_drift_recovery_figures.py` | f57, f58 |
| `tests/test_composite_inference.py` | A's unit tests |
| `tests/test_benchmark_projection.py` | S9's mirror of the S7 flat-truth test |
| `docs/plans/step-3-08-drift-recovery.md`, `docs/results/step-3-08-drift-recovery.md` | this plan, then its outcome |
| `docs/results/step-3-07-benchmark-truth.md` | correction note from B |
| `docs/05_roadmap/README.md` | outcome, and spec open questions 2 and 3 |

## Verification

1. `pytest` green near its current ~87 s; `pytest -m slow` green (~53 min); `ruff check . && ruff format --check .`.
2. **The corrected expectation reduces to the old one when it should.** On
   `test_composite_inference.gaussian_problem` with independent terms, `d_eff_godambe / d_eff = 1.00`
   to tolerance; with each term replicated `m` times, the ratio is `m`. This mirrors the existing
   `test_the_sandwich_puts_back_exactly_the_over_counting_factor` and is the check the new code
   cannot pass by accident.
3. **The real number is bracketed before it is believed.** On S7, `d_eff_godambe / d_eff` must land
   in `(1, 18.3]` — above 1 because the pairs are dependent, at or below the reuse count because pure
   replication is the worst case. A value outside that bracket is a bug, not a finding, and the plan
   says so rather than quoting it.
4. **`J` is stable against its own bootstrap.** `n_bootstrap` ∈ {200, 400, 800} changes
   `d_eff_godambe` by < 10%, reported. `J` has rank ≤ `n_bootstrap` against a 4,170-dimensional
   block, so this is the check that the trace is not an artifact of the estimator's rank.
5. **The S9 projection is sound where it can be.** Round trip through `log_rate_ratio` < 1e-9 on
   comparable slots; `n_clipped > 0` and `within_year_sd_max > 0` are *expected* and asserted, as the
   mirror of S7's exact-zero test.
6. The recovery rule is applied to the measured partial ρ and the outcome recorded, whichever row it
   lands on.
7. Coverage reported at all four nominal levels under both covariances, against the ≤ 0.10 tolerance.
8. Firewall: AST audit still finds 0 violations; `scripts/` additions read sealed data legally (the
   audit walks `src/` only) and any `src/` addition that does is declared in `TRUTH_READERS`.
   `git diff main -- data/raw legacy` adds only new folders with `MANIFEST.csv` rows.
9. Long runs detached via `setsid`, checkpointed, pinned — and waited on **by the fitting process's
   own PID**, not by a `pgrep` pattern that can match a wrapper.

## Compute

| | cost |
|---|---|
| B — corrected expectation on 2 committed S7 worlds | ~1 h, **no refitting** (Hessians on disk; `eigh` ~2 min, 200 bootstrap gradients ~15 min per world) |
| C — S9, two arms, two seeds | **~3.5 h** (S7's measured cost was 83 + 16 + 56 + 34 min) |
| D — coverage, four worlds | ~3 h, Hessian-bound; **gated last** and droppable without touching A–C |

CPU only, 64 cores available, `JAX_PLATFORMS=cpu`.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | `J` is rank-deficient (≤ `n_bootstrap` against 4,170) and the trace is unstable | verification 4's sweep; the bracket in verification 3 |
| R2 | `(H+P)` is not positive definite — S7 had 344 and 807 non-positive directions | the same clamp `d_eff` already uses; `n_dropped` reported beside every corrected number, and the correction inherits rather than hides the non-convexity |
| R3 | The corrected number reopens the optimizer reading | that is a legitimate outcome, pre-committed this session; it would be reported as a reversal, not buried |
| R4 | S9 lands between the recovery thresholds | the rule says report and re-plan; thresholds are fixed now |
| R5 | S7/S9 differ in breaks as well as walk scale | declared up front, and break slots reported separately |
| R6 | D overruns | it is last and independent; A–C stand without it |
| R7 | A refactor of `godambe_correction` changes released ensembles | the refactor is extraction only; the existing tests at `test_composite_inference.py:88,118,240` are the guard, and `Correction`'s fields are untouched |

## Out of scope

Marginalizing ζ in the **fit** (the likely fix, but it is gated on C's answer); removing the drift
block; recalibrating `DRIFT_SIGMA`; `trust-constr` or any optimizer change; re-scoring the full
benchmark; making the corrected variability the production default; re-releasing a series; Step 4,
which stays held.

## Deviations from the plan as approved

### D1 — the verification bracket fired, and what it caught was bigger than a wrong bound

Verification 3 required `d_eff_godambe / d_eff` to land in `(1, 18.3]` and said a value outside it
"is a bug, not a finding". It fired, twice, and the second firing is the result of this plan.

**First reading, 108×.** The bracket's premise was that pair reuse is the only dependence. It is
not: the year-block bootstrap also captures within-year correlation across days and across observers
sharing the same latent activity, which the composite likelihood ignores just as thoroughly. That
much is real, and the repo's own number corroborates the scale — `inference/composite.py` records a
median inflation of 8.0 on the real record, an **sd** ratio, hence ~64× in variance.

**Second reading, and the one that matters.** Running the second seed gave **278,891×**. Two seeds
of one scenario cannot differ 2,600-fold, so the number was held back rather than reported. Two
causes, found in order:

1. **An unbounded support.** `v'Jv / mu` explodes as `mu -> 0+`, and `mu` in `(0, 1)` is a direction
   whose *data* curvature is negative — the fit is not at a mode there. `d_eff` is immune because
   `1 - 1/mu` goes very negative and is clipped to 0. The claim in the first implementation that "no
   clip is needed, the terms are non-negative" was wrong: non-negativity was never the issue,
   unboundedness was. Fixed by restricting both sums to `mu > 1`, the same support `d_eff` counts
   on, which is also what makes their ratio meaningful.
2. **That was not the whole story.** After the fix the seeds read 75× and **201,510×**, with the
   excluded directions holding **0.0%** of `J`. The disparity is `J` itself: `tr(J)` is 4.54e11
   against 1.67e8, a 2,700-fold difference between two worlds differing only in seed, stable across
   200 and 800 resamples.

**The finding is that the expectation is not estimable at a point that is not a mode**, and that
Wilks hides this while Godambe reveals it — `d_eff` is a dimension and bounded by construction, so
it cannot report the violation. See the results doc §4. The bracket did its job: it stopped a
plausible-looking number from being published twice.

### D2 — `d_eff` needed the clip, and the first reconstruction was 17.7% out because of it

`prior_whitened_spectrum` clips the per-direction share to `[0, 1]`; directions with `0 < mu < 1`
are held more tightly by the prior than by the data and contribute **0**, not a negative. The first
implementation omitted the clip and reproduced 2422.36 against a saved 2942.47. With it, the
recomputed `d_eff` matches to **3.7e-15**. The Godambe side needs no clip: `v' J v >= 0` and
`mu > 0` there, so every term is already non-negative.

### D3 — the objective invariant cannot be exact, and the reason is structural

`calibrate_network` refreshes the activity after each *outer* pass and then runs `settle` and
`drift_settle` without refreshing again — both report `max_log_activity_shift: 0.0` because no
refresh happens, not because nothing moved. The fit's final `static` is therefore the activity's
fixed point at the **pre-settle** theta, while the settle stages moved theta a further 10,154 nats.
Iterating at the saved theta converges to a different, self-consistent point ~32 nats away: 1.6e-6
of the objective and **2.8e-5 of the 1.14M-nat gap being priced**. The invariant was re-expressed as
a fraction of that gap (`OBJECTIVE_GAP_FRACTION = 1e-3`), and `d_eff` stays exact, which is what
pins the curvature convention.

### D4 — the recovery guard is on magnitude, not distinctness

S7's truth is flat, but `slot_targets` averages a few hundred identical logs per station-year and
differences them, so its "true range" is float error of order 1e-15 — hundreds of *distinct* values,
every one noise. A `nunique` guard let S7 through and produced a correlation of 1e-15 against 1e-15
with an attenuation of 1.8e14. The guard is now `max(true_drift_range) > 1e-9`, the same bound
`test_the_projection_of_a_flat_world_has_exactly_no_drift` uses.

### D5 — S9 was fitted before `drift_marginal` was plumbed through

The plan had S9's free arm run with `drift_marginal=True` so the joint drift+level Hessian would
exist for part D. S9 was launched first, to overlap its 3.5 hours with parts A and B, and the
plumbing had not landed. Part D therefore builds its own joint Hessian inside `godambe_correction`
at the saved theta, which costs ~40 minutes per world and needs no refit. The `drift_marginal`
keyword is still not plumbed through `fit_netcal`; it is recorded here as an open item rather than
done.

### D6 — part D was scoped to one seed per scenario

The plan budgeted part D for four worlds. It ran on two (S7 and S9, seed 20268122), because the
joint Hessian is ~40 minutes per world per arm and the two worlds already agree to within 0.06 at
every coverage level — a third and fourth would buy precision on a question the first two answer
unambiguously. The second seed of each scenario is left unmeasured and the report says so.

## Approval

Approved 2026-11-29 (PI, in session), including the two pre-commitments made before any number
existed: that a Godambe correction **supersedes** the Wilks expectation and the same 10x/100x
thresholds are re-read against it, and that the scope covers the gate expectation plus a benchmark
coverage re-measure. Deviations D1-D4 were found during implementation and are recorded above.
