# Step 3 out-of-band plan: drift identifiability, the gate on the re-run

- Spec: [`docs/05_roadmap/step-3-global-network-calibration.md`](../05_roadmap/step-3-global-network-calibration.md)
  (this is out-of-band work under Step 3, not a new step)
- Verification that triggered it: [`docs/results/step-3-04-verification.md`](../results/step-3-04-verification.md)
- Author: Claude Code session, 2026-11-26
- Status: **Draft** <!-- Draft → Approved (by PI, with date) → Superseded -->

## Context

Step 3 was verified **Fail** on 2026-11-26: six criteria pass, seven fail, three were never measured.
The failures are real, but **none can be acted on yet**, because the fits behind them never converged:

- Three parameters are exponentiated inside the objective and `scipy.minimize` was called without
  `bounds`, so two of R1's four outer passes returned `objective = nan` and the loop kept the failed
  pass's vector. Probing the negative-curvature directions, 40 of 40 *increase* the objective.
- The numerical fixes are already in the code (box constraints, a pass-acceptance gate, persisted
  `passes` / `grad_max` / `newton_step_sd`). They are not enough: repairing the mode moves the
  whole-record mean from **3.799 to 6.888**, and the repaired trajectory is *rougher*, not smoother
  (increment sd 0.033 → 0.129, single steps reaching 2.7 in log — a factor of 15 in acuity in a year).

The diagnosis in [`step-3-03-weak-mode-experiment.md`](../results/step-3-03-weak-mode-experiment.md) is that
this is **a modelling problem, not a numerical one**: R1 carries **5,985 `zeta` drift innovations plus
508 `log_drift_sigma` scales** over 417 years, leaving the penalized objective nearly flat in a very
large subspace. A converged optimizer spends those innovations on level; the published 3.8 came from
one that stopped before entering the subspace — early stopping as de facto regularization, which is
not a method. Until the parameterization is fixed, the 14-hour re-run would only bake in whichever
level the optimizer stalls at.

**The outcome of this plan is a number, not a model change.** The reparameterization's form depends on
how many drift degrees of freedom the record supports, and that has never been measured: the Godambe
covariance spans only ~1,015 dimensions (thresholds + splits + κ₀) and *deliberately holds the drift
trajectory at its mode* ([`composite.py`](../../src/gn_next_gen/inference/composite.py) module
docstring), so the drift block's own spectrum does not exist anywhere. Choosing a knot spacing before
measuring it would make the spacing a choice to defend in the methods paper instead of something the
record told us.

Three facts shape the approach:

- [`docs/plans/step-3-02-plan.md`](step-3-02-plan.md) (Risks) already contemplates the mechanism — "coarser
  drift knots (5-year instead of annual); then drift only for observers with ≥ N observing days" —
  though it registered it against a *different* trigger (a Hessian too large to factor).
- The basis already exists and the Step 3 plan already names it: `knot_basis` and
  `second_difference_penalty`,
  [`src/gn_next_gen/inference/forward_filter.py:138-160`](../../src/gn_next_gen/inference/forward_filter.py),
  exported and tested at `tests/test_dynamics_and_filter.py:169-184`.
- **`zeta` are standardized innovations.** The non-centred parameterization *is* the prior-whitening
  of the random-walk prior, so the prior curvature on the drift block is the identity — verified
  bit-exact on a 19-station network during planning. That is what makes the measurement clean rather
  than convention-dependent (§A.3).

**Step 4 is held until this is settled** (PI, 2026-11-26): its observer model is built on these same
parameters, so planning it now risks baking in a parameterization about to change.

## Scope

**This plan stops at the gate** (PI decision, 2026-11-26). It measures and does the unblocked work; the
reparameterization and the re-run get a second short plan once `d_eff` is known.

| In scope | Out of scope (second plan) |
|---|---|
| **A** — measure the drift block's spectrum: 7 arms, ~1.5 h wall clock, detached and resumable (§A.8) | the basis implementation |
| **B** — the A22 noise-free test, the solver alarm that was never built | the bundled 14-hour re-run |
| **C** — the A18b producer, so the re-run computes it rather than discovering it missing again | re-verifying Step 3 |
| **D** — three reporting defects that are wrong in the repository right now | Step 4 planning |
| the **pre-committed decision rule** below, fixed before any number exists | |

## The pre-committed decision rule

Fixed **before** the measurement, so no number is rationalized after the fact.

`d_eff` is read from the R1 `repaired-settled` arm at `μ_σ = −2`, and **only if both gates pass**:

- **Stability gate.** `d_eff` agrees within 20% across the three θ points (stalled / drift-settled /
  prior-mean), and `d_eff_raw ≈ d_eff` with `n_nonpositive` small. One point is an anecdote.
- **Calibration gate.** The validation arms (§A.5) show `d_eff ≈ 0` on a drift-free world and a clear
  rise on a heavily-drifting one. A number from an uncalibrated instrument is worse than none.

| Outcome | Meaning | What the second plan then does |
|---|---|---|
| **either gate fails** | not identified from this record | **Freeze drift** (weak-mode option 3); report its effect entirely as prior sensitivity, which A20 already asks for. **A21 is withdrawn, not re-measured** — a detector reading a frozen trajectory has no mechanism — and the withdrawal is proposed as a roadmap change, not done silently. |
| **`d_eff` ≥ 500** | over-parameterized but genuinely resolvable | Per-observer `knot_basis`, spacing set **per era from the decade profile**, not globally. Documented breaks keep a free jump. A21 survives intact. |
| **50 ≤ `d_eff` < 500** | resolvable in aggregate, not per observer-year | Coarse basis **and** the approved fallback: drift only for observers with enough observing years; everyone else constant. A21 re-scoped. |
| **`d_eff` < 50** | effectively unidentified | As "either gate fails". |

**The spacing comes from the decade profile, not the integer.** The per-parameter shrinkage `s_j` sums
to `d_eff` and aggregates per observer and per decade, so the usable output is "the record resolves
≈1 drift DOF per career before 1850 and ≈6 after 1950" → knots at ~50 y and ~10 y. The integer only
selects the branch.

**Two riders.** `d_eff` is read from R1, never from a benchmark world (§A.5 says why they are not the
same object). If `d_eff(μ_σ)` or `d_eff(λ)` varies strongly across the sensitivity arms, the
deliverable is that curve, the branch is chosen at the default, and the spread is reported.

## Design

### Stage A — the drift-block spectrum

#### A.1 The definition

```
d_eff  =  tr( H_data (H_data + H_prior)^-1 )  =  Σ_i max(0, 1 − 1/μ_i)
```

`μ_i` are the eigenvalues of the **prior-whitened** penalized curvature on the drift block. Each
direction casts a continuous vote in `[0,1)` — **no threshold anywhere**, which matters when the goal
is a number rather than a judgement.

Rejected, both hiding a cut: `#{eigenvalues > along}` counts a direction with `μ = 1 + 1e-12` as fully
constrained and would report ≈6,492 for any numerically noisy Hessian; the `WEAK_MODE_RATIO` count is
set by the best modern observer, not by the record — `composite.py`'s own docstring calls it "a
floating-point threshold, not a statement about information".

Limits, all satisfied: data constrains nothing → `μ = 1` → **exactly 0**, not 6,492; constrains
everything → `d_eff → n`; one direction → `d_eff → 1`.

Because `zeta` are standardized, `H_prior = I` exactly, so the `μ` are literally information in units
of prior information and `d_eff` is **invariant under every drift reparameterization that preserves
the prior** — exactly the class being chosen among.

#### A.2 Block dimension and exclusions

`507 free log_drift_sigma + 5,985 zeta = 6,492` on R1. Excluded, with the function raising rather than
silently folding them in: the anchor's `log_drift_sigma` (pinned to −50 in `_unpack`, zero curvature
on both sides, would make every ratio NaN) and any documented-break `zeta` (free jump, `zeta_term`
masked to 0, unwhitenable — "informed beyond the prior" is not meaningful for an unregularized
parameter).

**Finding to record on the way through:** `documented` is **all-`False` on every real run**, because
`scripts/run_network_calibration.py:259` never passes `metadata=`. `BREAK_SCALE` and the free-jump
mechanism are dead code on the real record. That belongs in the results doc regardless of `d_eff`.

#### A.3 One Hessian, not two — and why that is a redefinition

`deterministic_objective` is `log_prior + activity_spline_penalty`. Measured on a 19-station network:
`log_prior`'s block curvature is the identity **to the bit** (`max|H − I| = 0.0`), while the spline
adds a **dense (58% nonzero), indefinite** contribution (eigenvalues −0.153 to +0.164).

`activity_spline_penalty` computes `obs_counts / exp(log_r)` — **it reads the data**. It is a
data-dependent penalty, not prior information, so it belongs on the data side:

```
H_total(block) = H_lik + H_spline + I      H_data = H_total − I   (I commutes: same eigenvectors)
```

One Hessian of `final_objective`; the prior comes off analytically; `along ≡ 1` for free. This is more
correct than the existing accounting, not merely cheaper, and must be labelled a redefinition so
nobody later "optimizes" `godambe_correction` by substituting `I` for its second Hessian.

Consequence to report (**R7**): part of `d_eff` is then the smoothness penalty's doing, not the
overlaps' — and the results doc already warns this prior "becomes the dominant source of information"
across gaps. The `lambda_penalty = 0` arm prices it.

#### A.4 Implementation

**Do not route this through `godambe_correction`.** Its bootstrap meat is rank-199 in 6,492 dimensions
(`np.cov` of 200 resamples), its `along` einsum (`composite.py:415`) costs a measured **172 s** of `n³`
work to produce a vector that is analytically all-ones, and its `ridge = 1e-8 · tr(C)/n` lands exactly
where `d_eff` lives (~0.65 spurious DOF). `ridge = 0` is required.

Reuse `hessian_by_chunks` for the mathematics — it is already subset-generic, the subsetting living in
the caller's `reduced_objective` closure.

#### A.5 The calibration arms

The generator is Brownian **on observing days** with increments `N(0, σ√Δyears)`
(`benchmark/observers.py:181-185`); the fit is a per-observer-**year** walk with **no gap scaling**
(`network.py:522-531`). The fit's basis is a coarsened, misspecified version of the truth, so the
truth's drift **has no integer dimension in the fit's basis**. Do not match `d_eff` to a truth integer.
Validate the estimator's calibration instead:

- **T1, the null — the only test that can disqualify the method.** An S2 world with `drift_sigma = 0`
  and `n_breaks = 0` for every observer. A correct method reports `d_eff ≈ 0`, because the fitted `σ`
  collapses toward the prior's lower tail and `H_lik` on the ζ-block is `∝ σ²`. Anything above ~1% of
  6,492 means the estimator is counting the parameterization, and the headline is void. Secondary
  diagnostic: `d_eff ≈ 0` with `σ` stuck at the prior mean is a *different* defect.
- **T2, monotonicity.** The same world with `drift_sigma` ×4. `d_eff` must rise substantially.
- **T3, attribution.** Join per-observer `Σ_j s_j` against the sealed truth
  (`observer_parameters.parquet`: `drift_sigma`, `n_breaks`, `kind`; `observer_breaks.parquet`: break
  days) and check that the share rises with true `drift_sigma`; that observers with ≤2 slots or no
  overlap get ≈0 (the **83 floating observers** on the real record are a falsifiable prediction); and
  that observer-years near a true break pick up a visibly larger share than quiet years in the same
  career.

#### A.6 Arms

| arm | isolates |
|---|---|
| `repaired` | `repaired-200`'s θ as-is — is `d_eff` readable at the stalled point? |
| `repaired-settled` | + a drift-only settle — **the headline** |
| `prior-mean` | θ = `initial_parameters` — is `d_eff` a property of the data or of the optimizer? |
| `mu-5`, `mu-0` | `drift_log_sigma_mean` ∈ {−5, 0} — **mandatory**, see R3 |
| `lambda-0` | `lambda_penalty = 0` — prices R7 |
| `bench-zero`, `bench-large` | the calibration gate (§A.5) |

#### A.7 Cost

Measured during planning, not estimated: **209 ms per tangent** at R1's 6.9M pair rows (cost is linear
in pair rows, flat in block dimension), so the Hessian is **22.6 min** at 12.8 GB; `eigh(6492²)` is
**5.6 s**; the `s_j` decomposition is `O(n²)` and free. **≈23 min of new compute per arm.** The
prerequisite dominates: reaching a mode (≈37 min) plus a drift-only settle (17–30 min) →
**≈1.5 h per arm, ≈1.5 h wall clock for seven in parallel** (91 GB of 1 TB).

CPU, not GPU: `eigh` is host LAPACK anyway, the grid already pins `JAX_PLATFORMS=cpu`, and the
weak-mode note measured the worst inflation moving 17× between devices — `d_eff` lives at `μ − 1` near
0, the most float-sensitive part of the spectrum (**R8**). Record the device; never mix across arms.

#### A.8 Execution: detached, and nothing costs more than a few minutes to lose

**Policy change, stated explicitly:** Step 2's decision 10 — no run over ~15 minutes launched from a
Claude Code session — is **superseded for this work** (PI, 2026-11-26). The session launches and
monitors the arms. In exchange the run must survive disconnection and be cheap to resume, which is a
design requirement on the code, not a promise about care.

**Survival.** Reuse the existing pattern rather than inventing one: `run_step3_grid.sh:106-134` already
does `setsid` + `nohup` with log rotation (never truncation), and `:151-159` resolves and import-checks
the interpreter first. Because it is `setsid`, the run is in its own session and survives the shell,
the terminal and the conversation ending.

**Resumability, stage by stage.** Artifacts per arm under `outputs/step3/drift_spectrum/<arm>/`, each
skipped when present and current — "current" meaning its `config_hash` matches, following the
schema-currency precedent in `run_baselines.py:68-78` and the test that pins it,
`tests/test_grid_scripts.py:375-392`.

| stage | cost if lost | artifact | checkpoint inside the stage |
|---|---|---|---|
| mode fit | ~37 min | `theta_mode.npy` + `activity.npy` | `scipy.minimize`'s `callback=`, θ every 50 iterations → **lose ≤ ~2 min** |
| drift-only settle | 17–30 min | `theta_settled.npy` | same callback → **lose ≤ ~2 min** |
| Hessian | 22.6 min | `hessian.dat` (`np.memmap`) + `hessian.json` with `rows_done` | row-blocks written straight into the memmap, `rows_done` updated every 50 chunks (~85 s) → **lose ≤ ~85 s** |
| eigh + `d_eff` + report | 6 s | `spectrum.parquet`, `meta.json` | none needed |

**Persisting θ removes a stated constraint.** `NetworkFit.theta` is never written today (the runner
writes series/observers/slots/diagnostics/breaks/meta only), and neither is `inputs.activity` after
`_refresh_activity` — which is why the spectrum would otherwise have to run in-process. Writing both
means the objective can be rebuilt deterministically (`build_inputs` + `make_static` are deterministic
given the same data and config), so the Hessian and everything after it become **separately
re-runnable** with `--from-stage hessian`. That matters beyond crash recovery: R3 and R7 both suggest
`d_eff` will want recomputing under more than one accounting, and with `hessian.dat` on disk each
recomputation is **seconds instead of 23 minutes**.

Keeping the Hessian is worth its 337 MB (6492² float64; 451 MB for the 7507² full-vector form) —
~3 GB for seven arms in git-ignored `outputs/`, against ~2.6 h of recompute.

**A crash mid-chunk** can leave a partially written row-block. `rows_done` is updated only **after**
`memmap.flush()` returns, so a torn block is simply recomputed on resume; the test kills a run
mid-Hessian and asserts the resumed matrix is bit-identical to an uninterrupted one, which is
checkable because `hessian_by_chunks` is already pinned exact.

### Stage B — the A22 noise-free recovery test

A22 exists to separate solver error from model error, so that whatever the blind benchmark leaves over
is attributable to misspecification. It was never built, and the thing that went wrong was solver
error. It is the alarm that would have fired.

`simulate_matched_network` already defaults `drift_sigma=0.0` and `split_rate=0.0`; four effects have
no knob:

| line | effect | noise-free replacement |
|---|---|---|
| `:1893` | latent drawn from the activity-conditional empirical PMF | that PMF's conditional **mean** per bin — same PMF object, never a substitute law (the docstring at `:1863-1869` records that a plain Poisson makes the test unmatched and adds +0.76 log-threshold bias) |
| `:1916` | `rng.binomial(latent, min(k,1))` | deterministic `latent · k` |
| `:1917` | `rng.poisson(latent·(k−1))` | folded into the same expectation |
| `:1940` | anchor observes a hard-coded 90% of days | all days |

One `noise_free: bool = False` parameter, not four. Concept precedent for naming: scenario **S5**
`perfect_observers=True` (`benchmark/scenarios.py:154-162`).

### Stage C — the A18b producer

`make_step3_figures.py:98` reads `outputs/step3/concurrent_vs_chained.parquet`; a repo-wide grep finds
that line and two prose mentions and **nothing that writes it**, so f30's right panel is a permanent
placeholder and A18's "the advantage grows with resistance" has never been tested.

`viz.loop_closure_figure` needs exactly `resistance` (x, symlog) and `advantage` (y, chained −
concurrent, positive = NetCal wins), and does **no** filtering, so the producer must drop infinite
resistances for unreachable observers.

**Unit of analysis: the observer, not the world** — the thesis is a per-observer statement, and a
per-world scatter would have 30 points. Per-observer estimates are already persisted for every method
and cell (`<method>_observers.parquet`: `station, factor, factor_sd, recovered_threshold_msh, reached,
n_hops`). Join inner on `reached` (`Pathfinding` is NaN for unreached observers).

Two inputs must be rebuilt: **resistance is per-world and not persisted** (world graphs are built
inside `run_baselines.py:95` and thrown away — recompute with `build_overlap_graph` +
`resistance_to_set`; **do not** use `outputs/step3/graph/diagnostics.parquet`, which is the real
record's graph and a different population, exactly the confusion the verification's finding T1 names);
and **the true factor per observer**, for which `score_benchmark.py:167`'s `factor_ratio` path is
reused. `_floor_comparison` (`score_benchmark.py:333-399`) is the paired-join precedent.

### Stage D — three reporting defects

| | Where | Fix |
|---|---|---|
| **F2** | f34's caption and the §9 table score A14 as "miss by 22 yr" from S3's median earliest year of 1682 | On the pool the report declares, the median is **1660** and 98.3% of observation-bearing years get an estimate, so **A14 passes**. Also note 1660 is the first year any observation exists, so the bar can only be tied. |
| **F3** | §8 reports the anchorings agreeing to 2.55% whole-record | Add the per-era table A17 asked for: −3.8 / −1.1 / +4.6 / −5.0 / **+10.2**% across 1610–1700 / 18th C / 19th C / 1900–1970 / 1970+. |
| **F6** | §9's f43 paragraph quotes +0.055 / +0.136 / −0.000 / +0.000 | Those are all-51-world **medians**; the figure pools S2–S4 and takes the **mean**: +0.043 / +0.111 / −0.010 / −0.005. |

One item to confirm, not fix: `NetCal-H` is registered and already passed by `run_step3_grid.sh:228`,
yet **zero cells exist** and `scores.csv` has no `NetCal-H` rows.

### Firewall and estimand

Nothing here changes either. No new data, so **no `MANIFEST.csv` rows**. Every arm runs under
`configs/step3_network.yaml`, whose only non-sunspot input is `silso_2026-11` at `role: comparison`,
and writes a `lineage.json` with `variant: sunspot_only`. The measurement reads curvature of an
objective that was already firewall-clean; it introduces no new input of any kind.

## Files

| Path | Change |
|---|---|
| `docs/plans/step-3-05-drift-identifiability.md` | this plan |
| `src/gn_next_gen/inference/composite.py` | **new** `Spectrum` + `prior_whitened_spectrum()` + `spectrum_report()`; optional `checkpoint` on `hessian_by_chunks` and `callback` on `fit_mode` |
| `src/gn_next_gen/models/network.py` | **new** `drift_block_indices()`; `calibrate_network(..., drift_spectrum, drift_settle, checkpoint_dir)`; unconditional `n_clipped_slots` in `meta`; `noise_free` on `simulate_matched_network` |
| `scripts/run_drift_spectrum_experiment.py` | **new** — arms, `--detach`, `--status`, `--from-stage`, `--force`, `--jobs` |
| `scripts/run_network_calibration.py` | `--drift-spectrum` / `--drift-settle` / `--checkpoint-dir` |
| `scripts/make_concurrent_vs_chained.py` | **new** — Stage C |
| `src/gn_next_gen/viz/network.py` | **new** `drift_spectrum_figure` (f52) |
| `scripts/make_step3_figures.py` | wire f52 |
| `tests/test_composite_inference.py` | spectrum correctness, the analytic-prior pair, resumability |
| `tests/test_network_model.py` | the A22 noise-free test (`slow`); `drift_block_indices` exclusions |
| `docs/results/step-3-05-drift-spectrum.md` | **new**, figure-first |
| `docs/results/figures/step-3/f52_drift_spectrum_{light,dark}.png` | **new** |
| `docs/results/data/step3_drift_spectrum.csv`, `step3_drift_resolution_by_decade.csv` | **new** |
| `docs/results/step-3-02-global-network-calibration.md` | Stage D (F2, F3, F6) |

No legacy code to port.

## Tests

Fast suite (target: the additions keep `pytest` near its current ~75 s):

- `test_composite_inference.py` — `prior_whitened_spectrum` on a hand-made quadratic where `d_eff` is
  known in closed form; `d_eff = 0` when `H_data = 0`; `d_eff → n` as `H_data` grows; the clamp keeps
  every term in `[0,1)` at a non-stationary point; `prior_diagonal <= 0` raises and names the index.
- The analytic-prior pair, on the 14-observer fixture **with `lambda_penalty=20`** so the spline is
  live (the fixture's default 0 would make it vacuous): `max|H(log_prior)_block − diag| == 0.0`
  exactly, and `max|H(deterministic)_block − diag| > 1e-6` with a negative minimum eigenvalue. The
  second pins *why* §A.3 is a redefinition.
- Agreement with `godambe_correction`'s eigenvalues given the same indices and `ridge=0`.
- Resumability: a Hessian interrupted mid-way and resumed is **bit-identical** to an uninterrupted
  one; a completed arm re-executes nothing; a changed `config_hash` invalidates rather than reuses.
- `test_network_model.py` — `drift_block_indices` excludes the anchor row and documented-break `zeta`.
- `test_viz.py` — unchanged mechanism; f52 picked up automatically.

Slow (`-m slow`): the A22 noise-free recovery test, mirroring
`test_the_rate_ratio_recovers_on_a_matched_network` exactly (same fixtures, same `_fit`, same
`_true_log_r`, same 30-observer / 3000-day world).

## Acceptance criteria

| Criterion | Measurement | Pass condition | Figure |
|---|---|---|---|
| **G1** The spectrum is correct | the closed-form quadratic test and agreement with `godambe_correction` at `ridge=0` | exact to float tolerance | — |
| **G2** The analytic prior is exact, and the spline is why it is a redefinition | `max|H(log_prior)_block − diag|`; `max|H(deterministic)_block − diag|` and its min eigenvalue | `== 0.0`; `> 1e-6` and `< 0` | — |
| **G3** Resumability is real | kill mid-Hessian, resume, compare | **bit-identical**; completed arms re-execute nothing | — |
| **G4** Stability gate | `d_eff` across the three θ points and `μ_σ`; `d_eff_raw` vs `d_eff` | within **20%**, or the answer is "not identified" and the rule's first row fires | `f52` |
| **G5** Calibration gate | T1 / T2 / T3 (§A.5) | T1 `d_eff ≲ 1%` of 6,492; T2 rises substantially; T3's three attribution checks hold | `f52` |
| **G6** A22 | `|mean(log r error)|` on a noise-free matched network | **< 0.01**, or reported as a finding | — (table) |
| **G7** A18b exists | `outputs/step3/concurrent_vs_chained.parquet` written; f30's right panel populated | non-empty, real points, slope reported | `f30` |
| **G8** Stage D | each corrected number re-derived from the committed CSVs | all three corrected | `f43`, `f34` |
| **G9** Hard rules | `git diff main -- data/raw legacy`; AST firewall audit; `lineage.json` per arm | empty / 0 / `variant: sunspot_only` everywhere | — |

**G4 and G5 are gates, not targets.** Failing them is a legitimate outcome that selects the first row
of the decision rule; neither is a reason to retune anything.

## Compute and data

**No new raw data, so no `MANIFEST.csv` rows.** Inputs are the already-frozen `gn_database_v1.3`
(v1.3_4), `gn_observer_extension_2026-10`, `reference_groups_2026-10`, `area_law_2026-11`, plus the
existing benchmark worlds for the calibration arms.

| Stage | ~Time | Device |
|---|---|---|
| Stage A, seven arms at `--jobs 7` | ~1.5 h wall, ~91 GB peak | CPU |
| Stage B, the slow test | ~5–10 min | CPU |
| Stage C, producer over 30 worlds (rebuilds each world's graph) | ~20–40 min | CPU |
| Stage D | minutes | — |

Outputs to git-ignored `outputs/step3/drift_spectrum/`; committed are f52 (both modes) and the two
CSVs above.

## Risks

| | Risk | How it shows | Fallback |
|---|---|---|---|
| R1 | **No θ on disk is a mode**, and the stall is *in the drift subspace this measurement looks at*. `repaired-200`: `grad_max = 20,039`, 31 of 40 probed negative directions still improve, `newton_step_sd` median 1.86; `patient-200` at `maxiter=3000` is worse | `gradient_max` stays large after the drift settle | the drift-only settle makes θ stationary **for the reduced objective**, the only function differentiated; report `gradient_max` before and after; three θ points, not one |
| R2 | a single run is an anecdote | arms disagree | the stability gate, fixed before any arm runs |
| R3 | **`d_eff` scales with `σ²`, and `σ` is fitted.** A20's range spans σ = 0.0067 → 1.0, a factor of 22,000 in σ² | `mu-5` and `mu-0` differ wildly from the default | mandatory arms; if it moves, the deliverable is the curve `d_eff(μ_σ)` — a finding, not a failure |
| R4 | **133 of 5,985 slots sit on the hard `[1, 500] MSH` clip** in `repaired-200` (115 high, 18 low) with identically zero gradient → `μ = 1` → zero contribution. `n_at_bound: 0` does not see it (the clip is on `log_threshold + drift`, not on a `theta` entry) and it *grows* with convergence | `n_clipped_slots` rises | report it as a column on every arm; `d_eff` is measured on 6,492 − `n_clipped` directions and the report says so |
| R5 | conditional overstates; marginal needs a PD level block it does not have | `min eig(D) ≤ 0` | report both; `d_eff_marginal = NaN` with `min eig(D)` beside it |
| R6 | the benchmark and real-record `d_eff` are **not the same object** (gap-scaled daily Brownian vs un-gap-scaled annual walk) | a reader quotes the benchmark number | the benchmark validates calibration only; stated in the results doc and in every caption |
| R7 | the smoothness penalty is counted as data (§A.3) | `lambda-0` differs sharply | report `d_eff(λ)` |
| R8 | device sensitivity at `μ ≈ 1` | arms disagree across devices | pin CPU, record the device, never mix |
| R9 | a ~1.5 h run dying, or the session dropping under it | a partial arm | §A.8: `setsid`, per-stage artifacts, ≤ ~2 min checkpoint granularity, and G3 |

## Open questions for the PI

None blocking. Three decisions were taken in session on 2026-11-26 and are recorded above rather than
asked again: gate on the measurement rather than planning through the re-run; pre-commit the decision
rule; hold Step 4. One item is flagged for awareness rather than decision:

1. **§A.3 changes an accounting convention**, moving `activity_spline_penalty` from the prior side to
   the data side of the ledger. It is better justified than the current split (the penalty reads
   `obs_counts`), but it means `d_eff` and the existing `n_prior_dominated` count answer subtly
   different questions. Both are reported; no ADR is needed, since neither is a published estimand.

## Approval

<!-- PI writes: "Approved <date>" or requested changes. -->
