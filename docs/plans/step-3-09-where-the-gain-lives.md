# Plan: find where the million nats come from, and whether a real mode makes them go away

## Context

The last plan measured two things and left one question standing. The drift block **does** recover
real drift (partial ρ = 0.32, attenuation 0.35 on S9), and the gate's expectation **cannot be priced**
at a point that is not a mode (the Godambe correction read 75× on one seed and 201,510× on its twin).
What neither settled is the fact underneath both: **on a world whose true drift is exactly zero, the
fit gains 1,140,401 nats from the drift block.** Everything else is downstream of that number, and
nobody has asked where in the model it comes from.

Three things found while planning changed what this plan should be.

**1. Marginalizing ζ would not fix it, and the preview was free.** With the prior's normalization
cancelling, `ΔE ≈ Δ − ½‖ζ̂‖² − ½ Σ log μ`. Computed on the committed S7 fits:

| | seed 20268122 | seed 20268123 |
|---|---:|---:|
| Δ (likelihood gain) | 1,140,401 | 5,130,671 |
| −½‖ζ̂‖² | −719 | −89 |
| −½ Σ log μ (Occam) | −5,170 | −4,004 |
| **Laplace evidence difference** | **1,134,513** | **5,126,578** |

The Occam factor absorbs **0.5%** and **0.08%**. For it to pay, mean `log μ` would have to be ~547
against a measured ~2.7. There is a reason it cannot, and it generalizes: a composite likelihood that
counts each datum ~18 times inflates the *gain* by ~18× while the Occam factor grows only by
`(d/2)·log 18` ≈ 6,000 nats. **The over-counting breaks the Bayesian model comparison exactly as it
broke the frequentist one.** The Laplace build is therefore dropped before a line of it was written.

**2. It would have been infeasible anyway.** The drift Hessian is **not** block-diagonal by observer:
the pairwise kernels couple observers along overlap-graph edges (~16% of observer pairs, one giant
component of 426), and `activity_spline_penalty` couples *every* observer active in a common
three-year window through a single scalar `log_level[y]`. So `logdet H_ζζ` is a dense O(N³) operation
needing a 20-minute Hessian per outer evaluation, plus a third derivative for its gradient.

**3. The coverage finding from §5 of the last report does not imply the production fix, and I should
not have implied it did.** Reading the columns that experiment wrote but I did not look at: adding
the drift block made **CRPS worse** on both worlds (0.230 → 0.369, 0.365 → 0.430) — a proper scoring
rule moving the wrong way — while `pit_ks` stayed ≈ 0.5 against a ~0.11 critical value. Across all
13 methods on the pooled worlds, CEA17 reaches `pit_ks` = 0.121 on the *same* worlds, so a calibrated
predictive is achievable and NetCal's 0.327 is NetCal's problem. Production already **over**-covers at
50% (0.610) and is already 1.6× over the width bar (4.203 against ≤ 2.49); a ~4× widening would
wreck both. `draw_parameters` emits Gaussian draws by construction, so no index set and no weak-mode
policy can fix a shape defect.

**Intended outcome:** an exact answer to where the 1.14M nats lives, and a decisive test — on a world
small enough that convergence is actually achievable — of whether it survives a real mode.

## Scope

### A. Localize the gain, exactly

`Δ` is a difference between two persisted parameter vectors, so it admits an **exact** additive
decomposition by integrated gradients along the straight path `θ(t) = θ_pinned + t(θ_free − θ_pinned)`:

```
Δ = ∫₀¹ ∇L(θ(t)) · (θ_free − θ_pinned) dt
```

A ~32-point Gauss–Legendre quadrature gives per-coordinate attribution to float accuracy, at ~32
gradient evaluations — minutes, no refitting. Reuse `godambe_drift.rebuild` (`scripts/godambe_drift.py:139`)
for `inputs`/`layout`/`static` at the saved `theta`, which already proves itself against two saved
invariants.

Decompose three ways and report all three:

- **By objective term** — `pairwise_loglik_conditional`, `pairwise_loglik_marginal`, `occupancy_loglik`
  evaluated separately (`models/network.py:641`, `:679`, `:753`). `fingerprint_weight = 1.0` on these
  runs, and the occupancy term runs over 890,028 observer-days, so it is a live suspect.
- **By parameter block** — ζ against the levels, since both moved between the two fits.
- **By observer and by slot** — summing the per-coordinate attribution, then cross-tabulated against
  `n_days`, career length, and whether the slot is **clipped** (`count_clipped_slots`,
  `network.py:1514`; 101–219 clipped slots on real arms, and a clipped slot has an exactly zero row
  *and* column).

Deliverable: the 1.14M nats accounted for to within a stated residual, and a named culprit or an
explicit "it is spread evenly", which is itself a finding.

### B. The same measurement at a mode that is actually reachable

A 30-observer, 3,000-day synthetic world has **31 free outer parameters** and a drift block of
~130 — small enough that L-BFGS-B can genuinely converge, where the benchmark's 4,170-parameter
block never has (`grad_max` 22,242–39,749 on every committed fit).

Three arms, on both a **null** world (`drift_sigma = 0`) and a **drifting** one, across 10 seeds:

| arm | drift model | free parameters |
|---|---|---|
| `walk` | the current per-observer-year random walk | ~130 |
| `pinned` | ζ ≡ 0, via the existing `freeze_drift` | 0 |
| `linear` | per-observer linear trend in elapsed years | ~30 |

The `linear` arm is the structural alternative, and it has a tidy implementation: the
`log_drift_sigma` slice is `n_stations` wide and **currently dead** — pinned to a constant in
`_unpack` (`network.py:546`) — so it can carry one trend coefficient per observer with no layout
change. The branch goes in `log_rate_ratio` beside the existing cumulative-sum path
(`network.py:597-619`), selected by a new `drift_model` field on the frozen `ParameterLayout`,
following `freeze_drift`'s precedent exactly.

Each arm reports, **and only counts as measured if it converged**: `grad_max` on the drift block,
`n_nonpositive`, `n_clipped_slots`. Non-convergence at 30 observers would itself be the finding.

### C. Slot-resolution truth for the small simulator

`simulate_matched_network` already supports drift (`drift_sigma`, `network.py:2344-2359`) and its walk
is annual, cumulative and pinned at the career start — the same convention ζ uses. What it discards is
the walk itself: `truth_rows` keeps only `true_threshold_msh`, the career-start level
(`network.py:2388`). Add a per-day `(station, date_ord, threshold_msh)` table on `truth.attrs`, in the
**same schema** as the benchmark's sealed `observer_thresholds.parquet`, so
`benchmark.projection.slot_targets` and the recovery statistics from the last plan apply unchanged.

Note `noise_free=True, drift_sigma > 0` is a legitimate and currently untested combination — the
arithmetic-only bed, and the first thing to run.

### D. The coverage diagnosis, from scores already on disk

No refitting. `outputs/step2/scores/scores.csv` carries `pit_ks` and `crps_yearly` for all 663 cells.
Decompose NetCal's failure against the eleven published methods on the same 30 pooled worlds:
calibration (`pit_ks`), sharpness (`crps_yearly`), width, and coverage at all four levels, with CEA17
as the existence proof that calibration is achievable here.

Deliverable: a statement of **what class of change could fix the criterion**, plus a correction to
§5 of `docs/results/step-3-08-drift-recovery.md` retracting the implication that adding the drift block
is that change.

### E. Report and figures

`docs/results/step-3-09-where-the-gain-lives.md`, figure-first. **f59** — the gain decomposition (by
term, by observer, against clipping and observing days). **f60** — the small-scale three-arm
comparison, ratio against `d_eff/2` on the null worlds with the pre-committed thresholds drawn, and
drift recovery on the drifting ones. Coverage goes in a table.

## The decision rules, pre-committed

**B is the fork.** On the **null** small worlds, with convergence verified, let
`ratio = Δ / (d_eff/2)` for the `walk` arm, median over 10 seeds. The thresholds are the project's
existing ones, unchanged:

| ratio | reading | what follows |
|---|---|---|
| **≤ 10×** | the benchmark's 775×/4,289× is an artifact of never reaching a mode | convergence becomes the whole problem; optimizer work is the main line |
| **> 100×** | the over-fit is structural and survives a real mode | the parameterization is the problem, and the `linear` arm's ratio says whether parameter count is the mechanism |
| in between | neither | report and re-plan |

**A has no threshold** — it is a decomposition, not a test. The pre-commitment is that all three
cuts are reported whatever they show, including "evenly spread".

## Files

| Path | Change |
|---|---|
| `scripts/localize_gain.py` | **new** — A's integrated-gradient decomposition, reusing `godambe_drift.rebuild` |
| `src/gn_next_gen/models/network.py` | `drift_model` on `ParameterLayout`; the `linear` branch in `log_rate_ratio`; slot-resolution truth from `simulate_matched_network` |
| `scripts/small_scale_arms.py` | **new** — B's three arms × two worlds × 10 seeds, with convergence gates |
| `scripts/diagnose_coverage.py` | **new** — D, reading `outputs/step2/scores/scores.csv` |
| `src/gn_next_gen/viz/network.py`, `scripts/make_step3_gain_figures.py` | f59, f60 |
| `tests/test_network_model.py` | the `linear` drift model's pins; slot truth round-trip; a synthetic-recovery test per CLAUDE.md:116 |
| `docs/plans/step-3-09-where-the-gain-lives.md`, `docs/results/step-3-09-where-the-gain-lives.md` | this plan, then its outcome |
| `docs/results/step-3-08-drift-recovery.md` | D's correction to §5 |
| `docs/05_roadmap/README.md` | outcome |

## Verification

1. `pytest` green near ~88 s; `pytest -m slow` green; `ruff check . && ruff format --check .`.
2. **The decomposition closes.** The per-coordinate attributions sum to `Δ` within 1e-6 relative —
   the check integrated gradients cannot pass by accident, and the one that says the quadrature is
   fine enough. Reported, not assumed.
3. **The `linear` arm is pinned like `freeze_drift` was**: the walk's innovations exactly zero outside
   the trend, the prior term dropped rather than zeroed, the drift-block gradient exactly zero on the
   coordinates it does not use.
4. **Slot truth round-trips**: with `drift_sigma > 0` the new table reproduces the thresholds the
   simulator actually used, to float accuracy; with `drift_sigma = 0` its per-station range is
   **exactly** zero, the mirror of the S7 projection test.
5. **Convergence is verified before any arm is read**, per B. An arm that does not converge is
   reported as not measured rather than quoted.
6. The B rule is applied to the measured ratio and the outcome recorded, whichever row it lands on.
7. Firewall: AST audit clean; `git diff main -- data/raw legacy` adds nothing.
8. Long runs detached via `setsid`, waited on **by the measured process's own PID**.

## Compute

| | cost |
|---|---|
| A — decomposition on 4 persisted fits | **~1 h**, no refitting (~32 gradients + one `rebuild` per fit) |
| B — 3 arms × 2 worlds × 10 seeds | **~5–10 h**, each fit 5–10 min at 30 observers, parallel across cores |
| C — simulator truth | minutes |
| D — coverage diagnosis | **minutes**, reads existing CSVs |

CPU only, `JAX_PLATFORMS=cpu`, 64 cores.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | The gain is spread evenly and names no culprit | that is a reportable finding, and it still rules out the "a few pathological observers" family |
| R2 | The small world does not reproduce the pathology at all | then the pathology is a property of scale or of the real overlap graph, which is itself the answer and redirects to A's decomposition |
| R3 | Even 30 observers will not converge | reported as the finding; it would make convergence the whole problem without further argument |
| R4 | Integrated gradients mis-attribute through the `clip` | the clip's zero-gradient region is exactly what the path integral handles correctly, and clipped slots are reported as their own cut |
| R5 | The `linear` arm confounds parameterization with parameter count | declared; the arm is diagnostic, and a positive result would be a reason to test the two separately, not to ship it |
| R6 | Scope creep into fixing what A finds | A and B are measurements; every fix is gated on them |

## Out of scope

Building the Laplace-marginal estimator (retired above, with its preview recorded); changing the
production covariance index set (~45 CPU-hours to re-run the pooled grid, for a change the evidence
says would worsen width and `coverage_50`); `trust-constr` or any optimizer change until B says
whether convergence is the problem; re-scoring the benchmark; re-releasing a series; Step 4, which
stays held.

## Deviations from the plan as approved

### D1 — the whole-vector path integral was replaced, twice

The plan's part A proposed integrated gradients along the straight path between the two fits. Two
things were wrong with it, both found by running it.

**Its block split is path-dependent**, so it is the wrong instrument for "how much of this is
drift": it attributed **−294,124** nats to `zeta` and **+1,505,887** to the thresholds, which says
more about the straight line than about the model. Replaced by an exact 2×2 factorial over
(levels, zeta), four evaluations and no path.

**And its quadrature would not close.** The plan required 1e-6; a 16-node rule left 1.2% and a
composite 4×8 rule 0.76%. The cause is not the acuity clip — zero slots are clipped anywhere along
the path — but the many small kinks `jnp.clip(p, 1e-9, 1 - 1e-9)` makes in the conditional kernel as
rows move in and out of it. Replaced by **leave-one-observer-out**, which is exact, needs no
quadrature, and answers "which observers" directly. It also turns out to be nearly additive (the
per-observer losses sum to 100–104% of the leg), which is itself a finding.

Verification criterion 2 ("the decomposition closes to 1e-6") is therefore **retired**, and the
factorial's exactness replaces it.

### D2 — the `linear` arm needed three fixes before it could be read

Each was caught by the convergence gate rather than by inspection, and the first is the worst:

1. **Its prior and block indices never landed.** A patch script aborted on its first edit and the
   two later ones silently did not run, so the arm fitted an *unpenalized* trend while the spectrum
   measured the 124 `zeta` entries it no longer used. Visible only because `n_drift_parameters` read
   124 where it should have read 30.
2. **`initial_parameters` started the trend at `DRIFT_LOG_SIGMA_MEAN = -2.0`** — correct for a log
   scale, absurd for a rate, and it opened every career at −2 in log acuity per year.
3. **`TREND_BOUND` was ±2 on a standardized parameter**, i.e. two sigma. L-BFGS-B sat on it and
   reported `CONVERGENCE: NORM OF PROJECTED GRADIENT` while the raw drift-block gradient stood at
   **41**. A bound a parameter can legitimately reach is a pin.

The trend was also made **non-centred** (`trend = scale * tau`, `tau ~ N(0,1)`) so that both arms
carry a unit prior on a standardized parameter and their gradients are comparable — which is what
makes comparing them fair, not only what makes them converge.

Even after all three, only **9 of 20** `linear` cells cleared the gate, so the arm is reported and
not relied on. The `walk` arm, on which the rule is read, cleared **20 of 20**.

### D3 — "null" is not a safe label in a CSV

The world was called `null`, and `pandas.read_csv` reads a bare `null` as a missing value, which
turned that column into NaN the first time the cells were summarised. Renamed `no-drift`.

### D4 — a finding about the generator, recorded as a test

`simulate_matched_network` builds its walk as `cumsum(steps)[years]` with `years[0] == 0`, so an
observer's **first** observing year already carries `steps[0]`. `true_threshold_msh` is therefore the
pre-walk base and *not* the realized career start whenever drift is on. Pinned by
`test_the_simulator_records_the_acuity_it_actually_used` rather than left as a comment.

## Approval

Approved 2026-11-29 (PI, in session). Two choices made before any measurement: **redirect** away from
the Laplace build to localizing the gain and testing it at a reachable mode, and **include** the
structural `linear` arm as a third comparison rather than holding it as a fallback.
