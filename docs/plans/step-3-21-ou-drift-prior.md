# Step 3 — out-of-band plan: an Ornstein–Uhlenbeck drift prior, and the gates it has to clear

- Raised: 2026-12-08, out of band against Step 3 (**Fail**, verified 2026-11-26)
- Author: Claude Code session, 2026-12-08
- Status: **Approved** — PI, 2026-12-08. **Run and closed, 2026-12-08** — see the outcome below and
  the report at [`docs/results/step-3-21-the-ou-prior.md`](../results/step-3-21-the-ou-prior.md).
- Approval also settled the three open questions below: **(1)** if G-OU-1 passes, OU is **adopted
  officially** as the released model; **(2)** declared ℓ = **20 yr**, and **(3)** an OU-truth
  benchmark world follows as a separate plan. (2) and (3) are this plan's own recommendations,
  adopted with it — say so if either was meant otherwise.
- Relates to: [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) (gate design),
  [ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md) (measurements carry their space),
  [ADR-015](../06_decisions/ADR-015-per-observer-drift-scale.md) (proposed per-observer σ),
  [ADR-007](../06_decisions/ADR-007-benchmark-first-limiting-cases.md) (benchmark before claims)
- Prior reading: [report 14](../results/step-3-14-the-drift-scale.md) (the drift scale),
  [report 15](../results/step-3-15-the-drift-shape.md) (the drift shape),
  [report 17](../results/step-3-17-the-drift-conversion.md) (the conversion),
  [plan 15](step-3-15-drift-shape.md)

**Nothing in this plan runs until the PI marks it Approved.** The gates in "Pre-committed gates" are
committed by this document's existence, before any arm is fitted (ADR-013).

---

## Context

Step 3's status table names one blocker: **the re-run is blocked on the drift parameterization, and no fit at benchmark scale has reached a mode.** Five routes to one have closed — the 11× ridge repair does not carry from 30 observers to ~355 (2026-12-01); the marginalization route gives a drift scale that is identified but uninformative (2026-12-02, T2 = 1.00× against a 3× bar); the parameterization, re-centring and declared-scale routes are all read and spent. Every arm in the Step 3 drift sweep is unconverged at `mode_grad_max` 1e4–1e5.

The drift prior is a **random walk**, and a walk's prior precision is singular: it has one flat direction per career, pinned today only by forcing `drift = 0` at each career's first slot. This plan replaces it with an **Ornstein–Uhlenbeck (AR(1)) prior**, which is the same process with a finite correlation length `ℓ`. The walk is the `ℓ → ∞` limit, so it nests exactly and the change is a one-parameter generalization rather than a different model.

Three things make OU the right next intervention rather than a guess:

1. **The record already prefers it, and the preference was measured, not assumed.** Fitting the three candidate shapes to the committed overlap variogram (`docs/results/data/step3_overlap_drift_points.csv`, 1,506 edges) over the fitted lag range, weighted by pair count, gives:

   | covariate control | linear (walk) | quadratic (trend) | **OU (saturating)** | best |
   |---|---:|---:|---:|---|
   | `areas` | −43.56 | −47.01 | **−47.26** | OU |
   | `network` | −41.71 | −45.55 | **−45.85** | OU |
   | `none` | −19.11 | −36.90 | **−47.09** | OU |

   (AIC; lower is better.) The walk loses under all three controls. The quadratic ties OU on two of them but carries `c < 0` — report 15 §3's finding — which is a saturation *proxy* that turns over and goes negative at long lag. OU is the physical form of the same curvature. The variogram module's own docstring already records the finding without fitting it: *"observer acuity is not an unbounded walk at career length"* (`drift_variogram.py:91-108`).

2. **`ℓ` survives the conversion that voided the σ declaration.** Report 14 measured drift in log *count* and declared it into a log *threshold* constant; report 17 caught it and ADR-014 was written for it. That error cannot recur here: the count↔threshold elasticity rescales the variogram's *amplitude*, not its *lag axis*, so `ℓ` is invariant under it. It is the one drift quantity that transfers between spaces unchanged — including under the heterogeneous elasticity (0.03–1.2 across the detection table) that makes no scalar σ conversion exist.

3. **It regularizes exactly where the walk is worst, and the career distribution says so.** Median career is 4 years (p75 = 15, only 140 of 776 observers reach 20). A career much shorter than `ℓ` is indistinguishable from a walk, so OU changes nothing for most observers — but at `ℓ = 20` the 131 careers longer than `ℓ` carry **59% of all observer-years**. The regularization lands on the long, well-overlapped careers where the walk's flat direction is longest, and leaves the short ones alone.

**What this plan is not.** It is not a selection claim. ADR-007 requires benchmark scores before any method is called better, and none are run here. It is one sensitivity plus one conditioning gate.

---

## Design

### The parameterization, and why it costs almost nothing

Keep `ζ ~ N(0, I)` **exactly as it is** and change only how the trajectory accumulates. Per slot `k` within a career:

```
d_k = φ_k · d_{k−1} + σ · sqrt( (ℓ/2) · (1 − exp(−2·gap_k/ℓ)) ) · ζ_k ,    φ_k = exp(−gap_k/ℓ)
```

`σ` is the existing declared `DRIFT_SIGMA = exp(DRIFT_LOG_SIGMA_MEAN)`, unchanged in meaning: the per-√year innovation scale. As `ℓ → ∞`, `φ → 1` and the innovation scale → `σ·√gap`, which is the current walk term for term.

**This keeps the single global `cumsum` the code already uses.** The recursion has a closed form that reuses `slot_elapsed_years` (which exists, added for the `linear` arm):

```
d = exp(−elapsed/ℓ) · ( cumsum(w) − cumsum(w)[run_start] + w[run_start] ) ,
w = exp(+elapsed/ℓ) · σ_k · ζ_k ,  w[run_start] = 0
```

I verified this against a sequential AR(1) scan at ℓ ∈ {5, 20, 10⁶}, exact and approximate innovation scales: **max |scan − closed form| = 4.2e-17**. Nesting: `max |OU(ℓ=10⁹) − walk| = 6.5e-9`, i.e. the O(1/ℓ) truncation and nothing else. `elapsed` resets to zero at each career start, so the run-start subtraction still isolates each career, and `exp(+elapsed/ℓ)` tops out at `exp(90/10) ≈ 8.1e3` — no overflow in float64.

**The consequence that makes this cheap: the prior does not move.** `log_prior`'s drift term stays `−0.5·Σ ζ²` over free slots (`network.py:1019-1021`) verbatim, and `drift_block_indices` returns `prior_diagonal = ones` (`:1946-1948`) verbatim. Every downstream assumption of an exactly-diagonal, exactly-unit prior therefore survives untouched — `prior_whitened_spectrum`'s elementwise whitening (`composite.py:979-980`), `_marginal_drift_block`'s commuting-Schur argument (`network.py:2051-2071`), `confounding.py`'s broadcast, and the hard guard at `godambe_drift.py:293-300` that refuses a non-unit diagonal. **OU joins the `walk`/`centred` branch everywhere except `log_rate_ratio`.** This is the whole reason to do OU before the rank-truncation route, which breaks that assumption in roughly ten places.

### Amplitude, handled explicitly

At fixed σ, OU shortens long careers. Slot-weighted career-end drift sd, declared σ = exp(−2.5) = 0.0821:

| ℓ | 10 | 15 | **20** | 25 | 40 | ∞ (walk) |
|---|---:|---:|---:|---:|---:|---:|
| career-end sd | 0.173 | 0.205 | **0.230** | 0.249 | 0.288 | 0.409 |
| ratio to walk | 0.424 | 0.503 | **0.562** | 0.609 | 0.704 | 1.000 |
| σ-match factor | 2.361 | 1.989 | **1.779** | 1.642 | 1.420 | 1.000 |

So an ℓ sweep moves **shape and amount together** — the confound that made report 15's `linear` arm unreadable (101% series move at an eighth of the parameters). Two things handle it, both pre-committed: the primary sweep runs at the declared σ so that ℓ=∞ is bit-identical to today's walk, and one control arm runs at **ℓ = 20, μ_σ = −1.92** (σ × 1.779), which matches the walk's slot-weighted career-end amplitude. Every table row carries its implied amplitude so shape and amount read separately.

### Arms

Ten arms, one batch, one `source_sha256`, one device, **12 cores per shard** (recorded here, as ADR-013 rule 3 requires; matches report 15's batch so the numbers are comparable). ~200 s per arm measured → ≈ 33 min wall sharded over two cards.

| arm | ℓ (yr) | μ_σ | purpose |
|---|---:|---:|---|
| `ou-10` | 10 | −2.5 | below the variogram's lower bound — rule 1's nearest expressible fail |
| `ou-15` | 15 | −2.5 | sweep |
| `ou-20` | 20 | −2.5 | **the candidate centre** |
| `ou-25` | 25 | −2.5 | sweep (the variogram's RSS minimum) |
| `ou-40` | 40 | −2.5 | sweep |
| `ou-inf` | 1e12 | −2.5 | the nesting arm; must reproduce `walk-control` |
| `ou-20-matched` | 20 | −1.92 | amplitude-matched control |
| `walk-control` | — | −2.5 | co-fitted incumbent; the rule-3 reference for every comparison |
| `walk-refit` | — | −2.5 | second fit of `walk-control` — this batch's own refit floor |
| `ou-20-refit` | 20 | −2.5 | second fit of `ou-20` — the OU refit floor |

The two refit arms are not optional. `make_step3_drift_reproducibility.py:88-90` skips pairs whose `drift_model` differs, so an OU arm contributes nothing to the published refit floor; ADR-013 rule 4 requires a spread to clear a refit before it is read as a measurement, and this batch has to supply its own.

Arms follow the `linear-3.4` precedent in `run_drift_spectrum_experiment.py:142` — a config-generated run name plus a `--drift-model ou` CLI overlay.

### The batch, as one command

```bash
cd /d0/amunozj/git_repos/GN_Next_Gen
conda activate gn-next-gen          # the GPU env, and the only one built on this box
python scripts/run_drift_spectrum_experiment.py \
  --arms ou-walk-control ou-walk-refit ou-inf ou-10 ou-15 ou-20 \
         ou-20-refit ou-25 ou-40 ou-20-matched \
  --force --detach --gpus 1 2 --cores-per-shard 12 \
  --out outputs/step3/ou_prior
```

If `conda activate` fails with *"your shell has not been properly configured"* — which is what a
non-interactive or freshly-spawned shell gives — initialise it first and then activate:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gn-next-gen
```

Three things about that command are load-bearing, not decoration:

- **`--force` is required.** `is_done` keys on the uncertainty dict, not on the drift model, so
  without it every OU arm would be counted finished by a walk fit already on disk and the batch
  would return the walk ten times. `run_network_calibration.py:566-569` says so in its own comment.
- **`--cores-per-shard 12` is ADR-013 rule 3**, which the plan has to record because
  `arm_staleness` checks the code state and the device but *not* the core count. Twelve matches
  report 15's batch, so these arms are comparable with it.
- **The machine is shared.** Two cards and twelve cores per shard is the budget; check
  `/proc/loadavg` and `nvidia-smi` before adding anything beside it.

---

## Pre-committed gates

Stated before any arm runs, per ADR-013. Each names its instrument, its bar's derivation, its expressibility, and what happens on failure.

### G-OU-0 — exact nesting (correctness; a unit test, not a fit)

*Instrument:* `max |drift_ou(ℓ=1e12) − drift_walk|` at one θ on a benchmark layout, in `tests/test_network_model.py`.
*Bar:* `< 1e-9` in log acuity — the same tolerance `test_the_projection_round_trips_through_the_model` already uses.
*Expressible:* measured 6.5e-9 at ℓ=1e9 on a toy, so ~6.5e-12 at ℓ=1e12; pass and fail both well inside float64.
*If it fails:* the implementation is wrong. Nothing else in this plan is read, and no arm runs.

### G-OU-1 — conditioning at matched flexibility (the gate the change exists for)

*Instrument:* `mode_grad_max`, from `summarize_step3_runs.py`, co-fitted in one batch.
*Invariance (rule 2, second clause):* read **only at `spectrum_d_eff ≥ 2,700`**. OU is expected to reduce flexibility, and a gradient bought by allowing less drift is not the claim; 2,700 is the floor report 15's G1 already used.
*Bar:* OU's `mode_grad_max` ≤ (minimum `mode_grad_max` over co-fitted **walk** arms with `spectrum_d_eff ≥ 2,700`) **÷ 1.924**.
*Tolerance derivation (rule 2, first clause):* 1.924× is the measured spread of `mode_grad_max` across arms differing only in a non-drift axis — the `w-*` fingerprint family in `step3_drift_scale_v2.csv`: 24,687 / 25,273 / 43,661 / 47,491, so max/min = 1.924. The bar is "beat the best comparable walk by more than this instrument's own nuisance-axis noise."
*Expressible:* on the committed table the reference would be 30,223 (`mu-3`), giving a bar of **15,711**; the instrument spans 7,208–265,514 across committed arms, so both pass and fail lie inside its range.
*If it fails:* OU does not fix conditioning at matched flexibility. Reported as a **bound**, not as a refutation of OU, and the recommendation reverts to the KL/DCT rank-truncation route (K=3–4 captures 93–95% of the walk's variance at 22–27% of the parameters), which gets its own plan.

### G-OU-2 — the null, with the ADR-015 trap named. Both conditions required.

*Instrument:* `analyse_drift_absorption.py` — `walk_signature`'s `loglog_slope` and `recovery`'s `attenuation`, on the existing five-rung ladder **S7(0) / S11(0.25) / S12(0.5) / S13(1.0) / S9(1.75)**, already on disk, no generation needed.

**(a) Null.** On S7 — `drift_sigma = 0` and no breaks — the OU arm's invented drift range must not exceed the co-fitted walk arm's by more than the **3.24%** same-core refit floor (ADR-013 rule 4). Committed walk reference: S7 `loglog_slope` = 0.603.

**(b) Separation — the anti-trap.** The OU arm's `attenuation` regressed across the planted ladder must be **≥ 0.40**, which is `RECOVERY_SIGNAL`, already declared at `analyse_drift_absorption.py:55` and not invented here.

**A pass on (a) with a fail on (b) is recorded as a FAIL**, by name. That is the `centred` failure mode ADR-015 names: a parameterization that passes a null by switching the drift block off, which *looks* like a pass. The 283 `d_eff` of report 15's `linear` arm is what that looks like in practice.

*Expressible:* the ladder spans planted σ from 0 to 1.75× the population draw, `attenuation` is an unbounded least-squares slope, and 0.40 sits well inside. Stated explicitly because this is where T2 failed: its 3× bar could not be reached on its own grid, whose top node capped the ratio at 2.23×.
*If (a) fails:* OU invents drift the walk does not; the route closes. *If (b) fails:* OU buys its conditioning by refusing to fit drift at all; the route closes.

### G-OU-3 — the ℓ sensitivity (reported, not gated)

*Instrument:* series mean across `ou-10 … ou-40`, against the σ-sweep's **59.90%** (report 15 §2) and the refit floors **3.24% / 9.28%**.
*Three readings, all written down now:* above 59.90%, `ℓ` is a declared constant at least as consequential as σ and needs its own ADR before Step 4; below 3.24%, it is reported as not resolvable by the series and OU is adopted or not on G-OU-1 alone; between, it is a **bound**, per rule 4.
*No selection claim either way* (ADR-007). This is a sensitivity, not a score.

### G-OU-4 — the variogram's own reading of ℓ (model-free, no fit)

*Instrument:* a new saturating fit in `drift_variogram`, with a bootstrap over edges reusing `bootstrap_sigma`'s machinery.
*Bar:* the fitted ℓ̂'s 95% bootstrap interval must **exclude ℓ ≤ 10**. That is the only claim the data supports: my weighted-RSS profile (covariate `areas`, fitted range) reads 6.257× the minimum at ℓ=5, 1.854× at 10, 1.324× at 13, 1.020× at 20, **1.000× at 25**, 1.070× at 40, 1.263× at 100.
*Expressible:* yes — ℓ=10 sits at 1.854× the minimum, far outside a 95% interval that contains 20–40.
*Stated limitation, pre-committed:* **the variogram bounds ℓ from below and not from above.** ℓ=100 is only 1.26× worse than ℓ=25. ℓ is therefore a *declared* constant with a measured lower bound, never a measured value — this is said now so it cannot later be read as a measurement, which is exactly how the −3.4 declaration went wrong.
*If it fails:* the record does not support a finite correlation length; the record-based motivation is withdrawn and the ℓ sweep is reported purely as a regularization sensitivity.

---

## Outcome (2026-12-08, after the batch)

Ten arms ran in one batch at commit `836033a`, one `source_sha256`, one device, 12 cores per shard,
no failures.

| gate | verdict | reading |
|---|---|---|
| G-OU-0 | **pass** | 11 unit tests; at scale `ou-inf` reproduces the walk to 0.773%, inside the 2.35% walk refit floor |
| G-OU-1 | **fail** | candidate ℓ=20 at 9.59× the bar; best arm ℓ=40 misses by 0.02%, inside the 2.700× OU refit spread |
| G-OU-2 | **blocked** | `run_benchmark_truth.py` not generalized; deliberately not half-wired |
| G-OU-3 | **bound** | ℓ moves the series mean 44.92%, between the 2.20% refit floor and the σ sweep's 59.90% |
| G-OU-4 | **pass** | 95% CI for ℓ̂ excludes ≤ 10 yr under both activity controls (areas [19.9, 40], network [15, 30]) |

**G-OU-1 failed, so the adoption section below never triggered.** Nothing is superseded; the released
model stays the walk. The recommendation reverts to this plan's own pre-committed fallback, the KL/DCT
rank-truncation route, which needs its own plan.

The section that follows is kept verbatim as the pre-commitment it was, not as work to do.

**Two deviations from the plan body below, both recorded rather than quietly absorbed.** The figure
codes `f76`/`f77` named under "Files" were **already taken** (`f76_netcalh_coverage`,
`f77_drift_elasticity`); the figures shipped as **`f99_drift_correlation_length`** and
**`f100_ou_conditioning`**. And `f100`'s right panel draws the ℓ sensitivity (G-OU-3) rather than the
ladder recovery the plan specified, because G-OU-2 is blocked and there is no ladder result to draw.

---

## Adoption, if G-OU-1 passes (ADR-013 rule 5, pre-committed before any arm runs)

The PI decided at approval that a passing G-OU-1 **adopts OU officially** as the released drift
model. Rule 5 requires the consequences stated beforehand, so they are stated here and not after the
reading is on the screen.

**What "adopted" means, and what it does not.** It means *this is the model that describes the
configuration we release*. It does **not** mean the walk readings did not happen. Every existing
Step 3 number stays in the record as a reading at the walk, labelled with the model it was read at —
the same treatment the 3× ordering rule got when it was read at μ = −2 and re-read at μ = −3.4.
Nothing is deleted and nothing is silently re-pointed.

**The mechanism, and it is not optional work.** On adoption, each report that quotes a
drift-dependent number gains a **dated banner** naming the walk as the model its readings were taken
at, in the style the Step 3 reports already use. The affected set, to be confirmed against
`check_step3_claims.py`'s CSV list at the time:

| report | what it quotes that becomes a walk reading |
|---|---|
| [01 surviving claims](../results/step-3-01-results.md) | §3 and §6, the sensitivity ordering |
| [05](../results/step-3-05-drift-spectrum.md), [06](../results/step-3-06-ridge-removal.md), [08](../results/step-3-08-drift-recovery.md) | the drift spectrum, the ridge removal, the recovery slopes |
| [10](../results/step-3-10-the-ridge.md), [11](../results/step-3-11-the-ridge-at-scale.md), [12](../results/step-3-12-the-marginal-scale.md) | the ridge geometry and the marginal route's closure |
| [14](../results/step-3-14-the-drift-scale.md), [15](../results/step-3-15-the-drift-shape.md), [17](../results/step-3-17-the-drift-conversion.md) | the scale, the shape, the conversion |
| [18](../results/step-3-18-the-all-method-scorecard.md), [19](../results/step-3-19-the-period-card.md), [20](../results/step-3-20-the-covariance-pair.md) | every `NetCal` score, which was fitted under the walk |
| [00 reading guide](../results/step-3-00-reading-guide.md), [`docs/05_roadmap/README.md`](../05_roadmap/README.md) | the map and the status table |

**Three things adoption also requires, named now so they are not discovered later.**

- **A new ADR**, superseding nothing but declaring `DRIFT_LOG_ELL_MEAN` the way `DRIFT_LOG_SIGMA_MEAN`
  is declared — with its provenance, its measured *lower* bound, and the explicit statement that the
  variogram does not bound it from above.
- **The benchmark scores are walk scores.** Reports 18–20 score `NetCal` on 51 worlds fitted under
  the walk. Adoption does **not** re-score them, and no claim that OU scores better may be made until
  they are re-run (ADR-007). The scorecard's banner says exactly this.
- **`DRIFT_SIGMA` keeps its meaning and its measurement.** OU changes the accumulation, not the
  innovation scale, so reports 14 and 17's σ work is not invalidated by adoption — only re-read at a
  model where the same σ produces less total career drift, which the amplitude table above quantifies.

**If G-OU-1 fails, none of this fires.** The walk stays released, the OU arms are reported as a
sensitivity, and the route reverts to KL/DCT truncation.

---

## Files

| path | change |
|---|---|
| `src/gn_next_gen/models/network.py` | `DRIFT_MODELS += "ou"` (`:515`); new declared `DRIFT_LOG_ELL_MEAN` near `:151`; `make_static` gains `drift_log_ell` and stores `slot_gap` + `drift_ell` (`:1050`, `:1153`); the OU branch in `log_rate_ratio` (`:778`); `calibrate_network` gains the kwarg and persists it to meta. **`log_prior`, `drift_block_indices`, `initial_parameters`, `parameter_bounds`: OU joins the existing walk branch — no new logic.** |
| `src/gn_next_gen/baselines/netcal.py` | `drift_log_ell` in **four** places — two signatures (`:154`, `:236`) and two explicit forwards (`:189`, `:300`) — per that file's own `**_kwargs` warning at `:295-299`. |
| `src/gn_next_gen/benchmark/projection.py` | OU branch for the level anchor (`:204`) and the innovation rule `ζ = (d_t − φ·d_{t−1})/σ_t` in place of `np.diff` (`:195-216`), with `σ` rebuilt from the OU scale (`:168`). |
| `src/gn_next_gen/graph/drift_variogram.py` | new `saturating_fit()` beside `quadratic_share()` (`:464`), same `(controlled, *, column, max_lag, cohort)` signature, honouring the `cohort=="fixed"` equal-weight branch; a sibling bootstrap for ℓ. `drift_conversion.match_scale` (`:589`) is the existing non-linear-scan template. |
| `configs/step3_network.yaml` | `sensitivities.drift_prior.drift_log_ell: [...]`; declared default beside `drift_log_sigma_mean` (`:70`) with the same provenance comment discipline. |
| `scripts/run_network_calibration.py` | `--drift-ell`; `("drift_prior", "drift_log_ell")` in the sensitivity tuple list (`:104-109`); the hand-enumerated `--drift-model` help text (`:496-500`) gains the fifth name. |
| `scripts/run_drift_spectrum_experiment.py` | the ten arms in `ARMS` (`:77`); `drift_ell` in `summarise()`'s row (`:495`). |
| `scripts/run_benchmark_truth.py` | **Bigger than this plan estimated — not done, and G-OU-2 is blocked on it.** The plan assumed its hardcoded `choices=("walk", "centred")` (`:761`) needed one more name. It does not: the whole arm is centred-specific — `run_world_centred` (`:388`), `CENTRED_SUMMARY` (`:73`), `comparison_centred.json` (`:404`), and a pre-committed rule keyed to the centred arm (`:86-99`). An OU arm needs that machinery generalized, which is its own change. The property that would license the cheap version is now established and tested: a frozen OU block is **bit-identical** to a frozen walk, so an OU arm could reuse the walk's persisted `pinned` fit as its null rather than refitting one. |
| `scripts/check_step3_claims.py` | a `check_drift_ou` group following `check_drift_scale_v2` (`:703`): the rule-3 preamble (one digest, one device, one `n_slots`), a `READ_AT` literal pin, and G-OU-0…4 as re-derivable checks. |
| `src/gn_next_gen/viz/network.py` | `:3708` hardcodes `("walk", "linear")`; extend for f76/f77. |
| `scripts/summarize_step3_runs.py` | **The plan was wrong here.** It said no change: the file is arm-agnostic and already carries `drift_model`, so the arms looked covered. But `META_COLUMNS` has no `drift_ell_years`, and this is the script that writes the very table G-OU-1 and G-OU-3 are read off — so the six length arms would have arrived indistinguishable, and the sweep would have been read off arm names rather than off the model fitted. Added, renamed to `drift_ell` beside `drift_mu`. |
| `scripts/make_step3_drift_reproducibility.py` | **no change** — matches on `drift_mu` and already skips pairs whose `drift_model` differs, which is why this batch carries its own refit arms. |

### Figures (deliverables, not afterthoughts)

- **f76** — left, the variogram's three candidate shapes over lags 1–13 with the OU fit and its bootstrap band; right, the weighted-RSS profile over ℓ with the G-OU-4 bar marked. Carries G-OU-4 and the "bounded below, not above" claim.
- **f77** — left, `mode_grad_max` against `spectrum_d_eff` for every arm with the G-OU-1 bar drawn; right, the ladder recovery, OU against the co-fitted walk, with the G-OU-2(b) bar. Carries G-OU-1 and G-OU-2.

Both via `viz.style.save_both_modes`, embedded **and** captioned in the report as plain Markdown light-variant images, under 400 kB, enforced by `tests/test_viz.py`.

---

## Tests

- `tests/test_network_model.py` — the OU trio, following the `centred` template (`:1299-1433`), which is the existing nesting/limit pattern: **nesting** (G-OU-0), **unit prior diagonal** on the drift block, **free-parameter count unchanged** from the walk. Plus two tripwires for the hazards this change actually has:
  - *silent walk fallthrough* — `ou(ℓ=20)` must differ from `walk` at the same θ. Adding `"ou"` to `DRIFT_MODELS` without every branch makes it behave as the walk, which is what `test_an_unknown_drift_model_is_refused` (`:1434`) exists to warn about.
  - *the `**_kwargs` swallow* — two OU fits at different ℓ routed through `netcal.fit_netcal` must produce different series. A kwarg added to a signature but not its forward is accepted and ignored.
  - overflow: assert `exp(max(elapsed)/ℓ_min)` stays finite and below 1e6 on the real slot grid.
- `tests/test_benchmark_projection.py` — OU round-trip to `round_trip_max_abs < 1e-9`, and the flat-world null (`:85`) under the OU layout. **Note for the PI:** `theta_from_truth` has no `linear` branch either, so it is already silently wrong for that arm. Flagged, not fixed — out of scope here.
- `tests/test_drift_variogram.py` — walk-vs-OU as a third shape on the discriminant block (`:234-298`): a simulated OU pair-world must read low `quadratic_share` *and* a finite saturating ℓ̂, where a walk reads a diverging one.
- Fast suite stays under its current budget; the ladder analysis is `pytest -m slow`, pinned with `taskset`.

---

## Verification

1. **G-OU-0 first.** It is a unit test, runs in seconds, and nothing else starts until it passes.
2. `arm_staleness` returns `None` for all ten arms — one `source_sha256`, one `device_backend`, one `n_slots` — checked before any number is read.
3. G-OU-1 … G-OU-4 evaluated and recorded against their pre-committed bars, pass or fail, each traced to a committed CSV under `docs/results/data/`. **G-OU-2 additionally needs the benchmark-truth arm generalized first** — see the `run_benchmark_truth.py` row above.
4. `python scripts/check_step3_claims.py` exits zero; every number in the report traces to a committed CSV.
5. `pytest` fast suite; `pytest -m slow` pinned with `taskset`; `ruff check .` and `ruff format .`.
6. `pytest tests/test_viz.py` — f76 and f77 embedded *and* captioned, both modes, under 400 kB.
7. **Firewall (ADR-002):** counts and reference areas only; `lineage.json` per arm shows no proxy, isotope, aurora or SILSO input, and KMAS keeps its single role (ADR-009).
8. `/proc/loadavg` and `nvidia-smi` consistent with 12 cores per shard and the two cards named in the run log.
9. Report `docs/results/step-3-21-the-ou-prior.md`, figure-first and self-contained, verdict in the first two sentences with the number in it.

---

## Compute and data

~200 s per arm measured on GPU at `n_slots = 5,985` / 508 observers; ten arms ≈ 33 min wall sharded over two cards at 12 cores per shard. No new raw data, no `MANIFEST.csv` row. The benchmark ladder is already generated.

---

## Risks

| risk | how it shows | fallback |
|---|---|---|
| OU reduces `mode_grad_max` only by allowing less drift | G-OU-1 fails at the `d_eff ≥ 2,700` floor, or passes only below it | Reported as a bound; route reverts to KL/DCT truncation |
| OU passes the null by not fitting drift | G-OU-2(b) `attenuation` < 0.40 with (a) passing | Recorded as a FAIL by the ADR-015 name, not a pass |
| `ℓ` unidentified, sweep uninformative | G-OU-3 spread below the 3.24% refit floor | Reported as not resolvable; OU judged on G-OU-1 alone |
| Silent walk fallthrough on a missed branch | `ou(ℓ=20) == walk` tripwire fails | Caught in the fast suite before any arm runs |
| `**_kwargs` swallows `drift_log_ell` | two-ℓ series-difference test fails | Caught in the fast suite |
| Arms compared across code states | `arm_staleness` returns `stale:` | `--force`, one batch, no `--allow-stale` |

**No generator change.** Nothing here touches `observers.py`, `scenarios.py` or `GENERATOR_VERSION`, so no world's `dataset_digest` moves and no committed benchmark score is invalidated.

---

## Questions, answered at approval (2026-12-08)

1. **If G-OU-1 passes, does OU become the released model, or stay a sensitivity arm until Step 4?**
   **Answered: adopted officially.** The supersession this triggers is specified in "Adoption, if
   G-OU-1 passes" above, pre-committed before any arm runs, as ADR-013 rule 5 requires.
2. **Declared ℓ, if adopted: 20 yr or 25 yr?** 25 is the variogram's RSS minimum; 20 is the lower edge of its flat region and the more conservative regularizer. I recommend **20**, but it is a declaration, not a measurement, and the choice is the PI's.
3. **Should an OU-truth world join the benchmark?** Every world today plants a walk, so OU would only ever be tested against a walk truth — the failure mode `docs/02_research/notes/intercalibration_homogenization.md:325` names, where a benchmark reusing the fitted model overstates performance. It is now cheap: generation measured at ~1 s per 1874–2026 realization (6 worlds in 5.5 s), and the drift-ladder precedent (`scenarios.py:273-274`) shows how to add it strictly additively, with no `GENERATOR_VERSION` bump and no existing digest moving. **Recommend yes, as a separate follow-up** rather than inside this plan, so the gates above stay readable.
