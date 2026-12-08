# Step 3 — out-of-band plan: prove the drift signal is real, refit the curve, test its shape

- Raised: 2026-12-04, out of band against `step-3-marginal-scale`
- Approved: PI, 2026-12-04
- Outcome: [report 14 §11](../results/step-3-14-the-drift-scale.md#11-does-observer-drift-happen-at-all-added-2026-12-04)
  (Stage 0) and [report 15](../results/step-3-15-the-drift-shape.md) (Stages A and B1)
- **This is the plan as approved, kept unedited.** Where it was wrong, the reports say so: Stage 0's
  `fixed` cohort as specified here controls the edge *set* and not each edge's *weight*, which the
  planted artifact caught and the implementation fixed; and the "cliff" between −3 and −5 that
  motivated G1 turned out to be an artifact of having no arms in the gap.

## Stage 0 — does observer drift happen at all? (first, cheap, and it gates everything below)

**PI challenge, 2026-12-04: "We have spent a lot of energy on this drift. Do we have observational
evidence that it happens?"** One piece, and it has an untested confound.

*The evidence.* If no observer drifted, `R_e(y)` would be a constant plus counting noise and `V(τ)`
would be **flat** at `2σ²_white`. It rises 0.0165 → 0.0459 across lags 1–13 — nearly triple — from an
intercept (0.0167) that matches the Poisson floor predicted independently from the counts (0.0182),
with a positive slope in all 48 variants.

*The confound, which report 14 asserted rather than tested.* `V(τ)` pools over (edge, year) pairs and
the pair count falls **37,410 → 20,298 inside the fitted range**, so the *edge population changes
with lag*: long lags are reachable only by long-lived pairs. If those pairs carry higher ratio
variance for non-drift reasons, `V` rises with no drift at all. Report 14 flagged this past lag 20
and treated 1–13 as safe **without testing it**.

*The test.* Add `cohort="fixed"` to `graph/drift_variogram.variogram()`: restrict to edges whose span
≥ `max_lag`, so the edge set is **identical at every lag** and composition cannot manufacture a
slope. Re-run the headline configuration only (not the 48-cell sweep) — minutes, no GPU.

**G0, pre-committed.** *Instrument:* the cohort variogram's bootstrap over edges, the machinery
already in `bootstrap_sigma()`. *Bars:* (a) the cohort slope's 95% CI **excludes zero** — drift
exists; (b) the cohort `μ_σ` is within **±0.30** of the pooled −3.42 — the measurement is not a
composition artifact. The ±0.30 is the half-range of the 48-variant spread [−3.83, −3.24] we already
publish, not a number invented here (ADR-012 rule 2).
*If (a) fails:* there is no evidence of drift in the real record, report 14's central claim is
withdrawn, and Stages A–C are cancelled — that becomes the finding and the work stops there.
*If (a) passes and (b) fails:* the measurement stands as evidence drift exists but not at the quoted
scale; the declared −3.4 reverts to a reported range and Stage A runs with the gate widened to it.

**Two things to record in the same pass, both checked and both negative.**

- The one independent real-record check in the project points the *other* way and is not currently
  cited anywhere near the drift claim: `raw-data-renovation.md:152` gives KMAS/network **0.825 ±
  0.062** and SWPC/network **0.734 ± 0.100** over 15 years — *"a near-constant multiplicative offset,
  stable through a complete solar cycle."* At σ = 0.033/yr a 15-year walk is ~13%, inside that
  scatter, so it does not refute the measurement; it belongs beside it either way.
- **The record carries no break metadata at all.** `data/raw/gn_database_v1.3/gn_v13_observers.parquet`
  is 776 rows of `STATION, INITIAL, FINAL, TOT_OBS, OBSERVER, changed_in_v13` — no instrument or
  break column. `build_inputs(metadata=None)` is the default and `run_network_calibration.py` never
  passes it, so `BREAK_SCALE` has **never fired on a real run**. The sunspot literature's strongest
  drift evidence is for abrupt discontinuities (Wolf→Wolfer, Waldmeier), and that mechanism cannot be
  switched on without new raw data. Step 4 should learn this here, not later.

---

## Context

Report 14 (committed `07985db`) measured the drift scale from overlapping observer pairs at
`μ_σ = −3.42` and moved the declared default from −2.0 to **−3.4**. That change created two gaps,
both of which have to close before Step 4 can be planned.

**1. The declaration invalidated the arms that justified it.** Changing `DRIFT_LOG_SIGMA_MEAN` moved
the source digest `b2f9bb11e6 → b901fb3b41`, so every arm behind report 14 is now at a dead code
state. This is not a formality: `run_drift_spectrum_experiment.arm_staleness` *refuses* to reuse an
arm fitted at a different digest unless `--allow-stale` is passed (ADR-012 rule 3).

**2. The declared value sits in the one unmeasured region.** `d_eff` — how many of the drift block's
5,439 parameters the record constrains beyond the prior — falls monotonically with μ and then falls
off a cliff:

| μ_σ | 0 | −1.5 | −2 | −2.5 | −3 | **−3.4** | −5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `d_eff` | 4,730 | 4,492 | 4,234 | 3,904 | 3,395 | **never fitted** | **770** |

There is no arm anywhere between −3 and −5, and we have just put the declared value inside that gap.
We do not know whether −3.4 leaves the drift block working or already sliding into prior domination.
Separately, **the released configuration has never been run**: every series number in Step 3 came out
of a fit at μ = −2.

**3. And the PI asked a question Step 3 can still answer.** *Is observer drift random in either
direction, or always toward worse acuity?* In the model it is symmetric — `ζ ~ N(0,1)`, no mean term.
The variogram's shape agrees: fitting `V = a + bτ + cτ²` over lags 1–13 gives **`c < 0`** under all
three activity controls (−10% of `V(13)` with the controls on), where a per-observer trend requires
`c > 0`. But `drift_model="linear"` — the model's own directional hypothesis, one constant rate per
observer — **has never been fitted**: across every `meta.json` under `outputs/`, 14 runs are `walk`,
4 are `centred`, **0 are `linear`**. The two reasons were the defects fixed yesterday (unreachable
from the production runner; a silent no-op under a declared-scale sweep).

### PI decisions, taken before this plan was written

- **The 3× ordering gate is re-read at μ = −3.4, and the new reading is authoritative.** I argued
  against this and the PI decided otherwise; the plan executes that decision. Two things make it
  defensible and both are conditions of doing it: the bar and the arms are **pre-committed below,
  before any arm runs**, and the μ = −2 reading is **retained in the record** rather than deleted —
  "authoritative" means *this is the reading that governs the released configuration*, not *the
  earlier measurement did not happen*. Reports and the methods paper state that the gate was read at
  two declared values, with both results.
- **ADR-012 is superseded by ADR-013** rather than patched. Its rule-3 rationale cites a 0.5% device
  floor and a ~1% drift spread; the floor is 6.70%, the spread 68%, and same-device refit noise
  9.28%. The rule is right and its stated reason is 13× too small.

---

## Stage A — the drift curve and the ordering, at one live code state

**Runs only if G0 passes.** 13 arms, one digest, one device, ~35 min wall sharded over two cards. Each arm is ~200 s
(measured: `outputs/step3/drift_scale_range/*/progress.json`).

| family | arms |
|---|---|
| drift curve | `mu-5`, **`mu-4`**, **`mu-3.5`**, `repaired-settled` (= −3.4, the new centre), `mu-3`, `mu-2.5`, `mu-2`, `mu-1.5`, `mu-0` |
| fingerprint | `w-0`, `w-0.5`, `w-2` |
| drift shape | **`linear-3.4`** (Stage B1) |

`mu-4` and `mu-3.5` are new; `mu-3.5` and `mu-2` were added to the registry yesterday but never
fitted. Both sweeps cross at `repaired-settled`, which is the property `SENSITIVITY_ORDERING`
exists to guarantee.

```bash
python scripts/run_drift_spectrum_experiment.py \
  --arms mu-5 mu-4 mu-3.5 repaired-settled mu-3 mu-2.5 mu-2 mu-1.5 mu-0 w-0 w-0.5 w-2 linear-3.4 \
  --force --detach --gpus 1 2 --cores-per-shard 12 \
  --out outputs/step3/drift_scale_v2
```

### Pre-committed gates — stated now, before any arm runs (ADR-012 rules 1–3)

**G1 — is the declared value on the shoulder or the cliff?**
*Instrument:* `spectrum_d_eff`, which ranges 770–4,730 across the existing sweep and agrees between
devices to 0.005% (`step3_device_probe.csv`). *Bar:* `d_eff(−3.4) ≥ 0.80 × d_eff(−3)`, both arms
fitted in this run. *Tolerance:* 0.20, taken from this script's own
`STABILITY_TOLERANCE = 0.20`, not invented here. *Expressible:* yes — at −3 the value is ~3,400 and
at −5 it is 770, so both pass and fail are far inside the instrument's range.
*If it fails:* the declaration is reported as sitting in the prior-dominated regime and −3.0 becomes
the recommended declared value instead, as the nearest fitted point on the shoulder.

**G2 — the 3× ordering, re-read at the new centre.**
*Arms:* `PRIOR_ARMS = (mu-5, repaired-settled, mu-0)` against
`(w-0, w-0.5, repaired-settled, w-2)`. *Statistic:* each family's spread `(max − min)/min`, then
fingerprint ÷ drift. *Bar:* ≥ 3×, unchanged from the original pre-commitment.
*Expressible:* yes — the published reading was 1.6× and the instrument resolved it.
*Recorded as:* the authoritative reading for the released configuration. The μ = −2 reading (68% /
106% / **1.6×, failed**) stays in reports 01, 13 and 14 and in `step3_sensitivity_ordering.csv`,
labelled as the reading at μ = −2. **Both outcomes are written down now:** if the new ratio is
≥ 3× the rule is met at μ = −3.4 and the reports say it was not met at μ = −2; if it is < 3× the
rule is not met at either value.

### Files

| path | change |
|---|---|
| `configs/step3_network.yaml` | add `-4.0` to the `drift_prior` sweep (`-3.5`, `-2.0` already added) |
| `scripts/run_drift_spectrum_experiment.py` | add `mu-4` to `ARMS`; add `mu-4`/`mu-3.5` to `DEFENSIBLE_ARMS`; add `"drift_model"` to `summarise()`'s row |
| `scripts/summarize_step3_runs.py` | reuse as-is → `docs/results/data/step3_drift_scale_v2.csv` |
| `scripts/make_step3_drift_reproducibility.py` | already matches on `drift_mu`, not arm name — no change |

---

## Stage B — is the drift directional?

### B1. Fit the directional model on the real record (ready today, 1 arm)

Everything `linear` needs is already wired and I verified each piece: `_unpack`
(`network.py:654`), `log_rate_ratio` (`:685`), `log_prior` (`:1017`), `initial_parameters`
(`:620`), and — the one I expected to be missing — **`drift_block_indices` (`:1951`) returns the
trend slice with unit prior curvature**, so `--drift-spectrum` and `--drift-settle` measure the
right parameters. The runner flag `--drift-model` landed yesterday.

The comparison is **controlled by construction**: `scale = σ/√career` makes the linear arm's total
career drift sd equal the walk's (`σ·√N`), and both carry a unit prior on a standardized parameter,
so the two arms have the same free parameter count and the same total drift allowed, differing only
in **shape**.

Add `("drift_shape", "drift_model")` to the sensitivity tuple list in
`scripts/run_network_calibration.py:105` — a one-line extension of an existing generic loop — plus a
`drift_shape: drift_model: ["linear"]` block in the config.

**What B1 may and may not claim.** ADR-007: no method is "better" without benchmark scores. B1 is a
**sensitivity** — *does the series depend on the drift shape?* — not a selection. Any evaluative
statement waits for B2.

### B2. A directional truth, so the answer can be calibrated

Two things are genuinely missing, and I confirmed both:

- **The generator only ever draws zero-mean steps.** `benchmark/observers.py:184`:
  `steps = rng.normal(0.0, drift_sigma * sqrt(gap_years))`. There is no directional world anywhere
  in the benchmark, so fitting `linear` against it tests misspecification in one direction only.
- **`projection.py` assumes a walk.** It writes `zeta` only (`:206–213`), so projecting a truth into
  a `linear` layout would yield a theta with **zero** drift. Synthetic recovery for `linear` does not
  currently exist.

The work, following the idiom the scenarios already use (`_scale_drift` at `scenarios.py:316` is
documented as "deliberately narrow" so a pair of worlds differs in exactly one thing):

1. `ObserverParams.drift_trend: float = 0.0` and a per-year mean on the steps. **Must leave every
   existing world bit-identical** — a test asserts byte equality of a regenerated S2 realization
   against the current one before anything else proceeds.
2. `_tilt_drift(params, rate)`, sibling to `_scale_drift`.
3. **Scenario S10** — S7's world with a per-observer linear trend whose total career drift matches
   S9's walk, so S10 : S9 is shape-against-shape at matched amplitude, exactly as S7 : S9 is
   amount-against-amount. Subject to the same `max_unrepresentable_share` generation check.
4. Extend `projection.py` to invert a linear truth into the trend slice when
   `layout.drift_model == "linear"`, with the existing round-trip assertion as the proof.

**G3 — recovery, with the bar set from the null's own spread.** Fit both `walk` and `linear` on
**S7** (no drift) and **S10** (planted trend). *Instrument:* regression slope of recovered
per-observer rate on planted rate. *Bar:* on S10 the linear arm's slope must exceed the **S7 null's
own 95th percentile across its two realizations**, computed and written down *before* S10 is fitted
— which is how rule 2 is satisfied without a bar pulled out of the air. Mirrors the existing
`random_walk_slope 0.5 / white_noise_slope 0.0` discrimination in
`step3_drift_absorption_walk.csv`.

**Stage B2 is separable.** If the generator work runs long, B1 plus the variogram curvature result
already answer the PI's question descriptively; B2 is what licenses an evaluative claim. Generation
time for a 1874–2026 two-realization world is unknown to me — **measure it before committing**, and
drop B2 to its own follow-up if it is not under an hour.

---

## Stage C — write it down

- **ADR-013**, superseding ADR-012. Same three rules with corrected numbers, plus two additions the
  last two days earned:
  - *a spread must clear the **same-device refit spread**, not only the cross-device floor* —
    9.28% measured against 6.70%, so the refit is the binding constraint and no one had priced it;
  - *when a model change forces a pre-committed gate to be re-read, the plan states beforehand which
    reading governs and both readings are retained* — the general form of the PI's decision above.
- **Report 15**, `docs/results/step-3-15-the-drift-shape.md`, figure-first: `f74` (the `d_eff`
  shoulder-vs-cliff curve with −3.4 marked) and `f75` (walk against linear: series, and recovery on
  S7/S10 if B2 runs). Both modes via `viz.style.save_both_modes`.
- **Report 14 gains a §5 entry and a banner for G0**, whatever it returns. If the cohort test passes,
  the "does drift happen at all" question is answered in the report that claims the measurement,
  with the KMAS/SWPC stability finding cited beside it and the absent break metadata recorded. If it
  fails, the banner is a withdrawal, not a qualifier.
- **Qualifiers** wherever the ordering is quoted — `step-3-01-results.md` §3 and §6, `step-3-13`
  (A1), `step-3-14` §3 and §8, `step-3-00-reading-guide.md`, `docs/05_roadmap/README.md` — each
  carrying *both* readings and which governs.
- **`scripts/check_step3_claims.py`**: G1, G2 and G3 as re-derivable checks (currently 120).

## Verification

0. **G0 first, and nothing else starts until it reports.** The fixed-cohort slope, its bootstrap CI
   and its `μ_σ` are committed to `docs/results/data/step3_overlap_drift_cohort.csv` and checked by
   `check_step3_claims.py` against both bars. A new synthetic test in `tests/test_drift_variogram.py`
   plants a *composition* artifact — edges whose variance rises with their span and no drift at all —
   and asserts the pooled estimator is fooled by it while the fixed-cohort estimator is not. Without
   that test G0 only shows agreement, not that it could have detected disagreement.
1. `arm_staleness` returns `None` for all 13 arms — i.e. one `source_sha256`, one `device_backend`,
   one `n_slots` — checked before any number is read off them.
2. G1, G2, G3 evaluated and recorded with their pre-committed bars, pass or fail.
3. The bit-identity test on an existing benchmark world passes **before** S10 is generated.
4. `python scripts/check_step3_claims.py` exits zero; every number in report 15 traces to a
   committed CSV.
5. `pytest` fast suite, `pytest -m slow` pinned with `taskset`, `ruff check .`, `ruff format .`.
6. `pytest tests/test_viz.py` — f74 and f75 embedded *and* captioned, both modes, under 400 kB.
7. Firewall: counts and reference areas only; `lineage.json` per arm shows no proxy or SILSO input,
   and KMAS keeps its single role (ADR-009).
8. `/proc/loadavg` and `nvidia-smi` consistent with the pinned cores and cards 1–2.

## Out of scope

- Step 3's **Fail** verdict, and any further attempt to reach a mode. Every arm here is unconverged
  (`mode_grad_max` 1e4–1e5) and is a sensitivity, not a released series.
- `NetCal-H` (0 of 102 cells) and A21's plumbing gap — the other two unmeasured criteria. Worth
  doing, not part of this.
- Re-scoring the full Step 2 benchmark for walk-against-linear. S7/S10 recovery is the claim this
  plan supports; a selection claim across all 102 cells is its own job.
- Changing `run_network_calibration.py`'s `cpu` default.
