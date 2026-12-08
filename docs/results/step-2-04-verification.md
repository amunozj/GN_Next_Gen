# Step 2 verification: the blind benchmark of synthetic observers

- Reading order: [`step-2-00-reading-guide.md`](step-2-00-reading-guide.md) — this is report **04** of four
- Plan: [`docs/plans/step-2-plan.md`](../plans/step-2-plan.md) (approved 2026-11-22, with ten in-session decisions)
- Results under verification: [`step-2-03-blind-benchmark.md`](step-2-03-blind-benchmark.md)
- Branch / commit verified: `step-2-blind-benchmark` @ `be05087`, working tree clean
- Environment: conda env **`gn-next-gen`**; Python 3.12.16, JAX 0.12.1 on
  `[CudaDevice(0..3)]` (4× A100), NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, 64 cores
- Date: 2026-11-22

> **How this was run.** Every measurement below was re-taken from the committed
> code and the grid's own CSVs. Determinism was checked by regenerating into a
> scratch root; the A157 validation was re-run from scratch. Nothing here is
> copied from the implementation session's claims — and two of those claims
> turned out to be wrong (F1, F2).

## Verdict: **Pass with caveats**

> **Revised 2026-11-24, after four defects were found and the grid re-run.** The
> verdict and every criterion's pass/fail are unchanged. Three measured numbers in
> this document moved and are corrected in place: the coverage levels (A5), the
> grid's size (A1: 561 cells over 11 methods, not 459 over 9), and the structural
> ensemble's spread (A10). **The central claim of A5 changed direction for one
> method** — CEA17's intervals are close to nominal once the scorer aggregates a
> year correctly — which is recorded in §13.7 of
> [the results doc](step-2-03-blind-benchmark.md) rather than hidden by a silent edit.
> The plan is [`docs/plans/step-2-scorer-followups.md`](../plans/step-2-scorer-followups.md).

The benchmark works, the grid is complete and reproducible, and its central
claims hold on re-measurement. Three acceptance criteria do not pass as written.

1. **A8 fails.** The criterion asks that the linear methods *amplify* strong
   cycles on the real overlap graph. They do not: HoSc98 −0.023 and SvSc16 −0.061
   against a required positive. The *families still separate* cleanly, and the
   same five methods do agree in sign on A157's own setup (A7), so what fails is
   the transfer of the published sign to the overlap graph — a result, not a bug.
2. **A7 passes in half.** Sign agreement 5 of 5; the exclusion limits do not
   reproduce (HoSc98 73 msd against 31), for a cause measured in the catalogue.
3. **A9 fails.** Three of the five named published series, not five.
   *(Closed 2026-11-23 — both arrived and the table now carries eight series.
   See the addendum at the end of this document; the verdict above stands as
   what was true on 2026-11-22.)*

Two criteria are **mis-specified** rather than failed — the numbers they name are
not reachable by the design the same plan describes (F3, F4). And two statements
in the results doc were **wrong and are corrected here** (F1, F2).

## The six scenarios

Defined in code in [`src/gn_next_gen/benchmark/scenarios.py`](../../src/gn_next_gen/benchmark/scenarios.py)
(the `SCENARIOS` dict); which ones run, with how many worlds and from which seed, is
[`configs/step2_benchmark.yaml`](../../configs/step2_benchmark.yaml) and
[`configs/step2_baselines.yaml`](../../configs/step2_baselines.yaml) (S6).

| | What the world is | Span | Worlds | The one thing it changes |
|---|---|---|---|---|
| **S1** | **Modern sub-network** — the cheap scenario, for development and for enough worlds to pin interval coverage | 1874–2026 | 20 | only the span: the network is whatever observers the real calendars put after 1874 |
| **S2** | **The full network over the whole record** — the headline scenario, and the default for any claim that does not name a scenario | 1610–2026 | 10 | nothing; this is the reference world |
| **S3** | **Grand minimum** — the Maunder question | 1610–2026 | 10 | cycle amplitudes over **1645–1715 divided by 30**, imposed by deleting **whole groups**, never by shrinking areas, so every surviving group keeps its real area profile and lifetime |
| **S4** | **Synchronous-break stress** | 1610–2026 | 10 | one **era-wide acuity improvement in 1850** — log threshold −0.45 (thresholds × 0.64) added to **every** observer whose career spans it. Common-mode drift that looks exactly like real solar change, and the MULTITEST case where pairwise methods fail |
| **S5** | **Hay-style sampling-only** | 1610–2026 | 1 | **detection switched off**: perfect observers (no threshold, no drift, no seeing noise, no split/merge, no MNAR omission of spotless days) on the real calendars, so any residual bias is the sampling pattern and nothing else |
| **S6** | **Structural ensemble** | 1610–2026 | — (re-scores S2) | **no new world.** Each method's own free graph choices are perturbed one knob at a time over three of S2's worlds: `day_tolerance` 0/1/2/3/5, `min_overlap_days` 20/40/60/100/200, `min_distinct_values` 2/3/4/6/8. A structural ensemble perturbs the *method*, not the Sun |

S1–S5 are the **51 sealed worlds** (20 + 10 + 10 + 10 + 1) that every score in this
document is computed over. They share everything the table does not list: truth
replayed from real reference groups with their real areas and lifetimes, real
observing calendars (and therefore the real overlap graph) transplanted station by
station from the observation database — `gn_database_v1.3` plus the SWPC half of the
2026-10 extension, KMAS withheld because it serves as the reference areas here
(ADR-009) — keeping every station with at least 50 observing days in the window,
the reference observer (station 9001) present in the network but seeing **only its own
anchored epoch**, and the ADR-009 secondary anchoring `rgo_15_19` (RGO cycles 15–19).
Seeds are `20261122 + scenario offset + realization`, so changing one scenario's world
count never reshuffles another's worlds.

**How they are pooled.** Every pooled number in this report — the score table, the
coverage curve, the floor comparison, the yearly curve and the era table — is the
**scenario-balanced average over S2, S3 and S4**, the three that share the full span
and therefore share an estimand. **S1 and S5 are scored and reported but never
pooled**: S1 is a different span and an easier world for every method that uses
the data, and S5, with detection switched off, is exact for some. **S2 and S3 are also reported on
their own, as the realism pair** (PI, 2026-11-26) — neither is the realistic world
alone, since S2 has no grand minimum where the real Sun had one and S3's is imposed
at a chosen depth. **The pair is a comparison, not a controlled experiment**: the two
scenarios use different seeds, so paired worlds differ in their truth draw and their
observer population as well as in the minimum, and a difference between them is only
attributable to the minimum if it survives the world-to-world spread *and* sits in
1645–1715, where the two actually differ. S4 is pooled but never called realistic. One statistic throughout:
the **mean** over the pooled worlds of a per-world score, never the median. The rule,
the three conventions it replaced and what moved are in
[`docs/plans/step-2-pooling-unification.md`](../plans/step-2-pooling-unification.md).

## Acceptance criteria

| Criterion | Measurement | Result | Pass? |
|---|---|---|---|
| Determinism: same config + seed → identical datasets | `generate_benchmark.py --check` regenerating S1–S5 into a scratch root, SHA-256 per file | **MATCH** on all five scenarios, every file | **Pass** |
| Scorer unit-tested on hand-made cases | `tests/test_scoring.py` | 15 passed. Nominal-coverage case within ±0.03 of 50/68/90/95; CRPS matches a 400,000-draw Monte-Carlo estimate to 2% | **Pass** |
| Every baseline scored on every scenario | `scores.csv` pivot | **561 cells**, 11 methods × 51 worlds, **0 empty combinations** | **Pass** (the "42 cells" arithmetic is wrong — F3) |
| A port reproduces legacy thresholds | Dropped by PI decision 7 | Deviation recorded in the plan; recovered `runcsvs/` parameters are in `docs/03_legacy/adfssn.md` | **Superseded** by A7 |
| **A1** Truth sealed from fitting code | AST import audit over `src/`, plus `tests/test_benchmark_blindness.py` | **0** imports of `benchmark.truth` from `baselines`, `models` or `inference`; 10 tests pass, including one proving the audit catches a planted leak | **Pass** |
| **A2** Truth carries real areas *and* real lifetimes | Two-sample KS of the generated truth against the donor survey | area **KS 0.0065** (verbatim era) and **0.0082** (resequenced); `obs_duration` **0.0016** and **0.0083**; threshold 0.05. D22-colliding ids absent | **Pass** |
| **A3** Real calendars and the real graph | Per-station day sets, synthetic against real | **0 of 466** stations report a day they never had. 63 match exactly; 388 are strict subsets — MNAR omission and blanket conversion remove days by design. Graph: 422 stations, 16,675 edges, 14 components (largest 383), 20 bridges | **Pass on substance**, criterion mis-worded (F4) |
| **A4** Generator ≠ Step 4's model, four ways | The misspecification table, each switchable | All four present: disk-censored real lifetimes (median 5, max 15 days), donor-cycle emergence, 46 observers with breaks and 456 with drift, 23 copiers. Nine switches on `ObserverParams` | **Pass** |
| **A5** Interval coverage for every baseline, stratified by era | Coverage at 50/68/90/95 | Finite for every cell whose method reports an interval (the two naive floors do not, by construction). Era stratification was a hand computation in this document until 2026-11-24; it is now `scoring.era_errors`, written to `era_scores.csv` and committed as `step2_era_errors.csv` (F5, results §5). Re-measured 2026-11-26 on the unified pool (S2–S4): CEA17 **0.591 / 0.872** at nominal 0.50 / 0.90, the chained three 0.371–0.404, UEA21 **0.090** (F8) | **Pass** |
| **A6** Hay sampling-only bias measured | Induced trend bias, bootstrapped | +0.0136 groups/century against a true 0.2865 (1610–); bootstrap sd falls 0.212 → 0.008 from 5 to 400 observers while the mean holds at +0.01 to +0.02 | **Pass**; range 5–400, not the planned 25–600 (only 467 observers exist) |
| **A7** Ports reproduce A157's published behaviour | `validate_against_a157.py`, re-run | **Sign: 5 of 5 agree.** HoSc98 −0.00157 and SvSc16 −0.00076 fall (99.2% and 90.8% of steps non-increasing); CEA17, UEA21, VHS24 at +0.0003 to +0.0006. **Exclusion limits: HoSc98 73 msd against their 31, CEA17 300 against 87** | **Partial** — sign passes, exclusion limits do not |
| **A8** A157's secular bias reproduces on the real graph | Cycle-amplitude slope, S2 | Linear **HoSc98 −0.023, SvSc16 −0.061** — the criterion requires positive. Non-parametric −0.218 to −0.412. Families separate strictly | **Fail as written** |
| **A9** Published GN series acquired | Folder, manifest, checksum test | 5 files present but only **3 of the 5 named** (Hoyt & Schatten, the SvSc16 backbone, an unversioned Usoskin-family series) plus Vaquero and Zolotova. `role: comparison_only`; `--check` MATCH; `test_data_manifest.py` 35 passed | **Fail** — 3 of 5, **closed 2026-11-23** (addendum) |
| **A10** Structural ensemble beside parametric uncertainty | Within-world spread across 15 settings vs mean reported sd | 495 cells, 3 knobs × 5 settings × 3 worlds × 11 methods. **The ensemble is narrower than the reported uncertainty for every method** (e.g. Pathfinding 0.081 against 0.694; UEA21 and GRP are exactly zero, since neither uses the graph). Unaffected by the 2026-11-26 pooling change: the ensemble is S2-only by construction and its default marker is matched world by world | **Pass** |
| **A12** Ten case studies shown individually | `case_study_observers.csv`, 3,500 rows, summarised in committed `data/step2_case_study_observers.csv` | All ten present. Methods off by >2× in scale **in at least one of the fifty replicates**: `slow-drift` **6**, `copier` 5, `clean-modern` 4, `poor-instrument` 4, `leaf-node` 3, `break-undocumented` 2, `sparse-maunder` 1, `break-documented` 1, `zero-omitter` 1. Off by >2× **in the median**: `poor-instrument` 3, `clean-modern` 2, `copier` 2, `break-undocumented` 1, `leaf-node` 1, the rest 0 | **Pass** — all four required kinds show a failure |
| **A13** No long job run in session | `grid.log` | The grid was launched by the PI — 17:33:52 on 2026-11-22 (16 min) and again at 12:25:57 on 2026-11-24 for the full re-run (18 min), both detached. The sessions ran only S1 slices and 16-second validations | **Pass** |
| **A11** Figure-first results doc | Folder scan against the doc | **19 figures** f13–f28, f41–f42 and f49, both modes, largest **335 kB** (limit 400), all embedded as plain Markdown and all captioned `**Figure fNN**`; `tests/test_viz.py` 35 passed | **Pass** |

## Test suite

```
$ pytest -q
387 passed, 12 deselected in 60.85s

$ pytest -m slow -q
12 passed, 387 deselected in 399.68s (0:06:40)

$ ruff check . && ruff format --check .
All checks passed!
150 files already formatted
```

No failures, no skips beyond the marker split. The slow suite includes the
Step 2 additions: the verbatim-span fidelity test (RGO reproduced exactly over
24,219 days), UEA21's acuity recovery from active-day statistics, and the real
overlap graph on the full 1610–2026 record.

## The hard rules

| Rule | Check | Result |
|---|---|---|
| `legacy/` untouched | `git diff --name-status main -- legacy` | **empty** |
| `data/raw` additions only | `git diff --name-status main -- data/raw` | one modified file (`MANIFEST.csv`, 3 rows appended) and one new folder — exactly what ADR-006 allows |
| Manifest rows for new raw data | `grep`, `tests/test_data_manifest.py` | 3 rows; 35 tests pass |
| No SILSO in calibration | import audit of `src/` | SILSO appears only in `io/silso.py`, its re-export in `io/__init__.py`, and the firewall's own reject-list in `config/run_config.py`. **No module under `benchmark/`, `baselines/`, `models/` or `inference/` touches it** |
| Firewall (ADR-002) | `lineage_baselines.json` from the grid | `variant: sunspot_only`, and the explicit statement "No isotope, aurora, proxy or SILSO input entered calibration" |

Decision 3 is satisfied **by construction** rather than by substitution: the
published UEA21 derives acuity from active-day statistics and never needs a cycle
phase, so the SILSO-dependent scanning-window machinery of the 2017 ADFSSN engine
was simply not ported.

## Findings

### F1 — the results doc understated the structural ensemble (corrected)

§9 claimed the ensemble was "405 cells over four fast methods and one S2 world …
a slice". Measured from `structural.csv` at the time: **nine methods, three
worlds, three knobs × five settings = 405 cells** — the full planned ensemble, now
495 cells with the two naive floors registered. The implementation session had run
a four-method slice by hand earlier and then described the orchestrator's full run
in the slice's terms.

Corrected in place, and the limitation "the structural ensemble is a slice" is
removed from the limitations list (§13 since the 2026-11-24 restructure).

### F2 — A10's actual answer was never given, and it sharpens §6

The criterion asks whether the ensemble is wider than the parametric
uncertainty. The results doc reported a magnitude and never answered the
question. Measured:

| method | structural spread | mean reported sd | wider? |
|---|---|---|---|
| HoSc98 | 0.192 | 0.645 | no |
| Pathfinding | 0.221 | 0.669 | no |
| CEA17 | 0.401 | 0.510 | no |
| VHS24 | 0.508 | 1.084 | no |

**For every method the ensemble is narrower than the interval already reported.**
That is a stronger statement than coverage alone: these intervals are not too
narrow because the methods ignored their own free choices — the choices move the
answer by less than the interval allows. Widening an interval to admit structural
choices would not fix the coverage. §9 now says so.

### F3 — "7 baselines × 6 scenarios = 42 cells" is arithmetically impossible

The plan's own design states that **S6 generates no worlds** — it perturbs S2 —
so there are five dataset scenarios, not six. The criterion's own number cannot
be produced by the design in the same document. The intent (every baseline scored
on every scenario) is met with 0 empty combinations across 459 cells. The
threshold is wrong, not the work.

### F4 — A3 as worded cannot pass, because MNAR is in the design

The criterion asks for an "exact match of observing-day sets for every
transplanted station". The generator deliberately omits spotless days
missing-not-at-random and converts some records to blanket statements, so a
reported set is a **subset** of the calendar for 391 of 466 stations. The
property that matters — nothing invented — holds exactly: **0 stations report a
day the real observer never had.** The criterion should have been written as
subset-plus-zero-violations.

### F5 — coverage gets *worse* toward the present *(recomputed 2026-11-24)*

**The table first published here was stale and is replaced.** It was computed by
hand on 2026-11-22 and never recomputed after the 2026-11-24 fix to `_yearly_sd`,
which until then pooled a method's correlated and day-level uncertainty as if both
averaged down. Its CEA17 row (0.016–0.100 at nominal 0.50) carries that bug's
signature; CEA17's pooled coverage after the fix is 0.591. **The direction F5
reported survives. Its numbers were low by roughly a factor of two.**

The stratification is no longer a hand computation. `scoring.era_errors` builds it
from the same per-year frame the pooled coverage table reads, so the two cannot
drift apart again, and a unit test asserts that the per-year interval flags average
to exactly what `uncertainty_scores` reports. Below are the pooled rows of
[`step2_era_errors.csv`](data/step2_era_errors.csv), scenario-balanced over
S2/S3/S4, at nominal 0.50:

| method | maunder | 1st disc. | 2nd disc. | pre-modern | pre-anchor | anchor | post-anchor | extension |
|---|---|---|---|---|---|---|---|---|
| HoSc98 | — | — | 0.534 | 0.485 | 0.367 | 0.354 | 0.257 | — |
| SvSc16 | — | — | 0.491 | 0.463 | 0.355 | 0.343 | 0.233 | — |
| Pathfinding | — | — | 0.531 | 0.540 | 0.361 | 0.351 | 0.250 | — |
| CEA17 | — | — | 0.609 | 0.626 | 0.464 | **0.888** | **0.224** | — |
| VHS24 | — | — | 0.218 | 0.167 | 0.154 | 0.230 | 0.092 | — |
| UEA21 | 0.079 | 0.207 | 0.172 | 0.079 | 0.010 | 0.086 | 0.054 | 0.119 |
| GRP | 0.096 | 0.117 | 0.141 | 0.154 | 0.008 | 0.409 | 0.095 | 0.262 |

The three chained scalings are **least** honest where the data are **best** —
HoSc98 falls 0.534 → 0.257 between 1749 and 2010 — because inverse-variance
combination narrows the interval as observers accumulate faster than the error
actually falls. That was F5's claim and it holds.

**What the stale table could not show is CEA17.** It does not degrade toward the
present: it *over*-covers at 0.888 inside the anchor epoch and under-covers at
0.224 in the forty years after it. The pooled 0.591 is the average of the two, so
"one method is close to calibrated" is a whole-record statement and not an era-wise
one. §6 of the results doc now says so.

The dashes are the reach result (§7 of the results doc): five methods produce
nothing before 1774.

![Two panels: pooled yearly bias per method against year with a zero line, and empirical coverage at nominal 50% per method across the eight populated eras.](figures/step-2/f42_bias_and_era_coverage_light.png)

**Figure f42** — The right panel is the table above. CEA17's spike to 0.888 inside
the anchor epoch and its fall to 0.224 after it are the shape no pooled number
shows, which is why F5's replacement is a finding and not only a correction.

### F6 — A8's failure is informative and should not be smoothed away

On A157's own setup all five methods agree in sign (A7). On the real overlap
graph the linear group's positive slope does not survive: it sits at −0.02 to
−0.06 rather than above zero, while the non-parametric group stays at −0.22 to
−0.41. The *separation* between the families — the substance of A157's §4 —
reproduces; the sign of one family does not. The likely cause is that A157
compares each observer directly to RGO while here every observer is reached
through a chain, which is precisely the difference the benchmark was built to
measure. Recorded as a failed criterion rather than a reworded one.

## Figures

All 16 regenerate from the committed configs and the grid's CSVs. The four that
carry a verification claim are below.

![Nominal against empirical interval coverage at 50, 68, 90 and 95 percent; every curve far below the diagonal.](figures/step-2/f20_interval_coverage_light.png)

**Figure f20** — The step's central claim, re-measured twice. **One** method's
intervals are close to honest: CEA17 covers 0.591 and 0.862 against a nominal 0.50
and 0.90, with the smallest PIT distance of any method. The other six are
overconfident, by about 1.4× for the three chained scalings and 6.6× for UEA21.
Read beside the width column in §6 of the results doc: the return-the-prior null
also sits near the diagonal, with a 90% interval nineteen times wider than
HoSc98's. F5 adds that overconfidence gets worse toward the present, which the
pooled figure cannot show.

![Slope of estimated-minus-true cycle amplitude against true amplitude, per method, with error bars.](figures/step-2/f19_cycle_amplitude_light.png)

**Figure f19** — Criterion **A8**, which fails. The two families separate
cleanly, but the linear group sits at zero rather than above it, where A157
places it. The figure's own caption states this rather than claiming the
published result.

![Mean and RMS difference against acuity threshold for five methods on the A157 setup.](figures/step-2/f24_a157_validation_light.png)

**Figure f24** — Criterion **A7**, re-run from scratch during verification. All
five methods agree in sign with the published Fig. 3b. The exclusion limits do
not reproduce, and `a157_catalogue.csv` carries the measured reason.

![Bars spanning each method's yearly bias across its own free graph choices.](figures/step-2/f22_structural_ensemble_light.png)

**Figure f22** — Criterion **A10**, corrected by F1, F2 and the 2026-11-24
within-world fix: the full 495-cell ensemble, and the ensemble is **narrower** than
the uncertainty the methods already report — for UEA21 and GRP, which never touch
the overlap graph, it is exactly zero.

CSVs behind every number: `outputs/step2/scores/{scores,coverage,structural,case_study_observers}.csv`,
`outputs/step2/a157/{a157_validation,a157_verdict,a157_catalogue}.csv`,
`outputs/step2/sampling_only/sampling_only_{trend,bootstrap,summary}.csv`.

## Deviations from the plan

The plan records eight. Verification confirms all eight and adds the corrections
in F1–F4. Beyond those:

- **A6's bootstrap spans 5–400 observers, not 25–600.** The network has 467
  stations, so 600 is unreachable; the implementation also added sizes below the
  planned floor, which is where the interesting widening is.
- **One anchoring, not two.** Every scenario uses ADR-009's secondary anchor
  (RGO 15–19). The Debrecen 21–23 anchoring is supported and configured per
  scenario but was not run, so the anchor-sensitivity result ADR-003 asks for is
  still owed.

## Findings that affect later steps

1. **The bar and the floor, for Steps 3–4** *(restated 2026-11-26 on the unified
   pool, S2–S4)*. Yearly cRMSE **0.335** (HoSc98) is the best point error; the only
   near-nominal coverage is CEA17's **0.591** at a 90% width of **2.49** groups —
   and they are different methods, which is the opening. The floor is the daily
   **median of the uncalibrated counts** at **0.398**: it beats six of the seven in
   most of the 30 pooled worlds, paired, and **four of them in all thirty**. A new
   method that does not clear *that* has demonstrated nothing.
2. **Coverage is the open problem, and F5 says where it is worst.** Overconfidence
   grows with network density. A Step 3 composite-likelihood correction should be
   validated per era, not pooled, or it will be tuned on the easy end.
3. **Five of seven methods cannot reach before 1774.** This is the gap the joint
   model exists to close and it is now measured. Step 3's effective-resistance
   diagnostics should report, per era, how much of the record a chained method
   can reach at all — the benchmark's `graph.resistance_to_set` already does this.
4. **A8's failure belongs in the methods paper.** That the published secular-bias
   sign does not survive the move from pairwise-to-RGO onto a real overlap graph
   is a result about daisy-chaining, which A157 explicitly did not evaluate.
5. **No ADR change is needed.** Nothing here contradicts an accepted decision.
   A9's shortfall is recorded in `refresh_todo.md`; the anchor-sensitivity gap is
   ADR-003's existing requirement, now explicitly owed by Steps 3–4.
6. **Two criteria should be reworded if this spec is ever reused** (F3, F4). The
   roadmap spec for Step 2 is unchanged; the corrections live here rather than
   being edited silently into it.

## Addendum, 2026-11-23 — A9 closed

A9 was the one criterion that failed for want of data rather than for a reason.
Both series arrived on 2026-11-23 and `published_gn_series.csv` now carries
**eight** series: Chatzistergos et al. (2017) from CDS catalogue J/A+A/602/A69
via the NAOJ VizieR mirror, and Velasco Herrera et al. (2024) from the
Adv. Space Res. supplement the PI supplied from his own access, plus that
supplement's Hoyt & Schatten update as a third series. Re-verified:

| Check | Result |
|---|---|
| `python scripts/fetch_published_gn_series.py --check` | `published_gn_series.csv: MATCH` |
| `pytest tests/test_data_manifest.py` | 40 passed (38 manifest rows) |
| `pytest tests/test_published_series.py` | 9 passed (new) |
| `pytest tests/` fast suite | 364 passed, 11 deselected |
| `pytest tests/ -m slow` | 11 passed (6m36s) — re-run because the lineage record gained fields |
| `ruff check . && ruff format --check` | clean |
| `make_step2_figures.py` (all 15 figures) | f13–f26 byte-identical to the committed set; only f27 is new |

**A9 now passes**, with one wording note: the criterion said "five", and what is
in hand is eight — the five from the 2017 MATLAB snapshot plus three read from
the two upstream supplements. Nothing in the scoring changes, because no
baseline and no scorer reads this folder.

Two defects surfaced while adding them, both now fixed and pinned by tests:
**D25**, the snapshot's `gn = -1` no-data sentinel being carried into the table
as a negative group count (seven rows), and **D24**, the 12.08 scale trap in the
Velasco Herrera supplement. Details and the figure are in
[§11 of the results doc](step-2-03-blind-benchmark.md).

A third was a rule that was documented but unenforced: `validate_run_config` now
refuses a `kind: published_series` dataset in role `calibration` in **either**
variant, kept separate from the ADR-002 proxy firewall so that neither run's
lineage statement has to lie about what the other covers. The benchmark grid,
the baselines and the scores are untouched by all of this — nothing outside the
exporter and the figure script reads this folder — so **no re-run of Step 2 was
required**, and the figure rebuild above confirms it.

## Addendum, 2026-11-23 — f25/f26 rebuilt on all fifty replicates

The PI spotted that `f25`'s legend was short: it was built from the first
column's handles alone, so the five methods with no finite point in
`clean-modern` were drawn in the panels and named nowhere, and the dashed truth
lines were unlabelled. Fixing it exposed the larger defect behind it.

**The panels were reading one replicate of fifty.** `case_study_figure` took
`.iloc[0]` of each (observer, method) block, which is scenario S1, seed
20261122 — an arbitrary draw. The prose beside the figure was quoting
whole-distribution numbers, so figure and text did not describe the same thing:
"the worst by 10.7×" was VHS24's worst single replicate for `clean-modern`
(that draw's worst is 6.9×), and "209 MSH" was roughly the mean recovered
acuity across all fifty (that draw shows 300).

The same single reading sat behind **A12's counts**: they were "off by >2× in at
least one of the fifty replicates", stated as though they were typical
behaviour, and they omitted `break-documented`, which qualifies at 1.

| Change | Where |
|---|---|
| `summarise_case_studies` — median, quartiles, full range and finite-replicate count per (observer, method) | `src/gn_next_gen/benchmark/scoring.py` |
| `f25`/`f26` redrawn: median marker (one shape per method), IQR bar, full-range whisker, finite-replicate count under each slot; legend from every method drawn anywhere, plus a `truth` entry | `src/gn_next_gen/viz/benchmark.py` |
| The committed per-observer table the Step 2 plan asked for, written by the figure script from the same summary the figures use | `docs/results/data/step2_case_study_observers.csv` |
| §8 rewritten around the two counts — typical (median) and occasional (worst replicate) — which disagree for eight of the ten observers | `docs/results/step-2-03-blind-benchmark.md` |
| A12 restated with both counts and `break-documented` added | this document |

The headline finding moves. On the **median**, `slow-drift` defeats nobody —
every method is within 1.9× — while all seven have replicates past 2×; it is a
reliability failure, not a bias. `clean-modern` is unchanged and is now the
worst result in `f25`: four of seven off by more than 2× in the median, on the
observer every method should get right. A12 still passes: `sparse-maunder`,
`leaf-node`, `copier` and `zero-omitter` each show a visible failure.

| Check | Result |
|---|---|
| `pytest tests/` fast suite | 368 passed, 11 deselected |
| `pytest tests/test_scoring.py` | 19 passed (4 new, on the summary) |
| `ruff check . && ruff format --check .` | clean |
| `make_step2_figures.py` | f13–f24 and f27 byte-identical; only f25 and f26 redrawn |

## Addendum, 2026-11-23 — f28, and the design figures were showing the wrong scenario

The PI asked whether `f15` and `f17` come from a graph network and whether the
network itself could go in the report. `f15` does: both panels are quantities of
the overlap graph (`src/gn_next_gen/graph/overlap.py`). `f17` does not — it is
per-station calendar summaries, and only its caption referred to the graph.
Neither drew the network, and nothing in the package did.

**The design figures were built from the wrong worlds.** `make_step2_figures.py`
defaulted to `--scenario S1`, the *modern sub-network*, so `f14`, `f15`, `f16` and
`f17` all stopped at 1874 while their captions described 1610–2026: `f14`'s alt
text said "1610-2026" over a figure starting in 1874, and `f17` claimed "the
sparse Maunder-era calendars" over a panel whose earliest point was 1874. Nothing
in the code forced this — pandas handles the pre-1677 ordinals fine — it was the
default alone. The default is now **S2**, the full record, and the four figures
are rebuilt; no number in the prose depended on them.

| Change | Where |
|---|---|
| `temporal_cut_profile` — edges and matched days crossing each year's cut, with the stations each side, so a bottleneck is a number | `src/gn_next_gen/graph/overlap.py` |
| `decimal_year` — fractional-year conversion that accepts a career midpoint (a *float* ordinal, which pandas rejects before 1677) | `src/gn_next_gen/graph/overlap.py` |
| `network_figure` — f28: the graph drawn, bridges marked, unreachable observers kept visible, beside the cut profile | `src/gn_next_gen/viz/benchmark.py` |
| f28 and the committed cut table wired in; `--scenario` now defaults to S2, `--network-scenario` added | `scripts/make_step2_figures.py` |
| f28 embedded and captioned after f15; f15, f17 captions corrected to what their panels now show | `docs/results/step-2-03-blind-benchmark.md` |
| The year-by-year cut, as the file behind f28's numbers | `docs/results/data/step2_overlap_graph_cut.csv` |

What f28 adds to the record: **39 of 422 observers never reach the anchor**, 20
edges are bridges, and the cut is **empty in 1727–1745 and 1777–1798** — 41 years
that no chain of overlaps crosses, with at most five edges across the whole
1727–1801 stretch. The 1774 wall five of seven methods hit (§7 of the results) is
therefore structural: it is where the real overlap pattern stops, not a choice any
method made.

| Check | Result |
|---|---|
| `pytest tests/` fast suite | 373 passed, 12 deselected |
| `pytest tests/test_graph_overlap.py` | 15 passed (4 new, on the cut and the year conversion) |
| `ruff check . && ruff format .` | clean |
| `make_step2_figures.py` | f13, f18–f28 unchanged; f14–f17 rebuilt on S2 |

## Addendum, 2026-11-26 — one pooling convention, and two defects found with it

Raised by the PI: *"we pool all scenarios except S5 — what are the pros and cons?"*
The premise turned out to describe only one of **three** conventions in the
repository, and the one carrying the headline was the weakest of the three.

| Where | Pool before | Pool now |
|---|---|---|
| `_headline`, `scores_figure` (f18, f32), `amplitude_slope_figure` (f19) | all 51 worlds, S5 included | **S2–S4**, scenario-balanced |
| `coverage_figure` (f20, f33) | S1–S4, S5 dropped | **S2–S4** |
| `_floor_comparison` (`floors.csv`) | all 51 worlds | **S2–S4**, with every scenario also in its own `pool` rows |
| `pool_yearly`, `era_errors` (f41, f42, f44) | S2–S4 | unchanged |
| `reach_and_maunder_figure` (f34), Maunder panel | all four scenarios with a 1645–1715 window | **S3 only** |

### Why S5 had to go, measured

Detection is off in S5, so an exact method is exactly right: HoSc98 and
Pathfinding score cRMSE **0.000** and coverage **1.000** there. Under the
per-scenario weighting the era tables already used, including S5 would give
HoSc98 a coverage-50 of **0.495 against a nominal 0.50** and Pathfinding
**0.505** — the two most overconfident chained methods in §6 reading as perfectly
calibrated. The exclusion is load-bearing, not hygiene.

### Why excluding S5 alone was not enough

S1 is the larger distortion and was still in the pool: 20 of 51 worlds, 1874–2026
only, and **easier than the pool for twelve of the thirteen methods** — the sole
exception is `null-prior`, which ignores the data and so gains nothing from an
easier world. It also
pulled coverage the *other* way — UEA21 covers 0.252 there at nominal 0.90
against ~0.54 on S2–S4 — so no single pool was conservative for both metrics.

### F7 — a bias ranking that was an artifact of the pool

VHS24 was reported in §4 at **+0.014**, the smallest absolute bias of the
thirteen methods. It is **−0.222 on S1** and **+0.14 to +0.18 on S2, S3 and S4**:
the old pool cancelled a real bias against a different span's. On S2–S4 it is
**+0.161** — **first of thirteen on |bias| before, fourth after**.
`null-segmentation` moved **third to ninth** the same way. **cRMSE
rankings were stable** across all three conventions, with one adjacent swap, so
this was specific to the signed metrics.

### F8 — a tie against a floor scored as a loss

`_floor_comparison` counted a win as `method < floor`. On S5, HoSc98,
Pathfinding, `naive-mean` and `naive-median` all score exactly 0.000, so one world
of the 51 could not be won by construction. `n_ties` is now a column, and the
pooled rows exclude S5 anyway.

### F9 — f34's Maunder panel contradicted its own caption

`maunder_truth` is finite in every full-span world, because 1645–1715 is a window
of dates — but only **S3** has a grand minimum in it. The panel pooled all four,
drawing GRP at **2.3×** while the caption beside it said **24.1×** (the S3
median, which was correct). Reporting a Maunder level on a scenario with no
Maunder Minimum is not a weaker version of the test; it is a different test.
Fixed: the panel is S3 alone and titled so.

### F10 — Step 2's figures acquired Step 3's methods when they were rebuilt

Found by rebuilding them. Step 3 registers `NetCal` and `NetCal-M` into the
**same** `scores.csv`, `coverage.csv`, `era_scores.csv` and case-study table, and
`make_step2_figures.py` drew whatever the table held — so the first rebuild after
Step 3's grid returned f18, f20, f23, f25, f26, f41 and f42 with Step 3's methods
in them, contradicting Step 3 §9's own statement that it redraws the shared
comparisons under its own codes and leaves Step 2's alone. The script now filters
every table it reads to `viz.STEP2_METHODS`, the eleven. After the fix, the four
figures that depend only on the per-year tables (f23, f25, f26, f41, f42) rebuild
**byte-identical** to their committed versions, which is the check that the filter
is doing only what it claims.

### What moved, and what did not

| | before | after |
|---|---|---|
| HoSc98 yearly cRMSE | 0.301 | **0.335** |
| HoSc98 beats the raw-count median | 35 of 51 | **25 of 30** |
| CEA17 / VHS24 / UEA21 / GRP beat it | 3 / 2 / 2 / 2 of 51 | **1 / 0 / 0 / 0 of 30** |
| VHS24 yearly bias | +0.014 (2nd of 13) | **+0.161 (9th of 13)** |
| UEA21 coverage at nominal 0.50 | 0.076 | **0.090** |
| CEA17 mean 90% width | 1.92 | **2.49** |
| NetCal yearly cRMSE (Step 3 §9) | 0.446 *(a median)* | **0.500** *(a mean)* |
| f34 GRP Maunder ratio | 2.3× *(figure)* / 24.1× *(prose)* | **24.1× in both** |

**No per-cell score changed.** `scores.csv` is byte-identical before and after the
re-score — MD5 `7c482b75d34ecd54c51cb12c941b7841` — which is the evidence that
this was an aggregation change and nothing else. Every verdict in this document
and in the two results docs is unchanged; one *rank* changed (VHS24's bias).

| Check | Result |
|---|---|
| `score_benchmark.py` re-score, 663 cells | 0 skipped, 0 failed, **2m13s** |
| `pytest tests/` fast suite | 554 passed, 26 deselected (**14 new**) |
| `ruff check . && ruff format --check .` | clean |
| `make_step2_figures.py` / `make_step3_figures.py` | 38 and 36 files; **f49** and **f50** new, largest 335 kB |
