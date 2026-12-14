# Step 3-24 — Two defects inside the likelihood, and what fixing them was worth

**One of the two defects halved the fitted record; the other moves nothing measurable; and the
benchmark card does not move at all.** Correcting the count prior's activity scale takes the fitted
GN series mean from **8.12 to 3.86** and the median observer threshold from **100 to 50 MSH**. The
lag off-by-one, which reached 27% of pair *rows* but only **10% of pair observations**, changes the
fitted level by **+0.30 groups** on its own and **+0.005** once the first is fixed. Across 51 benchmark worlds refitted under both arms, **1
of 18 paired sign tests clears p = 0.05** — which is what eighteen tests give by chance.

Both defects were found by reading the code while writing
[report 01](step-3-01-how-netcal-works.md) §13, both were one line, and every Step 3 number fitted
before 2026-12-12 went through them.

**One sweep did move.** Refitting the day-tolerance sensitivity shows its slope was almost entirely
defect 1: fitted through it the series rose **7.5%** from tolerance 2 to 10, and corrected it is
**flat to within 1%**. That is the largest single thing this correction changed outside the level
itself, and it is in "The tolerance sweep, refitted" below.

---

## The two defects

**Defect 1 — the lag index was off by one.** `reference_autocorrelation` returns the ACF at lags
`1..max_lag`; `build_inputs` copied it into an array indexed *from zero* and repaired only index 0.
So every pair read the autocorrelation of the **next lag up**, and the top lag fell back on the fill
value `1.0` — which sends `pairwise_loglik_conditional` down its plain-binomial branch and scores the
pair as **exactly simultaneous**. On the record that was **27.0% of pair rows with the wrong ρ and
9.7% scored as simultaneous**: the ±2-day assumption the reuse map puts on the Drop list, reintroduced
by an indexing slip.

**Those are shares of rows, and a row is not an observation.** The pair table is collapsed — one row
stands for every identical `(edge, year, count_a, count_b, lag)` — and the lag-0 rows are by far the
most collapsed. Weighted by what each row stands for, the defect reached **10.2% of pair
observations and 3.4% scored as simultaneous**, a factor of 2.6 and 2.8 smaller than the row shares.
Report 01 §13.1 states both ("about a quarter of the pairwise term's rows and about a tenth of its
observer-days"); the row share alone overstates how much of the data was touched, and this report's
first draft quoted only that one. The fix carries a **ρ = 0.0** fallback for an unmeasurable lag (PI, 2026-12-12) —
an immeasurable pair claims the least information available, not the most.

**Defect 2 — the count prior was indexed on the wrong activity scale.** `activity_level` offers an
emergence and an instantaneous weighting and warns in its own docstring that *"the difference is a
factor of about six"*. Three call sites name instantaneous explicitly; `empirical_count_pmf` took the
default. Its bin centres span **0.0097–0.3544** while the slot activity indexing into them runs to
**3.89**, so nearest-neighbour lookup pinned **63–80% of slots onto one pooled row**. The
"activity-conditional" count prior was, for most of the record, not conditional on anything. It
reaches `pairwise_loglik_marginal` (Kernel B) and `occupancy_loglik` — the two terms that exist to
reach observers no pair can reach.

## What each was worth on the record

![Three bar panels across the four arms. Fitted GN mean 8.12, 8.42, 3.86, 3.87; median threshold 100, 98.3, 50.4, 50.8 MSH; slots on the clip 167, 177, 10, 4. The two binning-corrected arms are green and far lower in every panel.](figures/step-3/f120_the_record_2x2_light.png)

**Figure f120** — the 2×2 on the real record. All four arms ran at **one `source_sha256`**, each
reaching the old behaviour through a flag rather than a checkout, and `--measure` refuses to report
if the four `lineage.json` digests disagree (ADR-013 rule 3).

The binning defect was worth **4.26 groups** of fitted level, it **doubled** the median threshold,
and it pushed **167 slots** onto the acuity clip against 4 when corrected. The lag fix moves none of
these.

**The interaction is −0.295 groups**, against a 4.26 main effect — about 7%. That replaces report 01
§13.2's assertion that the two defects *"interact — both touch the rows §6 handles"*. **They do
not:** `pair_rho` is read only by Kernel A, and `slot_count_pmf` only by Kernel B and occupancy. The
terms are disjoint; they share one objective, one θ and one outer fixed point, which is why a cross
is still the right way to size them, but the stated reason was wrong and is corrected here.

**The corrected series is less certain, not more.** The ensemble sd rises from 1.255 to 1.606 on a
mean that halved — **15% of the level to 42%**, a 2.7× relative widening. The corrected likelihood
is not a sharper instrument; it is a less confident one, and that is the honest direction for a
defect that had been pinning most slots to a single prior row. The ensemble ran on **A0 and A3
only**, so there is no interaction term for the sd. The uncorrected arms also sit on the acuity
ceiling — `threshold_max_msh` is exactly 500 for A0, A1 and A2, and **346 for A3**, the only arm not
pinned there. That is the same ceiling [report 25](step-3-25-the-linear-step.md) lowers to 200.

**The objectives are not comparable across arms.** A0 reads −2.831e7 and A3 −2.790e7, but these are
*different likelihoods*, not the same one evaluated at different points. Nothing in this report
treats the higher number as the better fit.

`docs/results/data/step3_corr_arms.csv`

## Whether the corrected likelihood recovers better

![Left: recovery error over true spread, 0.617, 0.611, 0.403, 0.409 across the four arms. Right: absolute bias in the noise-free simulator, 0.0599, 0.0592, 0.0109, 0.0069, with a dashed 1% bar that only the last bar clears.](figures/step-3/f121_corrected_recovery_light.png)

**Figure f121** — a ten-observer matched world under each arm, and the same simulator with counting
noise removed. The right panel is the stronger statement: with noise gone the planted acuity is
recoverable exactly, so any remaining bias belongs to the likelihood. **Only the fully corrected arm
clears 1%** (0.0069), and the defective arms sit near 6%.

**Each arm is matched to itself, so the four arms fit four different worlds.** That is deliberate —
`simulate_matched_network` and `make_static` both read the count prior, so correcting the estimator
and not the world would make the arm unmatched and show up as a threshold bias belonging to neither.
It does mean the left panel is **not** a like-for-like difficulty comparison: the planted worlds
differ (mean groups 5.18 against 2.26, true spread 0.500 against 0.603), and the ratio to true
spread normalizes that only partly.

**A matched batch cannot say this likelihood is more accurate.** It bounds the solver's own
contribution and nothing more; Step 2's blind benchmark is the accuracy claim, and the next section
is what it says.

**The null is the floor.** With every observer planted at the same acuity, the estimator still
invents a spread of **0.057** against a true spread of 0.002 — about 9% of the signal the four arms
are recovering.

`docs/results/data/step3_corr_recovery.csv`, `step3_corr_noisefree.csv`

## Whether any benchmark criterion moves

![Two horizontal bar panels. NetCal: most criteria worsen by 5-15%, splits 11/19 to 17/13. NetCal-M: every criterion improves by 5-25%, splits 17/13 to 21/9.](figures/step-3/f122_corrected_card_light.png)

**Figure f122** — 51 released worlds × 2 methods × 2 arms, **both refitted in one batch** so neither
is scored against the released grid. The two methods move in opposite directions: NetCal is modestly
*worse* on point error, bias, acuity RMSE and three of four coverage levels; NetCal-M is modestly
*better* on everything. Neither is distinguishable from noise. The paired splits run from 11/19 to
21/9 out of 30, where 15/15 is no change, and **one of eighteen sign tests reaches p = 0.05**
(NetCal-M CRPS, p = 0.043) — the expected haul from eighteen tests.

**So the honest reading is that the card does not move.** Two real defects, one of them worth a
factor of two on the record, and the blind benchmark cannot see either. That is a statement about
what the card is sensitive to as much as about the defects, and it is why ADR-007's bar — no "better"
claim without benchmark scores — leaves this correction making no accuracy claim at all.

`docs/results/data/step3_corr_card.csv`

## A docstring that got weaker

`occupancy_loglik` justifies itself by saying the reference's count distribution is *"almost exactly
Poisson: variance-to-mean runs 0.94 to 1.16 across twelve activity bins"* once activity is
conditioned on — so the shape carries almost no information about the thinning rate. That range is
the **corrected** binning. On the emergence scale the defect used, it read **0.88 to 1.17**. Fixing
the scale moved the reference *closer* to Poisson, which makes the term's own argument for itself
**weaker**, not stronger.

## What this does and does not change

- **ADR-013 rule 5.** Every Step 3 reading on record was taken at the defective code state and is
  **retained, not withdrawn**. The post-fix readings govern the released configuration; a run's
  `lineage.json` digest tells them apart.
- **Released R1 reads 3.818 and corrected A3 reads 3.869 — they agree to 1.3%, by coincidence.**
  Read `gn_mean` across the four arms, never against the released series. A0 reproduces the
  pre-2026-12-12 *likelihood* under today's code and lands at 8.12; R1 is the unrepaired *fit* from
  before the bounds repair (which alone took the level to 6.888) and the ridge removal (7.920,
  [report 07](step-3-07-ridge-removal.md) §2). The distance from 3.818 is accumulated
  repair, not an effect of this batch.
- **No fit here reaches a mode.** `mode_grad_max` runs 4.7e4 to 1.9e5 across the four arms. [Report 17](step-3-17-the-godambe-correction.md)'s finding that the intervals are not calibrated
  stands, and nothing here is evidence against it.
- **The `day_tolerance` sweep — corrected 2026-12-14, see the section below.** This bullet first
  said the committed sweep at `{0,1,2,3,5}` was fitted through defect 1. **It was not, and those are
  not the affected cells**; the sweep that was is a different one. See "The tolerance sweep, refitted".
- **The legacy flags are gone.** `legacy_acf_index` and `legacy_activity_weighting` existed for this
  report only, and were removed on 2026-12-14 — a bug-compatibility switch that outlives its report
  becomes a trap, since every later reader has to work out whether a run took the corrected path.
  **The cost is that batches A and B are not re-runnable at HEAD.** `git checkout 58b2f43` is what
  reproduces them; both scripts refuse with that instruction rather than failing three frames down,
  and `--measure` still works, because it reads the committed run outputs and needs no flag. The
  guards replace them: `test_network_model` now pins the ACF shift against the raw lags it comes
  from, and a slow `test_emissions` test asserts that the count prior and the detection grid share
  one activity scale.

## The tolerance sweep, refitted

**Defect 1 is tolerance-dependent, so a sweep over tolerance that was fitted through it confounds
the two.** That was this report's named follow-up. Carrying it out turned up a misidentification
first: the sweep named in the plan and in this report's first draft is not the affected one.

**Not affected: Step 2's `day_tolerance = {0,1,2,3,5}` cells.** Those are the S6 structural
ensemble, three of S2's worlds with each method's graph choices perturbed one knob at a time. They
hold the **eleven published baselines and no NetCal cell** — and `baselines/netcal.py` is the only
baseline that reaches `models.network`, where both defects lived. As a cross-check, none of the
seven score tables on disk carries a `day_tolerance` perturbation on any method. **Nothing there was
fitted through either defect, and nothing there was re-run.**

**Affected: the Step 3 sensitivity sweep on the real record**, `R1` at tolerance 2 and its two
`S-day_tolerance-*` siblings at 5 and 10. Each one says so in its own `meta.json`: the stored `acf`
begins `[1.0, 0.6305, …]`, and 0.6305 is the lag-**2** correlation where lag 1 is 0.7875, so the
array is shifted; and each ends on the `1.0` fill. Beside them, batch A's corrected arms stored
`[1.0, 0.7875, 0.6305]`.

### How far the defect reached, per tolerance

| day tolerance | pair rows | wrong ρ (rows) | simultaneous (rows) | wrong ρ (obs) | simultaneous (obs) |
|---:|---:|---:|---:|---:|---:|
| 2 | 6,885,258 | 27.0% | 9.7% | 10.2% | 3.4% |
| 5 | 7,783,932 | 35.4% | 2.6% | 13.9% | 0.9% |
| 10 | 8,331,674 | 39.6% | 0.9% | 16.0% | 0.3% |

**The defect changes character across the sweep, which is why it could not just shift the curve.**
Widening the tolerance puts *more* rows on a shifted ρ (27% → 40%) and *fewer* on the 1.0 fill
(9.7% → 0.9%), because the top lag holds a smaller share of a wider table. So the tolerance-2 arm
carried the simultaneity error and the tolerance-10 arm almost none of it, while the shifted-ρ error
grew. No fit is involved in this table — it is a property of the graph — and tolerance 2 reproduces
report 01 §13.1's row counts to the digit.

`docs/results/data/step3_tolerance_lag_reach.csv`

### What the refit found

Three arms — `R1` at tolerance 2 and its two siblings at 5 and 10 — refitted together at one
`source_sha256`, 90.5 minutes, none failed.

| | tol 2 | tol 5 | tol 10 | rise |
|---|---:|---:|---:|---:|
| **pre-fix** GN mean | 3.818 | 3.950 | 4.103 | **+7.5%** |
| **corrected** GN mean | 3.870 | 3.870 | 3.834 | **−0.9%** |
| **pre-fix** median threshold (MSH) | 46.3 | 50.5 | 56.2 | **+21.3%** |
| **corrected** median threshold (MSH) | 49.2 | 51.4 | 52.0 | **+5.8%** |

**The sweep's slope was the defect.** Fitted through it, the series rose 7.5% as the tolerance
widened from 2 to 10 days; corrected, it is **flat to within 1%**. The threshold slope shrinks by
3.7×. So NetCal is far less sensitive to this graph choice than the committed sweep implied, and the
apparent sensitivity was an artifact of giving lagged pairs the wrong overdispersion.

**Read the slopes, not the levels.** The pre-fix arms were also fitted at
`drift_log_sigma_mean = −2.0` where today's config declares −2.5, so a level difference prices two
changes at once. Each arm is therefore shown against its own state's tolerance-2 point.

**A consistency check falls out of it.** The corrected tolerance-2 arm is `R1` at today's defaults,
which is also what batch A's `A3-both` is — two independently launched fits, and they agree to
**0.016%** (3.8697 against 3.8691).

`docs/results/data/step3_tolerance_sweep.csv`

### The guard that was not guarding

`--measure` on both batches refuses to report if the arms' `lineage.json` digests disagree. It was
reading `source_sha256` from the top level of that file, where it does not exist — it lives under
`code_state` — so every arm read `None`, and a set of `None`s has size one. **The check passed
without checking anything**, in this batch and in batch A, until it was fixed on 2026-12-14.

The claim it was meant to support holds: re-read correctly, batch A's four arms all carry
`9598bf6b…` and these three all carry `93897b5a…`. But it was unverified when this report first
asserted it, which is the same class of defect as the two this report is about — a guard whose
passing says nothing.

**The other readers were audited and are correct.** `summarize_step3_runs.py` and
`run_drift_spectrum_experiment.py` both go through `lineage["code_state"]`, and the latter also
falls back to the commit when a digest is missing; `check_step3_claims.py` reads the column the
first of those writes. `make_step3_method_figures.py --measure` claims no code-state guard and has
none. The two batch scripts were the only ones affected.

**And the guard is now tested the way it failed.** `test_the_one_code_state_guard_actually_fires`
plants a mismatched digest in one arm of each batch and requires `measure()` to refuse. Checked
against the old reader, it fails on both; that is the half that was never exercised, and is what
report 01 §13 means by the guard being the part that lasts.

## Reproducing this

The first three lines need the `legacy_*` flags, which were removed with this report; `git checkout
58b2f43` for those. Everything downstream — the scoring, the table and the figures — runs at HEAD,
and so does `run_correction_rescore.py --status`, which reads the 204 fitted cells off disk.

```
python scripts/run_step3_correction_arms.py --run        # batch A, ~1 h, 8 cores (needs 58b2f43)
python scripts/run_step3_correction_arms.py --measure    # -> step3_corr_arms.csv
python scripts/run_step3_correction_recovery.py          # batch B, ~30 min (needs 58b2f43)
python scripts/run_correction_rescore.py --gpus 0 1 2    # batch C, PI-launched (needs 58b2f43)
python scripts/score_benchmark.py --tag corr-neither --out-dir outputs/step2/scores-corr-neither
python scripts/score_benchmark.py --tag corr-both    --out-dir outputs/step2/scores-corr-both
python scripts/make_correction_table.py                  # -> step3_corr_card.csv
python scripts/make_step3_correction_figures.py          # -> f120-f122
```

**The scorer's pooled tables came out empty for a tagged arm — fixed 2026-12-14.** Two different
things wore the `perturbation` column. A structural-ensemble row perturbs a method's own free graph
choice, and `headline_scores` drops it from every pool, correctly. A re-score **arm** is not that:
it is the whole grid refitted under a different code state, and it pools exactly like the released
one. `--tag` wrote the arm tag into `perturbation` anyway, so every tagged arm's headline table came
out empty, and emptiness was the only symptom. The tag now lands in its own `arm` column, and all
six tagged arms on disk — covdrift, netcalh, covpair, breaks and this report's two — were re-scored.

**Re-scoring changed no value.** The comparison was run before overwriting anything: every numeric
column of `covdrift`'s 102 cells is identical, so the fix moves where the tag is written and nothing
else.

**And it reproduces this report's card.** `make_correction_table.py` pools `scores.csv` by hand
because the headline table was empty. Against the restored `headline.csv`, all ten directly scored
metrics agree to **1.4e-14**. The four `coverage_*_error` rows are not in that table because this
report derives them as |coverage − nominal| from the scored `coverage_50`…`coverage_95`.
