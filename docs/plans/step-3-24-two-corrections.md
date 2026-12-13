# Step 3 — plan: fix the two defects report 01 found, and score the fix

- Raised: 2026-12-12, out of band against Step 3 (**Fail**, verified 2026-11-26)
- Status: **Approved** — PI, 2026-12-12. The decisions taken at approval are in the section below.
- Deliverables: two fixes in `src/`, the tests and the guard that would have caught them, three
  measurement batches, and `docs/results/step-3-24-the-two-corrections.md`
- Found by: [report 01](../results/step-3-01-how-netcal-works.md) §13
- Governed by: **ADR-013 rule 5** (both readings survive; this plan names which governs beforehand),
  **ADR-014** (a measurement carries its space — defect 2 is that ADR's own class, recurring),
  **ADR-007** (no "better" claim without benchmark scores — this plan produces them)

## Decided at approval (PI, 2026-12-12)

- **Scope: the full one** — fix, guard, the controlled batch, *and* a benchmark re-score.
- **The ρ fallback for an unmeasurable lag is `0.0`** — full overdispersion at κ₀. An immeasurable
  pair claims the least information available, not the most.

---

## Context

Writing the NetCal explainer meant reading the estimator as a reader, and that turned up two bugs in
deployed code. Both sit **inside the likelihood**, both are one line, and every Step 3 number on
record was fitted through them.

### Defect 1 — `reference_autocorrelation` is off by one

[`stats/discrepancy.py:36`](../../src/gn_next_gen/stats/discrepancy.py) returns the ACF at lags
`1..max_lag`. [`models/network.py:295`](../../src/gn_next_gen/models/network.py) copies it into an
array indexed from lag 0 **without shifting**, then repairs index 0 only:

```python
out = np.ones(max_lag + 1)
usable = min(len(acf), max_lag + 1)
out[:usable] = acf[:usable]  # acf[0] is the lag-1 value, written to index 0
out[0] = 1.0  # index 0 repaired; 1..max_lag all still one lag too low
```

`build_inputs` reads `pair_rho = acf[|lag|]` (network.py:453), so **every pair gets the
autocorrelation of the next lag up**, and the top lag falls back on the fill `1.0` — which sends
`pairwise_loglik_conditional` down its **plain-binomial branch** and scores the pair as exactly
simultaneous. On the real record the fit computes `[1.0, 0.6305, 1.0]` where the series' own
detrended ACF at lags 1 and 2 is `0.7875` and `0.6305`: **27.0% of pair rows get the wrong ρ, 9.7%
are scored as exactly simultaneous** — the ±2-day assumption `reuse_map.md` puts on the Drop list and
this module's docstring claims to have replaced.

### Defect 2 — the count prior is indexed on the wrong activity scale

`activity_level` ([`reference/area_law.py:256`](../../src/gn_next_gen/reference/area_law.py)) offers
two weightings and warns in its own docstring: *"the difference is a factor of about six, so the
choice is not cosmetic"* — emergence peaks at 0.50 mHem for RGO, instantaneous at 3.24.

Three call sites name **instantaneous** explicitly and say why — `reference_activity`
(emissions.py:202), the `Catalogue` grid axis, and `fit_activity_map` (activity_map.py:335), whose
comment reads *"to match the activity axis of the detection grid … mixing them would silently
misplace every observer on the grid's activity axis."*

`empirical_count_pmf` (emissions.py:873) is the only one that **takes the default**, in the same
2026-11-24 commit that wrote the other three:

```python
single = load_group_single_entry([survey])
activity = activity_level(day_status, single, weighting="emergence")  # the odd one out
```

Its bin centres span **0.0097–0.3544**. `build_inputs` indexes it by
`bin_of = argmin|slot_activity − pmf_activity|` (network.py:1207) with `slot_activity` on the
**instantaneous** scale, running to **3.89**. Measured:

| run | activity median | activity max | rows used | share on the top row |
|---|---|---|---|---|
| toy network (per slot) | 2.457 | 2.609 | **1 of 12** | **100%** |
| real record, released R1 | 0.502 | 4.248 | 12 of 12 | **63%** |
| real record, tr-control-refit R1 | 1.270 | 8.850 | 12 of 12 | **80%** |

So for most of the record the "activity-conditional" prior is **one pooled row**. That reaches
`pairwise_loglik_marginal` (Kernel B) and `occupancy_loglik` — the two terms that exist to reach
observers no pair can reach, and whose docstrings justify themselves by saying the conditioning is
what rescues them from the Poisson-thinning degeneracy.

### Why a plan and not a commit

ADR-014 rejected treating its own case as a one-off because *"this project keeps finding the same
class of defect, and a correction that does not name the class does not prevent the next one."*
Defect 2 **is** that class recurring: a known factor (~6), documented in three comments, enforced
nowhere. The fix is one word; the guard is the point.

### A correction report 01 owes first

Report 01 §13.2, the reading-guide row, the roadmap row and the explainer plan's outcome all say the
defects *"interact — both touch the rows §6 handles"*. **That is wrong.** `pair_rho` is read **only**
by `pairwise_loglik_conditional` (Kernel A, §5); `slot_count_pmf`/`log_prior_n` by
`pairwise_loglik_marginal` (Kernel B, §6) and `occupancy_loglik` (§8). The terms are **disjoint**.
They still share one objective, one θ and one outer fixed point, so a cross is still the right way to
size them — but the stated reason was not the real one, and it gets corrected in the same commit as
the fix.

---

## Fix 1 — the lag index

`src/gn_next_gen/models/network.py`, `reference_autocorrelation`:

```python
acf = autocorrelation(values, max_lag=max(max_lag, 1), detrend_days=detrend_days)  # lags 1..max_lag
out = np.ones(max_lag + 1)  # index 0 is lag 0, which is exactly 1.0
usable = min(len(acf), max_lag)
out[1 : 1 + usable] = acf[:usable]  # acf[i] is lag i+1
out[1:] = np.nan_to_num(out[1:], nan=0.0)  # PI 2026-12-12: unmeasurable -> full overdispersion
```

`autocorrelation` returns `NaN` at a lag with ≤30 usable pairs or zero variance; today that would
flow into `κ = κ₀/(1−NaN)` and produce a NaN likelihood. The fallback is **0.0** — κ = κ₀, the most
overdispersed the kernel offers. Keep the existing `np.clip(out, -0.999, 1.0)`. Say both in the
docstring: the array is indexed by lag from 0, and an unmeasurable lag is maximally overdispersed.

### The test that would have caught it

`tests/test_network_model.py::test_the_reference_autocorrelation_decays_from_one` exists and is **too
weak** — it asserts `acf[0] == 1`, `len == 6`, `all <= 1`, all of which the off-by-one passes.
Replace with a test on a series of **known** ACF: an AR(1) with φ = 0.7, asserting `out[k] ≈ 0.7**k`
for k = 1..4. Add a second test that an unmeasurable lag returns `0.0` and never NaN.

---

## Fix 2 — the activity weighting

`src/gn_next_gen/models/emissions.py`, in `empirical_count_pmf.build()`:

```python
activity = activity_level(day_status, weighting="instantaneous")
```

Drop the now-unneeded `load_group_single_entry` call and its import if it goes unused (ruff F401 will
say). State the weighting in the docstring, which today does not mention it at all.

### Two traps that will bite if missed

1. **The cache key does not carry the weighting.** `cached_arrays("reference_count_pmf", …)` is keyed
   on `{survey, threshold, n_bins, max_count}` only, so after the fix the **stale `.npz` is silently
   reused and nothing changes**. Four are in `data/interim/` now. Add `"weighting"` to the options
   dict — the pattern `reference_activity` and `fit_activity_map` already use — which fixes the key
   and forces the rebuild in one move.
2. **The matched simulator reads the same object.** `simulate_matched_network` (network.py:3040,
   3071) bins with the identical `argmin`, so the toy worlds are *matched to the bug*. Fixing the
   estimator alone makes every recovery test quietly **unmatched** — the exact failure that
   function's own docstring warns about ("+0.76 in log that belongs to the mismatch"). Both sites
   move in one commit.

### The guard — the part that outlasts the fix

A test asserting the **shared activity scale**, since three docstrings claim it and nothing enforces
it: for the reference survey, assert `empirical_count_pmf`'s bin centres and the `DetectionGrid`'s
activity axis overlap on their interquartile ranges, and that the pmf's top centre is within a stated
factor of the grid's instantaneous median. An emergence/instantaneous mix fails it by ~6×; so does
the next one.

Plus a **runtime warning** in `build_inputs` when more than half of `slot_activity` falls above the
top pmf bin centre, naming both ranges. A warning, not an error — a legitimately quiet world can sit
outside the bins, and that is information, not a crash.

### One consequence to re-measure, not assume

`occupancy_loglik`'s docstring justifies the term with *"variance-to-mean runs 0.88 to 1.17 across
twelve activity bins"*, measured on the **emergence** binning. Re-measure under the corrected binning
and update it. If the dispersion moves toward 1, the docstring's own argument for the term gets
*weaker* — a result to report, not to bury.

**Do not assume the fix empties the top bin.** Instantaneous bins reach higher, but the fit's
activity still runs to 8.85 and `argmin` is still nearest-neighbour. The residual pinned share is a
measurement in the batches below, not a claim here.

---

## Making the arms differ by flag, not by checkout

Every arm must run at **one `source_sha256`** (ADR-013 rule 3, and report 21's whole lesson). So both
fixes land as the **default**, each with an opt-out that reproduces the old behaviour:

- `reference_autocorrelation(..., legacy_index=False)` → threaded from `build_inputs` and
  `calibrate_network` to a `--legacy-acf-index` flag on the runners
- `empirical_count_pmf(..., weighting="instantaneous")` → a `--legacy-activity-weighting` flag that
  passes `"emergence"`

Both flags carry a docstring saying they reproduce the pre-2026-12 defect for report 24 only.
**They are removed in a follow-up commit once 24 ships** — a bug-compatibility switch that outlives
its report becomes a trap of its own.

---

## The three batches

### A. The real record, 2×2 — cheap, run in-session

Two disjoint terms, one shared objective, so cross them. One code state, one device, one core count.

| arm | lag fix | binning fix |
|---|---|---|
| `A0-neither` | — | — |
| `A1-lag` | ✓ | — |
| `A2-binning` | — | ✓ |
| `A3-both` | ✓ | ✓ |

A real-record fit without the sandwich is **239 s** (`tr-control-refit/R1` meta), so four arms is
~20 minutes; the corrected ensemble runs on `A0` and `A3` only. Reported per arm: objective,
`mode_grad_max`, the series and its two-part sd, median/max inflation, weak-mode count, the share of
pair rows at each ρ, and the share of slots on the top prior row. The interaction is
**`A3 − (A1 + A2 − A0)`** on each — which answers "do they interact" with a number.

### B. Synthetic recovery through the whole pipeline — cheap, run in-session

ADR-014 rule 4. The ten-observer matched world from `scripts/make_step3_method_figures.py`, fitted
under all four arms with the planted thresholds known, plus a **null**. The only batch that can say
whether the corrected likelihood recovers *better* — and it is matched, so it is a self-consistency
check, not evidence of accuracy.

### C. The benchmark re-score — **the PI launches this, not the session**

`scripts/run_baselines.py` says so in its own docstring, and this is a long one.

The infrastructure already exists and must be reused rather than rebuilt:
`gn_next_gen.benchmark.sharded_refit.ShardedRefit` + `add_arguments`, driven by a ~20-line script
modelled line-for-line on [`scripts/run_covdrift_rescore.py`](../../scripts/run_covdrift_rescore.py).
It shards by `CUDA_VISIBLE_DEVICES`, writes to `seed-NNNN__<tag>/`, leaves the released grid
byte-identical, and is resumable per cell.

- **Methods: `NetCal` and `NetCal-M` only.** Nothing else reads `pair_rho` or `slot_count_pmf`; the
  eleven published baselines are untouched, which is what keeps the contrast fair.
- **Two arms, both refitted under tags in the same batch**: `corr-neither` and `corr-both`.
  `sharded_refit`'s own docstring gives the reason — *"a tagged arm scored against the released grid
  confounds the change with every code change since"*. The existing untagged cells are **not** the
  control.
- **Size: 51 released worlds × 2 methods × 2 arms = 204 cells.** On CPU a cell is 24.5 min (NetCal)
  and 59 min (NetCal-M); `run_covdrift_rescore`'s docstring measures **~16× faster on an A100**, so
  expect ~7–8 min a cell and **~6–7 hours wall over four cards**. One overnight run.
- Score each arm with `score_benchmark.py --tag <arm> --out-dir outputs/step2/scores-<arm>`
  (~10 min each), then read the acceptance card across the two.

**What C may claim and what it may not.** It can say whether a card criterion moves and by how much —
that is what ADR-007 asks for, and it is why the PI chose this scope. It still cannot call either
method *converged*: no fit here reaches a mode, and report 17's finding that neither arm's intervals
are calibrated stands until one does.

### A consequence worth checking while the grid is open

`outputs/step2/baselines/` already carries `day_tolerance={0,1,2,3,5}` tagged arms. Defect 1 is
**day-tolerance-dependent** — at tolerance 0 there are no lagged pairs and the bug cannot fire, while
at 2 it reaches 27% of rows. So that sweep's shape is partly the defect. Report 24 should say so; a
re-run of the sweep is **out of scope here** and gets named as follow-up rather than quietly implied.

---

## What is published

`docs/results/step-3-24-the-two-corrections.md`, figure-first and self-contained:

- the two defects, their fixes, and the before/after on the real record from batch A
- **the arms read against each other, not against the released series**: A0 reproduces the
  pre-2026-12-12 likelihood at today's defaults and lands near 8.1, where the released R1's
  3.818 is the unrepaired fit — the bounds repair alone took the level to 6.888 and the ridge
  removal to 7.920 ([07](../results/step-3-07-ridge-removal.md) §2), and the trust-region
  batch's own L-BFGS-B controls sit at 7.98–8.30 (`step3_trust_region_objective.csv`)
- the measured **interaction term**, replacing report 01's wrong assertion
- synthetic recovery under each arm, with its null (batch B)
- the acceptance card under `corr-neither` against `corr-both` (batch C), per criterion
- the re-measured dispersion numbers behind `occupancy_loglik`'s docstring
- **ADR-013 rule 5, stated for this change**: every Step 3 reading on record was taken at the
  defective code state and is **retained, not withdrawn**; the post-fix readings govern the released
  configuration. A run's `lineage.json` digest tells them apart.

### Documents to update

- `docs/results/step-3-01-how-netcal-works.md` — §13 from "reported, not fixed" to the fix and its
  commit; the **disjoint-terms correction** in §13.2; f102f, f106b, f108, f114, f115 and their CSVs
  re-measured against corrected code (`make_step3_method_figures.py --measure` already writes every
  one of them)
- `docs/results/step-3-00-reading-guide.md` and `docs/05_roadmap/README.md` — the same correction in
  the report-01 rows, plus a row for 24
- `docs/plans/step-3-01-netcal-explainer.md` — the outcome section's "they interact" claim
- `docs/04_data/` — a D-number each, if the PI wants them tracked with the other known issues

---

## Verification

1. `pytest`, plus `-m slow`. The new ACF test and the scale guard **fail on the old code and pass on
   the new** — demonstrated by running them against the legacy flags, not asserted.
2. `ruff check . && ruff format --check .`
3. **The cache trap, explicitly.** Build the pmf twice without deleting anything and confirm the
   second call returns corrected bins — i.e. that the key changed. A green suite over a stale `.npz`
   is the failure this step exists to catch.
4. **The matched-simulator check.** `simulate_matched_network(noise_free=True)` still recovers its
   planted thresholds to the tolerance the existing recovery tests use. A degradation means the two
   sites did not move together.
5. `python scripts/make_step3_method_figures.py --measure --render` reproduces report 01 against
   corrected code; `git status` shows only the five affected figure codes and their CSVs moving.
6. All four batch-A arms, and both batch-C tags, carry **identical `lineage.json` digests**.
7. Batch C completes 204 of 204 cells (`--status` reports it) before anything is scored.
8. **The read-through.** Report 24 states, without the code open, what each defect was, what it did
   to the likelihood, how much it moved the fit, whether any card criterion moved, and what is still
   not known.
