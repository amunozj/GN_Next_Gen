# Plan: one pooling convention, and a realism pair (out-of-band)

- Raised: 2026-11-26, in session, by the PI: "unify the pooling and re-score. I
  want also the most realistic scenario to be evaluated and reported
  independently."
- Status: **done 2026-11-26.** Implemented, re-scored (663 cells, 2m13s, 0
  failed), figures rebuilt, three reports updated. No baseline re-fit and no world
  regeneration: the fits in `outputs/step2/baselines/` are untouched, and
  `scores.csv` is byte-identical before and after
  (MD5 `7c482b75d34ecd54c51cb12c941b7841`) — the evidence that this changed
  aggregation and nothing else. Findings are **F7–F9** in
  [`step-2-04-verification.md`](../results/step-2-04-verification.md).
- Affected: `src/gn_next_gen/benchmark/scoring.py`,
  `scripts/score_benchmark.py`, `src/gn_next_gen/viz/benchmark.py`,
  `scripts/make_step2_figures.py`, `scripts/make_step3_figures.py`,
  `tests/test_scoring.py`, `tests/test_viz.py`,
  `docs/results/step-2-03-blind-benchmark.md`,
  `docs/results/step-2-04-verification.md`,
  `docs/results/step-3-02-global-network-calibration.md`.

## Why

The repository had **three** pooling conventions, and the weakest of them carried
the headline:

| Where | Pool | Weighting |
|---|---|---|
| `_headline`, `scores_figure` (f18, f32) | all 51 worlds, S5 included | per world |
| `coverage_figure` (f20, f33), `COVERAGE_EXCLUDED_SCENARIOS` | S1–S4, S5 out | per world |
| `pool_yearly`, `era_errors` (`POOLED_SCENARIOS`) | S2, S3, S4 | per scenario |

Three measured consequences, from `outputs/step2/scores/scores.csv`
(663 rows = 51 worlds × 13 methods):

1. **S5 can invert the central calibration claim.** Detection is off there, so an
   exact method is exactly right: HoSc98 and Pathfinding score cRMSE 0.000 and
   coverage **1.000**. Under the per-scenario weighting the era tables already
   use, including S5 gives HoSc98 a coverage-50 of **0.495 against a nominal
   0.50** — perfectly calibrated — where S2–S4 give **0.388**. §6's
   "the rest are overconfident" flips for two methods on one degenerate world.
2. **S1 dominates whatever it is pooled with, and it is the easy world.** 20 of
   51 worlds, 1874–2026 only, and a lower cRMSE than the pool for **12 of the 13
   methods** (the exception is `null-prior`, which ignores the data). Dropping S5
   alone moves HoSc98 from 0.301 to 0.307; dropping S1 too moves it to 0.335.
3. **Bias cancels across scenarios and the ranking is an artifact of it.** VHS24
   is −0.222 on S1 and +0.14…+0.18 on S2/S3/S4; pooled over S1–S4 that cancels to
   **+0.007**, ranking it the least biased of thirteen methods, against **+0.161**
   and 4th on S2–S4. `null-segmentation` goes 3rd → 9th the same way. cRMSE
   rankings, by contrast, are stable across all three conventions, with one
   adjacent swap — the artifact is specific to the signed metrics.

Three defects found in the same measurement, numbered as they are in the
verification doc:

- **Mean and median are mixed** (decision 5 below). Step 3 §9 quotes
  0.446 / 0.272 / 0.302 / 0.341, which are **medians** over 51 worlds, while
  `scores_figure` draws **means** and the plan's acceptance bar (≤ 0.301) is
  HoSc98's **mean**. The fail verdict survives either statistic (NetCal's mean is
  0.478) but the comparison as written crosses two estimators.
- **F7 — a bias ranking that was an artifact of the pool.** VHS24 at +0.014,
  the smallest |bias| of the thirteen, against +0.161 and fourth on S2-S4;
  `null-segmentation` third against ninth.
- **F8 — a tie is scored as a loss.** `_floor_comparison` wins on
  `method < floor`; on S5, HoSc98, Pathfinding, `naive-mean` and `naive-median`
  are all exactly 0.000, so "35 of 51" includes one world that cannot be won.
- **F9 — f34's Maunder panel contradicted its own caption.** It pooled the four
  scenarios whose 1645-1715 was scored and drew GRP at 2.3x, where only S3 has a
  grand minimum in that window and the caption beside it said 24.1x.
- **F10 — Step 2's figures acquired Step 3's methods on rebuild**, because later
  steps register into the same `scores.csv` and `make_step2_figures.py` drew
  whatever it found.  Fixed with `viz.STEP2_METHODS` and a filter in `_read`.

## Decisions

| | Decision | Why |
|---|---|---|
| 1 | **One pool for every pooled number: `POOLED_SCENARIOS = (S2, S3, S4)`**, scenario-balanced | S2–S4 share a span (1610–2026) and therefore an estimand. S1 is a different span, S5 a different question |
| 2 | **S1 and S5 are reported, never pooled** — their own rows in every table and their own markers in the pooling figure | They are a development scenario and a scorer correctness check, not skill tests. Excluding them silently would make the pooling a hidden knob |
| 3 | **The realism pair is S2 *and* S3, reported independently** (PI, 2026-11-26) | Neither is the realistic world alone: S2 replays real cycles across the whole record and therefore has **no** grand minimum where the real Sun had one; S3 puts one there at an imposed depth (÷30 over 1645–1715). Reporting both is the honest form of the question |
| 4 | **S4 is the pure stress arm**: pooled, never called realistic | An era-wide 1850 acuity jump on every observer is a designed trap, not a world |
| 5 | **The headline statistic is the mean over the pooled worlds** of a per-world score, and medians leave the prose | Closes F6. The mean is what f18/f32 draw and what the plan's bar was set from, so the bar stays comparable |
| 6 | **The acceptance bar becomes a derived quantity**, "HoSc98's pooled cRMSE on the same pool", not the frozen 0.301 | The bar is defined in `step-3-02-plan.md` as "best point error among seven published methods"; it has to move with the pool or it compares two different pools |
| 7 | **Per-scenario rows stay in every CSV**, and `headline.csv` carries a `pool_kind` column | A pooled number a reader cannot decompose is the thing this change exists to remove |

## Design

`scoring.py` gains the vocabulary and one function:

- `REALISM_PAIR = ("S2", "S3")`, `STRESS_SCENARIOS = ("S4",)`,
  `DIAGNOSTIC_SCENARIOS = ("S1", "S5")`, and `POOL_KIND` naming each.
- `score_pools(present)` → `{label: scenarios}`: `"pooled"` plus one label per
  scenario actually present, so a `--quick` run with two scenarios still works.
- `headline_scores(scores)` → **long** frame
  `pool, pool_kind, method, metric, value, n_worlds, n_scenarios`. Long, because
  `maunder_error` exists in 62% of S2–S4 cells and in **none** of S1's: a wide
  table gives every metric the same apparent denominator and a long one carries
  `n_worlds` per metric. Weighting is per scenario (mean of per-scenario means),
  which is identical to the row mean inside S2–S4 — each holds exactly 10 worlds —
  and stays correct if a count ever changes.

`score_benchmark.py`: writes `headline.csv` and `headline_reported.csv`;
`_coverage_table` gains a `scenario = "pooled"` row; `_floor_comparison` gains a
`pool` column, runs over every pool, and reports `n_ties` beside `n_wins` (F8).
`reach_and_maunder_figure` takes `maunder_scenario`, defaulting to the new
`GRAND_MINIMUM_SCENARIO = "S3"` (F9).

`viz/benchmark.py`: `scores_figure` and `coverage_figure` take
`scenarios = POOLED_SCENARIOS`; `COVERAGE_EXCLUDED_SCENARIOS` is deleted, since
excluding S5 alone is no longer the rule. New `pooling_figure`, committed twice
because the two reports hold different method sets: **f49** (Step 2's eleven) and
**f50** (Step 3's thirteen). Three panels — yearly cRMSE, yearly bias, coverage-50
— each method a row, the pooled value as a bar and one marker per scenario, so
decisions 1–4 are visible rather than asserted.

## Firewall and estimand

Unchanged. This is a re-score of existing fits: no new data, no new lineage
inputs, `variant: sunspot_only`, and the anchoring stays `rgo_15_19`. ADR-007's
"benchmark before claims" is the reason the change is worth making — a pooled
score that mixes spans is not a benchmark score.

## Tests

`tests/test_scoring.py`: `headline_scores` labels every pool and kind; the pooled
value equals the mean of per-scenario means and **not** the row mean on a frame
with deliberately unequal world counts; S1 and S5 never enter `"pooled"`; the
realism pair appears as its own rows; `n_worlds` counts non-null worlds per
metric. `tests/test_viz.py`: `pooling_figure` builds in both modes, tolerates a missing
scenario, and keeps one bar per method in the coverage panel where the floors
report no interval (the `pivot_table` row-drop that would silently shift every
bar below `naive-median`). `tests/test_grid_scripts.py`: `make_step2_figures._read`
drops a later step's methods and passes a table without a `method` column through
(F10). Fast suite, no new slow tests: **554 passed**, 14 more than before.

## Compute

A re-score only: no fit, no world regeneration. **Measured: 2m13s** for all 663
cells on one process, well inside the ~15-minute limit decision 10 of the Step 2
plan puts on a session-launched job. The two figure scripts took 22s and 17s.

## Risks

- **Every pooled number in three reports moves.** Mitigation: the old and new
  values are tabulated side by side in the results doc rather than silently
  replaced, and `headline.csv` is committed so each one traces.
- **The S1 exclusion could be read as cherry-picking.** Mitigation: decision 2 —
  S1 stays in every table and in f49/f50, and the figure shows it is the easy
  world rather than asserting it.

## Open questions for the PI

1. Decision 6 changes two acceptance criteria's numbers, both of which are
   *derived from the published methods* rather than chosen: point error
   ≤ 0.301 → **≤ 0.335** (HoSc98 on the same pool) and interval width
   ≤ 1.92 → **≤ 2.49** (CEA17 on the same pool). Both verdicts are unchanged —
   NetCal fails either bar — but the criteria's text in `step-3-02-plan.md:411` and
   the coverage row still carry the old numbers. Approve the re-statement, or
   should the bars be frozen at their 51-world values and the comparison
   annotated instead?
2. **Should S3 be re-seeded to match S2?** The realism pair as built is not a
   controlled contrast: the two scenarios draw different seeds, so paired worlds
   differ in truth and observer population as well as in the grand minimum. That
   was tested on the one gap that looked like a result — NetCal's coverage, 0.668
   on S2 against 0.545 on S3 — and it does **not** survive: −1.8 SE against a
   per-world sd of 0.13–0.18, absent inside the Maunder window (0.552 → 0.594),
   and concentrated in eras where the truth is identical by construction. The
   control that shows the test *can* detect a real scenario effect is `null-prior`
   at −6.3 SE, with its whole gap inside the window (0.545 → 0.004). Giving S3
   S2's seed offset would make the minimum the only difference between paired
   worlds and turn the pair into a paired test with far more power — at the cost
   of regenerating S3's ten worlds and re-fitting every method on them (a grid
   re-run, ~18 min, PI-launched). Worth it, or a Step 4 question?
3. Until that is decided, **no criterion should require a method to agree with
   itself across the pair.** With the present seeding, a method would be judged on
   a contrast that is mostly noise.
