# Step 3 — out-of-band plan: score every method against NetCal's own bars

- Raised: 2026-12-05, out of band against `step-3-marginal-scale`
- Approved: PI, 2026-12-05 (four design choices settled in session, recorded below)
- Outcome: [report 18](../results/step-3-18-the-all-method-scorecard.md) and a new subsection in
  [02 §9](../results/step-3-02-global-network-calibration.md#9-the-benchmark-comparison-step-2s-eleven-with-netcal-in)
- **This is the plan as approved, kept unedited.** Where it was wrong, the report says so.

## Context

f51 (`scripts/make_step3_verification_figure.py`) draws the thirteen Step 3 acceptance criteria that
produced a number, each divided by its own bar, so that `>1` is a miss whichever direction the
criterion runs. It scores **one method**: `NetCal`. The bars themselves are a mix — two are
*derived from published methods* (point error ≤ 0.335 is HoSc98's own pooled cRMSE, 90% width
≤ 2.49 is CEA17's own), the rest are absolute (coverage ±0.10, Maunder ≤ 3×, |ρ| ≤ 0.25, reach ≥ 95%).

Nobody has ever asked what the other twelve methods score on the same card. The data to answer it
already exists: all thirteen methods were fitted on the **identical 51 worlds** and scored into
`outputs/step2/scores/` by the same scorer, with 30 non-null rows per method for `crmse_yearly`,
all four coverage levels and `interval_width_90`. **No refit is needed — this is a read of
committed outputs.**

The outcome is a benchmark-wide scorecard: for each criterion, where every method sits relative to
the bar. That is what ADR-007 asks for before any "better" claim, and it turns 02 §9's narrative
comparison into one legible card.

**This is descriptive, not a verdict on the published methods.** The bars were written for Step 3
and the published methods never agreed to them. The report must say so in its first paragraph.

## Decisions taken with the PI (2026-12-05)

1. **A new report plus one figure in 02 §9.** The per-criterion panels go in a new
   `docs/results/step-3-18-the-all-method-scorecard.md`; 02 §9 gains one summary figure and a short
   subsection. **04's f51 is not touched** — it stays the NetCal-only verdict figure.
2. **Self-referential bars are scored and marked.** HoSc98's point-error cell and CEA17's width cell
   come out at exactly 1.000 by construction. They are drawn in a third colour and labelled
   *defines this bar*, in both the figure and the table. Nothing hidden, nothing over-read.
3. **All thirteen methods**: the nine estimators (`CEA17`, `GRP`, `HoSc98`, `NetCal`, `NetCal-M`,
   `Pathfinding`, `SvSc16`, `UEA21`, `VHS24`) and the four floors (`naive-mean`, `naive-median`,
   `null-prior`, `null-segmentation`). `NetCal-H` is **out** — it was fitted in a separate 51-cell
   job (`outputs/step2/scores_netcalh/`) and is not in `headline.csv`; say so in one line.
4. **A18 generalizes, runtime does not.** A18 becomes "beats the chained reference `Pathfinding`
   in ≥ 20 of 30 paired worlds", scored for every method except `Pathfinding` itself. The two
   runtime criteria stay NetCal-only — the baselines' `*_meta.json` carries no timing (checked:
   only `NetCal`'s has `stage_seconds`/`total_seconds`) — and are **excluded** from the all-method
   figures with one line saying why.

**Ten criteria transfer**: point error, floor win, 90% width, coverage error at 50/68/90/95,
A14 reach, A15 Maunder, A16 activity confound, A18 — that is eleven rows, ten criteria, since
coverage is four rows of one criterion.

## The three statuses that are not pass/fail

A cell can be blank for three distinct reasons and the figure must not conflate them:

| Status | When | Example |
|---|---|---|
| `defines-bar` | the method's own score **is** the bar | HoSc98 on point error, CEA17 on width |
| `no-estimate` | the method produces no number in the window | `maunder_estimate` is NaN for `CEA17`, `HoSc98`, `Pathfinding`, `SvSc16`, `VHS24` — `scoring.maunder_level` returns NaN when the aligned series is empty over 1645–1715, i.e. **the five chained methods never reach the Maunder window**. That is a result, not a gap, and matches f34 and 02 §9's era table |
| `not-applicable` | the comparison is against itself | `Pathfinding` on A18; `naive-median` on "beats the raw-median floor"; the naive pair has no intervals at all (`coverage_*` and `interval_width_90` are NaN for `naive-mean`/`naive-median`) |

## Files

### New: `src/gn_next_gen/benchmark/criteria.py`

The single source of truth for the acceptance card, so f51 and the new figures cannot drift apart.
Today the thirteen bars are hard-coded literals inside `make_step3_verification_figure.py:collect()`;
a second hard-coded copy is exactly the defect the logical audit (13) spent a session finding
elsewhere.

```python
@dataclass(frozen=True)
class Criterion:
    key: str            # "crmse_yearly", "coverage_90", "a15_maunder", ...
    label: str          # the two-line label f51 already uses
    bar: float
    lower_better: bool
    unit: str = ""
    defined_by: str | None = None   # "HoSc98" / "CEA17", else None
    netcal_only: bool = False       # the two runtime rows

CRITERIA: tuple[Criterion, ...]     # the thirteen, in f51's order

def score_criteria(methods, *, scores_dir, baselines_dir, worlds_dir, step3_dir) -> pd.DataFrame
```

Returns one row per `(method, criterion)`:
`method, key, label, measured, bar, lower_better, unit, ratio, passed, status`,
with `status ∈ {pass, fail, defines-bar, no-estimate, not-applicable}` and `ratio` computed by the
**existing** rule lifted verbatim from `collect()` (`measured/bar` when lower is better, `bar/measured`
otherwise, `inf` guarded) so the two figures share one definition of "miss".

Measurement sources, all already present and all per-method:

| Criterion | Source | Note |
|---|---|---|
| point error | `headline.csv`, `pool=pooled`, `metric=crmse_yearly` | all 13 |
| floor win | `floors.csv`, `floor=naive-median`, `metric=crmse_yearly`, `n_wins` | 9 estimators only; the four floors are the `floor` column, not the `method` column → `not-applicable` |
| 90% width | `headline.csv`, `interval_width_90` | NaN for `naive-mean`/`naive-median` |
| coverage ×4 | `headline.csv`, `coverage_{50,68,90,95}`, as `abs(value − level/100)` | same |
| A14 reach | widen `_earliest_years()` from `("NetCal", "NetCal-M")` to all 13 | 30 worlds × 13 methods of parquet reads, ~1–2 min |
| A15 Maunder | `scores.csv`, `scenario == "S3"`, median of `maunder_estimate / maunder_truth` | NaN → `no-estimate` for the five chained methods |
| A16 confound | `case_study_observers.csv`, Spearman of `era_mean_truth` vs `recovered_threshold_msh` | 9 estimators |
| A18 | `scores.csv` pivoted on `crmse_yearly`, paired per `(scenario, seed)` against `Pathfinding` | `Pathfinding` → `not-applicable` |

Pooling is the standing convention and is **not** reinvented: `POOLED_SCENARIOS` from
`benchmark.scoring`, S2–S4, 30 worlds, except A15 which is S3 alone. The
`perturbation == ""` filter `collect()` already applies is kept.

### Refactor: `scripts/make_step3_verification_figure.py`

`collect()` becomes `score_criteria(["NetCal"], ...)` filtered to the thirteen rows and reshaped to
f51's existing frame. **f51 must redraw byte-comparable** — its thirteen numbers are quoted in two
reports and in the claims harness, and any movement is a bug in this refactor, not a finding. Verify
by regenerating and diffing the printed table against the values in 04's criteria table.

### New: `scripts/make_step3_criteria_matrix.py`

Writes `docs/results/data/step3_all_method_criteria.csv` (the committed table behind every cell,
~130 rows) and three figures via `viz.style.save_both_modes` into `docs/results/figures/step-3/`:

- **`f82_criteria_matrix`** — for 02 §9. A 13 × 10 grid, method on one axis, criterion on the other,
  each cell coloured by status and annotated with its ratio. One glance: who clears what.
- **`f83_criteria_spec`** — the spec's seven rows (point error, floor win, width, four coverage
  levels) as seven small-multiple panels, each a horizontal bar per method against a dashed bar line,
  NetCal highlighted.
- **`f84_criteria_plan`** — the same for A14, A15, A16, A18 (four panels).

Axis choices to pin down before drawing: log x where the spread demands it (A15 runs 0.94× to 26×),
and ratios clipped as f51 clips them (`[0.02, 12]`) with the true value in the cell label, so a
26× miss does not flatten everything else.

Colours come from `viz.style.palette(mode)`: `categorical[2]` pass and `categorical[7]` fail as f51
already uses, a third slot for `defines-bar`, and the surface/grid colour for the two blank statuses,
each with a one-word in-cell annotation. `caption()` carries the claim on every figure.

### New report: `docs/results/step-3-18-the-all-method-scorecard.md`

Figure-first and self-contained, verdict in the first two sentences with the number in it. Sections:

1. **What this is and is not.** The bars were written for Step 3; applying them to the published
   methods is a description of where each sits, not a judgement they signed up for. Two of the bars
   are defined by a published method's own score and those cells are tautologies.
2. **The matrix** (f82) and the tally per method.
3. **The spec criteria** (f83) — point error, the floor, width, the four coverage levels.
4. **The plan criteria** (f84) — reach, Maunder, confound, A18.
5. **What the card cannot say.** Three carried caveats, each one short paragraph:
   - **Pooled hides the era structure.** 02 §9's f44 is the standing finding: NetCal holds the
     lowest-RMSE ribbon across ~1650–1850 and loses the pooled number to the data-rich years after
     1850. A pooled scorecard flatters methods that only exist late. Link f44 rather than redraw it.
   - **Every coverage and width cell for `NetCal`/`NetCal-M` rests on the sandwich defect** — 41 of
     51 cells carry the non-positive-curvature signature (02 §9 under f33, and 03). The other
     methods' intervals do not have this problem, so the *comparison* is not like for like in the
     direction that flatters nobody in particular. Say it; do not resolve it.
   - **The five chained methods' blanks are informative**, not missing data: they do not reach the
     Maunder window at all.
6. **What this changes.** Expected to be: nothing about the Step 3 Fail verdict (04 stands, 7 pass /
   7 fail), and one new readable fact — the shape of the trade across the benchmark. Write what the
   run actually shows, not this sentence.

### Edits to existing reports

- **`docs/results/step-3-02-global-network-calibration.md` §9** — a new subsection after
  "What this settles, and what it does not", embedding f82 with a caption that states the claim, a
  one-line pointer to report 18, and the tally. Keep it to roughly a screen; §9 is already long.
- **`docs/results/step-3-00-reading-guide.md`** — a row for 18 in "The seventeen" (retitle to
  "The eighteen"), and a line in the organization section. It is an *adds-a-measurement* report like
  14, not a re-reading; say so.
- **`docs/results/step-3-01-results.md`** — one line pointing to 18 where the benchmark comparison is
  discussed. No claim of 01's is overturned by this work, so no retraction-graph entry.
- **`docs/05_roadmap/README.md`** claim ledger — one row.

### Claims harness and tests

- **`scripts/check_step3_claims.py`** — add `check_all_method_criteria` and register it in
  `CHECK_GROUPS` (`tests/test_step3_claims.py::test_every_group_is_registered` fails otherwise).
  It re-derives every number the new report quotes from `step3_all_method_criteria.csv` and the
  source CSVs, through `Checks.close(..., tol=TOL)`.
- **New `tests/test_benchmark_criteria.py`** — unit tests on `criteria.py` with small synthetic
  frames: the ratio direction both ways, `defines-bar` fires only for the defining method,
  `no-estimate` on an all-NaN metric, `not-applicable` for `Pathfinding` on A18 and `naive-median`
  on the floor win, and that `CRITERIA` still holds the thirteen with f51's bars.
- **`tests/test_viz.py`** — the generic tests (both modes, < 400 kB, embedded *and* captioned in
  some report) cover the three new figures once the reports embed them. Add the three stems to
  whichever pinning test is the right neighbour, following `test_every_promised_step3_figure_has_a_builder`.

## Out of scope

- Any refit. Nothing here re-runs a fit; everything reads `outputs/step2/scores/` and the committed
  baseline parquets.
- Re-timing the baselines to fill the two runtime criteria (considered and declined).
- Rescoring the bars as "best of the rest" (considered and declined — it would move NetCal's bars
  and break continuity with 04).
- `NetCal-H`, and the three non-numeric criteria (A17, A19, A20, A22, A23), which produce no ratio.

## Verification

1. `ruff check . && ruff format --check .`
2. `pytest tests/test_benchmark_criteria.py tests/test_viz.py tests/test_step3_claims.py` — fast suite.
3. **f51 is unchanged by the refactor**: run `python scripts/make_step3_verification_figure.py`,
   compare its printed thirteen-row table against the values in 04's criteria table (0.500, 6, 4.203,
   0.110/0.018/0.099/0.119, 0.983, 0.940, 0.129, 9, 21.4, 412.6) and confirm the two PNGs are
   visually identical to the committed ones.
4. `python scripts/make_step3_criteria_matrix.py` — writes the CSV and six PNGs. Cap it on the
   shared machine with `taskset` (env vars do not bind).
5. **Spot-check three cells by hand** against `outputs/step2/scores/` — one pass, one fail, one
   `no-estimate` — before writing a word of the report. Each number in the report must trace to
   `docs/results/data/step3_all_method_criteria.csv`.
6. `python scripts/check_step3_claims.py` — the new group passes along with the existing ones.
7. Read the three figures: does the matrix say in one glance what the panels say in detail? If a
   panel needs a paragraph to interpret, the panel is wrong.

## Sequencing

`criteria.py` + its tests → refactor f51 and prove it unchanged (step 3 above) → the matrix script
and the committed CSV → read the numbers → write 18 → edit 02 §9, 00, 01, the ledger → the claims
group. Branch `step-3-all-method-scorecard`; small commits; copy this plan to
`docs/plans/step-3-18-all-method-scorecard.md` at the start, per CLAUDE.md.

**Nothing in the report gets written before step 5 of the verification.** The findings are whatever
the card says.
