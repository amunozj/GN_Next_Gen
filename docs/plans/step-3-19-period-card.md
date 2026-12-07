# Step 3 — out-of-band plan: score every criterion separately on connected and disconnected years

- Raised: 2026-12-07, out of band against `step-3-all-method-scorecard`
- Approved: PI, 2026-12-07 (six design choices settled in session, recorded below)
- Outcome: [report 19](../results/step-3-19-the-period-card.md)
- **This is the plan as approved, kept unedited.** Where it was wrong, the report says so.

## Context

The acceptance card ([18](../results/step-3-18-the-all-method-scorecard.md),
f82–f85) pools every criterion over S2–S4's 30 worlds, 1610–2026. That mixes two regimes the project
treats as different problems. Report 02 §9's era table already says so: `NetCal` is best in the four
sparsest eras and beaten by the raw-median floor in the five densest, and A18b's resistance slope
says the same from the other side. A single pooled number is the average of a win and a loss.

Two facts found while scoping make the split urgent rather than cosmetic:

1. **The era labels put the boundary in the wrong place.** `first-disconnection` (1716–1748) and
   `second-disconnection` (1749–1798) are the real record's zero-edge windows (1727–1745, 1777–1798)
   *padded out* so the nine eras tile the record. But the graph's actual wall is **1774**, the
   earliest year with any path to an anchor — which sits *inside* `second-disconnection`. An
   era-based split would call 1774–1798 disconnected when it is the reconnected tail.
2. **The comparison set collapses.** On the era split, of 121 disconnected years the five chained
   methods return an estimate for **14**, all 1774–1798. `NetCal`, `NetCal-M`, `GRP` and the floors
   cover ~121. Scoring HoSc98's 14 easiest years against NetCal's 121 is not a comparison.

Those two together break the current bars: point error ≤ 0.335 is HoSc98's pooled score and 90%
width ≤ 2.49 is CEA17's, and neither method meaningfully exists before 1774. **The outcome is a
period-granular card** — every criterion computed separately on connected and disconnected years,
with the field-derived bars recomputed from the best method actually available in each period.

## Decisions taken with the PI (2026-12-07)

1. **Boundary: per-world, per-year, from each world's own graph.** Rebuild each world's overlap
   graph and read `graph.diagnostics.resistance_by_year(graph, [REFERENCE_STATION])`, whose
   `anchored` column is exactly the flag. Never substitute the real record's graph — that is
   verification finding **T1**, and `scripts/make_concurrent_vs_chained.py`'s docstring already
   warns about it in this exact situation.
2. **Each method is scored on the years it reaches**, with its **period coverage printed beside
   every number**, plus a second panel restricted to years every method reaches, as the like-for-like
   check.
3. **Field-derived bars become a per-period frontier bar.** One bar per criterion per period: the
   best score achieved by any *eligible* method. The method achieving it lands on 1.000 and is marked
   a tautology, as HoSc98 is now.
4. **Only the seven published methods set bars** (`HoSc98`, `SvSc16`, `VHS24`, `CEA17`, `UEA21`,
   `GRP`, `Pathfinding`). `NetCal` and `NetCal-M` never set their own bar; the four floors never set
   one, and are drawn as a separate reported baseline on every panel.
5. **Eligibility to set a bar: ≥ 80% of the period's years.** A method below that is still scored
   and shown, flagged `thin`, but cannot become anyone's bar. On the era split this admits `GRP`
   (98.8%) and `UEA21` (83.3%) in the disconnected period and excludes the five chained methods
   (8.9–10.5%); the graph split will move these and they are recomputed, not assumed.
6. **The four absolute bars stay absolute** — coverage ±0.10, A15 ≤ 3×, A16 |ρ| ≤ 0.25, A14 ≥ 95% —
   because a miscalibrated interval is miscalibrated whoever else is worse. Each panel *additionally*
   marks the period's best method, so both readings are visible. Only **point error** and **90%
   width** switch to a frontier bar.

## The warning this design must carry

**A weaker bar is not a stronger method.** In the disconnected period the frontier bar will be set
by `GRP` and `UEA21` alone — the only published methods that reach it — and both are 24–26× high on
the Maunder level. `NetCal` will very likely clear a point-error bar there that it misses by 49% on
the pool, and that is a statement about who else showed up, not about accuracy. Every frontier bar
must be labelled in the figure and the CSV with **its setter and that setter's period coverage**, and
the report must say this before it quotes a single pass.

## Three states, not two

`anchored` alone conflates "no path to the anchor" with "no observer at all": a world spanning
1660–2027 has `n_active == 0` before 1660. The partition is therefore three-valued:

| state | test | treatment |
|---|---|---|
| `absent` | `n_active == 0` | not a scoring period; excluded and counted |
| `disconnected` | `n_active > 0`, `resistance` infinite | scored |
| `connected` | `resistance` finite | scored |

The year axis differs per world (S2 seed-20262122 spans 1660–2027, 368 years, against the real
record's 1610–2026), so joins are on `(scenario, seed, year)` and any `yearly_errors` row with no
connectivity row is flagged and counted, never silently dropped.

## Files

### New: `src/gn_next_gen/benchmark/connectivity.py`

```python
def world_periods(scenario, seed, *, graph_kwargs=None) -> pd.DataFrame
    # scenario, seed, year, n_active, resistance, state

def period_table(scenarios=POOLED_SCENARIOS, *, cache=True) -> pd.DataFrame
    # every pooled world, cached to outputs/step2/scores/world_periods.parquet

def station_periods(graph, periods) -> pd.DataFrame
    # station, period  -- by career midpoint, for A16
```

Reuses `benchmark.store.read_observations`, `graph.overlap.build_overlap_graph` and
`graph.diagnostics.resistance_by_year` exactly as `scripts/make_concurrent_vs_chained.py` does.
Cost: graph build 0.25 s/world, `resistance_by_year` ~15 s/world → **~8 min for 30 worlds**, cached
so reruns are free. Cap it with `taskset`.

A component-membership shortcut reproduces `anchored` exactly in 0.15 s instead of 15 s; it is **not**
used as the production path, but `tests/test_benchmark_connectivity.py` asserts the two agree, which
is a cheap guard against a future change to either.

### New: `period_errors` in `src/gn_next_gen/benchmark/scoring.py`

Alongside `era_errors`, one row per `(scenario, seed, method, period)`:

`crmse_yearly, bias_yearly, coverage_{50,68,90,95}, interval_width_90, reach, n_years, n_years_reached`

Three things `era_errors` does not give and that must not be borrowed from it:

- **`era_errors`' `rmse` is un-centred.** The card's point error is HoSc98's *centred* RMSE. Use
  `scoring._bias_and_crmse` on the period's `(truth, estimate)` pairs; reusing the era table's `rmse`
  would silently change what the criterion means.
- **No per-era width exists.** Compute it as `mean(2 * norm.ppf(0.95) * sd)` from `yearly_errors`'
  `sd`, matching `uncertainty_scores` exactly.
- **Reach** is the share of the period's *observation-bearing* years (`n_days > 0`) with a finite
  estimate.

Everything else is read from the existing `outputs/step2/scores/yearly_errors.csv` (157,912 rows,
already carries `truth, estimate, sd, error, within_*`). **No refit, and no rescore of the 663 cells.**

### Extended: `src/gn_next_gen/benchmark/criteria.py`

- `Criterion` gains `bar_kind: Literal["absolute", "frontier"]` and `period_scope` (A15 is
  disconnected-only by construction — 1645–1715 lies wholly before 1774).
- New module constants: `BAR_SETTERS` (the published seven) and `BAR_ELIGIBILITY = 0.80`.
- `score_card_by_period(methods, periods, ...) -> pd.DataFrame` returning the existing columns plus
  `period, period_coverage, eligible, bar_source, bar_source_coverage`.
- Two new statuses beside the five that exist: **`thin`** (scored, but below 80% and so barred from
  setting a bar) and **`no-bar`** (no eligible method in this period defines this criterion's bar).
- The ratio rule, the five existing statuses and `tally()` are reused unchanged, so f51 and f82–f85
  keep reading the same card and cannot drift.

### Criteria that are not per-year

| Criterion | Rule |
|---|---|
| floor win | per world, compare the method's **period** cRMSE with `naive-median`'s; count worlds won of 30 |
| A18 | same pairing against `Pathfinding` — but `Pathfinding` reaches ~10% of the disconnected period, so A18 is **`not-applicable` there**, with the reason stated. The frontier bar on point error is what replaces it |
| A15 | computed once, in the disconnected period only, keeping its absolute ≤ 3× bar |
| A16 | each observer assigned to the period holding most of their observing days, via `station_periods` from the same rebuilt graph |

### New: `scripts/make_step3_period_card.py`

Writes `docs/results/data/step3_period_criteria.csv` and, via `viz.style.save_both_modes`:

- **`f86_period_matrix`** — the card as two grids side by side, connected and disconnected, each cell
  annotated with its ratio and each column header carrying the bar and its setter.
- **`f87_period_ratio_bars`** — f85's shared-ratio-axis bars, two bars per method per criterion
  (one per period), so the regime change is the thing the eye lands on.
- **`f88_world_connectivity`** — the partition itself: year on the x axis, one row per world, shaded
  by state, with the real record's 1774 wall drawn for reference. This is the figure that justifies
  the split, and it must be read before f86.

Each panel draws the best floor as a dashed reference line (decision 4).

### Report and updates

New `docs/results/step-3-19-the-period-card.md`, figure-first, verdict in the first two sentences.
It must carry, in this order: what the partition is and how it was measured (f88); the card per
period (f86, f87); **the weaker-bar warning**; the common-years like-for-like check; and what it
changes for Step 4. Then update 00 (reading guide row + the eighteen → nineteen), 01 §4, 02 §9,
18's §4 "what this card cannot say" (the pooled caveat now has a successor), and the roadmap ledger.

### Tests and the claims harness

- New `tests/test_benchmark_connectivity.py`: three states on a synthetic graph; `absent` never
  scored; the component shortcut agrees with `resistance_by_year`; a world whose year axis is shorter
  than `yearly_errors`' is flagged, not dropped.
- Extend `tests/test_benchmark_criteria.py`: frontier bar picks the best *eligible* method; a `thin`
  method is scored but never becomes a `bar_source`; `no-bar` fires when no published method is
  eligible; the absolute four keep their bars in both periods.
- `scripts/check_step3_claims.py`: add `check_period_criteria` and register it in `CHECK_GROUPS`
  (`test_every_group_is_registered` fails otherwise), re-deriving every number the report quotes.

## Out of scope

- Any refit or rescore. Everything is read from `outputs/step2/scores/` plus 30 rebuilt graphs.
- Changing f51, f82–f85, or the pooled card's verdicts. 18 stands; 19 is a second cut of the same
  cells.
- The nine-era cut. The partition machinery is parameterized by a year→label mapping, so the era cut
  comes free from the same code, but only the two-state split is drawn and reported here.
- A pre-existing gap found while scoping, recorded and not fixed: **nothing in the repo writes
  `docs/results/data/step3_era_errors.csv`**, though 01 and 02 both cite it.

## Verification

1. `ruff check . && ruff format --check .`
2. `pytest tests/test_benchmark_connectivity.py tests/test_benchmark_criteria.py tests/test_viz.py
   tests/test_scoring.py tests/test_step3_claims.py`
3. **The partition is right before anything is scored on it.** Print, per world, the first connected
   year and the count of each state; check the first connected year clusters near the real record's
   **1774** and report the spread across the 30 worlds rather than quoting one year. If a world's
   wall sits far from the rest, look at that world before proceeding.
4. **The pooled card is reproduced from the parts.** Scoring with a single all-years period must
   return f82's numbers exactly — same cRMSE, same coverage, same width. If it does not, the period
   scorer disagrees with `score()` and the difference is a bug, not a finding.
5. Spot-check three cells by hand from `yearly_errors.csv` — one connected pass, one disconnected
   fail, one `thin` — before writing any prose.
6. `python scripts/check_step3_claims.py` — the new group passes with the existing ones.
7. Read f88 first, then f86: does the partition explain the regime change the card shows? If the
   split needs a paragraph to justify after the fact, the split is wrong.

## Sequencing

`connectivity.py` + tests → verify the partition (step 3) → `period_errors` + the all-years identity
check (step 4) → `criteria.py` frontier bars + tests → the script, the CSV and f86–f88 → read the
numbers → write 19 → update 00, 01, 02 §9, 18, the ledger → the claims group.

Branch `step-3-period-card`; small commits; copy this plan to
`docs/plans/step-3-19-period-card.md` at the start, per CLAUDE.md.

**No prose before step 5.** The findings are whatever the two cards say.
