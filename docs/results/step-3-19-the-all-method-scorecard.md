# Step 3 — The all-method scorecard: every method against Step 3's own bars

*Renumbered 2026-12-13 — this report was **18**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 19 of 21 in the Step 3 sequence.** f51 scores Step 3's acceptance criteria for `NetCal`
> alone. All thirteen methods were fitted on the **identical 51 worlds** and scored by the same
> scorer, so the same card can be read for every one of them — with no refit. This is that reading.
> Start from [the reading guide](step-3-00-reading-guide.md).

**Verdict: no method clears Step 3's card. Of the four methods that can be asked all eleven
transferable criteria, the best score is `NetCal`'s 5 of 11; `UEA21` passes none and `GRP` one.
Two results cut against Step 3: nobody at all clears the point-error bar, and the one criterion
written to test the step's thesis — concurrent beats chained — is passed by `HoSc98`, a 1998 linear
scaling, in 24 of 30 worlds, against `NetCal`'s 9.**

**This is a description, not a verdict on the published methods.** The bars were written for Step 3
and the seven published methods never agreed to them. Two of the bars *are* a published method's own
score. Read the card as "where each method sits on Step 3's card", and nothing more.

| | |
|---|---|
| methods | **13** — the nine estimators and the four floors, all from `outputs/step2/scores/` |
| criteria | **11** of f51's thirteen; the two runtime rows do not transfer |
| worlds | the standing pool: S2–S4, 30 worlds, except A15 (S3 alone) |
| compute | **none** — no fit was re-run; 17 s to read the tables and draw |
| numbers | every cell is a row of [`step3_all_method_criteria.csv`](data/step3_all_method_criteria.csv) |

---

## 1. The card

![A thirteen-method by eleven-criterion grid of measured-divided-by-bar, green where a method clears
its bar and red where it misses, with colour deepening away from the bar. Two amber cells mark the
methods whose own score defines a bar. Grey cells carry the words n/a or none. The point-error
column has no green cell. Four rows — UEA21, GRP, NetCal and NetCal-M — carry a number in every
column; the rest have grey gaps.](figures/step-3/f82_criteria_matrix_light.png)

**Figure f82** — Step 3's acceptance card, read for every method. `>1` is a miss whichever direction
the criterion runs, and deeper colour is further from the bar. **No row is all green**: the card is
not a card any method in this benchmark passes. The grey cells are not missing data — `n/a` marks a
question the method cannot be asked, `none` a question it was asked and did not answer.

| | posed | pass | fail | not asked |
|---|---:|---:|---:|---:|
| HoSc98 | 8 | 3 | 5 | 3 |
| SvSc16 | 9 | 1 | 8 | 2 |
| VHS24 | 9 | 1 | 8 | 2 |
| CEA17 | 8 | 4 | 4 | 3 |
| UEA21 | **11** | **0** | 11 | 0 |
| GRP | **11** | 1 | 10 | 0 |
| Pathfinding | 8 | 2 | 6 | 3 |
| **NetCal** | **11** | **5** | 6 | 0 |
| **NetCal-M** | **11** | 3 | 8 | 0 |
| null-prior | 9 | 4 | 5 | 2 |
| null-segmentation | 9 | 3 | 6 | 2 |
| naive-mean | 4 | 2 | 2 | 7 |
| naive-median | 4 | 2 | 2 | 7 |

**A pass count is not a rank, because the methods are not asked the same number of questions.**
Only four methods are posed all eleven — `UEA21`, `GRP`, `NetCal` and `NetCal-M`, the four that
return both an interval and a recovered acuity threshold. The naive pair is posed four. Comparing
`naive-median`'s 2 of 4 with `NetCal`'s 5 of 11 as though they were the same measurement is the one
mistake this table makes easy, and it is the reason the posed column is first.

### The same card as bars

![Eleven panels, one per criterion, each with a horizontal bar per method on the same logarithmic
measured-divided-by-bar axis and a dashed line at one. The four coverage panels hold the longest red
bars of any panel; the point-error panel's bars are all short by comparison. NetCal's bars are green
and short in the A15 Maunder and A16 confound panels.](figures/step-3/f85_criteria_ratio_bars_light.png)

**Figure f85** — the same card drawn as bars, every criterion on **one shared ratio axis**, so a
length is comparable between panels as well as within one. That is what the grid cannot show, and it
reorders the failures: **the benchmark's deepest misses are in interval calibration, not in point
error.** Among the nine real methods, the worst coverage miss is `VHS24`'s **5.45×** at the 95%
level, while no method's point-error miss exceeds `GRP`'s **3.33×** and no width miss exceeds
`NetCal-M`'s 2.03×. Point error is the criterion the benchmark fails most *often* — 0 of 12 — and
the one it fails least *badly*.

## 2. The spec's criteria: nobody clears the point-error bar

![Seven panels — point error, worlds won against the raw-median floor, 90% interval width, and
coverage error at 50, 68, 90 and 95 percent nominal — each a horizontal bar per method against a
dashed threshold line. In the point-error panel every bar but HoSc98's own amber one sits right of
the line. In the width panel NetCal and NetCal-M are the two longest bars after
null-prior.](figures/step-3/f83_criteria_spec_light.png)

**Figure f83** — the spec's seven numeric criteria, each method against the bar in the criterion's
own units. The point-error panel is the one to read first: **it has no green bar at all.**

**Point error: 0 of 12.** The bar is `HoSc98`'s own pooled yearly cRMSE, so clearing it means
strictly beating the best published method, and none of the other twelve does. **The closest is
`naive-median` at 0.398** — a raw median of the counts, with no calibration in it at all — then
`Pathfinding` at 0.432; `NetCal` is 0.500 and `GRP` 1.116. `HoSc98` measures 0.3352 against a bar of
0.335, the same number rounded, which is why its own cell reads 1.001 rather than 1.000 and is drawn
as a tautology rather than a pass.

**The floor criterion is passed by one method in nine.** `HoSc98` beats `naive-median` in exactly 25
of 30 worlds, tying the bar. `NetCal` wins 6. Four methods — `VHS24`, `UEA21`, `GRP`, `NetCal-M` —
win **none**.

**Coverage and width pull in opposite directions, and the floors show why both must be read.**
`CEA17` is the only method to clear all four coverage levels, and it also defines the width bar.
`null-prior` — a returned prior, not a method — clears coverage at 50, 90 and 95 **by being 9.94
groups wide**, four times the width bar. A criterion that a returned prior passes is a criterion
with little power, and the width half is what catches it. `NetCal` clears 68% and 90% and misses 50%
and 95%, on an interval of **4.20 groups** — wider than every method except its own marginal arm
(`NetCal-M`, 5.06) and the returned prior.

## 3. The plan's criteria: where Step 3 is alone, and where its thesis is not

![Four panels — A14 reach as the share of observed years estimated, A15 Maunder level as a multiple
of truth on a log axis, A16 activity confound as absolute Spearman rho, and worlds won against the
chained reference Pathfinding. The reach panel splits the field in two at about 0.64 and 0.94. In
the Maunder panel UEA21, GRP and null-prior sit beyond 24x while NetCal and the naive floors sit at
about 0.94x. In the last panel HoSc98 is the only bar past the line at
20.](figures/step-3/f84_criteria_plan_light.png)

**Figure f84** — the plan's four criteria. The first three are where Step 3's case is strongest; the
fourth is the one it was written to win and does not.

**A15 and A16 are Step 3's, and not narrowly.** `NetCal` is the only method of four posed to clear
the activity confound (|ρ| = 0.129 against `UEA21`'s 0.621 and `GRP`'s 0.730), and on the Maunder
level it reads **0.94×** truth where `UEA21` reads 25.9× and `GRP` 24.1×. **The naive floors tie it
there** — `naive-mean` and `naive-median` are also at 0.94× — which is 03 §9's standing point: raw
counts in a minimum are near zero, so anything that does not inflate them inherits the right answer.
The win is over the two methods that reach the era and are wrong.

**Reach splits the field cleanly in two.** The five chained methods estimate **63–64%** of
observation-bearing years; everything else is at 94% or above. That same split is what produces the
`none` cells in the Maunder column: `HoSc98`, `SvSc16`, `VHS24`, `CEA17` and `Pathfinding` return no
estimate anywhere inside 1645–1715, so A15 cannot be measured for them at all.

**A18 is the uncomfortable one.** The criterion asks whether a method beats the chained reference
`Pathfinding` in at least 20 of 30 paired worlds. **`HoSc98` passes it, at 24 of 30.** `NetCal`
manages 9, `naive-median` 18, `naive-mean` 15. Read across the whole benchmark, the criterion does
not measure "concurrent beats chained"; it measures "beats `Pathfinding`", and the method that does
that best is a linear scaling from 1998. This does not change 05's reading of A18 as a failure for
Step 3 — it adds that the criterion was never specific to the thesis it was written for, and should
be restated against a named alternative rather than one arm of the comparison.

## 4. What this card cannot say

**Pooled hides the era structure, and the era structure is this project's whole subject.** Every
number here is the scenario-balanced S2–S4 pool. [03 §9's f44](step-3-03-global-network-calibration.md#9-the-benchmark-comparison-step-2s-eleven-with-netcal-in)
is the standing finding: `NetCal` holds the lowest-RMSE ribbon across essentially all of 1650–1850
and loses the pooled number to the data-rich years after 1850, where the floor and the chains are
strong. A pooled scorecard flatters methods that only exist late — and five of them, as §3 shows,
only exist late. Read f82 and f44 together or neither.

**This caveat now has a successor.** [20](step-3-20-the-period-card.md) cuts these same eleven
criteria on each world's own connectivity wall and measures what the pooling hid: `NetCal`'s point
error is 0.436 on connected years and **0.430** on disconnected ones, while the raw-median floor
goes 0.295 → 0.459 and the five chained methods return **nothing at all** past the wall. It also
shows that two of this card's bars were connected-period bars all along — `HoSc98`'s 0.335 is its
connected score to every digit.

**Every coverage and width cell for `NetCal` and `NetCal-M` rests on the sandwich defect.** 41 of
the 51 cells behind them carry the non-positive-curvature signature ([03 §9 under f33](step-3-03-global-network-calibration.md#9-the-benchmark-comparison-step-2s-eleven-with-netcal-in),
and [04](step-3-04-weak-mode-experiment.md)). The other methods' intervals have no such problem, so
those two columns are not like for like, in a direction that is not known. They are reported because
leaving them out would be the more misleading choice, not because they are settled.

**The two bars written from published scores are not neutral.** Point error and 90% width are
`HoSc98`'s and `CEA17`'s own values on this pool. A method can only pass them by beating a specific
competitor, and the competitor itself cannot pass its own. That is a defensible way to set a bar for
one new method and a poor way to rank thirteen; the amber cells mark it rather than hide it.

**`NetCal-H` is absent.** It was fitted in a separate 51-cell job
([17](step-3-17-the-godambe-correction.md), `outputs/step2/scores_netcalh/`) and is not in
`headline.csv`, so it is not on the same card as the rest.

## 5. What this changes

**Nothing about the Step 3 verdict.** [05](step-3-05-verification.md) stands at 7 pass / 7 fail over
its own fourteen criteria, which include criteria no other method is scored on. The eleven here are
a different and smaller set, and 5 of 11 is the same six failures read another way.

Two things are new and belong to Step 4's planning:

1. **The point-error bar is unreachable as written.** Nothing in the benchmark clears it, including
   four methods published after `HoSc98`. A criterion that the whole field fails is measuring the
   bar, not the methods, and Step 4 should state its point-error target against a pool and an era
   rather than against one competitor's pooled number. [20](step-3-20-the-period-card.md) does
   exactly that and finds the bar is reachable once the period is named: `NetCal` clears the
   disconnected frontier bar at 0.44×.
2. **A18 needs restating.** It is passed by a method that does not implement the thing it was
   written to test. The comparison it should make is against a named alternative on the eras where
   the two differ, which is what [03 §9's per-era table](step-3-03-global-network-calibration.md#9-the-benchmark-comparison-step-2s-eleven-with-netcal-in)
   already reports and what A18's pooled count discards.

## Reproducing this

```bash
conda activate gn-next-gen
python scripts/make_step3_criteria_matrix.py     # the CSV and f82-f84, ~17 s, no refit
python scripts/check_step3_claims.py             # re-derives every number above
```

The card is built by `gn_next_gen.benchmark.criteria`, which is also what f51 reads, so the two
cannot disagree about a bar. Sources, all already on disk: `outputs/step2/scores/{headline,floors,
scores,case_study_observers}.csv` and `outputs/step2/baselines/*/seed-*/*_series.parquet` with
`outputs/benchmark/S[234]/seed-*/open/` for A14.

## Figures

- **f82** (`f82_criteria_matrix_{light,dark}.png`, 159 / 162 kB) — the card as a grid.
- **f83** (`f83_criteria_spec_{light,dark}.png`, 171 / 171 kB) — the spec's seven, panel by panel.
- **f84** (`f84_criteria_plan_{light,dark}.png`, 98 / 98 kB) — A14, A15, A16 and A18.
- **f85** (`f85_criteria_ratio_bars_{light,dark}.png`, 203 / 202 kB) — all eleven as bars on one
  shared ratio axis, which is where the depth of a miss becomes comparable across criteria.

All three are built by `scripts/make_step3_criteria_matrix.py`, which prints the tally and the full
ratio grid so every number traces to a line of output and to
[`step3_all_method_criteria.csv`](data/step3_all_method_criteria.csv).
