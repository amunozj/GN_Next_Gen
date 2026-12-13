# Step 3 — The period card: the same criteria, scored on each side of the wall

*Renumbered 2026-12-13 — this report was **19**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 20 of 21 in the Step 3 sequence.** [Report 19](step-3-19-the-all-method-scorecard.md)
> reads Step 3's card for every method, pooled over 1610–2026. That pooling averages two regimes
> this project treats as different problems. This report cuts the same eleven criteria on
> connectivity — the years the overlap graph carries the anchor's scale into, and the years it does
> not. Start from [the reading guide](step-3-00-reading-guide.md).

**Verdict: the pooled card averaged a win and a loss. `NetCal`'s point error is flat across the
wall — 0.436 groups on connected years, 0.430 on disconnected ones — while the raw-median floor
degrades from 0.295 to 0.459 and five of the seven published methods return nothing at all past the
wall. `NetCal` beats the raw median in 4 of 30 worlds where the network is dense and in 16 of 30
where it is broken. That reversal is the step's thesis, and report 19's single pooled number could
not show it.**

**Read the bar before the pass.** Two criteria now take a *frontier* bar: the best score any eligible
published method reached in that period. Past the wall the eligible field is `UEA21` and `GRP`
alone, both 24–26× high on the Maunder level. `NetCal` clears the disconnected point-error bar at
0.44× — and so does the naive median, at 0.47×. **A weaker bar is not a stronger method.** Every
frontier bar below is printed with its setter and that setter's share of the period.

| | |
|---|---|
| partition | per world, per year, from **that world's own** overlap graph — never the real record's ([T1](step-3-05-verification.md)) |
| periods | **connected**, **disconnected-early**, **disconnected-late**; absent years are not a period |
| criteria | the same **11** transferable criteria as report 19; the two runtime rows have no period |
| worlds | the standing pool: S2–S4, 30 worlds, except A15 (S3 alone) |
| compute | **no refit** — 40 s to rebuild 30 graphs, then the committed score tables |
| numbers | every cell is a row of [`step3_period_criteria.csv`](data/step3_period_criteria.csv) |

---

## 1. The partition, before anything is scored on it

![Thirty horizontal rows, one per benchmark world, with year on the horizontal axis from about 1655
to 2026. Each row is red on the left, blue through the middle, and amber for a short block at the
right end. The red-to-blue edge falls at the same place, 1774, in twenty-eight rows; in the bottom
two it falls at 1841. A dashed vertical line marks 1774. Thin grey slivers appear inside the red
region where no observer was active.](figures/step-3/f88_world_connectivity_light.png)

**Figure f88** — each world's own wall, measured from its own graph. **Read this before the card.**
28 of the 30 worlds wall at **1774**, exactly where the real record does; two break the link 67
years later, at 1841. The split is per world, so those two needed no special case. Across the pool
the partition is 6 968 connected year-rows, 2 979 disconnected-early, 480 disconnected-late and 561
absent.

**The era labels could not have done this.** `scoring.ERAS` names two disconnection eras, but they
are the real record's zero-edge windows (1727–1745, 1777–1798) *padded out* so the nine eras tile
contiguously. The graph's actual wall is 1774, which sits **inside** `second-disconnection`. An era
split would have called 1774–1798 disconnected when it is the reconnected tail — and it did: on the
era cut the five chained methods appeared to reach 14 disconnected years. On the graph cut they
reach **none**.

**The amber tail is a construction artifact, not a result.** It is 2011–2026 in all 30 worlds, 16
years every time. The v1.3 database ends at 2010 and KMAS is withheld because it serves as the
reference areas ([ADR-009](../06_decisions/ADR-009-reference-survey-and-anchored-epochs.md)), so the surviving SWPC
station overlaps nobody. On the real record that extension *is* connected — resistance
5.10 × 10⁻⁶ at 2026 against the RGO anchor, 1.81 × 10⁻⁶ against Debrecen, on 2 active stations.
Its column is drawn and labelled `(artifact)`; nothing in it is evidence about reach into the early
record.

**Absent is measured on observer-days, not on careers.** The two readings disagree on 454 year-rows:
448 sit inside some sparse early observer's career with nobody actually observing, and 6 carry
observations only from stations the graph drops for reporting too few distinct counts. A year nobody
observed cannot sit in reach's denominator.

---

## 2. The card

![Three grids side by side, one per period, thirteen method rows by eleven criterion columns, green
where a method clears its bar and red where it misses. The connected grid is full. In both
disconnected grids the top four rows — HoSc98, SvSc16, VHS24 and CEA17 — and the Pathfinding row are
entirely grey, reading "none"; the A16 and A18 columns are entirely grey, reading "n a". The NetCal
rows carry a number in every remaining column, and their point-error cells are green in the
disconnected grids where they are red in the connected one.](figures/step-3/f86_period_matrix_light.png)

**Figure f86** — the same eleven criteria, scored separately on each side of each world's wall.
Each panel names its two frontier bars with the method that set them and that method's share of the
period. **The disconnected field is two methods deep**: `UEA21` reaches 83% of the early period and
`GRP` 99%, and the five chained methods reach 0%.

### The two bars that move, and the nine that do not

| criterion | bar | connected | disconnected-early | disconnected-late |
|---|---|---|---|---|
| point error, cRMSE | frontier | **0.335** `HoSc98`, 95% | **0.982** `UEA21`, 83% | **0.489** `GRP`, 100% |
| 90% interval width | frontier | **2.49** `CEA17`, 94% | **4.68** `UEA21`, 83% | **4.11** `GRP`, 100% |
| coverage ×4, A14, A15, A16, A18 | absolute | unchanged | unchanged | unchanged |

The connected bars are the published ones. `HoSc98`'s connected cRMSE is **0.335196** — equal to its
pooled headline value to every digit, because it contributes no disconnected year at all — and
`CEA17`'s connected width is 2.486 against the card's 2.49. **Step 3's two field-derived bars were
connected-period bars all along, and the pooled card never said so.**

Coverage, A14, A15, A16 and A18 keep absolute bars: a miscalibrated interval is miscalibrated
whoever else is worse.

### Who may set a bar

Only the seven published methods, and only on ≥ 80% of the period. `NetCal` cannot set the bar it is
judged against, and the four floors are a reported baseline, not a standard.

One further rule earns its place. **The 90% width bar requires 90% coverage.** Narrowest-wins hands
the bar to the most overconfident method on the board, and in the connected period it did: `HoSc98`'s
interval is 0.61 groups wide, narrower than anyone's, and it misses all four coverage bars. With the
gate in place `CEA17` sets that bar instead.

The 80% eligibility rule **never fired**: no method in any period scored between 0% and 80% of the
years. On the graph cut a method either reaches a period or it does not.

---

## 3. What the split shows that the pool hid

![Eleven panels, one per criterion, each with two horizontal bars per method — plain for connected
years, hatched for disconnected. The axis is logarithmic and a dashed line marks the bar. In the
point-error panel NetCal's hatched bar is shorter than its plain bar and falls left of the dashed
line while the plain bar falls right of it; the same reversal appears for NetCal-M. In the A15 panel
UEA21 and GRP run far past the line at 8.65 and 8.03 while NetCal sits at
0.31.](figures/step-3/f87_period_ratio_bars_light.png)

**Figure f87** — every criterion as measured ÷ bar, connected beside disconnected. A bar that grows
crossing the wall is a method that degrades where the network breaks. Ratios are clipped at 6× so
one 26× miss does not flatten the rest; the printed number is the true one.

**Point error does not move for `NetCal`, and moves for everyone else.**

| method | connected | disconnected-early | disconnected-late |
|---|---|---|---|
| `NetCal` | 0.436 | **0.430** | 0.393 |
| `NetCal-M` | 0.520 | 0.467 | 0.397 |
| `naive-median` | **0.295** | 0.459 | 0.401 |
| `UEA21` | 0.854 | 0.982 | 0.648 |
| `GRP` | 0.942 | 1.027 | 0.489 |
| `HoSc98`, `SvSc16`, `VHS24`, `CEA17`, `Pathfinding` | 0.335–0.923 | — | — |

The raw median is the best thing on the board where the network is dense, and its error grows 56%
where it breaks. `NetCal` is unchanged. **That is the whole claim, and the pooled card
averaged it to a single number that is true of neither regime.**

**The floor criterion reverses.** `NetCal` beats the raw-median floor in **4** of 30 worlds on
connected years, **16** of 30 on disconnected-early and **18** of 30 on disconnected-late. It misses
the 25-of-30 bar in every period — but the direction of the comparison flips at the wall.

**A15 is where the gap is largest and the bar is absolute.** On S3's grand minimum, `NetCal` recovers
0.94× the true level and `NetCal-M` 0.97×, against `UEA21`'s **25.9×** and `GRP`'s **24.1×**. This is
not a frontier-bar effect: the bar is a fixed 3×. The two naive floors also pass (0.94×), which is
worth saying plainly — in a minimum there is nothing to amplify, so reporting the raw counts is
nearly right, and A15 separates `NetCal` from the published methods but not from doing almost
nothing.

**`NetCal` pays width for calibration.** Its 90% interval is 6.43 groups wide on disconnected years
against `UEA21`'s 4.68, so it misses the width bar at 1.38× — while passing 90% coverage, which
`UEA21` also passes. Narrower is not better when the question is whether the interval holds the
truth.

---

## 4. Two questions that cannot be asked past the wall

**A18, concurrent beats chained.** `Pathfinding` returns no estimate in any disconnected year, so
there is nothing to pair against. The cell is `n/a` with that reason, not a miss. **The criterion
written to test Step 3's thesis is undefined precisely where the thesis matters**, which is itself
the finding: the frontier bar on point error is what replaces it.

**A16, the activity confound.** Of the 4 500 case-study observer rows, **18** sit in a disconnected
period — 2 per method, against a minimum of 3 for a rank correlation. The panel of ten observers per
world was drawn from the connected record. This is a fact about the panel, not about any method, and
it is a gap worth closing: A16 asks whether a method's recovered acuity tracks solar activity, and
the early record is where that confound would bite hardest.

---

## 5. What this card cannot say

- **A pass against a frontier bar is a statement about the field that showed up.** `NetCal`'s
  disconnected point-error pass is against `UEA21` on 83% of the period. The naive median clears the
  same bar more comfortably. Neither fact makes `NetCal` accurate in absolute terms.
- **Nothing here is a reconstruction of the real record.** These are 30 synthetic worlds whose wall
  happens to land where the real record's does in 28 of them.
- **The late block is an artifact of what was withheld.** Read it as a check that nothing breaks
  when the graph fragments, never as reach into the early record.
- **A15 rests on S3 alone**, ten worlds, and on an imposed minimum depth (amplitudes ÷ 30).
- **`NetCal-H` is absent**, as in report 19: it was fitted in a separate job and is not in
  `headline.csv`.
- **The pooled card stands.** Report 19 is not corrected by this one; 20 is a second cut of the same
  663 cells. Scored with a single all-years period, this code reproduces all 663 cells of
  `scores.csv` with maximum absolute difference **0** on bias, cRMSE, all four coverages and the 90%
  width.

---

## 6. What this changes

1. **Step 3's point-error and width bars are connected-period bars.** Quoting either against a
   method's whole-record score compares a method on 1610–2026 with `HoSc98` on 1774–2010. Step 4's
   acceptance criteria should be stated per period.
2. **The thesis has a number now, and it is not A18.** Concurrent calibration's advantage over the
   raw floor appears only past the wall: 4 of 30 worlds against 16 of 30. A18 cannot express this,
   because its chained reference is absent there.
3. **A14's bar is the one `NetCal` nearly meets and misses**: 0.937 of the disconnected period
   against a 0.95 bar. Worth a look before Step 4 fixes the bar.
4. **The A16 observer panel needs early observers.** Two per method is not a correlation.

---

## Reproducing this

```bash
python scripts/make_step3_period_card.py        # the CSV and f86-f88, ~1 min
python scripts/check_step3_claims.py            # re-derives every number quoted here
pytest tests/test_benchmark_connectivity.py tests/test_benchmark_criteria.py tests/test_scoring.py
```

The connectivity tables are cached at `outputs/step2/scores/world_periods.parquet` and
`world_station_periods.parquet`; delete them to rebuild the 30 graphs from scratch.

## Figures

| code | what it shows |
|---|---|
| [f88](figures/step-3/f88_world_connectivity_light.png) | the partition: each world's wall, and the artifact tail |
| [f86](figures/step-3/f86_period_matrix_light.png) | the eleven criteria as three grids, one per period |
| [f87](figures/step-3/f87_period_ratio_bars_light.png) | connected against disconnected, criterion by criterion |
