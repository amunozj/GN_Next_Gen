# Step 2 — how an observer is built

- Reading order: [`step-2-00-reading-guide.md`](step-2-00-reading-guide.md) — this is report **02** of four
- Companion to: [`step-2-01-world-construction.md`](step-2-01-world-construction.md) (how a world is built)
  and [`step-2-03-blind-benchmark.md`](step-2-03-blind-benchmark.md) (the scores)
- Figures: `f93a`–`f93e` (the career), `f94a`–`f94e` (one day), `f95`–`f98` (the standing rules)
- Table: [`data/step2_observer_build.csv`](data/step2_observer_build.csv) — 13 observers' parameters
- Script: `scripts/make_step2_observer_figures.py` · builders: `src/gn_next_gen/viz/observerbuild.py`
- World shown: **S2, seed 20262122** — 467 observers, 1,123,848 station-days, 57 breaks

## Verdict

**A synthetic observer is a real historical observing calendar plus seven drawn
parameters.** The calendar — which days this person looked at the Sun — is transplanted
whole from the v1.3 database; there is no cadence model. Everything else is drawn once per
observer and then applied day by day: an acuity threshold that drifts and occasionally
jumps, a soft detection curve, per-day seeing, a grouping-convention miscount, and a rate
of silently omitting blank days.

The generator is **deliberately misspecified against the Step 4 model** in four structural
ways — soft logistic detection with per-day jitter where the model will assume a smooth
curve with no noise; abrupt breaks where it will assume a smooth walk; copied neighbours
where it will assume independence; and clustered truth. Two of the four live here in the
observer layer. A benchmark that reused Step 4's own assumptions would overstate its
performance, which is the whole reason this layer is built the way it is.

Three observers are animated side by side throughout, one per era. They are
**hand-picked for legibility, not sampled** — a third of the horizontal space each, so a
frame can be read from the back of a room.

| | station 73 | station 328 | station 755 |
|---|---|---|---|
| era | 1682–1718 | 1871–1900 | 1947–2004 |
| base acuity θ₀ | 17.40 MSH | 8.58 MSH | 12.63 MSH |
| softness *w* | 0.762 | 0.976 | 0.420 |
| seeing σ | 0.327 | 0.241 | 0.429 |
| drift σ (per √yr) | 0.137 | 0.136 | 0.165 |
| MNAR ω | 0.073 | **0.436** | 0.106 |
| breaks (documented) | 0 (0) | 1 (**0**) | 1 (**1**) |
| calendar days → reported | 7170 → 7036 | 7584 → **6684** | 15389 → 14891 |
| realised θ range | 4.1–19.6 MSH | 6.3–35.7 MSH | 2.9–13.6 MSH |

Between them every mechanism fires: 328 hides nearly one blank day in ten and breaks
without saying so; 755 declares its break; 73 is a Maunder-era career with sparse days and
no break at all.

---

## 1. The career (f93)

Two rows, three columns, same axes in every frame. Top: acuity θ(t) in MSH, log scale.
Bottom: reported groups per day.

### f93a — the real calendars

![Three columns, each with a rug of observing days along the bottom row; the early career is sparse, the modern one near-continuous](figures/step-2/f93a_real_calendars_light.png)

**Figure f93a** — The first thing an observer *is*: a transplanted calendar. These are
real observing days from the v1.3 database — 7170, 7584 and 15389 of them. **There is no
cadence model anywhere in the generator**; a gap in the rug is a gap a real person left.
That matters because cadence and acuity are confounded in the real record, and a
synthetic cadence drawn from a tidy distribution would make the benchmark easier than the
problem.

### f93b — the base acuity

![A flat horizontal line added to each top panel at each observer's base threshold](figures/step-2/f93b_base_acuity_light.png)

**Figure f93b** — Each observer draws one base threshold,
`θ₀ = exp(N(ln 35, 0.75))` MSH — 17.40, 8.58 and 12.63 here. θ is the area at which the
observer detects half the time: the soft twin of the legacy hard acuity threshold, and the
parameter the scorer asks each baseline to recover.

### f93c — the drift

![The flat lines replaced by wandering random walks, the early career's walk visibly jumping across its long gaps](figures/step-2/f93c_career_drift_light.png)

**Figure f93c** — A random walk in log θ with increments `N(0, drift_σ·√Δyears)`,
evaluated on the observer's **own** days. Scaling by the real gap is the point: a career
with a ten-year interruption drifts across the interruption, so an observer who returns
after a decade returns a different observer. Realised ranges span a factor of 4.8 (73),
5.7 (328) and 4.7 (755) over a single career.

### f93d — the breaks

![Step discontinuities added to two of the three walks, one marked as documented and one not](figures/step-2/f93d_breaks_light.png)

**Figure f93d** — `Poisson(0.8 · span_years / 100)` abrupt jumps of `N(0, 0.35)` in log θ,
each documented with probability 0.5. Station 755's break is documented; station 328's is
not. **A method may see only the documented ones** — in this world, 57 breaks across 467
observers, of which 35 are documented and **22 are invisible by construction**. Criterion A21 in the benchmark
report scores break detection against the sealed full list, which is why that list is
sealed and the metadata table is not.

### f93e — the record

![The bottom rows filled with reported daily counts, with visible gaps where days were omitted](figures/step-2/f93e_the_record_light.png)

**Figure f93e** — What each observer actually wrote down. The gaps are MNAR omissions:
station 328 reports 6684 of its 7584 calendar days — it silently drops **900 days, 11.9%**
— while 73 and 755 drop 1.9% and 3.2%. Those gaps are not missing at random (§2.3 below),
and they fall where the Maunder Minimum is decided.

---

## 2. One day's detection (f94)

One day per observer, the same day in every frame; x is log area in MSH, y is detection
probability. The three days have 12 visible groups each, by selection — a legible day the
observer actually worked.

### f94a — the day's groups

![Rug ticks along the x-axis marking twelve true group areas, spread over three decades of area](figures/step-2/f94a_the_days_groups_light.png)

**Figure f94a** — The truth for 1682-06-11, 1871-02-25 and 1947-09-11: twelve groups on
the disc, areas spread across roughly three decades. Of those twelve, 10, 5 and 11
respectively are above the 28.084 MSH anchor floor — that is the estimand for the day.

### f94b — the threshold

![A vertical line added at each observer's acuity on that day](figures/step-2/f94b_the_threshold_light.png)

**Figure f94b** — The observer's θ on that specific day, read from the **stored**
trajectory: 17.72, 8.62 and 12.56 MSH. Note that these sit *below* the anchor's 28.084
MSH floor — on a good day these observers see more than the estimand asks for, and on a
bad day fewer. Neither the direction nor the size of that offset is told to any method.

### f94c — the logistic

![A sigmoid curve rising through each threshold, steep for the modern observer and gentle for the middle one](figures/step-2/f94c_the_logistic_light.png)

**Figure f94c** — `P(detect) = logistic((ln a − ln θ) / w)`. The softness *w* is what
makes this a *soft* threshold: at w = 0.420 (station 755) the curve is comparatively
sharp, at w = 0.976 (station 328) it is so gentle the observer is nearly as likely to miss
a group twice its threshold as to see one at half. The legacy hard-threshold observer is
the w → 0 limit; scenario S5 sets exactly that.

### f94d — the seeing blur

![A second, flatter curve overlaid on each logistic, showing the effect of per-day area jitter](figures/step-2/f94d_seeing_blur_light.png)

**Figure f94d** — Before the test, each group's area is jittered:
`ln a′ = ln a + N(0, seeing_σ)`, drawn **per group per day**. The overlaid curve is the
effective one — the logistic convolved with that Gaussian. It is flatter than the
logistic, and the flattening is pure extra noise with no counterpart in the Step 4 model.
This is misspecification #1 of the four.

### f94e — the count

![The twelve ticks coloured by detected or missed, with the reported count annotated](figures/step-2/f94e_the_count_light.png)

**Figure f94e** — The Bernoulli draw: which groups were actually detected. Reported counts
that day were 12, 7 and 10 — against estimands of 10, 5 and 11. Station 73 writes **more**
than the estimand (it sees below the anchor floor and splits a group); station 755 writes
fewer. **This single step is the only stochastic one shown**, and it is not reproducible
from a fresh RNG: `observe` runs one shared generator across the whole network in
population order, so the figure plots the stored draw rather than a re-drawn one.

---

## 3. The reporting layer (f95)

![Three panels: a split-and-merge count distortion, an MNAR omission probability falling with activity, and a year of daily records collapsing into one yearly statement](figures/step-2/f95_reporting_layer_light.png)

**Figure f95** — Three things that happen *after* detection, none of which any baseline
models.

1. **Grouping convention.** A detected group is occasionally written as two
   (`+Binomial(n, p_split)`) and a pair occasionally as one
   (`−Binomial(n−1, p_merge)`), with `p_split, p_merge ~ |N(0.02, 0.01)|`. Both are
   miscounts of the same Sun, and they do not cancel: splitting acts on *n*, merging on
   *n−1*, so the net bias is positive and grows with the count.
2. **MNAR omission.** `P(omit) = ω · clip(1 − activity_scaled, 0, 1)`, applied **only to
   days with zero groups**. A blank day is likeliest to go unrecorded exactly when the Sun
   is quiet. ADF's missing-at-random assumption denies this, and the quiet Sun is where
   the Maunder Minimum is decided, so the error is not a nuisance — it is aimed at the
   conclusion.
3. **Blanket statements.** 3% of observers, assigned to the earliest starters, have their
   daily record replaced by yearly statements carrying a *kind*: a literal one means every
   covered day really was blank, a rhetorical one does not. Hoyt & Schatten read generic
   statements as daily observations; Neuhäuser et al. (2018) showed that inflates the
   implied observing effort. Here the distinction is in the data and no method is told
   which is which.

A fourth, not shown as a panel: **5% of observers copy a neighbour.** A copier is resolved
*after* its partner and reproduces what the partner actually wrote, minus the occasional
dropped group (`−Binomial(n, 0.05)`), rather than drawing independently from the same
parameters. That is the difference between correlated error and none, and it is
misspecification #3.

---

## 4. The population draw (f96)

![Four panels of drawn parameter distributions — acuity, softness and seeing, drift and MNAR, and breaks per century — each with its generating law annotated](figures/step-2/f96_population_rules_light.png)

**Figure f96** — Every observer in the world comes from these laws, drawn once per career:

| parameter | law | what it controls |
|---|---|---|
| `base_threshold_msh` | `exp(N(ln 35, 0.75))` | acuity, median 35 MSH |
| `softness` | `exp(N(ln 0.45, 0.30))` | how soft the threshold is |
| `seeing_sigma` | `\|N(0.25, 0.08)\|` | per-day area jitter |
| `p_split`, `p_merge` | `\|N(0.02, 0.01)\|` | grouping miscounts |
| `mnar_omega` | `clip(N(0.25, 0.15), 0, 0.8)` | blank-day omission |
| `drift_sigma` | `\|N(0.08, 0.04)\|` | career drift, per √year |
| breaks | `Poisson(0.8 · span_years / 100)`, jumps `N(0, 0.35)`, documented w.p. 0.5 | abrupt changes |
| copiers / blanket | 5% / 3% of the population | correlated error, non-numeric records |

The acuity law puts most observers inside the 0–100 msd band where Usoskin et al. (2016b)
place real observers back to 1749, with a tail of poor instruments. The mean drift,
**0.08 per √year**, is `exp(−2.53)` — all but identical to the fitting model's declared
`DRIFT_LOG_SIGMA_MEAN = −2.5`. That near-agreement is worth flagging in both directions:
it means the drift prior is not fighting the data, and it means the drift layer is the one
place the benchmark is *not* adversarial.

---

## 5. The ten named archetypes (f97)

![A gallery of ten small panels, each an acuity trajectory, labelled with the one pathology it isolates](figures/step-2/f97_archetype_gallery_light.png)

**Figure f97** — Ten observers are not drawn from the population but set by hand, each
isolating one pathology so §8 of the benchmark report can ask which method survives which.
The x-axis is fraction of career, because the spans run from 2 years to 103 years and a
shared calendar axis collapses the short ones to dots.

| archetype | station | θ₀ (MSH) | the one thing it isolates | days |
|---|---|---|---|---|
| `clean-modern` | 459 | 10.0 | nothing — the control: no drift, no MNAR, no miscount | 6922 |
| `sparse-maunder` | 2 | 60.0 | a poor instrument in the Maunder era, ω = 0.5 | 863 |
| `break-undocumented` | 332 | 45.0 | one invisible break in a 1874–1976 record | 37465 |
| `break-documented` | 418 | 45.0 | the same break, declared | 10890 |
| `copier` | 460 | 30.0 | correlated error | 365 |
| `blanket-statements` | 1 | 50.0 | a record that is prose, not numbers | 214 |
| `zero-omitter` | 736 | 30.0 | ω = 0.8, the MNAR extreme — 4783 of 17726 days dropped | 17726 |
| `slow-drift` | 464 | 35.0 | drift σ = 0.3, nearly 4× the population mean | 10091 |
| `poor-instrument` | 722 | 100.0 | acuity far out in the tail | 517 |
| `leaf-node` | 202 | 40.0 | 68 days scattered over 48 years, almost no overlap | 68 |

Their parameters are the second block of
[`data/step2_observer_build.csv`](data/step2_observer_build.csv). `clean-modern` is the
one to watch: a method that cannot recover **that** observer has a problem that is not the
data's fault.

---

## 6. Scenario surgery and the acuity clip (f98)

![Three panels: a step-function detection curve for the perfect observer, five drift trajectories at increasing drift scale, and seven careers stepping down together at 1850](figures/step-2/f98_scenario_surgery_light.png)

**Figure f98** — Scenarios are built by **surgery on one drawn population**, so a
comparison isolates the knob rather than the draw.

1. **`_perfect` (S5).** Detection error off and `softness = 0`: the logistic becomes an
   exact step at θ. This is the legacy hard-threshold observer, and it is the ceiling —
   any method that cannot do well here has a problem independent of observer error.
2. **The drift ladder (S7 / S11 / S12 / S13 / S9) at scale 0 / 0.25 / 0.5 / 1.0 / 1.75.**
   All five share seed 20268122, so they are the same Sun and the same calendars with
   only `drift_sigma` scaled. Station 487 is shown: base 9.40 MSH throughout, drift σ
   0.000 → 0.046 → 0.092 → 0.183 → 0.321. The flat rung is not a drawing error; it is what
   `drift_scale = 0` means.
3. **`_with_synchronous_break` (S4).** An era-wide break of **−0.45 in log θ at
   1850-01-01** added to every career spanning it. Seven S4 careers do; the figure shows
   those seven in one world, within ±12 years. Six step down together by −0.448 to −0.484,
   median **−0.451** against the planted −0.45.

   **The seventh (station 279) steps the wrong way, by +0.565, and this is a generator
   bug, not a draw.** `_with_synchronous_break` inserts the new day into a *sorted*
   `break_days` tuple but *appends* the jump to `break_jumps`, and
   `threshold_trajectory` zips the two positionally. Any career with a drawn break after
   1850 therefore gets its jumps swapped. Station 279 has one drawn break at 1863-05-18:
   the planted −0.45 landed there and the drawn +0.565 landed at 1850.
   **Not fixed here** — fixing it changes S4's worlds on disk and would invalidate the
   committed S4 scores. Flagged for an out-of-band fix with a re-run; see
   [What this does not establish](#what-this-does-not-establish).

**The acuity clip.** The fitting model clips acuity to a finite band. In this world 0.959% of
station-days fell outside the **[1, 500] MSH** clip these worlds were generated under — about 1% of
the truth not representable by the model fitted to it, against a declared tolerance of 1%. Measured
worst-seed shares at that clip: S1 0.44%, **S2 0.96%**, S3 0.86%, S4 0.47%, and **S8 7.4%**, which is
why S8 was retired.

**Updated 2026-12-13.** The default ceiling moved to **200 MSH**
([ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md)) and the shares
roughly tripled: S1 3.77%, **S2 3.05%**, S3 3.31%, S4 3.73%, S9 4.51%, S8 12.4%. The generator's
tolerance rose from 1% to 5% to match. **The scores in these reports were produced at the old clip**
and are unaffected; what changes is that a *future* score on these worlds carries about 3%
unreachable truth rather than about 1%.

---

## Animating these in PowerPoint

Every frame in a sequence is **1560 × 585 px** (12.0 × 4.5 in at 130 dpi, 16:6 — room for
a slide header and footer), with the three observer columns pinned to the same rectangles
in every frame.

1. Drop `f93a_…` through `f93e_…` on five consecutive slides (or `f94a_…`–`f94e_…`).
2. Give every picture the same size and position: *Picture Format → Size*, then
   *Align → Center* and *Align → Middle*.
3. Advance the slides. The axes do not move and each frame only adds.

Use a plain cut, not a morph or cross-fade — the frames are already registered. The
standalone figures (f95–f98) are the same canvas, so they drop into the same deck without
resizing. `*_dark.png` variants are the same frames on a dark surface.

`tests/test_viz.py::test_every_frame_of_a_sequence_shares_one_canvas` fails the suite if
any frame's canvas drifts.

---

## What this does not establish

- **S4's synchronous break is mispaired for some careers.** See f98 above: 1 of the 7
  careers shown. The scale of the effect across the whole S4 grid has not been measured,
  and the S4 scores in [`step-2-03-blind-benchmark.md`](step-2-03-blind-benchmark.md) §4 were
  computed against the mispaired worlds. The bug affects only careers with a drawn break
  *after* the planted one, so most careers are unaffected — but "most" is not a number
  until it is measured, and it has not been.
- **The three animated observers are hand-picked.** Stations 73, 328 and 755 were chosen
  for era coverage and legibility, not sampled. They are illustrations of the rules, not
  evidence about the population; f96 is the evidence about the population.
- **One world, one seed.** Every realised number here is S2 seed 20262122's draw.
- **The chosen detection days are the most legible days each observer worked**, filtered
  to 5–12 visible groups. A typical day has fewer.
- **No score is claimed.** Nothing here says any method is better than another; that is
  the benchmark report's job, under ADR-007.

## Reproducing

```bash
conda activate gn-next-gen
python scripts/make_step2_observer_figures.py   # 28 PNGs + the observer table
pytest tests/test_viz.py -q                     # canvases, captions, size limits
```

The script reads the sealed observation, threshold, break and statement tables for S2 seed
20262122 (plus S4, S7, S11, S12, S13 and S9 for f98), writes
`docs/results/data/step2_observer_build.csv`, and exits non-zero if any figure exceeds the
400 kB commit limit (largest here: 192 kB).
