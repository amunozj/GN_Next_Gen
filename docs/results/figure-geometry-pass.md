# Figures: reclaiming the page width

**Verdict.** Every committed figure outside the pinned slide frames now reads at full page
width: aspect ratios run **0.91–2.84**, down from **1.05–5.20**, and **12.7 million blank
pixels** are gone. The worst offender, f49, went from **2802 × 548** — 48% of it blank paper —
to **1470 × 548**. The thirty f90–f98 slide frames are **byte-identical**; they were never
touched.

Almost all of it was one bug, in one function.

## The bug

`caption()` drew the caption as a single, unwrapped `fig.supxlabel`. A caption longer than the
figure hung off both edges, and `save_both_modes` saves with `bbox_inches="tight"`, which
**grows** the canvas to enclose whatever is hanging off it. The plot kept its size. Everything
the crop added was blank.

Reproduced exactly, on an 11.4 × 4.2 in figure — f49's own size — with f49's own caption:

| caption | saved canvas |
|---|---|
| one line, 394 characters | **2802 × 548** |
| the same words, wrapped | **1470 × 548** |

2802 px is f49's committed width to the pixel. Because `supxlabel` is centred, the canvas grew
symmetrically, which is why the waste showed up as a matched pair of gutters rather than as an
obviously broken margin — and why it was easy to miss.

![Three horizontal-bar panels — yearly centred RMSE, yearly bias, and coverage at nominal 0.50 — with eleven methods on a shared y-axis, pooled bars behind per-scenario markers. The panels span the full width of the image with no blank margin.](figures/step-2/f49_pooling_and_realism_light.png)

**Figure f49** — the same figure that was half blank paper, now filling its canvas. Nothing
about the plot changed; only the caption wraps. This is the shape the PI's reference case,
f14, has always had.

f14 was unaffected throughout, and that is the tell: its caption is 131 characters and always
fit. f41 and f42 also escaped, because their captions carried hand-written `\n` breaks — a
workaround for this bug, written before anyone knew what it was. Those breaks are now removed,
so their captions wrap to two lines instead of four and give the panels the height back.

## What changed

| | figures | change |
|---|---|---|
| Caption wrapped | 24 | `caption()` wraps to the figure's own width |
| `figsize` changed | 29 builders | over-wide three-across panels narrowed; figures the caption fix left too narrow widened |
| Unchanged, already right | 26 | includes f14 |
| Pinned frames, byte-identical | 30 | f90–f98 |

Narrowing a figure *raises* its effective font size: the page scales any figure to ~830 px, so
a 15.6 in figure is shrunk harder than a 12.4 in one. That is why the three-across panels
(f56–f65, f81, f89) were narrowed rather than only made taller.

### Worst ten, before and after

| figure | before | aspect | after | aspect |
|---|---|---|---|---|
| `f78_drift_forward_match` | 2982 × 573 | 5.20 | **1426 × 573** | **2.49** |
| `f49` / `f50_pooling_and_realism` | 2802 × 548 | 5.11 | **1470 × 548** | **2.68** |
| `f74_drift_cohort` | 2858 × 560 | 5.10 | **1470 × 560** | **2.62** |
| `f30_path_consistency` | 2373 × 483 | 4.91 | **1263 × 483** | **2.62** |
| `f75_drift_scale_v2` | 2553 × 560 | 4.56 | **1444 × 560** | **2.58** |
| `f22_structural_ensemble` | 2103 × 470 | 4.47 | **1340 × 522** | **2.57** |
| `f73_drift_scale_range` | 2344 × 548 | 4.28 | **1382 × 548** | **2.52** |
| `f18` / `f32_baseline_scores` | 1995 × 470 | 4.25 | **1418 × 560** | **2.53** |
| `f52_drift_spectrum` | 2247 × 535 | 4.20 | **1367 × 535** | **2.56** |
| `f20` / `f33_interval_coverage` | 2003 × 676 | 2.96 | **1262 × 728** | **1.73** |

f20 is the instructive one: its aspect looked respectable at 2.96, but **63%** of its width was
gutter — the real plot was only 741 px. Aspect alone would not have caught it.

The full table is `outputs/figure_geometry.csv`, written by
`scripts/audit_figure_geometry.py`.

## Why the frames are safe

The f90–f98 sequences are pinned to 1560 × 585 so they overlay on consecutive PowerPoint
slides (PI, 2026-12-07). At 12 in wide their captions already fit on one line, so wrapping is a
no-op for them. This was not assumed: all thirty were re-rendered to a scratch directory and
compared against the committed files. **All 60 light and dark files are byte-identical**, and
`test_every_explainer_figure_uses_the_sixteen_by_six_canvas` still passes.

## What now guards it

Two tests over the committed PNGs — the artefact a reader opens, not the intent of the code:

- `test_every_non_frame_figure_reads_at_page_width` — aspect within 0.85–3.2:1.
- `test_no_committed_figure_wastes_its_width_on_blank_paper` — under 8% blank margin **on both
  sides**, measured by importing `audit_figure_geometry.measure` so the test and the audit
  cannot drift apart.

Both sides, not one: a centred caption that overhangs grows the canvas symmetrically, whereas
a single blank side is an ordinary sparse panel. f38's right panel holds one line of text
saying the per-era data is not there, which leaves a 10% margin on that side alone and is not a
layout fault.

A fourth test, `test_an_unwrapped_caption_would_have_widened_the_canvas`, asserts that an
unwrapped caption *still* widens the canvas — so if matplotlib ever changes and the guard goes
vacuous, it fails loudly rather than passing for the wrong reason.

## Qualifications

- **The aspect floor is loose (0.85), the ceiling tight (3.2).** Width is fixed by the page and
  height is not; a reader scrolls past a tall figure but cannot zoom into a squashed one. f87,
  a 4 × 3 panel grid, is legitimately 0.91 and is not exempted — the floor accommodates it.
- **f87 was left at its size on purpose.** It is 379 kB against the 400 kB commit limit, and
  widening it would have risked the limit for a cosmetic gain. It is the only figure where the
  size limit, not readability, decided the answer.
- **Two figures claim the code f52.** `f52_structural_ensemble`
  (`scripts/make_step3_figures.py:253`) and `f52_drift_spectrum`
  (`scripts/run_drift_spectrum_experiment.py:658`). Only the latter is committed and embedded;
  the former has never been written, because it skips for want of a `structural.csv` with
  NetCal cells. Pre-existing, latent, and **not fixed here** — renumbering touches a figure
  that `step-3-05-drift-spectrum.md` cites.
- **f52 and f48 were redrawn from cached arms, not refitted.** Their scripts refit unless the
  arms match the current commit. Neither the data nor the fit changed — only the caption and,
  for f48, the figsize — so both were redrawn from the same `spectrum.parquet` and
  `series.parquet` files that produced the committed figures.
- **No report text needed editing.** No stem changed, and the only pixel sizes quoted in any
  report are the frames' 1560 × 585, which still holds.

## Reproducing

```
python scripts/make_step1_figures.py
python scripts/make_step2_figures.py
for f in scripts/make_step3_*.py; do python "$f"; done
python scripts/run_weak_mode_experiment.py --report      # f48
python scripts/audit_figure_geometry.py
```

About 10 minutes in total. `make_step3_ladder_table.py` is 171 s of it and recomputes the
ladder rather than reading a cached table; everything else draws from `outputs/`. The two frame
scripts are deliberately **not** in that list — they need no re-run, and the test asserts their
canvas has not moved.
