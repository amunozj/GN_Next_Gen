# Make every report figure use its space

## Context

Figures in the `docs/results/` reports are read at full page width (~830 px on GitHub
and in VS Code's preview). Several waste most of that width on blank gutters — f49 is the
worst — so the plot is crushed and the text is unreadable. Others (f14) are already right.
The PI asked for a per-figure assessment that maximises the use of space, **excluding the
f90–f98 world- and observer-construction frames**, which are pinned to 1560 × 585 on purpose
so they drop onto PowerPoint slides.

### What is actually wrong (measured, not assumed)

There are **two independent causes**, and the first is much the bigger one.

**Cause A — the caption inflates the canvas.** `caption()` in
[style.py:187-189](src/gn_next_gen/viz/style.py#L187-L189) draws the caption as a single
**unwrapped** `fig.supxlabel`. When the text is longer than the figure it overhangs both
edges, and `save_both_modes`' default `bbox_inches="tight"`
([style.py:192-218](src/gn_next_gen/viz/style.py#L192-L218)) then *grows* the saved canvas to
enclose it. The plot keeps its size; the extra width is pure blank gutter, symmetric left and
right. Reproduced exactly in memory:

| figure built at | caption | saved PNG |
|---|---|---|
| 11.0 × 4.0 in (≈1430 × 520 px) | f49's, one line, 394 chars | **2802 × 535** |
| 11.0 × 4.0 in | same text, wrapped | **1445 × 535** |

2802 px is f49's committed width to the pixel. f41 and f42 escape this only because their
captions carry hand-written `\n` breaks.

Measured blank gutter in the committed PNGs (ink bbox of the plotting region, caption strip
excluded):

| figure | committed | aspect | gutter | plot aspect once fixed |
|---|---|---|---|---|
| f20 / f33 `interval_coverage` | 2003 × 676 | 2.96 | **63 %** | 1.10 |
| f22 `structural_ensemble` | 2103 × 470 | 4.47 | 56 % | 1.97 |
| f78 `drift_forward_match` | 2982 × 573 | 5.20 | 53 % | 2.43 |
| f74 `drift_cohort` | 2858 × 560 | 5.10 | 49 % | 2.58 |
| **f49 / f50 `pooling_and_realism`** | **2802 × 548** | **5.11** | **48 %** | **2.64** |
| f30, f75, f73, f52, f77, f70, f71, f88, f76, f18/f32, f23/f31, f34, f05, f72, f25/f26/f46/f47 | — | — | 20–48 % | 1.7–3.0 |
| **f14 `replay_world`** | 1288 × 573 | 2.25 | ~0 % | 2.25 — the reference case |

About **24 figures** are affected. Fixing the caption alone puts nearly all of them in the
same shape band as f14, with **no figsize change at all**.

**Cause B — genuinely over-wide figsizes.** Eleven figures have no caption waste and are
still too wide by design (plot aspect 3.3–3.8): `f37`, `f39`, `f56`, `f57`, `f59`, `f60`,
`f61`, `f62`, `f64`, `f65`, `f81`. These need real `figsize=` edits. A handful more sit at
3.0–3.3 (`f11`, `f13`, `f16`, `f29`, `f48`, `f84`) and are judgement calls.

### Decisions taken with the PI (2026-12-08)

| Question | Decision |
|---|---|
| Scope | All three steps — 105 non-frame figures (step-1 f01–f12, step-2 f13–f49, step-3 f29–f89). Twins like f49/f50 and f18/f32 must not diverge. |
| Canvas | Keep `bbox_inches="tight"`. Once captions wrap it stops inflating anything, and a tight crop is itself the best use of space. |
| Target shape | Per-figure judgement, guided by a band. f14 (2.25:1) is the reference; most single-row and time-series figures land in ~1.8–2.8:1; multi-panel grids and stacked-panel figures may go taller. A test flags anything outside ~1.2–3.2:1. |
| Regeneration | Estimate requested — see below. |

### Regeneration cost estimate (the PI's open question)

**Nothing needs a refit.** All inputs are already cached in the git-ignored `outputs/`
(15 GB: `benchmark/` 1.3 GB, `step2/` 3.0 GB, `step3/` 11 GB), and every `make_*_figures.py`
is a *drawing* script that reads those tables. The expensive scripts — `measure_*.py`,
`analyse_drift_absorption.py`, `godambe_drift.py`, `profile_*.py`, `benchmark_forward_filter.py`,
`generate_benchmark.py` — **do not need to run.**

| script(s) | what it reads | estimate |
|---|---|---|
| `make_step1_figures.py` | `data/raw` + committed CSVs + `outputs/step1` (1.4 MB) | seconds |
| `make_step2_figures.py` | `outputs/step2/scores` + benchmark world observations | **~3 min** (its own docstring says "< 3 minutes"); the slowest, because f14/f28 read world observations |
| `make_step3_figures.py`, `make_step3_criteria_matrix.py`, `make_step3_period_card.py` | cached step-3 tables | ~1 min each |
| 15 other `make_step3_*.py` | 50–90 LOC CSV readers | seconds each |
| `make_step2_world_figures.py`, `make_step2_observer_figures.py` | — | **not re-run** (see risk below) |

**Whole set: roughly 10–20 minutes wall clock.** Per the shared-machine memory note, each
run is capped with `taskset`.

**The real risk is silence, not time.** `make_step2_figures.py` and `make_step3_figures.py`
*skip a figure with a reason* when an input is missing rather than failing. A silent skip
would leave an old wide PNG committed beside new narrow ones. The verification step below
diffs the regenerated set against the committed set and fails loudly on any figure that did
not rebuild.

---

## Approach

### 1. Fix `caption()` to wrap — the one change that does most of the work

In [src/gn_next_gen/viz/style.py](src/gn_next_gen/viz/style.py), wrap the caption to the
figure's own width before handing it to `supxlabel`:

```python
def caption(fig, text, mode="light", *, size=8):
    fig.supxlabel(
        _wrap_to_figure(fig, text, size),
        fontsize=size,
        color=palette(mode)["text_secondary"],
        ha="center",
    )
```

`_wrap_to_figure` measures the string with the renderer that will draw it, then wraps with
`textwrap.fill` at a character count scaled from that measurement:

- **Text containing `\n` is returned untouched**, so f41's and f42's hand-written breaks keep
  working and nothing that is already right moves.
- Measure with `fig.canvas.get_renderer()` + a throwaway `matplotlib.text.Text`
  `get_window_extent`. Fall back to a characters-per-inch heuristic if the backend has no
  `get_renderer`, so a non-Agg backend degrades rather than raises.
- Target width = `fig.get_size_inches()[0] * fig.dpi * 0.96`.

Prototyped in memory against the real captions:

| figure | before | after | caption lines |
|---|---|---|---|
| f49 at (11.4, 4.2), 1×3 | 2802 × 548 | **1497 × 561** (2.67:1) | 2 |
| f14 at (10.0, 4.4), 2×1 | 1288 × 573 | unchanged | 1 — no wrap |
| f90–f98 frame at (12.0, 4.5) | 1560 × 585 | unchanged | 1 — no wrap |

**This is why the frames are safe**: at 12 in wide their captions already fit on one line, so
the wrap is a no-op for them and their pinned canvas never moves.

A wrapped caption of 3+ lines eats vertical space (`constrained_layout` reserves it), so
where that happens the figure's height gets a small bump in step 3.

### 2. Add a geometry audit script

New `scripts/audit_figure_geometry.py`, reusing the measurement already prototyped: for each
committed `*_light.png` it reports width, height, aspect, and the blank gutter on each side
of the plotting region (ink bbox of the top 86 %, which excludes the caption strip). Writes a
CSV to `outputs/` and prints a flag list. This is the triage tool for step 3 and the evidence
behind the verification report — it is what makes "assess each figure independently"
reproducible rather than a one-off eyeballing.

### 3. Per-figure assessment and `figsize=` pass

Regenerate everything with the fixed caption first, then **look at all 105 non-frame figures**
and change `figsize=` only where the shape is still wrong. Hard-coded `figsize=` tuples live
at the builders, with no shared constant:

- [src/gn_next_gen/viz/benchmark.py](src/gn_next_gen/viz/benchmark.py) — ~20 calls, step-2 and step-3 benchmark figures
- [src/gn_next_gen/viz/network.py](src/gn_next_gen/viz/network.py) — ~20 calls, step-3 network figures
- [src/gn_next_gen/viz/checks.py](src/gn_next_gen/viz/checks.py) — 6 calls, step-1
- [src/gn_next_gen/viz/data.py](src/gn_next_gen/viz/data.py) — 6 calls, step-1

Known targets going in (the audit confirms the final list):

| group | figures | change |
|---|---|---|
| Three-across panels too wide | f56, f57, f59, f60, f61, f62, f64, f65 | raise height so each panel is nearer square; aspect 3.8 → ~2.5 |
| Single wide rows | f37, f39, f81 | narrow and/or raise height into the 2.2–2.8 band |
| Borderline, judge by eye | f11, f13, f16, f29, f48, f84 | leave unless the content reads badly |
| Narrow after the caption fix | f20/f33 (plot only 741 px wide) | widen so the panel is legible at page width |
| Already right — do not touch | f14, and anything the audit puts in band | — |

Twins must be edited together: f49/f50, f18/f32, f20/f33, f23/f31, f25/f46, f26/f47,
f19/f43, f41/f44, f42/f45.

### 4. Guard the result with a test

Extend [tests/test_viz.py](tests/test_viz.py) with a test over committed non-`f9*` figures
asserting aspect ratio within ~1.2–3.2:1 and blank side gutter under ~8 %, with an explicit
allow-list for any figure that genuinely needs to be out of band. This stops the problem
drifting back, which is what happened here: commit `f5eaa3c` found the tight crop was
resizing figures but deliberately left f01–f89 on the old behaviour.

Existing tests that must stay green:

- `test_committed_figures_stay_small` — **< 400 kB per PNG**. Tightest headroom is
  `f87_period_ratio_bars_light.png` at 390 kB and `f86_period_matrix` at 322 kB; do not make
  either taller. The caption fix shrinks most files, so this generally gets easier.
- `test_every_committed_figure_is_embedded_and_captioned` — stems are unchanged, so this holds;
  no report text needs editing.
- `test_every_explainer_figure_uses_the_sixteen_by_six_canvas`, `test_every_frame_of_a_sequence_shares_one_canvas` — f90–f98 stay exactly 1560 × 585.
- `test_the_pooling_figure_*` asserts f49/f50 keep **exactly 3 axes** — change figsize, not the panel count.

### 5. Regenerate, and write the report

Re-run the drawing scripts for steps 1–3 (**not** the two frame scripts) and commit the new
PNGs. Then a short figure-first report at `docs/results/figure-geometry-pass.md`: verdict and
the number in the first two sentences, a before/after table from the audit CSV, and a couple
of before/after figures. Per CLAUDE.md, out-of-band work that changes behaviour gets a short
plan in `docs/plans/` — this file becomes `docs/plans/figure-geometry-plan.md`.

---

## Files to change

| File | Change |
|---|---|
| `src/gn_next_gen/viz/style.py` | `caption()` wraps to figure width; new private `_wrap_to_figure` |
| `src/gn_next_gen/viz/benchmark.py`, `network.py`, `checks.py`, `data.py` | `figsize=` on the figures the audit flags |
| `scripts/audit_figure_geometry.py` | new — the measurement tool |
| `tests/test_viz.py` | new aspect/gutter guard; new tests for `_wrap_to_figure` (wraps long, leaves short alone, respects `\n`) |
| `docs/results/figures/step-{1,2,3}/*.png` | regenerated (not f9*) |
| `docs/results/figure-geometry-pass.md`, `docs/plans/figure-geometry-plan.md` | new |

Reports under `docs/results/` need **no** edits: filenames and stems do not change.

## Verification

1. `pytest tests/test_viz.py` — all existing guards green, new ones green.
2. Regenerate on a branch, then `python scripts/audit_figure_geometry.py` and compare against
   the pre-change CSV. Expected: no non-frame figure above ~3.2:1 aspect or ~8 % side gutter;
   f49 from 2802 × 548 to ≈1500 × 560.
3. **Completeness check** (guards the silent-skip risk): assert `git status` shows every
   non-`f9*` PNG as modified, and that the two frame scripts' outputs are **byte-identical**
   — i.e. `git status` shows **no** change under `f9*`. Capture each script's "skipped" lines
   and fail if any committed figure is in them.
4. Open `step-2-03-blind-benchmark.md` and two step-3 reports in VS Code's Markdown preview at
   full page width and read them, light and dark. This is the acceptance test the PI described;
   the audit numbers are supporting evidence, not a substitute.
5. `ruff check .` and `ruff format .`.

## As built

Outcome and numbers: `docs/results/figure-geometry-pass.md`. Two departures from the plan
above, both decided during implementation:

- `_wrap_to_figure` shipped as **`wrap_caption`**, public, so the tests can import it.
- The blank-gutter rule counts a margin only when it is on **both** sides, and the aspect floor
  is **0.85** rather than 1.0. The first removes a false positive on f38 (one sparse panel, not
  an overhang); the second accommodates f87, a 4x3 grid that is taller than it is wide by
  construction. The planned `ASPECT_EXEMPT` list is therefore empty.

One estimate in this plan was wrong: `make_step3_ladder_table.py` recomputes the ladder rather
than reading a cached table, and takes 171 s, not seconds. The rest held.

## Approval

Not yet approved.
