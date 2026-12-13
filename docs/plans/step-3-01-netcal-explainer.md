# Step 3 — out-of-band plan: an explainer for NetCal and NetCal-M

- Raised: 2026-12-12, out of band against Step 3 (**Fail**, verified 2026-11-26)
- Status: **Draft** — awaiting PI approval
- Deliverable: `docs/results/step-3-01-how-netcal-works.md`, a new viz module, a new script, ~13 figure codes
- Relates to: [ADR-003](../06_decisions/) (estimand, anchor), [ADR-013](../06_decisions/) (gate design), ADR-014 (unit discipline)
- Precedent: [step-2-01-world-construction.md](../results/step-2-01-world-construction.md) and
  [step-2-02-observer-construction.md](../results/step-2-02-observer-construction.md), built by
  [worldbuild.py](../../src/gn_next_gen/viz/worldbuild.py) / [observerbuild.py](../../src/gn_next_gen/viz/observerbuild.py)

---

## Context

Twenty-one Step 3 reports exist and **not one of them explains how the method works.**
[Report 03](../results/step-3-03-global-network-calibration.md) is the closest and it is a results
document: it states what was measured, assumes the machine, and spends its figures on scores.
Reports 06–22 are the mode hunt, each assuming everything before it. The actual mechanism —
how a day's two reports become a likelihood term, what the 7,510 entries of θ are, what the outer
loop iterates, where NetCal-M diverges from NetCal, what the sandwich is a sandwich of — lives only
in docstrings inside [network.py](../../src/gn_next_gen/models/network.py) (3,178 lines) and
[composite.py](../../src/gn_next_gen/inference/composite.py) (1,278 lines).

Three readers need that and cannot get it today: whoever carries the emission module and the
activity map into Step 4; the methods paper (ADR-008), which has to state the estimator to a
referee; and the PI, who has approved seven routes through a machine nobody has drawn.

Step 2 solved exactly this problem twice, for the world generator and the observer generator, with
frame sequences that build one picture element by element on a pinned canvas. This plan applies
that form to the estimator.

**Written for:** all three readers, layered — a narrative spine with the math stated inline, and
code-level detail in marked subsections a casual reader can skip.

### What the report must not become

It is an explainer, not a results report. **It measures nothing new.** Every number in it is read
off an existing committed artefact or off the toy world the script builds. Where report 04 or
06–22 already settled a question, the explainer links rather than restates. And it carries the
step's verdict honestly: NetCal does not reach a mode on a benchmark-scale world, and §8 says so
with the gradient in it rather than leaving it to a reader who stops early.

---

## The report

`docs/results/step-3-01-how-netcal-works.md`. (23 is reserved for the trust-region report whose
arms are already run on this branch; say so if the explainer should take a different number.)

| § | What it covers | Figures |
|---|---|---|
| — | Header block: reading order, companions, figures, tables, script, data shown | — |
| — | **Verdict** — what NetCal is, in six sentences, with the one line of algebra that justifies it | — |
| 1 | The machine end to end: ten stages, named with their real objects and both sizes (toy, R1) | f101a–j |
| 2 | From calendars to matched pairs: the overlap graph, day tolerance, κ(dt) | f102a–f |
| 3 | The parameter vector: five slices, three pinned blocks, two index blocks | f103a–f |
| 4 | A slot becomes a rate: base threshold → drift → clip → detection table → log r | f104a–e |
| 5 | **Kernel A**, the beta-binomial, and the exact cancellation of the latent level | f105a–e |
| 6 | **Kernel B**, the marginalization over the latent count | f106a–e |
| 7 | **NetCal vs NetCal-M**: the low-count switch, and what their disagreement means | f107, f108 |
| 8 | The two terms that connect observers who never met: occupancy, activity spline | f108, f109a–d |
| 9 | The outer fixed point, and the optimizer inside it | f110a–d |
| 10 | Uncertainty: H, G, the sandwich, the draws, and the two-part series sd | f111a–e |
| 11 | The arms: NetCal-H, NetCal-D, and the five drift models, one row each | f112 |
| 12 | **Where it breaks** — the unreached mode, with the toy world that does converge beside it | f113 |
| 13 | What this report does not establish; reproducing it | — |

Sections 3, 5, 6, 10 carry a marked **"at the code level"** subsection (index arithmetic, pinned
slices, the `rows=` subset trick, `_emission_column`'s two-column gather) that the narrative reader
can skip without losing the thread.

---

## The figures

Thirteen codes, **f101–f113**; f01–f100 are taken. Seven are frame sequences on the pinned 16:6
canvas (`FRAME_FIGSIZE`, `FRAME_PIXELS`), six are standalone panels under the ordinary shape rules.

| Code | Form | What it shows | Data |
|---|---|---|---|
| `f101a`–`f101j` | sequence, 10 | The pipeline, one stage lit per frame, each box labelled with its real class and its two sizes | both |
| `f102a`–`f102f` | sequence, 6 | Two calendars → dilation by `day_tolerance` → overlap counts → kept edges → pair rows → κ(dt) from the reference's own ACF | toy |
| `f103a`–`f103f` | sequence, 6 | θ drawn literally: `log_threshold`, `log_split`, `log_drift_sigma`, `zeta`, `log_kappa0`; then what `_unpack` pins; then `level_block_indices` and `drift_block_indices` | both |
| `f104a`–`f104e` | sequence, 5 | One observer's career: base `log T` → walk innovations × √gap → acuity clip → `bilinear` lookup on the detection grid → `log r` | toy |
| `f105a`–`f105e` | sequence, 5 | A matched pair: `y_a, y_b` → `n` → `p = r_a/(r_a+r_b)` → binomial at `dt=0` → beta-binomial as ρ falls. Final frame: three latent levels, one likelihood — the cancellation, drawn | toy |
| `f106a`–`f106e` | sequence, 5 | The emission library `P(y\|N,r)` → activity-conditional prior `π_N(AL)` → posterior over `N` given `y_a` → predictive for `y_b` → the sum, on a low-count pair | toy |
| `f107` | 3 panels | A against B: agreement at high counts, divergence as zeros dominate, the `LOW_COUNT_MEAN` switch, and NetCal-M's per-observer offset | both |
| `f108` | 3 panels | The occupancy term: spotless fraction vs `r`, the Royle–Nichols curve, and the measured variance-to-mean 0.88–1.17 that bounds what the term can be worth | reference |
| `f109a`–`f109d` | sequence, 4 | The activity spline: profiled `L_y` → second differences → an isolated observer pulled into line → a λ sweep | toy |
| `f110a`–`f110d` | sequence, 4 | The outer fixed point as a three-way circle, then the real per-pass trace (objective, `max_log_activity_shift`, accepted / rejected) | both |
| `f111a`–`f111e` | sequence, 5 | H → the day-block bootstrap G → `H⁻¹GH⁻¹` → inflation ratio → draws → `gn_sd_factor` vs `gn_sd_spread` | both |
| `f112` | 1 table-figure | NetCal / NetCal-M / NetCal-H / NetCal-D and walk / linear / centred / OU / marginal: what each changes, and the flag that selects it | — |
| `f113` | 3 panels | `mode_grad_max` across committed runs; non-positive curvature counts; the toy world reaching a mode beside R1 not reaching one | both |

"both" = the toy network for the mechanism panel and the real-record fit for the scale panel, in
the same figure, labelled.

### Where the data comes from

- **Toy network** — `nw.simulate_matched_network(n_observers=10, n_days≈2500, drift_sigma>0,
  seed` fixed`)` against a `DetectionGrid` built from the frozen RGO catalogue
  (`em.catalogue_from_survey("rgo")`). Ten observers keeps every pair, every slot and every
  emission table individually legible on a panel, and sits well inside the size
  [small_scale_arms.py](../../scripts/small_scale_arms.py) established as one where the fit
  **actually reaches a mode** — which is what makes f113's contrast possible. It is a matched
  simulation and the report says so in those words: *not a benchmark, and never to be reported as
  one.*
- **Real record** — `outputs/step3/trust_region/tr-control-refit/R1/`, the L-BFGS-B control arm at
  the live constants: `μ_σ = −2.5`, walk drift, hybrid kernel, corrected ensemble, 7,510
  parameters, `mode_grad_max = 7778`. It is the only real-record run on disk carrying **`theta.npy`
  plus `passes` plus `spectrum`**, which f103, f110, f111 and f113 all need. `outputs/step3/runs/R1`
  predates those fields and cannot serve. **Every panel drawn from it is labelled unconverged.**

---

## The code

### New: `src/gn_next_gen/viz/netcalbuild.py`

Modelled on `worldbuild.py` exactly: **one builder per sequence, taking a `stage` index**, so frames
that share a code path cannot disagree about their axes. Geometry from
`style.frame_grid`; every builder takes plain tables, never a fit object, so the module stays
importable without JAX.

```
pipeline_frame(stage, sizes, mode)        # f101
pairing_frame(stage, calendars, pairs, acf, mode)   # f102
vector_frame(stage, layout_sizes, blocks, mode)     # f103
slot_frame(stage, career, grid, mode)     # f104
kernel_a_frame(stage, pair, mode)         # f105
kernel_b_frame(stage, tables, mode)       # f106
spline_frame(stage, levels, mode)         # f109
fixedpoint_frame(stage, passes, mode)     # f110
covariance_frame(stage, blocks, mode)     # f111
kernel_split_figure(...)                  # f107
occupancy_figure(...)                     # f108
variant_figure(...)                       # f112
convergence_figure(...)                   # f113
```

Stage tuples (`(code, slug, headline)`) declared as module constants, as `MACRO_STAGES` is, so the
script and the report cannot drift apart from the module.

### New: `scripts/make_step3_method_figures.py`

Builds the toy world, fits it (CPU, `taskset -c` per the shared-machine rule — budget ~8 cores,
minutes not hours), reads the `tr-control-refit/R1` artefacts, writes one CSV per claim-bearing
panel to `docs/results/data/step3_netcal_*.csv`, and renders every frame with
`style.save_both_modes`. Resumable per sequence via `--only f105`.

### Tests — the part that is easy to miss

`tests/test_viz.py` hardcodes the frame machinery to step-2 and to the `f9x` prefixes:

| Line | What it does today | Change |
|---|---|---|
| `FRAME_PREFIXES` (571) | `("f90", … "f98")` — exempts frames from the aspect and blank-paper rules | Add `f101`–`f111`. **Without this the early frames of every sequence fail `test_no_committed_figure_wastes_its_width_on_blank_paper`** — a frame that is deliberately half empty is exactly what that test is written to catch |
| `FRAME_SEQUENCES` (1098) | `("f90", … "f94")` | Add the seven new sequence codes |
| `test_every_frame_of_a_sequence_shares_one_canvas` (1186) | globs `step-2` only | Iterate `_figure_folders()` |
| `test_every_explainer_figure_uses_the_sixteen_by_six_canvas` (1210) | globs `step-2/f9*.png` | Drive it off `FRAME_PREFIXES` across all step folders |
| `test_the_world_build_script_emits_its_codes` (1101) | asserts the step-2 script emits its codes | Add the twin for the new script |

The existing `test_every_committed_figure_is_embedded_and_captioned` and the 400 kB cap already
cover the new folder with no change, and both are real constraints here: **13 codes × ~50 frames ×
2 modes is ~100 committed PNGs**, so each must stay small and each must be embedded *and* captioned
in the report.

### Edits to existing docs

- `docs/results/step-3-00-reading-guide.md` — a row in "The twenty" table and a line in "The route
  in" saying this is where a reader who does not know the method should start.
- `docs/05_roadmap/README.md` — status table row.
- `docs/plans/step-3-01-netcal-explainer.md` — this plan, committed, per the CLAUDE.md rule that
  out-of-band work gets a plan in the repo.

No change to `src/gn_next_gen/models/network.py`, `baselines/netcal.py` or `inference/composite.py`.
If writing the explainer turns up a defect in them, it goes in a findings section at the end of the
report and gets its own plan — it does not get fixed here.

---

## Verification

1. `pytest tests/test_viz.py` — both modes, canvas pinned per sequence, aspect band, 400 kB cap,
   every committed figure embedded and captioned.
2. `pytest` — the fast suite, unchanged; nothing in `src/` outside `viz/` is touched.
3. `ruff check . && ruff format --check .`
4. `python scripts/make_step3_method_figures.py` from a clean `docs/results/figures/step-3/` and
   `git status` — reproduces every committed PNG and CSV, and nothing else moves.
5. **Numbers trace.** Every figure and every number in the report's prose resolves to a row of a
   committed `docs/results/data/step3_netcal_*.csv` or to a named field of
   `outputs/step3/trust_region/tr-control-refit/R1/meta.json`. Check by eye against the CSVs, the
   way `scripts/check_step3_claims.py` checks report 02.
6. **The read-through**, which is the real acceptance test: open the report alone, without the
   code, and check that a reader can say what θ contains, what each of the four terms is a
   likelihood of, which line of code makes NetCal-M different from NetCal, and why the step is a
   Fail. Any of the four that cannot be answered from the report is a section that is not finished.
7. The toy fit's `mode_grad_max` is recorded in f113's CSV. If it is not small, f113's contrast
   does not exist and the figure must say so instead of implying one.

## Decisions already taken (PI, 2026-12-12)

- **Audience:** all three readers, layered — narrative spine, math inline, code-level detail in
  marked skippable subsections.
- **Scope:** the full pipeline, plus the NetCal-H / NetCal-D arms and the drift-model variants,
  plus an honest section on the unreached mode.
- **Figures:** frame sequences for the spine and the kernels, standalone panels for what is
  inherently comparative.
- **Figure data:** a purpose-built toy network for mechanism, the real-record fit for scale.
- **Scale:** one report, the full build — all 13 codes, §§1–13.
- **Toy size:** ~10 observers throughout, so every panel stays legible.

## Open question for the PI

**Report number.** 23 as planned (renumbered **01** on 2026-12-13, when the explainer became the first report), with 23 reserved for the trust-region report whose arms are already run on
this branch — or should the explainer sit at the front of the folder, as Step 2's two explainers
do? The plan assumes 23; moving it is a rename and three link edits, at any point.

---

## Outcome (2026-12-12)

Built and delivered as [`docs/results/step-3-01-how-netcal-works.md`](../results/step-3-01-how-netcal-works.md).

**Deviations from the plan, all upward in scope:**

| Planned | Delivered | Why |
|---|---|---|
| 13 figure codes, f101–f113 | **15**, f101–f115 | Two defects turned up while writing; each got a figure in the findings section |
| ~100 committed PNGs | **112** (56 figures × 2 modes) | The two extra codes |
| §§1–13 | §§1–14 | §13 became two findings, and "what this does not establish" moved to §14 |
| Toy world ~2,500 days | **9,000 days** (~24 years) | At 2,500 the careers were six years — too short for a drift walk or a three-year spline triple |
| `test_the_world_build_script_emits_its_codes` twin | a **catalogue round-trip** test instead | The new script never names a code; it renders what `netcalbuild.catalogue` declares. The round trip (every declared code committed, nothing committed undeclared) is the check that actually bites |

**A claim this plan's own data retracted.** An early sweep at 2,500 days showed Kernel B costing 3–3.6 × 10⁶
in achieved gradient, and f107/f113 were drafted around "three orders of magnitude". At 9,000 days that did
not survive: the hybrid/conditional ratio runs **0.101 to 87.2**, and in two of eight switch-firing worlds
NetCal's gradient is *lower* than Kernel A's. Both figures were rewritten to the weaker claim the data
supports. What is exact and did survive: in **10 of 18** worlds no pair is low-count and NetCal is
bit-identical to Kernel A.

**Verification item 7 came back negative, and the report says so.** The plan said the toy fit's
`mode_grad_max` must be small or f113 must say so instead of implying a contrast. The toy's 36 fits stop
between **1.90 and 2,335** — better than the real record's 7,619 but not a mode. f113 and §12 now say that
no fit at any size reaches one, and f113's left panel is labelled "read each row against itself" because
the achieved gradient scales with problem size.

### The two defects, reported not fixed (plan rule), each needing its own plan

1. **`reference_autocorrelation` is off by one** (§13.1, f114). `autocorrelation` returns lags 1..max;
   the array it is copied into is indexed from lag 0. Every pair gets the next lag up, and the top lag
   falls back on the fill value 1.0 — the plain-binomial branch. On the real record **27.0% of pair rows
   get the wrong ρ and 9.7% are scored as exactly simultaneous**, which is the ±2-day assumption the
   module's docstring claims to have replaced.
2. **The activity-conditional count prior mostly does not condition** (§13.2, f115). `build_inputs`
   indexes the reference's count pmf by nearest activity bin, but the bins are quantiles of the
   reference's *daily* activity (0.0097–0.3544) while the fit's activity runs to 3.89. **63–80% of real
   years, and 100% of the toy's slots, resolve to one pooled row.** It affects Kernel B's prior and the
   occupancy term — the two terms that reach observers no pair can reach.

They were written up here as interacting — "both touch the rows Kernel B handles". **That was wrong,
corrected 2026-12-12:** `pair_rho` reaches Kernel A only, `slot_count_pmf` reaches Kernel B and occupancy
only, and the terms are disjoint. They share one objective and one fixed point, so a 2×2 still sizes them
honestly; whether they interact is then a measured number rather than an assumption. See
[step-3-24-two-corrections.md](step-3-24-two-corrections.md).

### Still open for the PI

- **The report number.** Delivered as 23, with the trust-region report's number reserved. **Renumbered 01 on 2026-12-13**, when the PI made the explainer the first report read; the trust-region reservation moved to 23. Moving it was a
  rename and three link edits.
- **Whether the two defects get one plan or two.** ~~They interact, which argues for one.~~ Settled
  2026-12-12: one plan, because they share an objective and a fixed point — not because they interact,
  which they were wrongly said to do and which report 24 now measures.
