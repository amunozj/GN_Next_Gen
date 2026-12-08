# Step 2 — how a world is built

- Reading order: [`step-2-00-reading-guide.md`](step-2-00-reading-guide.md) — this is report **01** of four
- Companion to: [`step-2-03-blind-benchmark.md`](step-2-03-blind-benchmark.md) (the scores) and
  [`step-2-02-observer-construction.md`](step-2-02-observer-construction.md) (how an observer is built)
- Figures: `f90a`–`f90h` (the record), `f91a`–`f91f` (one window), `f92a`–`f92b` (the paired minimum)
- Table: [`data/step2_world_build.csv`](data/step2_world_build.csv) — one row per synthetic cycle
- Script: `scripts/make_step2_world_figures.py` · builders: `src/gn_next_gen/viz/worldbuild.py`
- World shown: **S2, seed 20262122** — 89,433 groups over 152,306 days, 1610-01-01 to 2026-12-31

## Verdict

**A benchmark world is not simulated from a parametric Sun. It is the real RGO record,
cut into whole solar cycles, rigidly shifted in time, and thinned group by group to a
drawn amplitude.** In S2 seed 20262122, 21,924 groups (1877-05-02 to 1969-03-20) are the
real record verbatim; the other 67,509 are 31 resequenced copies of RGO cycles 13–19.
No parametric area law, no birth–death process, no positional model, and no visibility
model were used anywhere.

That is the point. The Step 4 model will assume a lifetime law and a smooth emergence
process; a benchmark that assumed the same ones would score the model against its own
assumptions. Replaying the real record instead means every area, every lifetime and the
rotation signature are inherited from the Sun rather than imposed by us.

The three figure sequences below each build one picture frame by frame. Within a
sequence the axes never move and each frame only ever adds — see
[Animating these in PowerPoint](#animating-these-in-powerpoint).

---

## 1. The record, 1610–2026 (f90)

### f90a — the stage

![An empty panel spanning 1610 to 2026 on the x-axis and annual mean groups per day on the y-axis, with the anchor threshold of 28.084 MSH named in the header](figures/step-2/f90a_the_stage_light.png)

**Figure f90a** — The empty frame: 417 years on the x-axis, annual mean reference count
on the y-axis, both fixed for the whole sequence. The number in the header is the one
constant the rest of the build is measured against: the RGO `rgo_15_19` completeness
floor, **28.08440791052081 MSH**. A group counts toward the estimand on a day when its
area is *strictly greater* than that (ADR-003, ADR-009).

### f90b — the donor library

![Eight horizontal bars marking RGO cycles 12 to 19 in their real places between 1877 and 1969, each labelled with its group count, the tallest being cycle 19 with 3976](figures/step-2/f90b_donor_library_light.png)

**Figure f90b** — The donor library is RGO's eight **complete** cycles, in their real
places. Nothing else is ever drawn from.

| cycle | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|
| groups | 1555 | 2206 | 1764 | 2830 | 2783 | 3463 | 3347 | **3976** |
| from | 1877-05 | 1887-05 | 1901-06 | 1911-12 | 1919-08 | 1931-09 | 1942-04 | 1954-02 |

Cycle 19's 3976 groups is `biggest`, and it sets the amplitude scale: amplitude 1.0 means
"as many groups as RGO's largest cycle".

### f90c — the verbatim span

![The same panel with 1877 to 1969 filled by the real RGO annual means, and the two flanking gaps shaded](figures/step-2/f90c_verbatim_span_light.png)

**Figure f90c** — Between **1877-05-02 and 1969-03-20** the world *is* the RGO record,
untouched — 21,924 groups with their real areas, lifetimes and overlaps. Only the two
shaded gaps, 1610–1877 and 1969–2026, have to be built. A synthetic cycle is never
allowed to spill into this span: the real record already carries that era in full, and a
spill would count the same Sun twice.

### f90d — the cycle tiling

![Thirty-one cycle boundaries tiling the two gaps, each about eleven years wide](figures/step-2/f90d_cycle_tiling_light.png)

**Figure f90d** — Each gap is tiled end to end with cycles of length
`max(2500, N(4015, 300))` days. S2 needs **31** tiles: `s001`–`s025` before the real span,
`s026`–`s031` after it. Realised lengths run 3479 to 4593 days, median 4089 — 11.2 years.
The tiling always overruns the far edge of its gap; the groups outside are clipped after
the fact, which is why the table's `end_year` for `s031` reads 2036.

### f90e — the amplitudes

![A bar per tile showing drawn amplitude, varying between about 0.24 and 1.0 with visible run-to-run persistence](figures/step-2/f90e_amplitudes_light.png)

**Figure f90e** — Each tile gets an amplitude from an AR(1) in the log:
`log a₀ ~ N(0, 0.35)`, then `log aₖ = 0.45 · log aₖ₋₁ + N(0, 0.35)`, normalised so the
maximum is 1 and clipped to [0.15, 1.0]. Realised range **0.244 to 1.000**, median 0.577.
The AR(1) is why the bars cluster into stretches of strong and weak cycles rather than
alternating at random — that persistence is the only "solar cycle physics" in the
generator, and it is deliberately crude.

### f90f — the donor shift

![The same bars coloured by which RGO cycle each tile replays, showing that one donor serves several tiles](figures/step-2/f90f_donor_shift_light.png)

**Figure f90f** — For each tile, `wanted = amplitude × 3976`; the donor is drawn uniformly
from the cycles with at least `wanted` groups, or from the largest if none qualify. The
chosen cycle is then rigidly shifted so its start lands on the tile's start. Donor usage
across the 31 tiles: cycle 15 eight times, 19 seven, 18 six, 13 and 17 four each, 16 twice,
and cycles 12 and 14 not at all.

Big cycles get used more because they are eligible more often: `wanted` runs 970 to 3976
here, so cycle 19 qualifies for all 31 tiles while cycle 12 (1555 groups) qualifies for 4
and cycle 14 (1764) for 7. Neither was drawn in those few chances — that is the luck of 31
draws, not a rule excluding them. The consequence is that a replayed world leans on RGO's
large cycles, and the small ones contribute mainly through the verbatim span.

### f90g — the group deletion

![Each tile's bar split into groups kept and groups deleted, with keep fraction annotated](figures/step-2/f90g_group_deletion_light.png)

**Figure f90g** — The donor is thinned to the wanted count by **whole-group Bernoulli
deletion** at rate `keep_fraction = min(1, wanted / donor_n_groups)`, realised 0.29 to 1.00.
A deleted group vanishes with its whole area profile; **no group is ever shrunk**. A weaker
Sun has fewer active regions, not smaller fragments of the same ones — so the area
distribution of the groups that remain is RGO's own, at every amplitude.

### f90h — the world

![The finished 1610 to 2026 series of annual mean reference counts, built span and verbatim span joined](figures/step-2/f90h_the_world_light.png)

**Figure f90h** — The finished latent population, with the reference count at 28.084 MSH
overlaid. 89,433 groups; daily reference count averages 2.52 and peaks at 19, against 3.33
and 26 for the count of *all* groups. The gap between those two numbers is the whole
problem Steps 3–4 exist to solve: a historical observer sees something between them, and
no method is told where.

Every number above is a column of [`data/step2_world_build.csv`](data/step2_world_build.csv),
one row per tile, written by the same script that draws the figures. The figures plot the
generator's own intermediates, captured through `replay_truth(..., trace=...)` — not a
re-implementation. `tests/test_benchmark_replay_trace.py` pins that a traced world is
bit-identical to an untraced one.

---

## 2. One 60-day window (f91)

The macro sequence shows annual means, which hide the object the model actually works on.
This sequence zooms to **1905-03-01 + 60 days**, inside donor cycle 14's replay. Top row:
group area in MSH, log scale. Bottom row: the daily reference count. Both rows are present
and empty from the first frame.

### f91a — the window

![A two-row panel, both rows empty, with a horizontal line at 28.084 MSH on the top row](figures/step-2/f91a_the_window_light.png)

**Figure f91a** — The empty window with the anchor threshold drawn. Everything that
follows is 43 groups and 190 group-days.

### f91b — one group

![One group's area traced day by day, rising and falling across several days](figures/step-2/f91b_one_group_light.png)

**Figure f91b** — One group's real day-by-day area profile, for its real observed
duration. This is a measured RGO group that lived on the Sun, moved here by a rigid shift
in time. Its shape was not drawn from any distribution.

### f91c — all groups

![Forty-three overlapping area tracks filling the window, spanning three orders of magnitude in area](figures/step-2/f91c_all_groups_light.png)

**Figure f91c** — Every group in the window: 43 tracks, areas from 2.1 to 2495 MSH. The
clustering in time and the three-decade spread in area are RGO's, inherited whole.

### f91d — lifetimes

![A histogram of track lengths in the window, concentrated at one to four days with none beyond thirteen](figures/step-2/f91d_lifetimes_light.png)

**Figure f91d** — Measured track lengths in this window: **1 to 13 days, median 3**. The
upper end sits against the ~13.64-day ceiling a feature can be carried across the visible
disc by rotation. That ceiling is *inherited* — the generator has no visibility model and
no rotation term; it comes from the fact that RGO's own `obs_duration` carries it.

### f91e — thresholded

![The same tracks with those that reach above 28.084 MSH highlighted and the rest dimmed](figures/step-2/f91e_thresholded_light.png)

**Figure f91e** — 26 of the 43 groups rise above 28.084 MSH at some point; 17 never do.
The test is applied per group-day, strictly greater — a group counts on the days it is
large enough and not on the others.

### f91f — the estimand

![The bottom row now filled with the daily count of tracks above the line, between one and five](figures/step-2/f91f_the_estimand_light.png)

**Figure f91f** — The bottom row is the estimand: the daily count of groups above the
anchor's completeness floor, 1 to 5 over this window, mean 2.53 (against 3.17 for all
groups). This number, day by day, is what every baseline in
[`step-2-03-blind-benchmark.md`](step-2-03-blind-benchmark.md) is scored against, and it is what
the Step 4 posterior will be a distribution over.

---

## 3. The paired grand minimum (f92)

### f92a — before

![The S2 world with the 1645 to 1715 window marked](figures/step-2/f92a_paired_before_light.png)

**Figure f92a** — S2 seed 20262122 again, with 1645-01-01 to 1715-12-31 marked. 16,335 of
its groups emerged inside that window.

### f92b — after

![The S3p twin, identical outside the window and collapsed almost to zero inside it](figures/step-2/f92b_paired_after_light.png)

**Figure f92b** — The S3p twin, built from the same seed by deleting whole groups inside
the window with survival probability 1/30: **15,801 of 16,335 deleted, 534 survive (3.27%,
against the 3.33% expected)**. Outside the window the two worlds are byte-for-byte the
same truth. That is what makes the pair a clean measurement: any difference a method
reports between them is the minimum and nothing else. §7 of the benchmark report uses this
pair to show five of seven baselines cannot see a Maunder-like minimum at all.

---

## Animating these in PowerPoint

Every frame in a sequence is **1560 × 585 px** (12.0 × 4.5 in at 130 dpi, a 16:6 canvas
that leaves room for a slide header and footer), with the axes pinned to the same
rectangle in every frame.

1. Drop `f90a_…` through `f90h_…` on eight consecutive slides.
2. Set each picture to the same size and position — in PowerPoint, *Picture Format →
   Size*, then *Align → Center* and *Align → Middle*.
3. Advance the slides. Nothing moves; each frame only adds.

No cross-fade or morph transition is needed, and none should be used: the axes are already
identical, so a plain cut reads as the build happening. The `*_dark.png` variants are the
same frames on a dark surface, for dark-themed decks.

`tests/test_viz.py::test_every_frame_of_a_sequence_shares_one_canvas` fails the suite if
any frame's canvas drifts, so this property is maintained rather than merely asserted.

---

## What this does not show

- **One world, one seed.** S2 seed 20262122 is the headline world, not an average one.
  The amplitudes, donor choices and keep fractions in f90e–f90g are that seed's draws;
  another seed tiles the same gaps differently. The scores in the benchmark report pool
  over 10 realizations per scenario for exactly this reason.
- **The window in f91 is illustrative.** 1905-03-01 was chosen because 60 days there are
  legible, not because it is typical. Its lifetime distribution (median 3 days) is a
  60-day sample, not the world's.
- **Only the replay generator.** S5's perfect-detection world and S8 (retired) are built
  by the same replay and differ only in the observer layer; the alternative truth
  generators the roadmap lists for later steps are not shown here.
- **Nothing here is a score.** No claim in this document says any method is better than
  another; that is [`step-2-03-blind-benchmark.md`](step-2-03-blind-benchmark.md)'s job, under
  ADR-007.

## Reproducing

```bash
conda activate gn-next-gen
python scripts/make_step2_world_figures.py          # 32 PNGs + the cycle table
pytest tests/test_benchmark_replay_trace.py -m slow # the trace is inert
pytest tests/test_viz.py -q                         # canvases, captions, size limits
```

The script re-runs `replay_truth` with a trace for the macro sequence and reads the sealed
world for the micro sequence and the pair. It writes
`docs/results/data/step2_world_build.csv` and the 32 figures, and exits non-zero if any
figure exceeds the 400 kB commit limit (largest here: 177 kB).
