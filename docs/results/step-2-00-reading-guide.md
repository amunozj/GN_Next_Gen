# Step 2 — reading guide

Step 2 built the project's **blind benchmark**: synthetic worlds whose truth is known, seen by
~470 synthetic observers through real historical observing calendars, with every published
method run against them without ever seeing the truth. It was verified **Pass with caveats** on
2026-11-22, and that verdict has not changed. It is what ADR-007 means when it says no method is
"better" without a benchmark score — every comparative claim in this project traces back here.

Four reports stand behind it, and **the numbers in the filenames are the reading order, not the
order the work happened.** The benchmark report (03) and the verification (04) were written first,
in November; the two construction reports (01 and 02) were written on 2026-12-07 and are placed
*before* them because they explain what the benchmark's worlds and observers are. A reader who
starts at 03 will meet the word "world" without ever having seen one built.

| | report | what it is |
|---|---|---|
| **01** | [how a world is built](step-2-01-world-construction.md) | The truth generator, frame by frame: the RGO donor library, the verbatim span, cycle tiling, amplitudes, rigid donor shifts, whole-group thinning, and the estimand that comes out. Figures f90–f92. |
| **02** | [how an observer is built](step-2-02-observer-construction.md) | The observer layer, frame by frame: transplanted calendars, drifting acuity, the soft detection curve, seeing, grouping miscounts, MNAR omission, copiers, blanket statements, and the ten named archetypes. Figures f93–f98. |
| **03** | [the blind benchmark](step-2-03-blind-benchmark.md) | **The results.** 561 scored cells over eleven methods and five scenarios, plus a 495-cell structural ensemble. Who is calibrated, who can reach the Maunder Minimum, who beats the median of the raw counts. Figures f13–f27 and f49. |
| **04** | [verification](step-2-04-verification.md) | The acceptance criteria re-measured from the committed code and the grid's own CSVs. Three criteria do not pass as written; the verdict is Pass with caveats. |

## Reading 01 and 02 first

They are **explainers, not results**. Neither scores anything, and neither is evidence for any
claim in 03 — their job is to make 03's claims legible. They were written at the PI's request in
frames sized for slides (1560 × 585 px, identical axes), so the same figures animate the
construction in a talk; each carries an "Animating these in PowerPoint" section.

Writing 02 turned up a genuine bug in the generator that the benchmark had not caught:
`_with_synchronous_break` inserts the planted break day into a *sorted* tuple but *appends* its
jump, so an S4 career with a drawn break after 1850 gets its two jumps swapped. **Not fixed** — a
fix changes S4's worlds on disk and invalidates the committed S4 scores. It is recorded in
[02 §6](step-2-02-observer-construction.md#6-scenario-surgery-and-the-acuity-clip) and in that
report's "what this does not establish". **The S4 columns in 03 §4 were computed against the
mispaired worlds**, and the scale of the effect across the grid has not been measured.

## What 03 withdrew from itself

Unlike Step 3, Step 2's results live in **one** document, corrected in place rather than
superseded by later ones. Four dated banners at the top of 03 record what moved and why: the
scope of the grid, the 2026-11-24 re-run after four defects (coverage levels, grid size, the
structural spread, and CEA17's direction), the 2026-11-26 pooling unification with its realism
pair, and §5's addition. The plans behind those corrections are [`step-2-scorer-followups.md`](../plans/step-2-scorer-followups.md),
[`step-2-pooling-unification.md`](../plans/step-2-pooling-unification.md) and
[`step-2-error-through-time.md`](../plans/step-2-error-through-time.md).

## If you only read one thing

03's **Summary** table. Eight questions, eight answers, each with the section that measures it.
The shortest honest statement of what Step 2 found is that **six of seven published methods lose
to the daily median of the uncalibrated counts**, and **five of seven cannot reach the Maunder
Minimum at all** — which is why Steps 3–4 exist.
