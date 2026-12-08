# Plan: finish Step 3's measurable results, and hand Step 4 a clean start

## Context

Step 3 is **Fail** (verified 2026-11-26) and its blocker — reaching a mode on the benchmark fits —
has now consumed five failed routes, the last two closed this week: the re-centring repair does not
carry from 30 observers to ~355 ([the ridge at scale](../results/step-3-11-the-ridge-at-scale.md)),
and marginalizing `ζ` identifies a drift scale that is **the same on a drifting world and a
drift-free one** ([the marginal scale](../results/step-3-12-the-marginal-scale.md)).

*(This plan is written to land at `docs/plans/step-3-01-results-and-handoff.md`; links are relative to
that location.)*

This plan stops pushing on the mode and harvests what Step 3 can still establish *without* it.
Three things make that worth doing now:

1. **The unidentifiable parameter looks like the one that matters least.** Across five e-folds of the
   declared drift scale the mean GN moves **3.983 → 3.818 → 3.760** (~6%), while doubling the
   fingerprint weight moves it **3.818 → 7.676** (+101%) and the ridge removal moved it
   **3.818 → 7.920** (+107%). On *repaired* fits the drift spread shrinks further, to **~1%**
   (6.9543 / 6.8881 / 6.9537, already on disk). If the ordering holds it tells Step 4 where to spend
   its sensitivity budget, and retires the drift scale as a *practical* worry even though it stays
   permanently unidentified. **But the numbers are not currently comparable**: the drift spread is
   measured on repaired fits and the fingerprint spread on unrepaired, pre-ridge-removal ones.
   Closing that gap is three runs, not fourteen.
2. **The benchmark comparison's headline rests on a defect that has already been fixed in principle.**
   NetCal's intervals are Gaussian draws from a Godambe sandwich built over `level_block_indices`
   alone, leaving ~4,170 drift parameters outside the covariance. Adding the block moves 90% coverage
   from **0.549 → 0.863** (S7) and **0.379 → 0.922** (S9). 41 of 51 NetCal cells carry the unfixed
   version. ADR-007 forbids calling any method better without benchmark scores *including coverage*,
   so this is the one change most likely to move the verdict.
3. **"Initialize from Step 3" currently resolves to nothing.** Step 4's spec says it, but
   `scripts/run_network_calibration.py` **never writes the fitted vector** — the released R1/R2/R3
   directories hold seven parquet/json files and no θ, so no released fit can be warm-started from.
   Nor can it be reconstructed: `slots.parquet`'s `log_r` does not separate `log_split`, `log_kappa0`
   and the `zeta` innovations. §12 of the main results doc is a *settings* table, not a parameter
   handoff, and the verification found two of its rows unsound. Worse, the released `meta.json` files
   carry **none** of the convergence diagnostics `calibrate_network` computes — `mode_grad_max`,
   `passes`, `n_clipped_slots`, `drift_spectrum` — because they were built and then dropped before
   any run wrote metadata. That is a serialization gap, not a measurement gap, and it is why items 1
   and 2 of the brief turn out to be one piece of work.

**Intended outcome:** one consolidated, figure-first results report for Step 3; a re-measured
sensitivity ordering on a single current configuration; a NetCal benchmark arm re-scored with the
covariance fix; and a concrete Step 4 handoff artifact. **No claim that Step 3 succeeded** — the
mode is still not reached and that stays the headline caveat on every fitted number.

## Scope 0 — the prerequisite, before anything else

`docs/results/step-3-12-the-marginal-scale.md` embeds **f67, f68, f69, and none of them exist in the
tree yet.** The canonical profile (`scripts/profile_marginal_scale.py`, 96 points) finished during
planning; the figure script has only been smoke-run against scratchpad data. Generate the three
figures from the committed CSV, verify `tests/test_viz.py`, and commit that work — it is the
precondition for a consolidated report that cites them, and it leaves three broken images in a
committed doc until it is done.

## Scope A — one re-run that produces the sensitivities *and* the handoff

**These were two items in the brief; the exploration showed they are one.** The harness exists:
`./scripts/run_step3_grid.sh` runs staged (`graph`, `benchmark`, `runs`, `score`, `figures`),
detached and resumable; `scripts/run_network_calibration.py --list` prints the 14 runs (2 anchorings
+ 12 sensitivities), which already include the `μ_σ` and fingerprint sweeps.

But two things must be **added to the runner first**, because they are the reason the handoff does
not exist today:

- **Write `theta.npy` per run.** `scripts/run_network_calibration.py` writes seven parquet/json files
  and *never writes the fitted vector*. Confirmed on disk: `outputs/step3/runs/R1|R2|R3|S-*/` have no
  θ. So no released fit can be warm-started from, and `slots.parquet`'s `log_r` cannot be inverted
  back to the vector (`log_split`, `log_kappa0` and the `zeta` innovations are not separable from it).
  The out-of-band trees already do this (`run_benchmark_truth.py:144`, `small_scale_arms.py:307`) —
  follow that pattern.
- **Persist the diagnostics that `calibrate_network` already computes.** `fit.meta` carries
  `mode_grad_max`, `mode_grad_max_at_fit`, `passes` (scipy's per-pass success flag and message),
  `n_at_bound`, `n_clipped_slots`, and the `drift_spectrum` block. **None of the released runs'
  `meta.json` contains any of them** — the code comment records that they were built and dropped
  before any run wrote metadata. This is a serialization gap, not a measurement gap.

Then re-run **only what is missing**, not all 14. A repaired μ_σ sweep already exists on disk from
the drift-spectrum harness (2026-11-27, flags `--bounded --settle --ftol 0 --drift-spectrum
--drift-settle --no-correct`):

| arm | mean GN | |
|---|---:|---|
| `drift_spectrum/mu-5` | 6.9543 | |
| `drift_spectrum/repaired-settled/R1` (μ = −2) | 6.8881 | |
| `drift_spectrum/mu-0` | 6.9537 | |
| | **~1% spread** | against A20's 6% on unrepaired fits |

So on repaired fits the drift scale matters **less**, not more. The gap is that **no fingerprint
ablation exists under those same flags** — the w sweep (3.628 / 3.608 / 3.818 / 7.676) is from the
unrepaired, pre-ridge-removal runs. Comparing a 1% repaired drift spread against a 101% unrepaired
fingerprint spread is exactly the apples-to-oranges the brief set out to fix.

**So Scope A is three runs, not fourteen:** `w = 0.0, 0.5, 2.0` under the drift sweep's flags, with
`repaired-settled/R1` (w = 1.0) as the shared baseline. Reuse `scripts/run_drift_spectrum_experiment.py`
as the template — it already wraps the runner per arm via `--runs NAME --force --out <arm dir>
--checkpoint-dir ...`, which is the clean way to re-run without touching `outputs/step3/runs/`.

That yields:

1. **A sensitivity ordering on one footing** — six points, same flags, same parameterization.
2. **Released-quality fits that carry a convergence record**, which is what makes the handoff table
   possible from production runs rather than from out-of-band experiment trees.

**Build the missing summariser.** `docs/results/data/step3_runs.csv` (columns `run, anchoring,
gn_mean, fingerprint_weight, lambda_penalty, drift_mu, median_inflation, n_weak, seconds, ...`) is
cited by the results doc but **has no writer in the repo** — it was assembled ad hoc in commits
`5be7542` / `6795c74`. A script that regenerates it from `outputs/step3/runs/*/` is required for the
numbers to trace to code, and is reusable for every later re-measure.

**One caveat to carry:** these arms are post-repair but **pre-ridge-removal** (6,492-parameter drift
block, `n_bootstrap=0`, `correct=False`, `mode_grad_max` ~2×10⁴–2×10⁵). They are consistent *with
each other*, which is what the ordering needs, but they are not the released configuration and must
not be quoted as the series.

**Pre-committed reading of the ordering.** Record it on whichever row it lands:
- *Holds* (drift spread smallest, by ≥3× over the next-smallest): report as Step 4's
  sensitivity-budget guidance.
- *Inverts* (drift spread comparable to or larger than the fingerprint's): a **more** important
  finding — it makes the unidentified scale a first-order problem for the series and changes Step 4's
  plan. Report it as such and stop.

## Scope B — the Step 4 handoff

Built from Scope A's re-run.

- **The vector, in a documented form.** Export per-observer threshold and rate plus the drift
  trajectory alongside the raw θ, rather than a bare ~7,510-wide array whose meaning lives in
  `ParameterLayout`. Reuse `layout.slices()` for block boundaries; do not re-derive them.
  Real-record size for reference: `n_stations = 508`, `n_slots = 5985`, `n_parameters = 7510`.
- **The per-block trustworthiness table.** One row per block — `log_threshold` (508),
  `log_split` (508, **pinned at 0**, R-split removed), `log_drift_sigma` (508, **dead weight**, the
  scale is declared), `zeta` (5985, first slot pinned), `log_kappa0` (1) — with its size, its
  convergence evidence, and a plain verdict: *use*, *use with caveat*, *do not inherit*. The drift
  block's row is already written by this week's work: it does not reach a mode, it invents drift on
  drift-free worlds, and its scale is unidentifiable by any of three routes.
- **Correct the two unsound rows of §12** the verification flagged — "weak directions 233 of 699"
  (from the S1 fit) and "cost shape mode 344 s" (from the defective covariance).
- **Carry forward, do not resolve**, the verification's standing warning that Step 4 should not
  inherit the annual random-walk drift parameterization unchanged. This plan adds evidence; the
  reparameterization decision belongs to Step 4's planning session.

## Scope C — measure what the covariance fix does to coverage

**A necessary reframing, flagged rather than slipped in.** The brief was "re-score NetCal with the
drift block in". That action is right, but the *claim* it can support is narrower than it looks.
Step 3's own verification says, in terms:

> Coverage cannot be judged at all until the mode is a mode. Its current near-miss is not evidence
> of near-success.

The mode is still not reached. So re-scoring cannot produce a trustworthy coverage number for NetCal,
and this plan will not present one as if it had.

**What it can establish, definitely:** whether including the drift block in the sandwich fixes
coverage *at grid scale*. That is a methods question with a real answer, measured as a **change**
rather than a level. The fix moved 90% coverage from 0.549 → 0.863 (S7) and 0.379 → 0.922 (S9) on
two worlds; this tests whether that holds across 51.

- Re-run the **`benchmark` and `score` stages for the NetCal arms only**. The eleven baselines' cell
  files stay untouched on disk — that is what makes the comparison fair and it is load-bearing.
  `score_benchmark.py` discovers cells by glob and writes to `outputs/step2/scores/`, shared by both
  steps by design.
- Report coverage at 50/68/90/95% **as before-and-after pairs**, against the current measured
  0.610 / 0.698 / 0.801 / 0.831 (deviations 0.110 / 0.018 / 0.099 / 0.119 against a 0.10 bar — a
  fail at 2 of 4 levels) and `interval_width_90` = 4.203 against CEA17's 2.49.
- **Report the known residual defect beside it.** The fix over-corrects at 50% (+0.14 on both
  worlds) — a wrong-*shape* error, not wrong-scale — and a later finding showed a simpler predictive
  matching NetCal's CRPS (0.434 vs 0.436) at **1.7× less width**. Even with coverage repaired,
  NetCal may be paying ~70% more width for no predictive gain.
- **The point-error verdict is not expected to move and must not be softened.** Pooled yearly cRMSE
  0.500 against HoSc98's 0.335 and the raw-median floor's 0.398, beating the floor in 6 of 30 worlds.
  The one real win is era-resolved: best of thirteen in the Maunder window, 0.396 against the floor's
  0.534. The honest headline stays that the pooled and era-resolved scores disagree.
- **f33 carries a standing "do not quote" and that does not lift here.** Its successor must state
  what changed and what still cannot be judged.

**Not in this scope:** `NetCal-H` (0 of 51 cells), the structural ensemble, break skill (NaN in all
663 rows), and the missing `S3p` cells that leave `REALISM_PAIR` with no data behind it. The
verification argues all four should ride the *same* re-fit so the comparison stays on one set of
fits — which is an argument for doing them after the mode is reached, not now.

**Also correct a stale verification row:** F5 states `concurrent_vs_chained.parquet` is "written by
nothing" and A18b is "never measured". Both are now false — `scripts/make_concurrent_vs_chained.py`
and the parquet landed in commit `09479d0`, and the roadmap records the result (slope +0.063/decade,
ρ = +0.388, win rate 3% → 46%). The verification doc was never updated.

## Scope D — the consolidated results report

`docs/results/step-3-01-results.md` — new, figure-first, self-contained, and **superseding nothing**:
the eleven existing step-3 docs (3,562 lines) stay as the detailed record and are cited from it.

**The hard part is the retraction chain, and it dictates the structure.** Several headline claims in
those docs have been withdrawn or qualified by later ones: drift-spectrum's `d_eff` number failed its
own stability gate; benchmark-truth's misspecification verdict was withdrawn *twice*; the-ridge's 11×
repair was killed by the-ridge-at-scale; the drift-scale route was closed by the-marginal-scale. The
consolidated report must state **the surviving claim per topic, not the chronology** — a reader
should not have to reconstruct what is still true by reading eleven documents in date order. Where a
claim was retracted, say so in one line and move on; the detail stays in the source doc.

Note also that the results doc and its verification deliberately disagree on three readings (F2, F3,
F6) and were never reconciled — "Nothing in this document was edited to match". The consolidated
report should name those three disagreements rather than silently pick a side.

`docs/05_roadmap/README.md` lines ~126–287 is already a condensed, chronologically-ordered claim
ledger and is the best available skeleton. There is **no results-doc template** in `docs/templates/`
(only `adr.md`, `step-plan.md`, `step-verification.md`), so CLAUDE.md's rules plus the main doc's
shape are the only guides.

Structure:
1. **What Step 3 set out to do, and where it stopped.** The mode is not reached; five routes closed;
   name them in one table with one line each.
2. **What is established without the mode** — the overlap graph (1774 reach, 83 floating observers,
   tied anchors), the detection ratio, the activity map, the Poisson latent-count finding, the acuity
   identifiability ratio. The verification already confirmed these reproduce independently of the fit.
3. **The sensitivity ordering** (Scope A), with its table and f35's successor.
4. **The benchmark comparison** (Scope C), pooled and era-resolved, with coverage.
5. **What Step 4 inherits** (Scope B), settings and parameters, with the trustworthiness table.
6. **Open PI decisions**, stated as decisions rather than buried: the fingerprint weight (evidence now
   favours `w = 0`; `w = 1` was a planning decision taken before any of this was measured), the
   drift reparameterization, and the three unrun benchmark arms.

Every figure embedded as plain Markdown, light variant, with a real caption; both modes rendered via
`viz.style.save_both_modes`; figures < 400 kB under `docs/results/figures/step-3/`. Reuse existing
committed figures where they still hold rather than re-rendering.

## Files

| Path | Change |
|---|---|
| `scripts/profile_marginal_scale.py`, `scripts/make_step3_marginal_figures.py` | **Scope 0** — already written; generate f67–f69 from the committed CSV and commit |
| `scripts/run_network_calibration.py` | write `theta.npy` per run (pattern: `run_benchmark_truth.py:144`); persist the `fit.meta` diagnostics that are computed and then dropped — `mode_grad_max`, `passes`, `n_at_bound`, `n_clipped_slots`, `drift_spectrum` |
| `scripts/run_drift_spectrum_experiment.py` | **template, not modified** — its per-arm `--runs/--force/--out` wrapper is the pattern Scope A copies |
| `scripts/summarize_step3_runs.py` | new — regenerates `docs/results/data/step3_runs.csv`, which is cited by the results doc and currently has **no writer in the repo** |
| `src/gn_next_gen/models/network.py` | include the drift block in the sandwich for the NetCal benchmark arms (the measured fix); no other behaviour change |
| `scripts/export_step4_handoff.py` | new — documented parameter export + the per-block trustworthiness table |
| `scripts/make_step3_results_figures.py`, `src/gn_next_gen/viz/network.py` | new figure builders: the sensitivity ordering, and coverage before/after the fix |
| `docs/results/data/step3_runs.csv` (regenerated), `step3_sensitivity_ordering.csv`, `step3_netcal_coverage.csv`, `step3_block_trust.csv` | the committed tables behind every number |
| `docs/results/step-3-01-results.md` | new — the consolidated report |
| `docs/results/step-3-02-global-network-calibration.md` | §12's two unsound rows corrected in place |
| `docs/results/step-3-04-verification.md` | F5 corrected — it is stale, see Scope C |
| `docs/05_roadmap/README.md` | the benchmark-comparison item and the Step 3 status row |
| `tests/` | export round-trip; θ is written and reloadable; the sandwich fix's block membership; `test_viz.py` |

## Verification

1. `pytest`, `pytest -m slow`, `ruff check . && ruff format --check .` all green.
2. **The eleven baselines are byte-identical before and after.** Checksum their cell files; the
   comparison is only fair if re-scoring NetCal cannot touch them.
3. The sensitivity table's every number traces to a committed CSV written by a committed script.
4. Coverage reported at 50/68/90/95%, including the levels where the fix is known to over-correct.
5. The handoff export round-trips: re-reading it reproduces the fitted vector it came from.
6. Each figure in both modes, < 400 kB, embedded and captioned; `tests/test_viz.py` green.
7. Firewall: `git status -- data/raw legacy` clean; no SILSO or proxy in any calibration path
   (ADR-002, ADR-003). Per ADR-007, no claim that any method is better than another except where a
   benchmark score with coverage supports it.
8. **Compute discipline:** every run `taskset`-pinned to an explicit core set, **at most three
   concurrent at 8 cores each** (24 of 64), with `/proc/loadavg` checked before launching and after
   the first lands. `OMP_NUM_THREADS` and `XLA_FLAGS` do **not** bind on this JAX build — one process
   was measured at 311 threads with `OMP_NUM_THREADS=16` set, which is how 20 processes reached load
   162. Only kernel affinity is enforced.

## Compute

All figures below are **recorded wall clock from this project's own runs**, not estimates.

| | cost | basis |
|---|---|---|
| Scope 0, f67–f69 + commit | minutes | figures only; the 96-point profile is already done |
| **Scope A, 3 fingerprint arms** | **2.4–3.1 h each** | the three repaired μ arms measured 8,466 / 10,995 / 10,387 s, of which correction is 4,715–7,004 s |
| Scope A, the summariser | minutes | reads `outputs/step3/runs/*/meta.json` |
| **Scope C, NetCal re-score** | **largest item** | the full 13-method grid was 14 h 07 m for 102 cells; this is 51 worlds × 2 NetCal arms plus re-scoring |
| Scopes B, D | an hour or two | assembly, figures, writing |

**Scope A's shape on a shared machine.** Three arms at 2.4–3.1 h each: ~8–9 h strictly serial, or
~3 h with all three running pinned to 8 cores apiece (24 of 64 cores, load ~24). The precedent is
7 arms sharing 64 cores in 10 h wall. **Recommended: three concurrent, 8 cores each**, which is a
third of the machine and well inside the budget that caused no trouble today.

**Drop `--no-correct` only if coverage is wanted from these arms.** The correction is half the
runtime (4,715–7,004 s of 8,466–10,995 s). The sensitivity ordering is a question about `gn_mean`
and does not need it; keeping `--no-correct` roughly halves Scope A.

**The estimates that are not measured are flagged as such.** Scope C's cost is the one real unknown —
the 14 h figure covers everything, and the NetCal-only subset has never been timed alone. **Time the
first cell, report the measured rate, and only then launch the rest**; if the total lands beyond a
working day, say so and let the PI choose. The last unmeasured estimate in this work was wrong by
more than an order of magnitude.

## Risks

| | risk | mitigation |
|---|---|---|
| R1 | Re-scoring NetCal perturbs the baselines and invalidates the comparison | checksum the eleven's cell files before and after; verification item 2 |
| R2 | The sensitivity ordering is read as "drift doesn't matter", licensing a weak drift model | the report states it as *these axes, this configuration, unconverged fits*, and the drift block's own failures are in the same document |
| R3 | Every fitted number still comes from a fit that never converged | stated once, prominently, and repeated on every table that carries one; no number is quoted without it |
| R4 | The covariance fix repairs coverage while the shape defect remains, and the report reads as a success | the 1.7×-width / equal-CRPS finding is reported beside the coverage numbers, not in a footnote |
| R5 | Scope creep into reaching the mode | explicitly out of scope; this plan harvests what does not depend on it |
| R6 | Compute overruns the shared machine again | `taskset`-pinned, ≤3 concurrent at 8 cores each, load checked before and after the first launch (verification 8) |
| R7 | Scope A's arms are pre-ridge-removal, so the ordering is measured on a configuration the series no longer uses | stated in Scope A and repeated in the report; the ordering is a *relative* claim among axes measured on one footing, and is not quoted as the series |

## Out of scope

Reaching a mode on the benchmark fits, and the trust-region/preconditioned optimizer that is the one
remaining route to it. The drift reparameterization decision (Step 4's planning session). The three
unrun benchmark arms. The fingerprint-weight decision itself — the evidence is reported, the choice is
the PI's. Re-releasing a series. Step 4 itself.

## Approval

**Approved 2026-12-02** — PI, in session ("I approve, please continue").
