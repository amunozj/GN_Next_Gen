# Step 3 — The Godambe correction, priced on the benchmark for the first time

*Renumbered 2026-12-13 — this report was **16**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 17 of 17 in the Step 3 sequence.** One of the two criteria Step 3 left **unmeasured** was
> `NetCal-H`: the same fit read through the plain inverse Hessian instead of the Godambe sandwich.
> The code had existed since Step 3 was written and had **never been run on a single world**. It has
> now been run on 51. Start from [the reading guide](step-3-00-reading-guide.md).

**Verdict: the correction is necessary, and by a wider margin than anyone argued for it. The naive
`H⁻¹` covers 0.098 at the 90% level against the sandwich's 0.761 — on an interval 38× narrower — and
it under-covers in all 20 scenario × level cells, without exception. The pre-committed criterion for
calling it "necessary" was underspecified and is recorded as a criterion defect; under two of its
three readings it is met and under the third it is not.**

| | |
|---|---|
| cells | **102** — 51 worlds × 2 methods, both arms **co-fitted** |
| wall time | 42.1 min on three cards, 8 cores per shard, 0 skipped, 0 failed |
| provenance | one code state, one device (`gpu`), one core count |
| scope | S1–S5, the five scenarios with a comparison arm |

---

## 1. Why both arms were re-fitted, and not just the new one

The obvious run is 51 cells: fit `NetCal-H`, score it against the `NetCal` column already in
`scores.csv`. That would have been confounded twice over, and both ways push the answer in the
direction the hypothesis wants.

- **The released `NetCal` cells are stale.** Written 2026-11-25, their `meta.json` carries **no
  `ensemble` key at all** — they predate the parameter, along with `n_draws`, `covariance_drift` and
  `n_clipped_slots`. `run_step3_grid.sh:216` says it plainly: they *"were produced at a vector two of
  whose four outer passes had failed."*
- **Device.** The released cells were CPU-pinned, and the same arm's mean moves **6.70%** between CPU
  and GPU (`step3_device_probe.csv`).

So a 51-cell run would have measured *"H⁻¹ now against V three weeks ago on another device"* —
exactly the defect [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 3 exists
to forbid. Both arms were therefore fitted together, 102 cells, and the released cells left on disk
untouched.

**That decision earned its cost.** The co-fitted `NetCal` does not reproduce the released one: at S2
and the 90% level it reads **0.779** against the released **0.831**, and it is lower in **16 of
20** cells. Had the comparison been run the cheap way, 0.05 of that gap would have been attributed to the
covariance.

## 2. What the two arms differ in

One line. Both covariances are computed on **every** fit —
`naive = pinv(curvature)` at [`composite.py:698`](../../src/gn_next_gen/inference/composite.py) and
the sandwich at `:739` — and `Correction` carries both;
`expand_covariance(..., which=)` at `:804` selects between them. `calibrate_netcal_naive`
([`baselines/netcal.py:329`](../../src/gn_next_gen/baselines/netcal.py)) sets `ensemble="naive"` and
changes nothing else. So this is not a comparison of two methods; it is a comparison of two ways of
reading one fit, at one point, with the same data and the same mode.

![Two panels. Left: empirical against nominal coverage pooled over S2 to S4, with a dashed diagonal and a shaded band marking plus or minus 0.10 of nominal. The Godambe sandwich curve runs 0.577, 0.654, 0.761, 0.792 against nominals 0.50, 0.68, 0.90, 0.95, crossing into the band at the low end and falling below it at the high end. The naive inverse-Hessian curve runs flat and far below at 0.042, 0.061, 0.098, 0.113, with vertical grey lines joining the two curves at each level and a label reading "0.68 of coverage, the whole correction". Right: three horizontal bars on a log x-axis of sandwich value divided by naive value, with a dashed line at 1. The 90 percent interval width bar is grey and reaches 37.83, labelled "4.924 vs 0.130". The yearly CRPS bar is red and reaches 1.42, labelled "0.511 vs 0.361". The PIT KS distance bar is green and sits left of 1 at 0.48, labelled "0.338 vs 0.699".](figures/step-3/f76_netcalh_coverage_light.png)

**Figure f76** — left, the gap between the two curves **is** the correction: at the 90% level it is
worth **0.663 of coverage**, and the naive arm is nowhere near the band at any level. Right, the
reason this needs two panels: the naive arm scores **better** on CRPS (0.361 against 0.511), because
CRPS rewards sharpness and a 38× narrower interval is very sharp. A reader who stops at the left
panel learns that `H⁻¹` under-covers; a reader who stops at the right one could conclude it wins.

## 3. The numbers

| nominal | sandwich `V` | deviation | naive `H⁻¹` | deviation | deficit | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.577 | **+0.077** | 0.042 | −0.458 | 0.535 | 13.6× |
| 0.68 | 0.654 | **−0.026** | 0.061 | −0.619 | 0.593 | 10.8× |
| 0.90 | 0.761 | −0.139 | 0.098 | −0.802 | 0.663 | 7.8× |
| 0.95 | 0.792 | −0.158 | 0.113 | −0.837 | 0.679 | 7.0× |

*(pooled over S2–S4; `docs/results/data/step3_netcalh_coverage.csv`, written by
`scripts/make_netcalh_coverage_table.py`. Deviations in bold are inside the 0.10 bar this project
uses everywhere for coverage.)*

Three things to read off it:

- **The sandwich clears the 0.10 bar at two levels of four; the naive arm clears it at none.** Its
  worst pooled deviation is −0.837, eight times the bar, and its worst
  single cell is −0.895 (S1 at the 95% level).
- **It under-covers in every cell.** All 20 scenario × level combinations, including S5, where
  detection is off and the problem is easiest.
- **The deficit grows with the nominal level in absolute terms and shrinks in ratio**, which is the
  signature of an interval that is uniformly too narrow rather than one with the wrong shape.

The price, pooled over S2–S4 (`step3_netcalh_cost.csv`):

| metric | sandwich | naive | ratio |
|---|---:|---:|---:|
| 90% interval width | 4.924 | 0.130 | **37.8×** |
| CRPS, yearly | 0.511 | 0.361 | 1.42× |
| PIT KS distance | 0.338 | 0.699 | 0.48× |

## 4. The pre-committed criterion, and why it is recorded as a defect

The plan pre-committed: *the correction is called necessary only if NetCal-H's 90% coverage is below
the refit NetCal's by more than the grid's own method-to-method spread.* **That bar does not name a
statistic**, and the three natural readings of "spread" do not agree. Under
[ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 1 a gate must be expressible
at the resolution of the instrument that reads it; a bar that resolves to three different numbers is
not expressible, and the failure is mine, in the plan, not in the result.

All three readings, over the nine non-NetCal methods' pooled 90% coverage
(`step3_netcalh_method_spread.csv`), against a deficit of **0.663**:

| spread read as | value | verdict |
|---|---:|---|
| range | 0.753 | **not met** — 0.88× |
| standard deviation | 0.238 | met — 2.79× |
| interquartile range | 0.227 | met — 2.92× |

The reading that fails is the range, and the range is 0.201 (`null-segmentation`) to 0.954
(`null-prior`) — the distance between a method that covers nothing and one that covers by saying
nothing. **Requiring a covariance correction to beat that distance is requiring it to beat the whole
width of the field, which is not what the criterion meant to say.** It is reported anyway, because
choosing among three readings after seeing which one passes is the exact failure ADR-012 and ADR-013
were written for. The conclusion below does not rest on it.

**What does the work instead** is already in §3 and does not depend on any choice of spread: the
naive arm misses the project's own standing 0.10 deviation bar at every level, by up to 0.837, in
every one of 20 cells, on an interval 38× narrower than the sandwich's.

## 5. What this does not establish

- **Neither arm is calibrated.** Step 3's verification holds that coverage cannot be judged until the
  mode is a mode, and the mode is not reached. This is a contrast between two covariances computed at
  the same non-stationary point. The sandwich arm itself misses the bar at two levels of four.
- **It does not re-open the covariance-drift question.** That axis
  ([02](step-3-02-results.md) §4, `f71`) was measured separately and the two were deliberately not
  crossed; the H⁻¹ × covariance-drift cell is unmeasured and stays so.
- **It says nothing about the eleven baselines**, whose cells were not touched and whose mtimes sit
  outside the run window.
- **It is not affected by the drift-scale units error** of the same day
  ([15](step-3-15-the-drift-scale.md)'s correction banner): these are benchmark worlds with their own
  planted drift, fitted at whatever the declared scale was, and both arms were fitted at the same one.

## 6. A counting error, fixed

Two documents recorded `NetCal-H` as *"0 of 102 cells"*
([05](step-3-05-verification.md) §A, [16](step-3-16-the-drift-shape.md) §5). `NetCal-H` is **51**
cells, one per world; 102 is the size of the job that fits it *and* its comparison arm, which nobody
had decided to run when those lines were written.
[02](step-3-02-results.md) §8 had it right at "0 of 51" the whole time.

## 7. Firewall and provenance

- **Inputs read:** the Step 2 benchmark worlds under `outputs/step2/data/` and their sealed truth. No
  real-record input, no isotope, aurora or proxy data, no SILSO. ADR-002's firewall is not engaged by
  a benchmark run and ADR-003's exclusion of SN from calibration is unaffected.
- **Fit provenance:** `outputs/step2/netcalh/manifest.json` and the three shard logs beside it —
  51 worlds, 2 methods, GPUs 1–3, 8 cores per shard, 42.06 min, 0 skipped, 0 failed.
- **Cells:** `outputs/step2/baselines/<scenario>/seed-NNNN__netcalh/`, tagged so they are invisible to
  the released scoring. The eleven baselines' files are the same bytes they were.
- **Scoring:** `outputs/step2/scores_netcalh/`, with `lineage_score-netcalh.json`.

## 8. Reproducing this

```bash
# the fit: 102 cells over three cards, ~42 min
python scripts/run_netcal_h.py --gpus 1 2 3

# scoring -- --out-dir is NOT optional; without it this overwrites the released scores
python scripts/score_benchmark.py --tag netcalh --out-dir outputs/step2/scores_netcalh

# the tables and the figure
python scripts/make_netcalh_coverage_table.py
python scripts/make_step3_results_figures.py --only f76

# every number above, re-derived from the committed CSVs
python scripts/check_step3_claims.py
```
