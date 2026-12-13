# Step 3 verification: global network calibration (Approach 2)

*Renumbered 2026-12-13 — this report was **04**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 05 of 13 in the Step 3 sequence.** With the step built
> ([03](step-3-03-global-network-calibration.md)) and one numerical defect already found
> ([04](step-3-04-weak-mode-experiment.md)), this re-measured every acceptance criterion from the
> committed code and the grid's own outputs rather than copying them, and returned the verdict:
> **Fail** — six criteria pass, seven fail, three were never measured (two as of 2026-12-03, when the
> [CPU-vs-GPU comparison was taken](#cpu-vs-gpu--measured-2026-12-03)). The two the step was built to
> clear are the ones missed: pooled point error by 49%, and A18, the step's own thesis, at 9 of 30
> worlds against a bar of 20. Three re-measurements **disagree** with 02 and were left
> unreconciled (F2, F3, F6). **The verdict stands**; F5 was withdrawn on 2026-12-02 once A18b's
> producer landed, and A18b now passes. Start from [the reading guide](step-3-00-reading-guide.md)
> or [the surviving claims](step-3-02-results.md); this is the criterion-by-criterion record and the
> source of the Fail.

- Plan: [`docs/plans/step-3-03-plan.md`](../plans/step-3-03-plan.md) (approved 2026-11-24, with eight in-session
  decisions and three recorded deviations D1–D3)
- Results under verification: [`step-3-03-global-network-calibration.md`](step-3-03-global-network-calibration.md)
  and [`step-3-04-weak-mode-experiment.md`](step-3-04-weak-mode-experiment.md)
- Branch / commit verified: `step-2-error-through-time` @ `0f8f5f4`, working tree clean at session start
- Environment: conda env **`gn-next-gen`** (`environment.yml`, GPU); Python 3.12.16, JAX 0.12.1 on
  `[CudaDevice(0), CudaDevice(1), CudaDevice(2), CudaDevice(3)]` (4× NVIDIA A100 80GB PCIe),
  NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, NumPyro 0.22.0, 64 cores. Every measurement below was taken
  with `JAX_PLATFORMS=cpu`, which is how the grid itself was pinned.
- Date: 2026-11-26

> **How this was run.** Every number was re-measured from the committed code and the grid's own
> outputs, not copied from the results doc. Three re-measurements disagree with it (F2, F3, F4), one
> of them in the direction of the step doing *better* than it claims. The graph diagnostics were
> re-run from scratch into a scratch directory and reproduce exactly. Step 3's branch
> (`step-3-network-calibration`) is fully contained in the branch verified here, which carries 24
> further commits of Step 2 follow-up and Step 3 defect work.

## Verdict: **Fail**

Not because the code is wrong — it is the most carefully measured step in the project so far, and
the results doc is unusually honest about its own gaps — but because **the two criteria the step
was built to clear are missed, and the one that looks closest rests on fits that are known not to
have converged.**

1. **Point error fails by 49%.** Pooled yearly cRMSE **0.500** against the bar of **0.335**
   (HoSc98's own value on the same pool), and NetCal beats the raw-median floor in **6 of 30**
   worlds against a bar of 25.
2. **A18, the step's own thesis, fails.** Concurrent beats chained in **9 of 30** worlds against a
   bar of 20. The second half of A18, that the advantage *grows with resistance*, had no producer
   when this was written; it has since been measured and **passes** (slope +0.063/decade,
   ρ = +0.388) — see F5, which is withdrawn.
3. **Coverage fails on both halves and is untrustworthy besides.** The 50% and 95% deviations
   (0.110 and 0.119) exceed the ±0.10 tolerance and the 90% width is **4.20** groups against
   **2.49**; and 41 of 51 NetCal cells carry the same mode defect as R1, so neither the near-miss
   nor the failure is a measurement of the method.
4. **The released real-data series is from an unconverged fit** and the implementation session says
   so: repairing the mode moves the whole-record mean from 3.80 to 6.89. A17 is discharged
   mechanically — both anchorings ran — but not scientifically.

Six criteria do pass, and three of them are substantial: the Maunder level (A15), the removal of the
activity confound (A16), and the per-observer diagnostics. **A14 passes, against the results doc's
own finding that it misses** (F2).

![Thirteen horizontal bars of measured-divided-by-bar on a log axis, six red to the right of a dashed vertical line at 1 and seven green to the left; the widest misses are the win fraction against the raw-median floor at 4.2x and A18 at 2.2x, and the closest calls are the 90 and 50 percent coverage errors either side of the line.](figures/step-3/f51_step3_criteria_light.png)

**Figure f51** — Every Step 3 acceptance criterion that produced a number, each divided by its own
bar so that >1 always means a miss whichever direction the criterion runs. The misses are not
scattered: they are the two bars derived from the published methods (point error, 90% width), the
two floor comparisons (the raw median, and A18's `Pathfinding`), and two of the four coverage
levels. Everything the step claims as a win — Maunder level, the activity confound, reach, runtime —
clears comfortably. Built by `scripts/make_step3_verification_figure.py` from
`outputs/step2/scores/{headline,floors,scores,case_study_observers}.csv`,
`outputs/step2/baselines/*/seed-*/*_series.parquet`, `outputs/benchmark/S[234]/seed-*/open/`
and `outputs/step3/runs/R1/meta.json`.

## Acceptance criteria

Pooling throughout is the convention the step itself declares: the **scenario-balanced mean over
S2–S4 (30 worlds)**, except A15, which is S3 alone because only S3 has a grand minimum. Numbers in
the "Result" column are this session's own re-measurements.

### The spec's four criteria

| Criterion | Measurement | Result | Bar | Pass? |
|---|---|---|---|---|
| Matches or beats legacy baselines at the stated time scales | `crmse_yearly`, `headline.csv`, pool `pooled` | **0.500** (daily 0.828, monthly 0.565) | ≤ 0.335 | **Fail** |
| …and beats `naive-median` per world | `floors.csv`, `n_wins` | **6 of 30** | ≥ 25 of 30 | **Fail** |
| Interval coverage within tolerance | `coverage_{50,68,90,95}` | 0.610 / 0.698 / 0.801 / 0.831 → deviations **0.110 / 0.018 / 0.099 / 0.119** | all ≤ 0.10 | **Fail** (2 of 4 levels) |
| …at a width that is not vacuous | `interval_width_90` | **4.203** groups | ≤ 2.49 | **Fail** |
| …under `H⁻¹` as well as under `V` | `NetCal-H` rows in `scores.csv` | **measured 2026-12-04** ([17](step-3-17-the-godambe-correction.md)): 51 worlds, both arms co-fitted. `H⁻¹` covers **0.098** at the 90% level against `V`'s **0.761**, on an interval **38×** narrower, and under-covers in all 20 scenario × level cells | both arms | **Measured — `V` required** |
| Diagnostics for every observer; disconnected components flagged | `outputs/step3/graph/diagnostics.parquet` | **509 rows, 509 unique stations, 0 nulls in any column**; 60 components; 426 anchored, **83 fingerprint-only**, 32 on a bridge | 0 stations without a row | **Pass** |
| …and the 39 Step 2 unreachables all carry `fingerprint_only` | rebuilt S2 graph vs the Step 3 table | 39 reproduced exactly; **24 of 39 appear** in the real-record table, **22 of those 24** are fingerprint-only | all 39 | **Fail as written** — see T1, the criterion compares two different graphs |
| Runtime on the full network stated | `outputs/step3/runs/R1/meta.json` | mode stage **21.4 s**; `B = 200` correction **412.6 s**; whole R1 run **1,492 s = 24.9 min**, single process, 1610–2026 | mode ≤ 600 s; bootstrap ≤ 3600 s | **Pass** |
| …with the CPU-vs-GPU comparison measured, not assumed | `step3_device_probe.csv` (2026-12-03); f40 is CPU-only | **GPU 20.2× faster** on the full network — 209 s against 4,210 s on 16 cores — and the same arm's mean moves **6.7%** between devices | measured | **Measured 2026-12-03** — [see below](#cpu-vs-gpu--measured-2026-12-03); the Fail verdict is undisturbed |

### The plan's added criteria A14–A23

| # | Criterion | Result | Bar | Pass? |
|---|---|---|---|---|
| A14 | Reach | earliest year, pooled median **1660** (S2 1660, S3 1682, S4 1660); share of observation-bearing years estimated, mean **0.983**, median 0.994 | ≤ 1660; ≥ 95% | **Pass** — the results doc records a miss; see F2 |
| A15 | Maunder level, S3 | **0.940×** (median), 0.960× (mean), against GRP 24.1× and UEA21 25.9× | ≤ 3× | **Pass** |
| A16 | Activity confound | NetCal ρ = **+0.129** (NetCal-M **+0.270**); >2× scale errors 3.0% against UEA21 40.7%, GRP 28.5% | \|ρ\| ≤ 0.25 | **Pass** for NetCal, **miss** for NetCal-M |
| A17 | Anchor sensitivity delivered | R1 (Debrecen 21–23) and R2 (RGO 15–19) both released; whole-record difference **2.55%**; R3 (RGO 12–19) delta −1.3% | both runs, difference per era with a figure | **Pass mechanically** — but both fits are unconverged, and the per-era difference is not tabulated (F3) |
| A18 | Concurrent beats chained | **9 of 30** paired worlds (S2 4/10, S3 3/10, S4 2/10); median margin +0.063 in NetCal's favour of error | ≥ 20 of 30 | **Fail** |
| A18b | …advantage grows with resistance | slope **+0.063 per decade** over 11,850 observer-worlds, ρ = **+0.388**, win rate 3% → 46% across the resistance range (measured 2026-11-27, after this verification) | positive slope | **Pass** — F5 withdrawn |
| A19 | Kernel disagreement reported | f38 drawn; Kernel A wins 27 of 30; NetCal-M better in `pre-modern` and `pre-anchor` only | reported, not thresholded | **Pass** |
| A20 | Drift as prior sensitivity | the three runs exist (`μ_σ` = −5, −2, 0 → mean GN 3.983 / 3.818 / 3.760); no claim of identified secular drift anywhere in the results doc | band published, no drift claim | **Pass** — but the band is computed on unconverged fits |
| A21 | Break-detection skill finite | **measured 2026-12-05** on a 102-cell refit: finite in **100 of 102** cells (the 2 NaN are S5, which plants no breaks). Pooled over S2–S4: `NetCal` POD **0.024**, FAR **0.987**, Heidke **0.0027**; `NetCal-M` POD **0.023**, FAR **0.988**, Heidke **0.0018** | finite for both methods | **Pass** — and see [below](#a21-measured-2026-12-05-finite-and-almost-no-skill): the criterion is met and the skill is ~0 |
| A22 | Noise-free recovery within 1% | **no noise-free test exists.** The nearest, `test_the_rate_ratio_recovers_on_a_matched_network`, is a *matched* (not noise-free) network and measures `log r` bias **−0.020**, scatter 0.033 — about 2% | ≤ 1% | **Fail / not built** |
| A23 | Firewall and provenance | **14 of 14** runs carry `variant: sunspot_only`, the firewall statement and the circularity statement, with empty proxy and published-series calibration lists; AST audit finds **0** SILSO/proxy/published-series imports under `models/`, `inference/`, `baselines/`, `graph/` | 0 violations | **Pass** |

**Tally: 6 pass, 7 fail, 3 not measured** — **2** as of 2026-12-03, when the CPU-vs-GPU criterion was [measured](#cpu-vs-gpu--measured-2026-12-03), **1** as of 2026-12-04, when `NetCal-H` was fitted on all 51 worlds ([17](step-3-17-the-godambe-correction.md)), and **0** as of 2026-12-05, when A21 was measured ([below](#a21-measured-2026-12-05-finite-and-almost-no-skill)). **Every Step 3 criterion now carries a number.** A21 moves from Fail to Pass, which changes the tally to **7 pass, 7 fail** and changes nothing about the verdict: its bar is finiteness, not skill, and the skill it reports is ~0. *(`NetCal-H` was recorded here as "0 of 102 cells" until 2026-12-04. It is **51** cells, one per world; 102 is the size of the job that fits it and its co-fitted comparison arm, a decision taken after this line was written. [02](step-3-02-results.md) §8 had it right.)*

### A21 measured, 2026-12-05: finite, and almost no skill

**The criterion is met and the detector has essentially no skill.** Pooled over S2–S4, the
two NetCal arms find about **2%** of planted breaks at a false-alarm ratio of about **99%**,
for a Heidke score of **0.002** against a sample space of observer-years.

| | `NetCal` | `NetCal-M` |
|---|---:|---:|
| `break_pod` | 0.0242 | 0.0225 |
| `break_pod_large` (`\|jump\| ≥ 0.2`) | 0.0223 | 0.0177 |
| `break_far` | 0.9871 | 0.9875 |
| `break_heidke` | 0.0027 | 0.0018 |
| breaks planted per world | 54.5 | 54.5 |
| detections raised per world | 107.5 | 108.8 |

![Left: probability of detection against false-alarm ratio, with both NetCal arms sitting in
the bottom-right corner at POD near 0.02 and FAR near 0.99, each with a short line to its
restriction to detectable jumps. Right: Heidke skill score as horizontal bars, both under
0.003.](figures/step-3/f80_break_skill_light.png)

**Figure f80** — both arms sit in the corner of the POD–FAR plane where a detector has no
skill, and restricting to breaks the record could carry (the open markers) does not move
them. The criterion asked only that these numbers exist; they now do, and they say the break
block does not identify breaks.

**It is not a near miss in timing.** On S1 seed 20261122 the detector raised 91 detections
across 43 stations against 42 planted breaks across 40 stations, and **9 stations are common
to both**. Of those 9, one detection falls inside the 365-day tolerance; the median
same-station gap is 1,197 days. The detector is flagging different observers, not the right
ones at the wrong time.

The magnitudes are the right size — detection `|size|` median 0.263 against a planted jump
median of 0.295 — which is consistent with it firing on excursions of the fitted trajectory
rather than on the planted steps. `break_pod_large` being equally low rules out small-jump
dilution as the explanation: these are the breaks the record could carry, and they are missed
too.

**How it was measured, and what was not touched.** The two links that dropped the detections
are fixed (`run_baselines.py` persists the frame; `score_benchmark.py`'s `_load` restores it
and the Heidke sample space). The released cells predate the detector and carry no `break_*`
key, so 102 cells were refitted onto `--tag breaks` — 51 worlds × 2 methods, 44.1 min on
three A100s, 0 failed. **The released grid is byte-identical**; the refit also runs at
`DRIFT_LOG_SIGMA_MEAN = −2.5` while the released cells were fitted at −2.0, so overwriting
would have mixed two model states (ADR-013 rules 3 and 5).

Two notes on the numbers above. They are pooled over **S2–S4**, which is what `f80` plots
(`POOLED_SCENARIOS`); across all five scenarios POD is 0.021/0.020 and Heidke 0.0008/0.0001,
and the ordering is unchanged. The 2 NaN cells are **S5, which plants no breaks at all** — an
absence of truth, not a skill of zero, which is why `break_detection_skill` returns NaN there
rather than 0.

**What this does not settle.** Whether the break block *could* detect breaks under a different
detector threshold, or whether the planted jumps are identifiable at all against a trajectory
whose own per-observer sd is 0.1–0.3, are both open. A21 asked for a number and this is the
number; it is not a tuning study.

### A21 and A22 re-read, 2026-12-04

Both rows above were written on 2026-11-26 and both have since moved. Neither verdict changes;
what changes is what kind of thing the failure is, which is what decides who fixes it.

**A21 is a plumbing gap, not an absent capability.** The detector exists and runs on every fit:
`models/network.py` computes `break_detections` and `break_opportunities` from the fitted
trajectory unconditionally, and `baselines/netcal.py` passes the whole `fit.meta` through. Two
links then drop it:

1. `scripts/run_baselines.py` serializes a cell's meta with
   `{k: v for k, v in result.meta.items() if not hasattr(v, "to_parquet")}` — a filter whose
   purpose is to keep the JSON writable, and whose effect is to discard the detections frame,
   silently, because it is the one meta value that is a DataFrame.
2. `scripts/score_benchmark.py`'s `_load` rebuilds a `CalibrationResult` from
   `{method}_series.parquet` and `{method}_observers.parquet` only, with no `meta` at all — so even
   `break_opportunities`, a plain integer that survives the filter above, never arrives.

`break_detection_skill` then takes its `detections is None` branch and returns its all-NaN dict,
which is why the column is NaN in **all 663 rows and all 13 methods** rather than for the methods
that have no detector. Independently, the 102 NetCal cells on disk were fitted at 00:04 on
2026-11-26, hours *before* the detector landed later that day, so they would carry nothing even if
the plumbing were whole. Both halves have to be fixed, and the fix is a persist-and-reload, not
research.

**A22 was built on 2026-11-27 and its answer is worse than "not met".** The row above says no
noise-free test exists; `tests/test_network_model.py::test_the_estimator_recovers_a_noise_free_network_to_one_percent`
has existed since `2520f62`, marked `xfail(strict=True)` so that fixing the model will fail the
test and force the note to be rewritten rather than quietly passing. Measured bias in `log r` is
**−0.067** against the 1% bar, and **it does not fall with information**: −0.067 at 30×3,000,
−0.065 at 30×9,000, −0.062 at 60×9,000. A bias that survives more data is not prior shrinkage.

That is the opposite of what A22 was added to establish. The criterion's purpose was to let the
blind benchmark's residual be *attributed* to misspecification of the Sun, as the SDSS analogue
does at 0.1%; instead a measurable part of Step 3's error is an **identifiability defect in the
emission parameterization**. A companion test pins down where it lives: freezing the split rate
removes the `r = k(1+s)` degeneracy exactly (`s` pins at ~1e-22, `log r = log k`) and the bias
barely moves, −0.067 → −0.066, now sitting undivided in the acuity. The degeneracy was
*redistributing* the bias, not causing it. One undivided discrepancy in the acuity is a cleaner
thing to chase than two halves cancelling, and it is a lead the re-run should carry.


## Test suite

Both suites were run in `gn-next-gen` with `JAX_PLATFORMS=cpu`.

```
$ python -m pytest -q
574 passed, 26 deselected, 13 warnings in 74.61s (0:01:14)
```

```
$ python -m pytest -q -m slow
26 passed, 574 deselected, 6 warnings in 3668.61s (1:01:08)
```

No failures, no errors. The fast suite's 13 warnings are all matplotlib's `tight_layout` notice from
`viz/benchmark.py`; the slow suite's 6 are NumPy `invalid value encountered in divide` from
`test_inflation_grows_with_how_much_the_network_double_counts`, which the test tolerates by design.
The slow suite's hour is dominated by `test_step1_scripts.py`, not by Step 3's own tests, and it ran
alongside this session's graph re-run.

The fast suite covers the five test files the plan named (`test_emissions.py`,
`test_network_model.py`, `test_composite_inference.py`, `test_graph_diagnostics.py`,
`test_config.py`) and keeps `test_benchmark_blindness.py` green, so `models` is still a blind
package with no import of `benchmark.truth`. **The one test the plan specified and the tree does
not contain is A22's noise-free recovery test** (see A22 above).

## Hard rules

| Rule | Check | Result |
|---|---|---|
| `data/raw/` immutable | `git diff --name-status main -- data/raw legacy` | **8 files added**, all under the new `data/raw/gn_published_series_2026-11/`, plus `MANIFEST.csv` modified by **8 added rows and 0 removed lines**. This is the permitted exception (new raw folder + manifest rows). `tests/test_data_manifest.py` passes. |
| `legacy/` immutable | same diff | **untouched** |
| Firewall (ADR-002) | 14 `lineage.json` files + AST import audit | **clean** — see A23 |
| No SILSO in calibration (ADR-003) | `configs/step3_network.yaml` | `silso_2026-11` is declared `role: comparison` with the inline note "never calibration (ADR-002, ADR-003)"; no calibration-role input has `kind` other than `sunspot` in any of the 14 runs |
| Benchmark regression — adding methods must not move the eleven | committed `docs/results/data/step2_headline.csv` against the live `outputs/step2/scores/headline.csv`, restricted to the eleven | max \|difference\| **5.0×10⁻⁵** across all 1,056 rows, i.e. the committed file's 4-decimal rounding and nothing else. **The eleven did not move.** |

## Reproducibility re-runs

**The graph diagnostics reproduce exactly.** `scripts/graph_diagnostics.py` was re-run from scratch
into a scratch directory and every §2 number came back identical:

| Quantity | Committed | Re-run |
|---|---|---|
| stations / edges | 509 / 20,412 | **509 / 20,412** |
| anchor-to-anchor resistance | 5.6×10⁻⁶, connected | **5.565×10⁻⁶, connected** |
| years reaching each anchor | 253 of 418, earliest 1774 (both anchorings) | **253 of 418, earliest 1774, both** |
| severed years | 120 of 393 | **120 of 393** |
| loops / median \|closure\| / p90 | 3,586 / 0.0603 / 0.2161 | **3,586 / 0.0603 / 0.2161** |

Every categorical column of `diagnostics.parquet` (`component`, `degree`, `on_bridge`, `anchored`,
`fingerprint_only`) is bit-identical between the two runs; the two resistance columns differ by at
most **1.1×10⁻¹⁴ absolute / 1.3×10⁻¹² relative**, which is the sparse solver's own nondeterminism and
changes no verdict.

**The one timing in §2 does not reproduce, and is not a reliable number.** The results doc says the
diagnostics took "5.7 minutes"; the committed `summary.json` records `seconds: 31.66`; this session's
re-run, with the slow test suite running alongside it, recorded **1,210 s (20.2 min)**. The field is
wall clock from a timer that starts before the loaders and therefore measures cache state and machine
load as much as the computation. It is not used by any criterion — the runtime criterion is scored
against R1 — but §2's "5.7 minutes" should not be quoted.

**Step 2's own graph reproduces too.** Rebuilding the S2 seed-20262122 world's overlap graph gives
**422 stations, 16,675 edges and 39 unreachable observers**, matching Step 2's f28 exactly — which
is what makes the cross-graph comparison in T1 a like-for-like statement.

**The 102 benchmark cells are all present and scored**: `scores.csv` holds 51 worlds × 13 methods
= 663 rows, of which 102 are `NetCal` / `NetCal-M` (20 S1 + 10 S2 + 10 S3 + 10 S4 + 1 S5 per method).

## Findings

### F1 — the step's thesis is contradicted, and only partly rescued by the era split

A18 fails at 9 of 30, and the per-era table makes the shape of it clear rather than softening it.
NetCal is the best method in **four of the nine eras** — `maunder-window` 0.396 against the floor's
0.534, `first-disconnection` 0.577 against 0.606, `second-disconnection` 0.512 against 0.534, and
`extension-only` 0.823 against 0.858 — and is beaten by the raw-median floor in all five others,
by a factor of 2.6 in `pre-anchor` (0.678 against 0.259). The plan anticipated exactly this
("separate calibration was more accurate when there were few common items … that is a publishable
finding against the step's own thesis"), so the honest reading is that **concurrent calibration
wins where the graph is sparse and loses where it is dense**, which is a narrower claim than the
step set out to make but is the one the data supports.

One era is missing from the results doc's table: `pre-network`, where NetCal scores 0.044 against
the floors' exact 0.000. It is a trivial era (the floors are exact because there is no network to
calibrate), but omitting it turns "best in four of nine" into "best in four of eight".

### F2 — A14 passes, and the results doc records it as a miss

The results doc's f34 caption reports "its median earliest year is **1682**" and the criterion table
scores A14 as "**miss by 22 yr**". That 1682 is **S3's** median. On the pool the whole rest of the
report uses — the scenario-balanced S2–S4 average — the median earliest year is **1660**, because
NetCal reaches 1660 in 27 of the 30 pooled worlds and S3's grand minimum is what pushes the other
three later by deleting the groups there were to see.

This matters twice over. First, the verdict flips: A14 **passes** both halves (earliest year 1660
≤ 1660; 98.3% of observation-bearing years estimated ≥ 95%). Second, **1660 is also the earliest
year any observation exists in these worlds** — the first observation year is 1660 in every S3
world and in 27 of 30 overall — so the bar cannot be beaten, only tied. A14's threshold is
therefore satisfiable in exactly one way, and a future step should restate it against the
world's own first observed year rather than a fixed calendar year.

### F3 — A17 is delivered, but the headline agreement is the wrong statistic

The two anchorings' whole-record means agree to 2.55% (3.818 Debrecen, 3.915 RGO), which is what
the results doc reports. Resolved by era — which is what A17's "the difference reported per era"
asks for and the doc does not tabulate — the spread is five times larger:

| Era | R1 (Debrecen 21–23) | R2 (RGO 15–19) | difference |
|---|---|---|---|
| 1610–1700 | 0.838 | 0.806 | −3.8% |
| 18th C | 1.461 | 1.445 | −1.1% |
| 19th C | 3.331 | 3.484 | **+4.6%** |
| 1900–1970 | 4.866 | 4.620 | **−5.0%** |
| 1970+ | 5.317 | 5.860 | **+10.2%** |

f36's lower panel does draw the difference through time, so the figure half of A17 is met; the
whole-record 2.55% is simply the one place where the two curves cross. Since both fits are
unconverged (F4), none of these numbers should be quoted — but **the per-era spread is the number
that will matter** once the fits are repaired, and the report should carry it instead of the
cancellation.

### F4 — the released series is from a fit that never converged, and the report says so

This is the implementation session's own finding, re-stated here because it governs how everything
in §8 of the results doc should be read. `log_split`, `log_drift_sigma` and `log_kappa0` are
exponentiated inside the objective and `minimize` was called without `bounds`, so two of R1's four
outer passes return `objective = nan` under scipy's `ABNORMAL` termination and the loop kept the
failed pass's vector. Probing the negative-curvature directions, 40 of 40 *increase* the objective.
Repairing it moves the whole-record mean from **3.799 to 6.888** and the 18th century from 1.44 to
4.39.

The verification position on this is the plan's own: *"A failed criterion is a result, not a reason
to retune."* The defect is diagnosed, the fixes (box constraints, an acceptance guard, persisted
`passes` and `newton_step_sd`) are in the code, and what blocks the re-run is a **modelling**
question — 5,985 annual drift innovations over 417 years of data leave the objective nearly flat in
a very large subspace — that is the PI's to settle. Three options are laid out in
[the weak-mode note](step-3-04-weak-mode-experiment.md); none can be chosen from the data.

### F5 — A18's second half has no producer — **superseded 2026-12-02; this finding is withdrawn**

> **This finding was true when written on 2026-11-26 and is false now.** The producer
> (`scripts/make_concurrent_vs_chained.py`) and the parquet it writes landed the next day in commit
> `09479d0`, and A18b has since been measured and **passes**: slope **+0.063 per decade** over
> 11,850 observer-worlds, ρ = **+0.388**, win rate rising from 3% to 46% across the resistance
> range. The roadmap records it as a met criterion. The paragraph below is kept as the record of
> what was found, not as a current claim — and the gap it names was a real one, closed by the work
> it prompted.

`scripts/make_step3_figures.py:98` reads `outputs/step3/concurrent_vs_chained.parquet` and, finding
nothing, draws f30's right panel as the words "awaiting the benchmark grid". A repository-wide grep
for that filename returns **that one line and nothing else**: no script, module, config or
notebook writes it. So the panel is not stale pending a run — the run would not fill it — and
A18's claim that NetCal's advantage *grows with resistance*, which is the mechanistic half of the
step's thesis and the reason resistance was computed at all, has never been tested.

![Left: a histogram of loop closure over 3,586 loops, centred on zero with a median absolute value of 0.060. Right: 11,850 observer-worlds of chained-minus-concurrent error against effective resistance, the points scattered about zero and a binned median rising from -0.13 near the anchor to about zero at the far end, annotated with a slope of +0.063 per decade.](figures/step-3/f30_path_consistency_light.png)

**Figure f30** — re-rendered 2026-12-02, after F5 was withdrawn; the right panel was empty when
this document was written. Left: independently estimated pairwise links fail to close 3,586
independent loops by a median 0.060 in log and 0.216 at p90 — misfit no choice of per-observer
scale can absorb. **Right, and read the sign before the slope:** the binned median is *below zero
at every resistance*, so the concurrent fit is behind the chained one throughout the measured
range. What rises with resistance is how much of that deficit is left — from −0.142 nearest the
anchor to −0.016 farthest, with the win rate going 3.1% → 46.2%. A18b asks for a positive slope and
gets one; it does not say concurrent wins, and the quintile that comes closest still loses more
often than not.

### F6 — one prose/figure mismatch survived the 2026-11-26 pooling unification

The results doc's f43 paragraph quotes NetCal at **+0.055** and NetCal-M at **+0.136** on the
cycle-amplitude slope, with HoSc98 at "−0.000" and Pathfinding at "+0.000". Those are **medians over
all 51 worlds** — the convention the pooling pass replaced. `amplitude_slope_figure` pools S2–S4 and
takes the **mean**, which gives **+0.043**, **+0.111**, **−0.010** and **−0.005**. The qualitative
claim is unaffected (NetCal sits near zero inside the linear scalings' band, clear of the four
non-parametric methods at −0.23 to −0.42), but this is the same prose-median/figure-mean mismatch
that `docs/plans/step-2-pooling-unification.md` F6 was written to eliminate, and it is still in the
report. One paragraph, easily fixed.

### F7 — three arms are genuinely absent, and the report is right that they are

Recorded so the verification agrees rather than re-litigates: no structural ensemble for the new
methods (Step 2's f22 has no twin), no `NetCal-H` cells for the uncorrected-coverage arm **at the
time of writing — 51 were fitted on 2026-12-04, [17](step-3-17-the-godambe-correction.md)** — and A21
NaN in every row because no method emits detections and the 51 worlds carry no break truth. All
three are runs, not missing estimators — `detect_breaks` exists, the worlds now seal
`observer_breaks.parquet`, `NetCal-H` is registered — and all three are downstream of the drift
decision in F4, so launching them now would bake in whichever level the optimizer stalls at.

## Thresholds that look wrong

Flagged separately, per the verification protocol. **None was loosened to reach a verdict**; every
number in the criteria table is scored against the bar as written.

**T1 — the diagnostics criterion compares two different graphs.** "The 39 Step 2 unreachables all
appear with `fingerprint_only = True`" cannot be satisfied, because the two graphs are different
populations by construction. Step 2's 39 come from a benchmark world built on the superseded inputs
with 422 stations, the reference observer seeing only its anchored epoch, and KMAS withheld; Step
3's table is the real 1610–2026 record on v1.3_4 plus the full extension, 509 stations, both anchors
present as pseudo-stations. Fifteen of the 39 are not in the real-record table at all, and two that
are — station 298 (1848–1893, degree 58) and station 1008 (1996–2026, degree 158, the extension
station Step 2 withheld) — are legitimately anchored there. The criterion's *intent* is fully met:
every station has a row, every component is labelled, and 83 floating observers are flagged
`fingerprint_only`. **Recommended restatement:** "every station in the fitted network has a
diagnostic row; every component is labelled anchored or floating; no station is silently dropped."

**T2 — A14's earliest-year bar is unbeatable by construction.** 1660 is both the bar and the first
year any observation exists in the benchmark worlds (F2). Recommended restatement: "the earliest
year estimated is within N years of the world's own first observed year."

**T3 — the runtime criterion's units are ambiguous.** "The mode fit ≤ 10 min" is scored here against
R1's recorded `stage_seconds["mode"]` of 21.4 s, which is the **last outer pass only**; the whole
R1 run over 1610–2026 is 1,492 s. Both clear their budgets, so the verdict is unaffected, but the
criterion should name the quantity (last pass, all passes, or end-to-end) and `meta.json` should
record per-pass timings.

## Figures

Every figure this document refers to is embedded above with a caption. One is new:

- **f51** (`f51_step3_criteria_{light,dark}.png`, 109 / 106 kB) — built by
  `scripts/make_step3_verification_figure.py` from the CSVs named in its caption. The script prints
  the table behind the bars so each one traces to a number.
- **f30** is re-embedded from the Step 3 results doc because F5 is a statement about what that
  figure shows. Its right panel is empty in the committed render because the producer did not yet
  exist; now that it does, the panel is **stale rather than empty**, and the measurement it was
  waiting for is quoted in F5 instead.

The CSVs behind this document stay in git-ignored `outputs/`:
`outputs/step2/scores/{headline,floors,scores,case_study_observers,era_scores}.csv`,
`outputs/step2/baselines/*/seed-*/*_series.parquet`, `outputs/benchmark/S[1-5]/seed-*/`,
`outputs/step3/graph/*.parquet`, `outputs/step3/runs/*/meta.json`, `outputs/step3/runtime.csv`.
The committed summaries they feed are `docs/results/data/step3_{runs,era_errors,activity_map,detection_ratio,count_dispersion,weak_mode_arms}.csv`.

## CPU vs GPU — measured 2026-12-03

One arm, two devices, everything else held fixed: `repaired-settled` (R1), identical flags, seed
`20261124` and `maxiter 600`, at one code state — `source_sha256 20c592e950`, recorded on both
sides, so the comparison is of machines and nothing else. Taken a week after this verification, as
a by-product of the [logical audit's A1 refit](step-3-14-logical-audit.md), which needed the device
floor priced before it could call a 68% spread real.

| | mean GN | wall | `mode` | `settle` | `correction`\* | `mode_grad_max` | `d_eff` | `d_eff_raw` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPU** (1× A100 80GB) | 7.6800 | **208.8 s** | 94.8 s | 21.7 s | 92.4 s | 61,448 | 4279.106 | 4413.66 |
| **CPU** (16 cores pinned) | 8.1949 | 4,210.0 s | 1,952.4 s | 302.1 s | 2,236.1 s | 45,492 | 4278.876 | 4759.09 |
| **ratio** | **+6.70%** | **20.2×** | 20.6× | 13.9× | 24.2× | 1.35× | **0.005%** | 7.8% |

*(`docs/results/data/step3_device_probe.csv`; re-derived by `scripts/check_step3_claims.py`.
\*The stage timers in `meta.json` do **not** partition the wall clock: `correction` is measured from
a `stage_start` set before the settle pass, so it contains `settle` and the intervening
`make_static`, and the three columns therefore sum to more than the wall. The per-stage ratios are
reported because each lands in the same 14–24× band whichever way the overlap is apportioned, not
because they add up. `mode` is also the **last outer pass only**, as T3 below already records.
Fixing that accounting is a separate, unrelated fix — and T3's recommendation that `meta.json`
record per-pass timings now has a second reason behind it.)*

**The runtime answer: the sign flipped, as the Step 3 plan predicted it would.** Step 1 measured the
GPU **4.8× slower** on a sequential scan; this likelihood is a parallel sum over a long-format
observation table, and on the full 508-observer network the A100 is **20.2× faster** end to end —
and uniformly so, 14–24× on each of the three fit stages. The criterion is discharged. Nothing here
proposes changing `run_network_calibration.py`'s `cpu` default: one shape was measured, and the
default stays until someone wants it changed on the record.

**The correctness answer is the one that matters, and it is worse than 04's.** The same arm's mean
moves **6.70%** between devices — thirteen times the 0.5% [04](step-3-04-weak-mode-experiment.md)
measured on the pre-removal fit. Two consequences:

- **No cross-arm comparison may mix devices.** A1 was a mixed-*code-state* comparison and cost a
  headline; a mixed-device one would carry an artifact of this size. The device is now recorded in
  every run's `lineage.json` for exactly this reason.
- **The 0.96% drift spread that A1 retired sat *below* this floor**, so it was never a measurable
  quantity at all. The 68% that replaced it is about **10×** the floor and stands.
- **The floor is not the only noise term, and for the range arms it is not the binding one.**
  Four arms fitted inside `μ_σ ∈ [−3, −1.5]` span 9.71%, and refitting one of them on the *same*
  device with nothing changed but the core count moves it **9.28%**
  ([15](step-3-15-the-drift-scale.md), `step3_drift_reproducibility.csv`). A same-device refit is
  therefore worth more than this cross-device probe, so clearing the 6.70% floor is necessary and
  not sufficient: a spread also has to clear the refit. The 68% clears both; the range spread
  clears neither and is reported as a bound.

**And a statement that no fit here has reached a mode, from a direction F4 did not use.** The drift
block's reported `d_eff` agrees between the two devices to **0.005%** — 4279.106 against 4278.876 —
while the mean they report differs by 6.70%. Identical code on identical inputs therefore agrees
about the effective dimension of the drift block and stops at different points of the surface.

That pairing is tempting to state more strongly than it earns, so the scope is worth being exact
about: `d_eff` is a **clamped** statistic — each per-direction information share is forced into
[0, 1] before summing — and the agreement is partly the clamp's. The *unclamped* spectrum does not
agree at all: `d_eff_raw` differs by **7.8%** (4413.7 against 4759.1) and the largest eigenvalue by
**2.66×** (1.30 × 10⁹ against 4.88 × 10⁸). `composite.py` reads the gap between clamped and
unclamped as how far the vector is from a mode, and that gap is **135 on the GPU and 480 on the
CPU**: not only is neither vector a mode, the distance from one is itself device-dependent, and the
CPU's larger `d_eff_raw` excess sits beside its *smaller* `mode_grad_max`, so the two
non-convergence diagnostics disagree about which run got closer.

So the defensible claim is the weaker and still sufficient one: **two runs of the same code, on the
same inputs, put the series level 6.7% apart, and their curvature diagnostics disagree about which
of them got closer to a mode.** No criterion whose value depends on the fitted level can be read to
better than that, which is why "**Coverage cannot be judged at all until the mode is a mode**" below
is a statement about measurability rather than a hedge. This is independent evidence for
[F4](#f4--the-released-series-is-from-a-fit-that-never-converged-and-the-report-says-so), not a
restatement of it.

## Deviations from the plan

The plan's own three deviations (D1 the measured detection ratio, D2 the file list, D3 the three
performance faults) are recorded in `docs/plans/step-3-03-plan.md` and are all confirmed present in the
tree. Two further departures were found by this verification and are **not** recorded there:

- **A22's noise-free recovery test was never written.** The plan specifies it twice, once in the
  Tests section and once as a criterion, with an explicit rationale (the SDSS analogue, so that
  blind-benchmark residual is attributable to misspecification rather than to the solver). The tree
  has only the matched-network test at 2%.
- **The CPU-vs-GPU runtime comparison was not taken**, although the criterion says "measured, not
  assumed" and gives the reason (Step 1 found GPU 4.8× slower for a sequential scan; this
  likelihood is a parallel sum, so the sign may flip). f40 has CPU bars only. The weak-mode note
  does record one incidental device comparison — R1's mean moves 0.5% between GPU and CPU and the
  worst inflation falls 17× on the CPU — which is a correctness finding, not a runtime one.
  **Taken on 2026-12-03**: the sign did flip, by 20.2×, and the correctness half is 13× worse than
  04's incidental number. See the next section.

## Findings that affect later steps

1. **Step 4 should not inherit the annual random-walk drift parameterization unchanged.** F4's
   diagnosis is that 5,985 drift innovations over 417 years leave the objective nearly flat in a
   large subspace, and that the published series was relying on early stopping as de facto
   regularization. Step 4's latent-population model adds dynamics on top of the same observer
   parameters, so it inherits the flat subspace unless the drift is reparameterized first. **This
   is a blocking decision for Step 4's plan, not only for Step 3's re-run.**
2. **Everything in `docs/results/step-3-03-global-network-calibration.md` §12 "What Step 4 inherits" is
   sound except the two rows derived from the fits.** The detection ratio (D1), the grain
   correction, the activity weighting, the activity map coefficients, the Poisson latent-count
   finding, `d log k / d log T ≈ −0.24`, the 1774 reach wall, the tied anchors, the 83 floating
   observers and the emission module are all measured independently of the mode fit and all
   reproduce here. The two that are not — "weak directions 233 of 699" and "cost shape mode 344 s" —
   come from the S1 fit and the defective covariance respectively.
3. **The 1774 wall and the 120 severed years are now a confirmed property of the real graph**, not
   of any method, measured without fitting anything and reproduced from scratch in this session.
   Step 4's contraction map should expect prior-dominated years before 1774 and should report them
   as such.
4. **ADR-009's Step 3 task is discharged in form but not in substance.** Both anchorings ran and
   their difference is reported, satisfying the ADR's ask; but the fits are unconverged, so the
   anchor-sensitivity *number* is not yet available. No ADR amendment is proposed — the task stays
   open against Step 3's re-run rather than moving to Step 4.
5. **No new known data issue.** Nothing in this step contradicts D1–D25 or the KMAS single-use rule,
   and the dual-use rule is honoured in all 14 runs (`kmas_role: observer_counts`).

### Proposed roadmap change

Step 3's status becomes **Fail**, with the re-run blocked on the PI's drift decision rather than on
any further implementation. Step 4's plan should not be started before that decision is taken,
because finding 1 makes it a shared dependency. No change to the step order or to any spec is
proposed here.

## What would change the verdict

Stated so the re-run has a target rather than a hope. The verdict turns on criteria that are
measured, and three of them could move:

- **Point error and A18 are the same failure seen twice**, and both are dominated by the data-rich
  years after 1850 where the floor and the chained methods are strong. If the repaired fit's level
  (F4) is nearer the truth in those years, both move together; if it is not, neither does, and the
  era-resolved claim is the only one the step can make.
- **Coverage cannot be judged at all until the mode is a mode.** Its current near-miss is not
  evidence of near-success.
- **A18b, A21, `NetCal-H` and the structural ensemble are runs, not research**, and all four should
  be in the same re-run so the comparison stays on one set of fits. **Two are now done**: A18b
  (2026-12-02) and `NetCal-H` (2026-12-04), the latter on its own co-fitted pair rather than in the
  re-run, because the released cells it would otherwise be compared against are stale and CPU-fitted.

## Approval

<!-- PI writes: reviewed / disputed, with date. -->
