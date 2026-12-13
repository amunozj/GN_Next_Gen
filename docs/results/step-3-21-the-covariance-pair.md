# Step 3 — The covariance pair: the same contrast, both arms in one job

*Renumbered 2026-12-13 — this report was **20**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 21 of 21 in the Step 3 sequence.** [02 §4](step-3-02-results.md) attributes a coverage
> and width change to one flag and says "same code otherwise". Its two columns were fitted three
> weeks and one ridge removal apart, on different devices. This refits both arms together and reads
> the contrast off one job. Start from [the reading guide](step-3-00-reading-guide.md).

**Verdict: the published reading survives its own repair. With both arms fitted in one job at the
live drift scale, adding the drift block to the sandwich moves 90% coverage 0.792 → 0.910 and the
90% interval 5.05 → 8.34 groups — paired across 30 worlds at t = 6.7 and 5.5, against 02 §4's
0.801 → 0.909 and 4.20 → 7.70. The defect was real and the conclusion it carried was not wrong.**

**What does change is what the point estimate can be asked.** No covariance block can move a mode,
and across the same 30 paired worlds the two arms' point error differs by **t = −1.16** — noise, not
a shift. The same test on 02 §4's cross-job columns reads **t = −0.47**. The gap I set out to
measure is smaller than the fit's own run-to-run spread, and that spread is the finding: at
`μ_σ = −2.5` two identical fits land a per-world **0.247** apart in cRMSE, **4.6×** the spread of
the same comparison at −3.4 (F = 20.9 on 29, 29 df).

| | |
|---|---|
| arms | `NetCal` (level block) and `NetCal-D` (level + drift block), one registered name each |
| worlds | the standing pool: S2–S4, **30 worlds**. 02 §4's table is pooled S2–S4 throughout |
| scale | **`μ_σ = −2.5`**, the live default — 02 §4 was fitted at −2.0, and stays a reading there |
| compute | **60 cells, 0 failed, 82.2 min** on three cards, 8 cores a shard, one code state |
| released grid | untouched: **0** files under `seed-NNNN/` modified inside the run window |
| numbers | every cell is a row of [`step3_covpair_paired.csv`](data/step3_covpair_paired.csv) and its three companions |

---

## 1. The contrast, and what 30 worlds can resolve

![Three panels. Left: empirical against nominal coverage pooled over S2-S4, the level-block arm
dashed and below the diagonal at 90 and 95 percent, the drift-block arm solid and above it at every
level. Middle: three arrows showing 90 percent width going 5.05 to 8.34, CRPS 0.51 to 0.67 and PIT
KS 0.34 to 0.35, all in units of CEA17's own values, with the prior-only null marked in amber.
Right: eight metrics on an axis of paired difference divided by its standard error, with an amber
band between minus two and two; the two point-estimate rows sit inside the band for both contrasts
and the six interval rows sit far outside it.](figures/step-3/f89_covariance_pair_light.png)

**Figure f89** — the omitted drift block, priced on a contrast that holds everything else fixed.
**Read the right panel first.** It puts every quantity on the scale of its own standard error across
the 30 paired worlds, so "this did not move" and "this moved by 3.3 groups" are read the same way.
The two control rows — point error and bias, which no covariance block can touch — sit inside the
band. Every interval row sits far outside it, and the clean contrast (circles) and the published
cross-job one (diamonds) agree on all six.

## 2. The block does what 02 §4 said it does

| pooled S2–S4 | level block | drift block | 02 §4, cross-job |
|---|---:|---:|---:|
| coverage at 50% | 0.634 (+0.134) | **0.814 (+0.314)** | 0.610 → 0.808 |
| coverage at 68% | 0.705 (+0.025) | **0.860 (+0.180)** | 0.698 → 0.855 |
| coverage at 90% | 0.792 (−0.108) | **0.910 (+0.010)** | 0.801 → 0.909 |
| coverage at 95% | 0.817 (−0.133) | **0.925 (−0.025)** | 0.831 → 0.926 |
| **levels inside ±0.10** | **1 of 4** | **2 of 4** | 2 of 4 → 2 of 4 |
| 90% interval width | 5.048 | **8.342** (1.65×) | 4.203 → 7.697 (1.83×) |
| CRPS, yearly | 0.514 | **0.675** (1.31×) | 0.436 → 0.633 (1.45×) |
| PIT KS | 0.337 | **0.347** (1.03×) | 0.324 → 0.345 (1.06×) |

*(Deviations in parentheses against a ±0.10 bar. `CEA17`, unchanged: width 2.486, CRPS 0.434,
PIT KS 0.136. [`step3_covpair_coverage.csv`](data/step3_covpair_coverage.csv) and
[`step3_covpair_cost.csv`](data/step3_covpair_cost.csv), from all 60 cells; 0 failed to score.)*

**Every one of those six changes is resolved by the 30 worlds**: paired t of 7.45, 7.64, 6.72 and
6.88 on the four coverage levels, 5.46 on width and 3.60 on CRPS, positive in 25 to 27 worlds of 30.

**And the result is still not "coverage fixed".** The level arm passes **one** of four levels here
and the drift arm two, in the other direction: the tails are repaired and the centre now over-covers
by +0.31. The price is a 90% interval of **8.34 groups**, which is 3.4× `CEA17`'s and **84%** of the
width of the prior-only null — the arm that covers by saying nothing. PIT KS does not move, because
the defect underneath is predictive *shape* and no choice of covariance block bends a Gaussian draw
onto the diagonal.

## 3. The control, and the gate that could not have worked

`covariance_drift` is read only inside `calibrate_network`'s `if correct:` block, after `theta` is
final, and `combine_series` builds `gn` from `theta` alone. The two arms' point estimates are
therefore identical in exact arithmetic. They differ on **30 of 30** worlds: median |Δ cRMSE|
**0.0151**, max **1.1183**.

**That is this job's own fit noise, and it is why 02 §4's defect is real but unmeasurable.**

| contrast | Δ point error, pooled | s.e. | t | resolves |
|---|---:|---:|---:|---|
| drift block vs level block, one job | −0.0522 | 0.0452 | **−1.16** | no |
| same arm, released vs covdrift job | −0.0207 | 0.0440 | **−0.47** | no |

**The plan's acceptance bar fired, and the bar was the thing that was wrong.** It read: *if pooled
|Δ cRMSE| exceeds 0.01 — ten times the netcalh floor — the contrast is reported as unresolved*.
Pooled |Δ cRMSE| is 0.0522, so it fired. But 0.01 came from one number: the `netcalh` job's two arms
agreed to 0.001 pooled. That agreement was **30 per-world differences of median 0.021 cancelling**,
not a floor — a coincidence quoted as an instrument. A pooled difference has a standard error, and
once it is written down the same data say the contrast's controls are clean. Recorded as a criterion
defect under [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 1, in the same
place report 17 recorded its own: the failure is in the plan, not in the result.

**The spread itself is a Step 4 finding.** The per-world sd of a difference that must be zero is
**0.2474** here at `μ_σ = −2.5` and **0.0542** in the `netcalh` job at −3.4 — a variance ratio of
**20.9** on 29 and 29 degrees of freedom (p = 1.7 × 10⁻¹²). More drift freedom, flatter likelihood,
further apart two runs of the same fit land. A mode that is not a mode is not reproducible either,
and the released configuration now sits at the looser of those two scales.

## 4. What this says about the published table

**02 §4's numbers stand and its control does not.** Its two columns do straddle commit `aa83c6b`
and a CPU-to-GPU move, and its "same code otherwise" is wrong. But the quantity it attributed to the
flag is attributable to the flag: on a contrast that holds code, device and core count fixed, the
same six changes appear, in the same direction, at the same size. Scored as a paired test its own
columns read t = 4.77 on 90% coverage and 10.93 on width — it was reading a real effect through a
dirty window.

**The one claim its columns cannot support is the one nobody made.** Nothing in 02 §4 turns on the
point estimate; the report's reading is about intervals throughout. Had it compared point error
across those columns, it would have been comparing fit noise.

## 5. What this cannot say

- **Not a coverage level.** 41 of 51 released cells carry non-positive curvature and no fit at
  benchmark scale reaches a mode. f89's left panel is a *change*. The standing "do not quote" on
  f33 does not lift.
- **Not `NetCal-M`.** The same argument applies to 02 §4's other two columns and they are
  **unrepaired**; this job fitted the headline arm only, which is what option B bought.
- **Not a repair of 02 §4's digits.** This is fitted at `μ_σ = −2.5` and that table at −2.0. Both
  stand as readings at their own value (ADR-013 rule 5); the newer governs the released
  configuration.
- **Absolute levels still move between jobs.** The level-block arm reads 5.05 groups of width here
  against the released cells' 4.20, in nominally the same configuration. The contrast is controlled;
  a level quoted across jobs is not.

## 6. What changes

1. **02 §4 keeps its conclusion and loses its control sentence.** It carries a banner naming what
   was wrong and pointing here.
2. **A paired difference needs a standard error, not a threshold.** This is the fourth Step 3 gate
   recorded as a defect for naming a bar its instrument cannot read — after J1, K1 and the
   `netcalh` spread. Step 4's criteria should state the test, not the number.
3. **Reproducibility is a Step 4 input.** At the live drift scale two runs of one fit differ by
   0.25 groups of cRMSE on a world. Any Step 4 criterion read on a single fit inherits that, and any
   released ensemble should record which run it came from.

## Reproducing this

```bash
conda activate gn-next-gen
python scripts/run_cov_pair.py --gpus 1 2 3                     # 60 cells, ~82 min
python scripts/score_benchmark.py --tag covpair --out-dir outputs/step2/scores_covpair
python scripts/make_covpair_table.py                            # the four CSVs
python scripts/make_step3_results_figures.py --only f89
python scripts/check_step3_claims.py                            # re-derives every number above
pytest tests/test_baselines.py tests/test_sharded_refit.py tests/test_network_model.py
```

`tests/test_network_model.py::test_the_point_series_does_not_depend_on_the_covariance_or_the_draws`
pins the premise of §3: `gn` is a function of `theta`, and the draws reach `gn_sd_factor` only.

## Figures

- **f89** (`f89_covariance_pair_{light,dark}.png`, 131 / 127 kB) — the contrast, its price, and what
  30 worlds resolve.
