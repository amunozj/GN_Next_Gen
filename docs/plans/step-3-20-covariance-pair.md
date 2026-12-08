# Step 3 — out-of-band plan: the covariance-drift contrast, both arms in one job

- Raised: 2026-12-07, out of band against `step-3-period-card`
- Approved: PI, 2026-12-07 ("let's just go straight with B")
- Branch: `step-3-covariance-pair`
- Outcome: report 20, and a correction banner on [01 §4](../results/step-3-01-results.md)

## The defect

[01 §4](../results/step-3-01-results.md) attributes a coverage and width change to one flag:

> re-fitted 2026-12-02/03 with `--covariance-drift` and nothing else changed — same seeds, same
> sealed truth, same draw count, **same code otherwise**.

That is not what happened. The *after* column is a GPU refit of 2026-12-02; the *before* column is
the released cells of 2026-11-25, fitted on CPU, before commit `aa83c6b` removed three likelihood
ridges. Two things moved besides the flag.

**The flag cannot move a point estimate.** `covariance_drift` is read only inside
`calibrate_network`'s `if correct:` block, after `theta` is final, and `combine_series` builds `gn`
from `theta` alone — draws feed `gn_sd_factor` and nothing else. Yet the point estimate moves on
**51 of 51** worlds: median |Δ cRMSE| 0.026, max 1.22; median |Δ bias| 0.043, max 0.62. Pooled over
S2–S4 the arm moves 0.500 → 0.479.

This is the defect the audit caught as A1 — arms fitted either side of `aa83c6b` — in a table the
audit did not reach. `run_netcal_h.py` names both causes a day later and co-fits for exactly this
reason (ADR-013 rule 3); `run_covdrift_rescore.py` does not.

## What the refit must clear, and what it cannot

**The noise floor is already measured, and it was free.** In the `netcalh` job `NetCal` and
`NetCal-H` are *the same fit* — `ensemble` is read only at `expand_covariance` — fitted in one job,
one code state, one card, 8 cores. Their point estimates differ on **51 of 51** worlds: median
|Δ cRMSE| 0.021 (3.9%), max 0.635. Pooled over S2–S4 they agree to **0.001**.

So: the fit is not reproducible per world, and is reproducible to 0.001 pooled. The contrast being
attributed is +3.5 groups of width and +0.11 of coverage, orders above that floor. **The pooled
reading will resolve; a per-world reading must be paired**, world by world, never two pooled numbers
differenced.

**It does not make coverage quotable.** 41 of 51 released cells carry non-positive curvature and the
standing "do not quote" on f33 holds while the mode is not a mode. This buys a clean *attribution*
of the width and coverage change to the covariance block. Nothing more.

## Decisions taken with the PI (2026-12-07)

1. **Option B of four priced.** The pooled 30 worlds (S2–S4), `NetCal` only, both covariances:
   60 cells, ~1.5 h on three cards. S1 and S5 are 42% of the full grid's cells and feed no number
   in 01 §4's table, which is pooled S2–S4 throughout. `NetCal-M` is out of scope: the same
   argument applies to its two columns and they are reported as unrepaired.
2. **At the live default, μ_σ = −2.5.** 01 §4's table is at −2.0 and stays a reading at that value
   ([ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 5). This is therefore a
   **third reading, not a repair** — so 01 §4 gets its banner whatever this run returns.
3. **A registered arm, not a flag.** `run_baselines.py --covariance-drift` applies to every method
   in the run, so a single job cannot carry one arm with it and one without. `NetCal-D` sets
   `covariance_drift=True` internally, exactly as `NetCal-H` sets `ensemble="naive"`.
4. **`NetCal-D` never joins the card.** Like `NetCal-H` it is fitted under its own tag and is not in
   `headline.csv`; `criteria.SCORED_METHODS` stays at thirteen, with a test that says so.

## The work

| | |
|---|---|
| `baselines/netcal.py` | `calibrate_netcal_drift_cov` → `NetCal-D`, registered in `BASELINES` |
| `scripts/run_cov_pair.py` | `ShardedRefit(tag="covpair", methods=("NetCal","NetCal-D"), scenarios=("S2","S3","S4"))` |
| tests | the new arm's signature and that it sets the flag; `NetCal-D` off the card |
| run | `python scripts/run_cov_pair.py --gpus 1 2 3` — card 0 is another user's |
| score | `scripts/score_benchmark.py --tag covpair --out-dir outputs/step2/scores_covpair` |
| report | `docs/results/step-3-20-the-covariance-pair.md` + one figure, f89 |

## Acceptance

1. **60 cells, 0 failed**, one tag, one code state, one core count per shard.
2. **The paired point estimates are reported, not assumed.** Per world, |Δ cRMSE| between the two
   arms is the fit noise this job carries; its pooled value is quoted beside every attributed
   change. If pooled |Δ cRMSE| exceeds **0.01** — ten times the netcalh floor — the contrast is
   reported as unresolved rather than as a measurement.
3. **The released grid is byte-identical afterwards**: no file under `seed-NNNN/` has a modification
   time inside the run window.
4. 01 §4 carries a dated banner naming what changed, per the folder's standing convention.
