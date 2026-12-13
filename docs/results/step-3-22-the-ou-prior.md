# Step 3.22 — An Ornstein–Uhlenbeck drift prior: measured, gated, and not adopted

*Renumbered 2026-12-13 — this report was **21**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

- Run: 2026-12-08, ten arms in one batch, commit `836033a`, one `source_sha256`, two cards, 12 cores per shard
- Plan: [`docs/plans/step-3-22-ou-drift-prior.md`](../plans/step-3-22-ou-drift-prior.md) — **Approved, PI, 2026-12-08**
- Decisions: [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) (gates), [ADR-014](../06_decisions/ADR-014-measurements-carry-their-space.md), [ADR-015](../06_decisions/ADR-015-per-observer-drift-scale.md), [ADR-007](../06_decisions/ADR-007-benchmark-first-limiting-cases.md)
- Data: `step3_ou_prior_arms.csv`, `step3_drift_correlation_length.csv`, `step3_drift_correlation_length_profile.csv`

---

## Verdict

**The OU prior does not fix Step 3's conditioning, and it is not adopted.** Every OU arm fails gate
G-OU-1: the candidate centre ℓ = 20 yr reaches `mode_grad_max` 190,305 against a bar of 19,853 —
**9.6× the bar** — and the single best arm, ℓ = 40 yr at 19,857, misses by 0.02%, a margin two orders
of magnitude inside this batch's own 2.700× refit spread.

The adoption pre-commitment in the plan was conditional on G-OU-1 passing. It did not, so **nothing
is superseded**: reports 02, 06, 07, 09, 11–13, 15, 16, 18–21, the reading guide and the roadmap
stand exactly as they are, and the released model remains the random walk.

Three results survive the failure and are worth keeping. The record does carry a finite drift
correlation length (G-OU-4 passes under both activity controls). That length is consequential — it
moves the series mean 44.92% — and the movement is *shape*, not amount. And the walk nests inside OU
at benchmark scale to 0.773%, which is a correctness result the next parameterization can reuse.

---

## 1. The gates, as pre-committed

| gate | instrument | bar, fixed before the run | reading | verdict |
|---|---|---|---:|---|
| **G-OU-0** | nesting, unit test + at scale | < 1e-9 (unit); refit floor (at scale) | 11 tests pass; 0.773% at scale vs 2.35% floor | **pass** |
| **G-OU-1** | `mode_grad_max` at `d_eff` ≥ 2,700 | ≤ 19,853 | best OU 19,857; candidate 190,305 | **fail** |
| **G-OU-2** | ladder null + separation | 3.24% / `attenuation` ≥ 0.40 | not run | **blocked** |
| **G-OU-3** | series-mean spread over ℓ | vs 59.90% / 9.28% | 44.92% | **bound** |
| **G-OU-4** | variogram ℓ̂, 95% bootstrap CI | must exclude ℓ ≤ 10 yr | areas [19.9, 40]; network [15, 30] | **pass** |

G-OU-2 is blocked, not failed. `scripts/run_benchmark_truth.py` is specific to the `centred` arm
throughout — `run_world_centred`, `CENTRED_SUMMARY`, `comparison_centred.json`, and pre-committed
rules at lines 86–99. Adding `"ou"` to its `choices` tuple would have produced a half-wired arm that
ran and reported nothing trustworthy, so it was deliberately not added. Generalizing it is its own
plan.

---

## 2. G-OU-1: OU did not buy conditioning, and not because it bought less flexibility

![Left: mode_grad_max against spectrum d_eff for all ten co-fitted arms on a log y-axis, with the G-OU-1 pass band shaded along the bottom and empty; the two walk arms sit at about 3.8–4.1e4 and every OU arm sits at or above the bar, most of them far above. Right: series mean group count against declared correlation length, showing a deep dip at 15 years and a plateau near 7.3–7.6 from 20 to 40 years, with the walk refit pair drawn as a band near 8.0.](figures/step-3/f100_ou_conditioning_light.png)

**Figure f100** — Left: the pass band is the shaded strip and no arm is in it; the best OU arm sits
*on* the bar, not under it. Right: the ℓ sweep moves the series far outside the walk's refit band,
and the amplitude-matched arm (open diamond) lands on top of its unmatched twin. Together: OU changes
the series a great deal and the conditioning not at all.

The reference is the better of the two co-fitted walk arms, 38,197, divided by 1.924 — the measured
spread of `mode_grad_max` across a non-drift axis (the `w-*` family). Against that bar:

| arm | ℓ (yr) | `mode_grad_max` | × bar | `d_eff` |
|---|---:|---:|---:|---:|
| `ou-walk-control` | — | 38,197 | — | 3,897 |
| `ou-walk-refit` | — | 40,806 | — | 3,903 |
| `ou-40` | 40 | 19,857 | **1.000** | 3,917 |
| `ou-20-refit` | 20 | 70,493 | 3.55 | 3,916 |
| `ou-20-matched` | 20 | 80,665 | 4.06 | 4,367 |
| `ou-inf` | 1e12 | 94,282 | 4.75 | 3,958 |
| `ou-25` | 25 | 125,440 | 6.32 | 3,923 |
| `ou-15` | 15 | 145,038 | 7.31 | 3,765 |
| `ou-10` | 10 | 167,832 | 8.45 | 3,915 |
| `ou-20` | 20 | 190,305 | 9.59 | 3,929 |

`ou-40` at 1.000× the bar is a tie, and the refit pair settles how to read a tie. `ou-20` against
`ou-20-refit` — same flags, same seed, same code, same config — is 190,305 against 70,493, a
**2.700× spread**. That is larger than the 1.924× tolerance the bar was built from, so a 0.02%
margin carries no information. `ou-40` is recorded as a fail.

**The invariance clause held, which is what makes this a clean negative.** The gate was to be read
only at `d_eff` ≥ 2,700, so that OU could not pass by allowing less drift. Every arm cleared it, and
`d_eff` is nearly flat across the sweep: 4.34% from ℓ = 10 to 40 against a 0.33% refit floor. OU did
not reduce the drift flexibility the data constrains. It simply did not improve the gradient.

---

## 3. What survives: ℓ is consequential, and it is shape

The ℓ sweep moves the series mean **44.92%** — twenty times this batch's own 2.20% series refit
floor, and below the σ sweep's 59.90%. By the plan's three pre-committed readings that is the middle
case, so it is recorded as a **bound** under ADR-013 rule 4, not a measurement.

The amplitude control is what makes the number mean something. At ℓ = 20 the OU process carries
0.562× the walk's slot-weighted career-end drift, so `ou-20-matched` raises σ by 1.779× to match it.
It lands 0.56% from `ou-20`. The 44.92% is therefore drift *shape*, not drift *amount* — the
confound that made report 16's `linear` arm unreadable does not bite here.

One caveat the figure shows and the number hides: the sweep is **not monotonic**. `ou-15` sits at
5.24 against 6.73 at ℓ = 10 and 7.29 at ℓ = 20. No arm in this batch reaches a mode, so part of that
44.92% is optimizer endpoint rather than posterior. The spread clears the refit floor by 20×, so the
sensitivity is real; its *shape* in ℓ is not yet readable.

---

## 4. G-OU-4: the record's own correlation length, with no model in it

![Left: the overlap variogram of the log count ratio against lag out to 30 years, under three activity controls, with saturating fits drawn over the fitted range to 15 years; all three curves bend over rather than running straight. Right: the weighted residual sum of squares profile against correlation length on a log axis, normalised to its minimum, falling steeply from 20 at ell=2 to 1.0 near ell=20-25 and then staying nearly flat out to 200 years for both controlled covariates, with the pre-committed 10-year floor marked in red and the bootstrap intervals shaded.](figures/step-3/f99_drift_correlation_length_light.png)

**Figure f99** — Left: the pair curve saturates; a random walk's variogram is a straight line
forever. Right: the profile is steep to the left of 20 years and nearly flat to the right of it.
That asymmetry *is* the result — the record places a floor under ℓ and no ceiling on it.

| covariate | ℓ̂ (yr) | 95% CI | excludes ℓ ≤ 10 | walk RSS | trend RSS |
|---|---:|---|---|---:|---:|
| reference-survey areas | 25 | [19.9, 40] | **yes** | 1.461× | 1.016× |
| network median count | 20 | [15, 30] | **yes** | 1.500× | 1.016× |
| no control | 8 | [5, 8] | no | 6.194× | 1.655× |

Both controlled covariates pass. The uncontrolled one does not, and reads a much shorter length —
which is the expected direction: without an activity control the shared solar-cycle signal adds
correlation at short lag. Report 16 already establishes that `none` is contaminated; it is shown
because dropping the arm that disagrees would be the wrong kind of tidy.

**Two limits, stated here so they cannot be read away later.** First, this bounds ℓ from below and
not from above: ℓ = 100 is only about 1.3× worse than the minimum. ℓ is a *declared* constant with a
measured floor, never a measured value. Reading it the other way is precisely how the −3.4
drift-scale declaration went wrong (report 18, ADR-014). Second, the saturating and the quadratic
shapes are **tied** at 1.016× under both controls, so this curve does not discriminate OU from a
downward parabola. The reason to prefer OU is physical, not statistical: a downward parabola turns
over and goes negative at long lag, which no variogram does.

ℓ is the one drift quantity that survives the count↔threshold conversion unchanged — that elasticity
rescales the variogram's amplitude, not its lag axis — so the ADR-014 error cannot recur in this
number.

---

## 5. G-OU-0: the walk nests, at scale as well as in the unit tests

Eleven unit tests pass, including the closed form against a sequential AR(1) scan (< 1e-12 at
ℓ ∈ {5, 20, 60}) and nesting at ℓ = 1e12 (< 1e-9).

At benchmark scale, `ou-inf` reproduces `ou-walk-control` to **0.773%** on the series mean, inside
the walk pair's own 2.35% refit floor. On `mode_grad_max` the two differ by 2.468×, which is inside
the 2.700× OU refit spread — so that gap is this instrument's noise, not a nesting defect.

This is reusable. The OU branch keeps `ζ ~ N(0, I)` exactly, so `log_prior` and
`drift_block_indices` are untouched and the prior stays exactly unit-diagonal — the assumption that
`prior_whitened_spectrum`, `_marginal_drift_block`, `confounding.py` and the hard guard at
`godambe_drift.py:293-300` all depend on. Any future shape change that accumulates differently but
leaves `ζ` standard inherits the same clean nesting test.

---

## 6. What this closes, and what it leaves open

This is the sixth route to a converged fit at benchmark scale to close, and it closes cleanly: the
negative is measured against a bar fixed before the run, at matched flexibility, with a refit floor
to price it against.

Per the plan's pre-committed fallback, the recommendation reverts to the **KL/DCT rank-truncation**
route — 3–4 modes capture 93–95% of the walk's variance at 22–27% of the parameters. That route was
deliberately deferred because it breaks the unit-diagonal prior in roughly ten places; this result
is what makes paying that cost the next thing to do. It needs its own plan.

Two smaller items remain open. G-OU-2 needs `run_benchmark_truth.py` generalized beyond the
`centred` arm. And every benchmark world still plants a walk, so OU has only ever been tested
against a walk truth — the failure mode `docs/02_research/notes/intercalibration_homogenization.md:325`
names. Generation is cheap (~1 s per 1874–2026 realization) and strictly additive, with no
`GENERATOR_VERSION` bump, but it is a separate change.

**No claim of better or worse is made here** (ADR-007). No benchmark scores were run. This is one
conditioning gate, one sensitivity, and one model-free measurement.
