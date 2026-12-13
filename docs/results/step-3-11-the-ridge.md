# The level↔drift ridge: where it runs, and what flattens it

*Renumbered 2026-12-13 — this report was **10**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 11 of 13 in the Step 3 sequence.** [10](step-3-10-where-the-gain-lives.md) had named the
> obstruction — a near-flat ridge in which a level shift and a career-long drift trade off — but not
> located it or priced a repair. This measures the ridge directly, by taking the canonical
> correlations of the whitened curvature over `level ∪ drift` on 30-observer worlds where the fit
> reaches a genuine mode. The ridge is **single-observer level against single-career drift**, not
> the latent-activity channel, and it is extremely concentrated but not a broken observer: 13
> distinct stations hold the top slot across 20 cells. **Re-centring each career's drift on its own
> mean cuts the worst section's condition number 11×** at identical free parameter count and no loss
> of drift recovery, composing with a spectral prior to 36×. **The 11× stands as measured at 30
> observers** and was fitted at benchmark scale the next day by
> [12](step-3-12-the-ridge-at-scale.md), where it **does not transfer**. §8 records that the same
> curvature measurement is not estimable on the benchmark at all. Start from
> [the reading guide](step-3-00-reading-guide.md) or [the surviving claims](step-3-02-results.md);
> this is the detailed record behind the ridge's geometry.

> **Corrected 2026-12-03 — four items, none touching the 11×.** §8 cited the Godambe correction as
> reading "107× on one seed and 278,891× on its twin"; those are the **pre-fix** values from the
> plan, and the published pair is **75× and 201,510×** ([09 §4](step-3-09-drift-recovery.md)). The
> floor sweep's justification is unaffected — both pairs differ by three orders of magnitude between
> twin seeds — and §8 now gives the published pair with the pre-fix one named as such. The short
> version attached one world's 1,146,669-nat gain to "all four benchmark worlds" and repeated 09's
> "neither block gains anything alone", which its source table contradicts on S7/20268123; it now
> gives all four gaps and the defensible form of the decomposition. §4's third criterion pinned its
> bar at 4.94×, the previous report's own point estimate of a quantity re-centring provably shifts
> through `d_eff`; it is **reclassified as a criterion defect** rather than a failure of the arm, and
> is the first lesson behind [ADR-012](../06_decisions/ADR-012-gate-design.md). The walk's condition
> number is 339/31 in §1 (measured) and 338/34 in §3 (priced at `tilt = 0`), now labelled at both
> points of use. See [the audit](step-3-14-logical-audit.md) C1, B1, B2, J1, N5.

**Branch** `step-3-drift-identifiability` · **Plan** [step-3-11-the-ridge.md](../plans/step-3-11-the-ridge.md) ·
2026-11-30 · CPU, `JAX_PLATFORMS=cpu`

## The short version

The 2×2 factorial priced the drift block's over-fit and could not locate it: on all four benchmark
worlds drift alone gains nothing and levels alone gain nothing on three of the four, and on all four
the gain lives overwhelmingly in the interaction — gaps of 1,146,669, 5,136,844, 713,550 and
3,404,241 nats. That is the signature of a **ridge** — a near-flat direction in which a level shift
and a drift trade off — and this measures it.

| | walk | re-centred walk |
|---|---:|---:|
| worst canonical correlation ρ, no-drift worlds | **0.9941** | **0.9387** |
| condition number of that section | **339** | **31** |
| same, drifting worlds | 356 | 27 |
| free drift parameters | 122 / 124 | **122 / 124, identical** |
| converged cells (drift-block gradient ≤ 1, no non-positive directions) | 20/20 | 20/20 |
| recovered drift amplitude on the drifting worlds | 91.7% of truth | 91.8% |

**Re-centring the walk on each career's mean, instead of pinning it at the career's first year, cuts
the worst section's condition number by 11× at identical parameter count, with no loss of drift
recovery.** It is a one-line change to `log_rate_ratio`, and it is the first candidate repair this
project has evidence for rather than an argument for.

Three things qualify that, and all three are in the body. The pre-committed `ramp_fraction` rule
landed in its **middle** band, so this is not the clean "it is all ramps" story. The centred arm
**fails one half of its own success criterion**, consistently, for a reason that is now exactly
identified (§4). And **the same measurement on the benchmark is not estimable** — ρ comes back above
1 on all four cells with ~99% of the curvature discarded (§8) — so everything above is a statement
about 30-observer worlds, and whether it carries to ~355 is open.

## 1. What was measured

Over `level ∪ drift`, partition the whitened curvature of the penalized objective and take the
canonical correlations:

```
W = [[B, X], [Xᵀ, A]]     ρ = singular values of  B^(-1/2) X A^(-1/2)
```

Each ρ ∈ [0,1) when `W ≻ 0`, with no threshold anywhere — the design `prior_whitened_spectrum`
already chose for `d_eff`. The 2×2 section a pair spans has condition number `(1+ρ)/(1−ρ)`. The
singular vectors are the point: they name which levels sit against which drift.

The index set is `network._marginal_drift_block`'s, unchanged, so the matrix measured here is the
same object the drift spectrum is taken over. Whitening is the identity on both blocks.

![Canonical correlation spectra, condition numbers, and the admissibility checks, for the walk and the re-centred walk on 30-observer worlds](figures/step-3/f61_ridge_spectrum_light.png)

**Figure f61** — Left: the walk's leading correlations sit flat against 1 across all twelve
directions measured; re-centring the same walk pulls the spectrum down and gives it a slope. Middle:
each cell's worst section, log scale, with the two medians a factor of ~11 apart; open circles are
cells whose *joint* gradient exceeds 1. **The first two panels are the small worlds only**, and the
third is why: the fraction of each block's curvature the positive-subspace floor had to discard is
**exactly zero** on every small-world cell and **~99%** on every benchmark cell, where the singular
values come back at 3.6–5.3 and are therefore not correlations of anything (§8).

## 2. Where the ridge runs

![Ramp fraction against rho, observer concentration beside the gain decomposition's own, and the effective number of thresholds on the level side](figures/step-3/f62_ridge_content_light.png)

**Figure f62** — Left: the share of each direction's drift trajectory explained by a per-career
straight line, with the pre-committed 0.3 and 0.7 bands drawn. The walk's leading directions cluster
at **0.55–0.61** — between the bands, not above them. Middle: the ridge's drift side puts **98.5%**
of its weight on three of thirty careers, and the benchmark's gain decomposition, a wholly separate
instrument, found **63%** on its top three of ~355. Right: the partner level direction has an
effective width of **1.83 thresholds** under the walk — essentially one observer's level against one
career's drift. Re-centring moves it to **3.2**, the expected signature of having removed the
single-observer part and left a more distributed residue.

Three readings follow, and the third is the one that matters.

**The ridge is not the latent-activity channel.** `log_kappa0` carries **0.0%** of the level side on
every cell, and the effective number of thresholds is under 2. The worry that drift is confounded
with the shared solar activity — which no reparameterization of the drift block could reach — is not
what these worlds show. It is one observer's level against that observer's drift.

**It is extremely concentrated — and it is not a broken observer.** The leading direction puts
**97–99% of its weight on a single career**, and 98.5% on three. But *which* career differs by seed:
**13 distinct stations hold the top slot across 20 cells**, with fresh observers drawn each time. So
the ridge is not a pathological record that could be found and excluded; it is a property of the
parameterization meeting an ordinary observing geometry, and in every world some observer has it.
That is what makes it a target for a change of coordinates rather than a data-quality cut, and it
agrees in kind with the gain decomposition's 50% on 1–3 of ~355 observers, measured a different way
on a fixed observer set where the "which" is stable.

**It is only half ramp.** `ramp_fraction` = 0.607 on the walk's no-drift worlds, which lands in the
decision rule's **middle band** (0.3–0.7). The pre-committed reading there is "report; the centred
arm runs regardless, since it is already built" — which is what happened, and the centred arm then
settled it empirically.

## 3. What flattens it

![Spectral prior priced across tilts, and the measured condition numbers of the walk and re-centred arms](figures/step-3/f63_ridge_pricing_light.png)

**Figure f63** — Left: a spectral prior tightening on low-frequency innovations, priced analytically
from the same matrix, normalized to hold the prior's geometric mean at one within each career so only
its *distribution* across frequencies moves. **`tilt = 0` is the control and reproduces the measured
value to 2.2e-15.** Right: re-centring, measured rather than priced. The two compose: the walk's 338
falls to 87 under the strongest tilt alone, to 34 under re-centring alone, and to **9.5** under both.

Priced from one matrix, so the rows are comparable to each other; `tilt = 0` is the control, which
is why the walk reads 338 here against §1's directly measured 339, and re-centring 34 against 31.

| repair | condition number, no-drift worlds | reduction |
|---|---:|---:|
| none (the walk) | 338 | — |
| spectral prior, tilt 4 | 87 | 3.9× |
| re-centring | 34 | 10× |
| both | 9.5 | **36×** |

Re-centring is the larger lever and the spectral prior adds on top of it.

## 4. The centred arm against its own criterion

The plan pre-committed three conditions. Taking them in order:

**1. "Predicted and measured ρ_max agree within 0.05" — superseded, see §6.** Route 1 is measured,
not priced, because no map on the drift block alone can represent it.

**2. "ρ_max falls materially below the walk arm's" — passes.** 0.9941 → 0.9387, which is 339 → 31 in
the units that matter — an **11×** reduction. (§3's table reads 338 → 34, a 10×, because it prices
every repair from one matrix with `tilt = 0` as the control; §1's pair is measured directly. The two
differ by rounding in the control, not in substance, and the 11× quoted elsewhere is §1's measured
one.)

**3. "Recovers ≥ 0.8× the true drift amplitude, and the no-drift ratio stays at or below 4.94×" —
the first half passes; the second half was unmeetable as written.** Recovery is **91.8%** against the
walk's 91.7%, so the arm has emphatically *not* bought its flatness by switching the drift block off
— which is the trap `drift_excess_fit`'s docstring names and the reason this criterion exists. The
ratio is **5.14×**, higher than 4.94× on **10 of 10 seeds** (+0.16 to +0.34), so the shift is
systematic and not noise.

**But 4.94× was the wrong bar to have pre-committed, and the arm should not be booked as failing
it.** 4.94× is the *measured point estimate* of this same statistic from
[10](step-3-10-where-the-gain-lives.md), carried over with no tolerance attached — for a quantity
this very intervention was known in advance to move, because `d_eff` is not invariant under
re-centring. The diagnosis below says exactly that: Δ moved +0.06% and `d_eff` −4.30%, so the ratio
moved +4.2% through its denominator alone. A criterion set at a prior point estimate of a quantity
the change provably shifts cannot be met except by luck, and the seed ranges overlap almost entirely
(3.45–6.17 against 3.65–6.43). It is recorded here as a **criterion defect**, not as evidence against
the centred arm — and as the first of the two rule-design lessons behind
[ADR-012](../06_decisions/ADR-012-gate-design.md).

The cause is identified exactly, and it is the non-invariance the plan predicted in advance:

| | walk | centred | change |
|---|---:|---:|---:|
| Δ (likelihood gain over the pinned null) | 240.75 | 240.89 | **+0.06%** |
| `d_eff` | 97.84 | 93.63 | **−4.30%** |
| ratio Δ/(d_eff/2) | 4.94 | 5.14 | +4.2% |

**The gain is unchanged; the whole shift is the denominator.** That is exactly what the plan said to
expect — *"the prior rides on the coordinates, so `d_eff` is not invariant under it and neither is the
gate's `Z`"* — and it is why re-centring is a different model rather than a different coordinate
system. The centred drift block absorbs about four fewer effective parameters out of ~122, so the
same gain is divided by a smaller expectation. Both values sit far below the 10× optimizer ceiling
and their seed ranges overlap almost entirely (3.45–6.17 against 3.65–6.43).

I am reporting this as a failure of the criterion as written, because it is one. It is not a reason
to prefer the walk.

## 5. Two honesty notes on the measurement

**ρ ≥ 1 on 2 of 40 cells.** `canonical_correlations` reports ρ unclipped by design, and a value at or
above 1 means the joint curvature was not positive definite on the kept subspaces — a fact about the
point, not something to round away. Both cells have a **joint** gradient of 3.5 and 5.3, the two
largest in the set. They are excluded from condition-number statistics (a negative condition number
is not a number to take a median of) and reported here.

**27 of 40 cells have a joint gradient above 1, while all 40 pass the drift-block gate at ≤ 0.54.**
The residual gradient is in the *level* block, which the pre-committed drift gate never looked at.
The conclusion survives either way: splitting on that gate gives walk 492 against centred 29 for the
converged cells, and walk 331 against centred 28 for the rest — an order of magnitude whichever
half is read.

## 6. Deviations

### D1 — route 1 could not be priced, and the verification caught it before any compute

The plan's Part C priced re-centring as a map `T` on the drift block, with
`trajectory_centred(ζ) == trajectory_walk(Tζ)` as verification item 4. **No such `T` exists.** The
walk pins every trajectory to zero at its career start and the centred walk does not, so the two
differ by a per-career constant — and a per-career constant *is* that observer's `log_threshold`.
Re-centring is therefore a **joint unit-triangular shear of the level block by the drift block**, not
a reparameterization of the drift block at all.

The identity that does hold is stronger than the one that was planned, and is now pinned by
`test_the_centred_walk_is_the_walk_sheared_into_the_levels`: the two models' **likelihood difference
is exactly 0.0**, and only the prior differs. Since `drift_model="centred"` is implemented, its
curvature is measured directly and nothing rests on the algebra. Route 2's pricing is untouched by
this — it only changes the drift block's prior, where `B_data = B − I` is exact — and keeps its
`tilt = 0` control.

### D2 — `centred` needed less of the model than the plan allocated

The plan listed branches in `log_rate_ratio`, `log_prior`, `drift_block_indices`,
`initial_parameters` and `parameter_bounds`. Only the first was needed. Both centrings annihilate
each career's first innovation — adding δ to it adds δ to every cumulative value in that career,
which `− cumsum[run_start]` and `− career_mean` both remove — so the prior, the block indices, the
bounds and the starting vector are all already correct. The identical free parameter counts in §1 are
that fact measured rather than asserted.

### D3 — `drift_model` had no validation, and the spelling is a trap

Every branch reading the field is `if drift_model == "<name>" ... else <the walk>`, so `"centered"`
would have fitted the walk, converged, and been reported under the centred arm's name with nothing
able to catch it. `ParameterLayout.__post_init__` now rejects anything outside
`DRIFT_MODELS = ("walk", "centred", "linear")`.

### D4 — two concurrency bugs in the measurement harness, both caught before they corrupted anything

The directions and pricing tables were written to fixed module paths, which is safe serially and a
silent race the moment the grid runs one cell per process. And `--seeds` was read only on the small
bed, so `--scenario S7 --seeds 20268122` ran *every* seed of S7 — which, launched one cell per
process, put two writers on one `hessian.dat` checkpoint. Both are fixed; all output paths now derive
from `--out`, and the affected checkpoints were deleted and recomputed rather than trusted.

## 7. What this does and does not license

**It does not license shipping `drift_model="centred"`.** That was out of scope and stays out. The
measurement is on 30-observer worlds; the benchmark reading is in §8 and is descriptive.

**It does name the next plan's target, with evidence.** The ridge is single-observer level against
single-career drift, not the latent-activity channel; it is reachable by a change of coordinates; and
the cheapest such change buys 11× at no cost in recovery, composing with a spectral prior to 36×.

**What it leaves open** is whether 11× at 30 observers is 11× at ~355, where the ridge is longer and
the overlap graph sparser. §8 tried to answer that by measuring the benchmark's geometry directly and
**could not** — so the only remaining route is to *fit* the centred arm on a benchmark world and see
whether `grad_max` moves off its 22,242–39,749 plateau. That is a fit, not a curvature measurement,
and it does not depend on any precondition the benchmark fails.

## 8. The benchmark: not estimable, and every check says so

Four joint Hessians were built over the full `drift ∪ level` block — 4,511 to 4,525 parameters, about
50 minutes each — at the saved benchmark fits. The measurement does not survive contact with those
points, and it fails every precondition it was given rather than drifting quietly.

| world | seed | drift / level | ρ_max | curvature excluded (drift / level) | ρ_max spread over floors | joint gradient |
|---|---|---:|---:|---:|---:|---:|
| S7 | 20268122 | 4170 / 355 | **3.60** | 0.063 / 0.032 | 2.08 | 21,027 |
| S7 | 20268123 | 4159 / 352 | **5.28** | 0.998 / 0.997 | 0.38 | 749,736 |
| S9 | 20268122 | 4169 / 354 | **3.96** | 0.981 / 0.985 | 3.67 | 301,854 |
| S9 | 20268123 | 4159 / 353 | **4.66** | 0.997 / 0.996 | 0.35 | 647,797 |
| *small worlds, for comparison* | | 122 / 31 | *0.93–0.99* | **0.000 / 0.000** | **0.000** | *0.2–5.3* |

**ρ above 1 is not a canonical correlation.** It is the arithmetic reporting that the joint curvature
was not positive definite on the subspaces that survived the floor. The module returns it unclipped
precisely so this cannot be mistaken for a strong result.

**On three of four cells about 99% of each block's curvature mass is non-positive.** The floor is
then not trimming a few bad directions; it is discarding the matrix.

**The floor sweep fires.** ρ_max moves by up to 3.67 across three decades of floor, where on the
small worlds it moved by exactly zero. That sweep exists because this project has been burned by a
near-null denominator before — the Godambe correction read **75×** on one seed and **201,510×** on
its twin — and here it earns its place by catching the same failure in advance rather than after.
(Those are the values after the support fix, from [09](step-3-09-drift-recovery.md) §4; the same two
seeds read 107× and 278,891× before it, which is the pair this sentence used to quote. The point is
the three orders of magnitude between twins, and it holds either way.)

**S7/20268122 is the instructive one.** Only 6.3% and 3.2% of its curvature was excluded, so most of
both blocks is positive — and ρ_max is still 3.60 with a floor spread of 2.08. Positive-definiteness
on most of the matrix is not enough; what is missing is a stationary point, and its joint gradient of
21,027 says so.

**This is the same obstruction, measured a third time.** The Godambe expectation could not be priced
at a non-stationary point; the 2×2 factorial's identity `I = −γ a* b*` could not be inverted into
curvatures for want of one; and now the canonical correlations cannot be taken for want of the same
thing. Three different instruments, one missing precondition.

So the benchmark reading is **withheld, not qualified**. f62 and f63 are the small worlds only, and
that is a decision rather than an omission: the benchmark's singular vectors would have yielded a
`ramp_fraction` of 0.38–0.65 and observer shares of 0.53–0.91 that plot perfectly happily and mean
nothing. The pre-committed rule was to be read on the small worlds, and it was.
