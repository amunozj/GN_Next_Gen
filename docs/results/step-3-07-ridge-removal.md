# Step 3, out-of-band: removing the likelihood ridges

*Renumbered 2026-12-13 — this report was **06**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 07 of 13 in the Step 3 sequence.** The drift-spectrum measurement
> ([06](step-3-06-drift-spectrum.md)) had failed its own gate, and the cause was found afterwards:
> the model carried three **likelihood ridges** — parameters no term in the objective could
> separate. This removed them, 1,560 free parameters deleted rather than re-expressed, and
> re-measured. Two real wins: the drift block **started descending**, gaining 49,894 nats where it
> had moved nothing in three iterations before, and the acuity clip stopped saturating. But the
> convergence precondition did not close, so the gate stayed unread at 0 of 4 worlds — and the cause
> of what remains is newly identified and is neither the ridges nor the optimizer alone: **one
> locally non-convex observer-year propagates back through the cumulative drift to every earlier
> year of that career**. **That mechanism stands.** Start from
> [the reading guide](step-3-00-reading-guide.md) or [the surviving claims](step-3-02-results.md);
> this is the detailed record behind the ridge removal.

> **Correction, 2026-12-03 — three bookkeeping items, no conclusion affected.** §2's column headed
> "committed (pre-removal)" mixes two fits: its `mean GN` of 3.818 is the *unrepaired* GPU R1, while
> its curvature numbers are the `repaired` arm, whose mean is 6.888. The ridge removal's own effect
> on the level is therefore **6.888 → 7.920, +15%**, not the "roughly doubled" §2 reports — the
> doubling is the repair, measured in [04](step-3-04-weak-mode-experiment.md). §1's parameter
> arithmetic does not close (1,013 drift-block parameters removed against a block falling by 1,053),
> and "the **free** vector now has 7,510 entries" names the full vector length, pinned entries
> included. See [the audit](step-3-14-logical-audit.md) D1, E1, E2. §2's refusal to say which level
> is closer to the truth is unaffected and is the governing caveat.

**Plan:** [`docs/plans/step-3-07-drift-identifiability-2.md`](../plans/step-3-07-drift-identifiability-2.md)
**Branch:** `step-3-drift-identifiability` · **Date:** 2026-11-28
**Verdict: the plan's own stopping point (verification step 4) fired. The ridges are gone and the
block now descends; the convergence precondition did not close, and the calibration gate is therefore
unread — 0 of 4 worlds readable.**

This records what the ridge removal changed, what it did not, and the cause of what remains, which is
newly identified and is neither the ridges nor the optimizer alone. Nothing here re-releases a series
and nothing unblocks Step 4.

## 1. What was removed

Three ridges, **1,560 free parameters**, deleted rather than re-expressed (plan §"The fix"):

| ridge | what the likelihood could not see | removal |
|---|---|---|
| **R-drift** | `innovation = σ_o · ζ_oy`; `(σ, ζ) → (cσ, ζ/c)` is exactly invariant | `σ_o` fixed to a declared `σ*`, gap-scaled by `√g`; **507** parameters (508 stations less the anchor's, pinned at −50 already) |
| **R-split** | `log r = log k(T) + log(1+s)` and the emission library is built with `split_values=[0.0]`, so **no term** in the objective separates `k` from `s` | `log_split` pinned at 0; **507** parameters, from the *level* block |
| **R-start** | each career's first-slot `ζ` **is** that career's own level, exactly collinear with `log_threshold_o` | first slot pinned driftless, and the anchor's slots with it; **546** parameters |

**The arithmetic, stated so it closes.** The two blocks a spectrum is taken over are the only places
these parameters lived, and `drift_block_indices` and `level_block_indices` define them:

| | pre-removal | post-removal | removed |
|---|---:|---:|---:|
| drift block: free `σ_o` | 507 | 0 | **507** (R-drift) |
| drift block: `ζ` | 5,985 | 5,439 | **546** (R-start) |
| **drift block total** | **6,492** | **5,439** | **1,053** |
| level block: `log_threshold` | 507 | 507 | 0 |
| level block: free `log_split` | 507 | 0 | **507** (R-split) |
| level block: `log_kappa0` | 1 | 1 | 0 |
| **level block total** | **1,015** | **508** | **507** |

R-start's 546 is the one that is not a round number, and it is a union rather than a sum: `ζ` entries
at a career's first slot **or** in the anchor's slots, which `drift_block_indices` excludes together
because neither enters the trajectory. There are exactly **508** run starts — one per station,
confirmed by `break_opportunities = 5,477` against `n_slots = 5,985` — and the anchor holds **39**
slots, one of which is its own run start, so the union is 508 + 38 = **546**.

Note what R-split's row does *not* say. After the removal the split rates are in **neither** block:
`level_block_indices` drops them for the same reason it drops the anchor's rows, because an
exactly-null direction inside a covariance block makes every inflation ratio `NaN`.

**So the free parameter count went from 7,507 to 5,947**, which is the two block totals added up
(6,492 + 1,015, then 5,439 + 508) and the 1,560 removed. The *vector* keeps its full width of
**7,510** entries either way — 508 `log_threshold` + 508 `log_split` + 508 `log_drift_sigma` + 1
`log_kappa0` + 5,985 `ζ` — because the pinning is applied inside `_unpack` so that the layout, the
checkpoints and every index set keep their meaning. The three entries by which the width exceeds
even the *pre*-removal free count are the anchor's own `log_threshold`, `log_split` and
`log_drift_sigma`, pinned from the start. Width is not freedom here, and the two numbers have to be
quoted apart: removing 1,560 free parameters cannot raise a free count to 7,510.

The centred reparameterization that this plan first proposed was **rejected on worked analysis** and
is recorded in the plan: the joint MAP sets `σ_o = exp(μ − n_o)`, which collapses whenever the
realized drift amplitude is below `n_o`, so centring would have passed the old null test by switching
the drift block off. `d_eff` is in any case invariant under any reparameterization preserving the
prior, so centring could only have moved the number through non-convergence artifacts.

## 2. What it changed

| | pre-removal (`repaired-settled`) | 600 iters/pass | **4,000 iters/pass** |
|---|---:|---:|---:|
| `n_nonpositive` | 636 | 163 | **143** |
| `mode_grad_max` | 20,039 | 45,490 | 82,105 |
| drift settle exit | `ABNORMAL`, 3 iters | `CONVERGENCE`, 473 | `ABNORMAL`, 1,533 |
| `n_block` | 6,492 | 5,439 | 5,439 |
| `d_eff` | 4,905.2 | — | 4,261.57 |
| `n_clipped_slots` (benchmark worlds) | up to 76% of slots | — | **0.0%** on both null worlds |
| mean GN, 1610–2026 | 6.888 | 8.195 | **7.920** |

**The pre-removal column is one fit throughout**, the drift spectrum's `repaired-settled` arm, and
has to be: it was previously assembled from three. Its `mean GN` was the *unrepaired* GPU R1's
**3.818**, from before the bounds fix; its `d_eff` was **4,920.0**, which is the `mu-5` arm's; and
only `n_nonpositive` and `mode_grad_max` belonged to the repaired fit. Every value above now comes
from the arm named in the heading, and reproduces in
[`data/step3_sensitivity_ordering.csv`](data/step3_sensitivity_ordering.csv) and
[06](step-3-06-drift-spectrum.md) §2.

**So the ridge removal's own effect on the level is 6.888 → 7.920, a rise of 15%** — not the
doubling this section used to report. The doubling is the **repair**, 3.818 → 6.888, measured two
reports earlier in [04](step-3-04-weak-mode-experiment.md) and correctly attributed there.

Two of these are real wins. **The block started descending**: before removal the drift settle quit
after three iterations having moved nothing; it now runs 1,533 iterations and gains 49,894 nats, five
times what the entire level block gains. And the threshold clip, single-sourced so that the detection
grid strictly contains it, no longer saturates — 76% of one benchmark world's slots were pinned on
the clip last round, with identically zero gradient, and the null worlds now clip nothing at all.

**The gradient rising is not a regression**, and reading it as one was an error on first pass. The
per-pass table shows a block-coordinate scheme landing, not stalling:

| pass | start | end | gain | re-map cost | iters | exit |
|---|---:|---:|---:|---:|---:|---|
| 0 | −29,777,116 | −28,161,306 | 1,615,810 | — | 1,167 | CONVERGENCE |
| 1 | −28,758,484 | −28,392,216 | 366,269 | 597,179 | 4,000 | iteration limit |
| 2 | −28,633,586 | −28,548,743 | 84,843 | 241,370 | 3,496 | CONVERGENCE |
| 3 | −28,550,757 | −28,544,305 | 6,452 | 2,014 | 2,262 | CONVERGENCE |
| settle | −28,543,724 | −28,533,726 | 9,998 | −581 | 4,000 | iteration limit |
| **drift_settle** | — | −28,483,832 | **+49,894** | — | 1,533 | **ABNORMAL** |

Per-pass gain falls 1.6M → 366k → 85k → 6.5k nats, and the cost of re-estimating the activity map
between passes falls 597k → 241k → **2.0k**. By pass 3 both are ~10⁻⁴ of the objective. Gradient
magnitude is not monotone along such a trajectory, so comparing `mode_grad_max` between two
non-stationary points says nothing. **The failure is one block**: `drift_settle` dies on `ABNORMAL`,
which is L-BFGS-B's line-search failure, with its gradient still falling (11,398 → 5,696).

**Caveat on the series.** The mean of the recovered series rose **15%, from 6.888 to 7.920** groups
per day over 1610–2026 — and **2.1× from the released 3.818**, of which the repair accounts for
everything up to 6.888 and this removal for the rest. That is plan risk R1 realized, and it is
recorded as a change, not as an error: **this document makes no claim about which value is closer to the truth**, because the real
record has no sealed truth to check either against, and an appeal to what a historical mean "should"
be would be assuming the answer the project exists to measure. The question "does the fit recover a
known level" is answerable, but only on a benchmark world, and §5 is where it goes. **No series is
re-released from this work.**

## 3. Why the precondition did not close

`n_nonpositive = 0` is a proof, not a tolerance: a minimum of the penalized objective cannot carry a
single non-positive direction. Rather than spend another 171-minute refit guessing, the Hessian the
refit checkpointed was read directly (`scripts/extract_drift_curvature.py`; the `d_eff` it recomputes
reproduces `meta.json` to the digit, which is how the sign and whitening convention is checked).

![Left: the 143 non-positive eigenvalues on a log axis of absolute value, one isolated near 2e6 and the rest falling smoothly from about 1e3 to 3e-2, coloured by participation ratio which is mostly below 10. Right: curvature against years since each career began for stations 73 and 412, each flat and strongly negative for its first four years then stepping up, with hollow markers showing that a single year carries the whole negative contribution.](figures/step-3/f53_drift_curvature_light.png)

**Figure f53** — The remaining non-positive curvature is local, and the count overstates it. Left: one
direction holds −1.86×10⁶ against a runner-up of −1,207, three orders of magnitude; the other 142 are
curvatures of order 1–100 inside a block whose largest is 1.2×10⁹, which is numerically flat rather
than wrong. The median participation ratio is 6.2, so these are short runs of consecutive years inside
one career, not a global confounding of drift against level. Right: the mechanism. Because
`drift_t = Σ_{y≤t} σ_y ζ_y`, the curvature obeys `H[y,y'] = C_suffix(max(y,y'))`, so every `ζ` earlier
than a locally non-convex year inherits that year's curvature — flat and negative, then a step
immediately after the offending year. **One bad observer-year becomes four bad directions.**

The cumulative structure was tested directly, not inferred: `max|H[y,y'] − diag[max(y,y')]| / max|H|`
is 1.7×10⁻⁵ for station 73 and 7.6×10⁻³ for station 412. It is not universal — across 301 careers the
median is 9.6×10⁻³ and the maximum 1.70 — but it is dominant in exactly the careers that own the bad
directions.

Concretely, for station 73:

| year | diagonal | the year's own contribution | observing days |
|---:|---:|---:|---:|
| 1683 | −464,068.31 | 0.00 | 165 |
| 1684 | −464,068.31 | 1.32 | 227 |
| 1685 | −464,069.63 | 0.00 | 184 |
| 1686 | −464,069.63 | **−464,092.60** | 200 |
| 1687 | **+22.97** | −1.35 | 201 |

So the picture underneath the 143 is **151 locally non-convex slots across 44 of 440 stations**,
amplified by the cumulative parameterization. Those slots are data-poorer than average (median 135
observing days against 214 overall) but not empty.

One candidate explanation was checked and **refuted**: 143 of the 151 slots belong to observers that
are `reached` and `anchored`. Station 73 — fingerprint-only, no overlap path to the reference — is the
exception, not the pattern, so "unanchored observers have unconstrained drift" does not account for
this.

## 4. The gate, unread

`run_drift_calibration_gate.py` refitted all four S7/S8 worlds at the same 4,000-iteration budget as
the real-record refit, so a gate failure cannot be an artifact of a smaller budget than the thing it
judges. Cached results from before the ridge removal were refused by a key-currency check rather than
reused.

| arm | seed | `n_block` | `d_eff` | share | `Z` | `n_nonpositive` | clipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| bench-zero (no drift) | 20268122 | 4,170 | 2,942 | 71% | 41,465 | 344 | 0.0% |
| bench-zero (no drift) | 20268123 | 4,159 | 2,392 | 58% | 39,100 | 807 | 0.0% |
| bench-large (4× drift) | 20268122 | 4,169 | 2,426 | 58% | 153,623 | 732 | 2.9% |
| bench-large (4× drift) | 20268123 | 4,163 | 1,611 | 39% | 248,339 | 1,172 | 16.9% |

**G2 fails, 0 of 4 readable, so G3, G4 and G5 are not scored.** That is the gate's own rule and it is
honoured here. What the table shows anyway is worth recording.

![Left: four hatched bars of d_eff as a share of its block, the two no-drift worlds at 0.71 and 0.58 and the two 4x-drift worlds at 0.58 and 0.39, each annotated with its clipped share. Right: the same four worlds' Z on a log axis, the no-drift pair near 4e4 and the 4x-drift pair at 1.5e5 and 2.5e5.](figures/step-3/f54_calibration_gate_light.png)

**Figure f54** — Of the gate's two statistics, the likelihood-ratio one discriminates and the dimension
count does not. `d_eff` still reads **backwards**: quadrupling the drift lowers it, and per-observer
attribution remains negatively rank-correlated with the truth's own `drift_sigma` (ρ = −0.105,
−0.100). Clipping prices part of that — a slot pinned on the acuity clip has identically zero gradient,
so saturation removes degrees of freedom exactly where more drift puts them, and one 4× world clips
16.9% of its slots — but not all of it: seed 20268122 clips 2.9%, under the 5% ceiling, and still comes
in below the null. `Z` separates the arms by a factor of 4–6 in the right direction and the two null
worlds agree with each other to within 6%. Every bar is hatched because no world passed the
precondition; this is what the numbers would have said, not a verdict.

**`Z` has a second defect, independent of convergence**, found while reading this output and recorded
so it is not relied on later: [`network.py:1627`](../../src/gn_next_gen/models/network.py#L1627)
computes `logL(0)` by zeroing `ζ` **without re-maximizing any other parameter**, and `ζ` also carries
the documented breaks. So the comparison is an unmaximized Wilks bound against a null that has no
breaks either, which is why it reads 10⁴–10⁵ on worlds where the expectation is order 1. Its
*ordering* survives; its scale does not, and `|Z| ≲ 3` is not a threshold it can currently be held to.

## 5. What this leaves

The plan made verification step 4 a stopping point — "if they do not move, the diagnosis is wrong and
the plan stops there rather than proceeding to a gate it cannot pass." The numbers moved, substantially
and in the predicted direction, but did not close, so the stopping point fires with a refined diagnosis
rather than a refuted one. Two routes follow, and they are **not** started here.

**A. `trust-constr` on the drift block — a decisive experiment, not merely a better optimizer.** A
trust-region method terminates at second-order points: it moves *along* negative-curvature directions
instead of failing its line search on them, which is exactly the `ABNORMAL` exit above. It is the only
scipy method taking both bounds and a Hessian, and the drift block's Hessian is already computed. One
704-second block fit, against another 171-minute refit, and it separates the two possibilities
cleanly:

- converges with `n_nonpositive = 0` → the non-convexity was escapable, the precondition closes, and
  G3–G5 become readable for the first time;
- converges with negative curvature remaining → those 151 slots are a genuine non-convexity of the
  likelihood. That is a **model** finding, not an optimizer one, and the gate as specified can never
  pass.

**B. Fit the drift block in level coordinates.** Parameterizing by `d_t` rather than the innovations
`ζ` removes the suffix accumulation that both drives the 1.2×10⁹ condition number and turns one bad
year into four bad directions. The posterior is unchanged, so this is pure conditioning — but the
prior is tridiagonal in `d`, so `prior_whitened_spectrum` would need a matrix whitening (a Cholesky of
the prior precision) in place of its supplied diagonal, and `d_eff`'s reparameterization invariance
holds only if that whitening is exact. Contained, but unplanned scope.

**A before B**, because A costs twenty minutes and its answer determines whether B is worth doing.

## Open items carried forward

1. The convergence precondition is **not met**; no `d_eff` from this work should be quoted.
2. `d_eff` fails monotonicity and attribution on the benchmark pair even setting the precondition
   aside. `Z` passes both in ordering. A redesigned gate should be built on `Z` with a re-maximized
   null, not on the dimension count.
3. The series mean rose 15% on this removal, and 2.1x from the released fit once the repair
   is counted. Step 3's re-run stays blocked and Step 4 stays held.
4. The A22 noise-free bias was re-measured under the frozen split: the split term went to exactly 0
   and the acuity term from −0.096 to −0.066, with the **total unchanged at −0.066**. The product
   degeneracy was therefore not its cause, contradicting the earlier attribution, and the residual is
   a separate open finding.

## Reproduction

```bash
# the refit, detached and checkpointed (171 min, 32 cores)
python scripts/run_network_calibration.py --runs R1 --force --jobs 1 --out <dir> \
    --bounded --settle --ftol 0 --maxiter 4000 \
    --drift-spectrum --drift-settle --no-correct --checkpoint-dir <dir>/ckpt
# the gate (4 worlds, same budget)
python scripts/run_drift_calibration_gate.py
# the diagnosis, straight from the checkpointed Hessian (seconds)
python scripts/extract_drift_curvature.py <run-directory>
python scripts/make_step3_ridge_figures.py
```

Committed: f53 and f54 in both modes, `docs/results/data/step3_drift_eigenvalues.csv` (143 non-positive
eigenvalues with participation ratios, plus the positive spectrum at percentiles),
`docs/results/data/step3_drift_curvature.csv` (428 slots across the 44 affected careers) and
`docs/results/data/step3_drift_calibration.csv` (the gate table).
