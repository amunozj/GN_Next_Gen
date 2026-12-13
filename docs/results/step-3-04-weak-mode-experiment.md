# Step 3 — the mode was not a mode

*Renumbered 2026-12-13 — this report was **03**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 04 of 13 in the Step 3 sequence.** The step's released fit
> ([03](step-3-03-global-network-calibration.md) §8) reported 271 non-positive curvature directions,
> which a minimum of a penalized objective cannot have — so either the vector was not a minimum or
> the Hessian was not what it claimed. Ten fits of R1, one per hypothesis, settle it: the mode fit
> was **failing outright**, two of four outer passes returning `nan` because three parameters are
> exponentiated and L-BFGS-B was called without bounds; box constraints are the repair; and
> repairing it moves the released series' whole-record mean from **3.80 to 6.89**, not just its
> band. **This stands**, and the modelling question it hands the PI — 5,985 annual drift innovations
> over 417 years leave the objective nearly flat in a very large subspace — is still open and is
> item 1 of [02 §6](step-3-02-results.md). Start from
> [the reading guide](step-3-00-reading-guide.md) or [the surviving claims](step-3-02-results.md);
> this is the detailed record behind the convergence caveat that governs every fitted Step 3 number.

> **Corrected 2026-12-03.** f48's caption said "the four earliest predate the probe" without naming
> them, and the arm table carried no per-arm rise count, so neither the exclusion nor the "40/40
> rise" annotation could be checked from the document. The four are now named in the caption
> (`keep-200`, `keep-1000`, `prior-200`, `dominated-200`) and the table carries a `rise/probed`
> column from `data/step3_weak_mode_arms.csv`. No measurement changed; see
> [the audit](step-3-14-logical-audit.md) N6.

**Status:** measured, 2026-11-26. Ten fits of R1, one per hypothesis, nothing else changed.

**Verdict:** the cause is found, and it is **not** what the first version of this note
concluded. R1's mode fit was failing outright — two of its four outer passes return
`objective = nan` — and every weak-mode policy in §6 was treating the symptom. Repairing it
changes the released series' **level** by a factor of 1.8, not only its band. **Do not re-run
the benchmark cells yet**, and do not quote f36: one modelling question has to be settled
first, and it is the PI's (§"What is left").

## What this note said first, and what was wrong with it

The first version read R1's 271 non-positive curvature directions as a fact about the
likelihood, tested four ways of coping with them, and concluded that what survived was a rank
argument: *a 1,015-dimensional meat cannot be estimated from 417 year blocks, and no treatment
of the bread repairs a meat that was never estimable.* The rank statement is true. It was also
beside the point, and the four arms could not have found that out, because none of them asked
whether the vector they were correcting was a mode at all.

## The question none of the policies asked

`godambe_correction` eigendecomposes the Hessian of `final_objective`, and
`composite_loglik` is `pairwise + occupancy + smoothness + log_prior` — the **penalized**
objective. A principal submatrix of a positive-definite matrix is positive definite. So a
minimum of that objective **cannot** have non-positive curvature directions, and R1 reported
271 of them. Either the vector was not a minimum, or the Hessian was not what it claimed.

`--probe-negative` walks the most negative directions and evaluates the objective along them.
**40 of 40 rise**, by up to 1,420 nats. They are descent directions. The fit had not arrived.

Nothing on disk could have shown this. `fit_mode` has always recorded scipy's own convergence
verdict in `NetworkFit.passes`, and `passes` was dropped before any run wrote its `meta.json`.
It is persisted now, with `grad_max` beside it.

## Why: three exponentials and no bounds

`log_split`, `log_drift_sigma` and `log_kappa0` are exponentiated inside the objective, and
`exp` overflows to `inf` past about 709. `minimize` was called with **no `bounds`** — L-BFGS-B
has always had the "B" — so one line-search step makes the objective `nan`. The Gaussian priors
penalize such a step; they cannot bound it.

On R1 that happens in **two of four passes**, which come back `nan` under scipy's `ABNORMAL`
termination. And the outer loop took `fit.theta` unconditionally, so a failed pass set the
mode. `objective_start` per pass settles the direction of blame: the failing pass *starts*
finite at −2.6596×10⁷ and reaches `nan`, so the activity refresh that precedes it is not what
breaks it.

## The arms

From [`step3_weak_mode_arms.csv`](data/step3_weak_mode_arms.csv). Every arm is the same
508-observer fit on the same record, CPU, `n_bootstrap = 200` unless stated.

| arm | what it isolates | passes that failed | grad max | neg. curv. | rise/probed | median infl. | worst infl. | mean GN |
|---|---|---|---|---|---|---|---|---|
| committed R1 (GPU) | the published fit | unrecorded | — | 277 | not an arm | 10.02 | 62,531 | 3.818 |
| `keep-200` | the same, on the CPU | 2 of 4 | 3.3e6 | 271 | — | 7.99 | 3,726 | 3.799 |
| `keep-1000` | 5× the bootstrap | 2 of 4 | — | 271 | — | 8.22 | 4,234 | 3.799 |
| `prior-200` | weak modes projected out | 2 of 4 | — | 271 | — | 24.58 | 6,756 | 3.799 |
| `dominated-200` | a wider cut for "weak" | 2 of 4 | — | 271 | — | 28.40 | 6,756 | 3.799 |
| `probe-200` | **does the objective rise along them?** | 2 of 4 | 3.3e6 | 271 | **40/40** | 7.99 | 3,726 | 3.799 |
| `tight-200` | `ftol = 0` alone | **3 of 4** | 2.4e5 | 286 | 40/40 | 4.58 | 983 | 6.767 |
| `settled-200` | a final fit after the refresh | 2 of 4 + settle | 1.9e4 | 270 | 40/40 | 4.41 | 373 | 3.802 |
| `bounded-200` | **box constraints** | **0 of 4** | 9.1e5 | 236 | 40/40 | 3.23 | 171 | 4.160 |
| `repaired-200` | bounded + settle + `ftol = 0` | 0 of 4 | **2.0e4** | 280 | **31/40** | **2.91** | **131** | **6.888** |
| `patient-200` | the same, `maxiter = 3000` | 0 of 4 | 2.7e4 | 248 | 29/40 | 3.58 | 144 | 6.487 |

![Three panels. Left: horizontal bars of the largest gradient per arm on a log axis, each annotated with how many of forty probed negative-curvature directions the objective rises along; the four original arms sit near 1e6 with "40/40 rise", the repaired arm at 2e4. Middle: median and worst inflation per arm on a log axis, falling from thousands to about 130. Right: ensemble sd over mean against year for five arms, the committed one climbing above 1.0 after 1950 and the repaired one flat near 0.09.](figures/step-3/f48_weak_modes_light.png)

**Figure f48** — The diagnosis, its cost, and the repair. Left: **every arm but
the last carries "40/40 rise"** — at the vector its covariance was computed from,
the objective increases along *every* negative-curvature direction probed, which
is only possible at a point that is not a minimum. `repaired-200` is the first to
get that count below forty, and 31 is still not zero. (Only the probed arms
appear: `keep-200`, `keep-1000`, `prior-200` and `dominated-200` are absent
because they ran before the probe existed, which is why their `rise/probed`
cell above is empty. `patient-200` reaches 29/40, the lowest of any arm.)
Middle: what that cost
the interval, from a worst-case inflation of 3,726 down to 131. Right: the
released series' own band as a fraction of the series — the committed arm climbs
above 1.0 after 1950, exactly where the network is densest, and the repaired arm
is flat at about 0.09. The band is fixed; the **level** moved too, which is the
next section but one.

## What each arm settles

**It is not the GPU, and it is not bootstrap noise.** Moving to the CPU cuts the worst inflation
17× and the mode moves 0.5% between devices (3.8176 → 3.7994), so R1's published mean was
device-dependent at that level. Five times the resamples moves nothing — predictably, since
every resampled score is a weighted sum of the per-year block scores and the meat has rank at
most the number of blocks whatever is drawn.

**Box constraints are the repair.** `bounded-200` is the first arm where **all four passes
succeed**: no `nan`, no `ABNORMAL`, median inflation 7.99 → 3.23 and the worst 3,726 → 171. No
parameter rests on a bound (`n_at_bound = 0`), which is what makes them a guard rather than a
constraint doing work.

**`ftol = 0` alone is worse, and that is the one result here I would not have predicted.**
Three of four passes fail and the weak modes go 271 → 497. The relative `ftol` I had identified
as a bug — it is measured against an objective of order 10⁷, so it stops when an iteration buys
about a nat — was **accidentally limiting the damage**, by halting the line search before it
reached the overflow. The mechanism is real and a test pins it; it was not this fault, and
removing it without the bounds makes things worse. With the bounds in place it becomes the
binding constraint again, which is why `repaired-200` is the best arm and `bounded-200` still
stops every pass on "RELATIVE REDUCTION OF F".

**Two hypotheses recorded because they failed.** The earlier one: nearly-flat *positive*
directions passing the 1e-8 ratio test, which `dominated-200` tested and refuted (302
prior-dominated against 271 already weak, 31 more). And restoring the prior curvature *into*
the bread rather than projecting out, which gave median inflation 408 against the default's
8.0 — "projected out **and then** restored" is an order, not a phrase.

## The finding that matters most, and it is not numerical

The first four arms all return a mean GN of **3.7994**, and the first version of this note drew
the obvious conclusion: the defect touches the band and not the level, so **f36's means are
usable**. That was wrong, and it was wrong for a reason worth stating — those four arms differ
only in what happens *after* the mode is fit, so their agreement was guaranteed by
construction and carried no information about the mode at all.

The arms that change the mode fit move the level by factors of two to three:

| arm | mean GN | 1610–1700 | 18th C | 19th C | 1900–1970 | 1970+ |
|---|---|---|---|---|---|---|
| `keep-200` (as committed) | 3.799 | 0.87 | 1.44 | 3.32 | 4.73 | 5.38 |
| `bounded-200` | 4.160 | 0.87 | 1.54 | 3.55 | 4.84 | 6.47 |
| `tight-200` | 6.767 | 0.88 | 2.60 | 6.74 | 9.13 | 7.64 |
| `repaired-200` | **6.888** | 0.92 | **4.39** | **6.97** | **9.43** | 6.51 |
| `patient-200` | 6.487 | 0.87 | 4.97 | 6.39 | 8.69 | 6.17 |

Only the Maunder window is stable (0.87 → 0.92). Everything else roughly doubles or trebles,
and **§8's whole real-data section is therefore a set of numbers from an unconverged fit** —
including the two anchorings "agreeing to 2.5%", which is an agreement between two equally
unconverged fits rather than evidence that either is right.

**And the mechanism is over-fitted drift.** The repaired fit's trajectory is *rougher*, not
smoother: year-to-year increments go from sd 0.033 to 0.129, with single steps reaching 2.7 in
log. An unconverged optimizer barely moves the 5,985 drift innovations off their zero start; a
converged one spends them. So the published series was relying on **early stopping as de facto
regularization**, which is not a method. Criterion A20 already states that era-wide drift is
not identified from sunspot data; this is what that costs when the optimizer is allowed to
exploit it.

That also means **anything read off the trajectory is downstream of this**, and the break
detector shows how violently. On R1 it flags **14** slots of 5,477 under `repaired-200` and
**162** under `patient-200` — a twelve-fold difference between two arms of the *same*
configuration differing only in an iteration cap. On an S1 benchmark world fitted at
`maxiter = 300` it flagged 352 of 4,287. None of those three is the detector's skill; all
three are the trajectory's state of convergence. Criterion A21 cannot be measured before the
drift question below is settled.

## `patient-200`: more iterations do not help

`repaired-200` and `tight-200` differed (6.888 against 6.767) and both hit their iteration cap,
so the obvious test was to raise it. `patient-200` is the same configuration at
`maxiter = 3000`, and it settles nothing:

- **The level does not converge.** 6.767, 6.888, 6.487 across the three arms that fit properly
  — moving by ±5% with no trend, where the whole question is whether the answer is 3.8 or 6.9.
- **The gradient does not fall.** 2.7e4 against `repaired-200`'s 2.0e4, and 29 of 40 probed
  directions still rise. More budget bought nothing.
- **The optimizer is not running out of iterations; it is giving up.** Pass 0 stops after
  1,567 of its 3,000 under `ABNORMAL` — with the bounds in place that is no longer an
  overflow, it is L-BFGS-B's line search failing to find a decrease. Three of five passes end
  the same way.
- **And the distance to a mode is now in the units of the answer.** `newton_step_sd` is the
  Newton step divided by each parameter's own naive sd — how far the mode would move, in
  standard deviations, under one more step. The **median is 1.86** and the max is 332. Not the
  interval being wrong around a good point estimate: the point estimate itself is unresolved
  by about two of its own standard deviations. *(Read with the caveat that 248 directions still
  carry negative curvature, so `H⁻¹` is not a covariance there and this number is contaminated
  in exactly those directions. It is a floor on the problem, not a precise measure of it.)*

## What is left, and the one decision that is the PI's

**The numerical defects are understood and fixed**: bounds stop the failures, the acceptance
guard stops a failed pass from setting the mode, and `newton_step_sd` reports convergence in
the units of the answer.

**What remains is not a numerical defect — it is the drift parameterization, and it is one
problem wearing two hats.** 5,985 drift innovations over 417 years of data, under a prior
centred on `exp(-2)` with sd 1, give an objective that is nearly flat in a very large subspace.
That is why the level is not identified (A20 already says era-wide drift is not identified from
sunspot data), *and* it is why L-BFGS-B stalls: a quasi-Newton method has nothing to work with
in a flat subspace of that size. The published 3.8 came from an optimizer that stopped before
entering it, which is early stopping as de facto regularization — not a method, but also not
nothing.

So the fix is to make the drift identifiable rather than to find a better optimizer, and the
form it takes is the PI's call. The options are different in kind, not just in degree:

1. **A tighter drift prior**, or a penalty on the drift's total variation. Keeps the
   parameterization and buys identifiability with an assumption that has to be stated and
   defended in the methods paper.
2. **Fewer effective drift parameters** — a coarser knot spacing, or a smooth basis in place of
   a per-year walk. Changes the model rather than the prior, and is the honest form of the
   claim that annual drift is not resolvable from this record.
3. **Drift held fixed**, with its effect reported entirely as prior sensitivity, which is what
   criterion A20 already asks for on the *reporting* side. The simplest, and it makes the level
   well-posed at the cost of a model that cannot represent a drifting observer.

**Until one of these is chosen, the benchmark re-run should not start.** It would bake in
whichever level the optimizer happens to stall at, across 183 cells and fourteen hours.

