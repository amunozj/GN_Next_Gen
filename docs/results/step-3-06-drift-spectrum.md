# Step 3 — how many drift degrees of freedom the record constrains

*Renumbered 2026-12-13 — this report was **05**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

> **Report 06 of 13 in the Step 3 sequence — the mode hunt starts here.** The verification
> ([05](step-3-05-verification.md)) had blocked Step 3's re-run on one modelling question: how many
> drift degrees of freedom the record actually supports, which decides between a tighter prior, a
> coarser basis and frozen drift. This built a statistic to answer it — the effective dimension of
> a penalized fit, `d_eff` — and measured **4,905 of 6,492** drift directions on the real record.
> **The number is not published, and that is the result:** it failed every test of the calibration
> gate fixed before the arms ran, returning half its block on a world with *no drift at all*.
> **Its conclusions about the record are superseded** by [07](step-3-07-ridge-removal.md), which
> found the cause — three likelihood ridges — and removed them; what survives is the machinery, the
> optimizer diagnosis, and the acuity clip as a silent parameter sink. Start from
> [the reading guide](step-3-00-reading-guide.md) or [the surviving claims](step-3-02-results.md);
> this is the detailed record behind the first closed route.

> **Superseded in its conclusions, 2026-11-27.** The measurement below failed its
> calibration gate, and the cause was found afterwards: the model carried three
> likelihood ridges — parameters no term in the objective could separate — and the
> drift one made the whole statistic unreadable. They are removed in
> [`step-3-07-drift-identifiability-2.md`](../plans/step-3-07-drift-identifiability-2.md).
> Everything here about the *machinery* still holds; nothing here about the
> *record* does.
>
> **Outcome of that removal, 2026-11-28:** the ridges are gone and the drift block
> now descends, but the convergence precondition did not close and the gate is
> still unread — 0 of 4 worlds readable. The cause of what remains is identified
> and is new: one non-convex observer-year propagates back through the cumulative
> drift to every earlier year of its career.
> See [`step-3-07-ridge-removal.md`](step-3-07-ridge-removal.md).


- Plan: [`docs/plans/step-3-06-drift-identifiability.md`](../plans/step-3-06-drift-identifiability.md)
- Branch: `step-3-drift-identifiability`
- Environment: conda env **`gn-next-gen`**, Python 3.12.16, JAX 0.12.1 pinned to **CPU**
  (`JAX_PLATFORMS=cpu`), NumPy 2.5.5, SciPy 1.18.1, 64 cores
- Date: 2026-11-27

> ### The number is not published, and that is the result
>
> `d_eff ≈ 4,905` of 6,492 drift directions, and **it fails the stability gate the plan
> fixed before any arm ran**. Two of the three failing conditions need no threshold:
>
> | condition | required | measured |
> |---|---|---|
> | the three θ points are three points | distinct | **no** — smallest relative gap **3.2×10⁻¹⁰** |
> | the headline vector is a mode | `n_nonpositive = 0` | **no** — **636** non-positive directions |
> | spread across θ points | ≤ 20% | 17.0% ✓ |
> | `d_eff_raw ≈ d_eff` | ≈ | 5,539 vs 4,905 — a **12.9%** clamp gap |
>
> The second is a proof rather than a judgement. The curvature is of the **penalized**
> objective, and a principal submatrix of a positive-definite matrix is positive definite, so a
> minimum cannot carry a single non-positive direction. 636 of them says the vector is not one.
>
> **And then the calibration gate failed all three of its tests (§7), which voids the whole
> statistic — including the profile this document first argued was worth keeping.** On a world
> with *no drift at all* `d_eff` comes back at 49–58% of its block; quadrupling the drift makes it
> *smaller*; and per observer it is uncorrelated with the drift the truth actually gave them
> (ρ = −0.026, −0.003). What it mostly tracks is **observing density**.
>
> Under the pre-committed rule, a failed gate selects **freeze drift**, and no branch is taken from
> a number this one produced. §6 is the retraction and §7 the evidence.

## 1. What was asked, and why a new statistic was needed

Step 3 failed verification and every failure sits downstream of a fit that never converged. The
[weak-mode experiment](step-3-04-weak-mode-experiment.md) found why — 5,985 `zeta` drift innovations
plus 508 drift scales over 417 years leave the objective nearly flat in a very large subspace — and
left three ways out: a tighter prior, a coarser basis, or frozen drift. The choice depends on how
many drift degrees of freedom the record actually supports, which had never been measured: the
Godambe covariance spans 1,015 dimensions and *deliberately holds the drift at its mode*.

Neither count already in `inference/composite.py` can answer it, because each is set by its own
threshold. `WEAK_MODE_RATIO` is a floating-point floor scaled by the largest eigenvalue — the
module's own docstring calls it "a floating-point threshold, not a statement about information" —
and `eigenvalues > along` scores a direction at `μ = 1 + 10⁻¹²` as fully constrained.

So the statistic is the effective degrees of freedom of a penalized fit:

```
d_eff = tr( H_data (H_data + H_prior)^-1 ) = Σ_i max(0, 1 − 1/μ_i)
```

over the **prior-whitened** curvature. Every direction votes continuously in `[0,1)` and there is no
cut anywhere. It returns **exactly 0** when the data says nothing — the limit where a ratio-based
count returns the full dimension — and because `zeta` are standardized innovations the
non-centred parameterization *is* the prior-whitening, so `H_prior = I` exactly and `d_eff` is
**invariant under every drift reparameterization that preserves the prior**: precisely the class the
decision is choosing among.

Two load-bearing facts were measured rather than assumed, on a 14-observer network:

| | measured |
|---|---|
| `max\|H(log_prior)_block − diag(prior)\|` | **0.0** — bit-exact, so supplying the prior analytically is not an approximation |
| the activity spline's contribution | max 0.718, **min eigenvalue −0.566**, 84% nonzero |

The second is why dropping the second Hessian is a **redefinition** and not an optimization:
`activity_spline_penalty` reads `obs_counts`, so it is data-dependent and the spectrum counts it on
the data side of the ledger. A test pins both, so nobody later "optimizes" `godambe_correction` the
same way and quietly changes what its numbers mean.

## 2. The arms

Seven, on the real 1610–2026 record, detached and checkpointed. Six returned.

| arm | d_eff | d_eff_raw | non-positive | grad max | clipped slots | seconds |
|---|---|---|---|---|---|---|
| `repaired` | 4905.2 | 5539.2 | 636 | 18,759 | 133 | 8,151 |
| **`repaired-settled`** | **4905.2** | 5539.2 | 636 | 18,759 | 133 | 8,466 |
| `prior-mean` | 4070.0 | 5360.5 | 886 | 42,566 | 0 | 3,944 |
| `mu-5` | 4920.0 | 5352.6 | 604 | 76,113 | 101 | 10,995 |
| `mu-0` | 4942.7 | 5888.6 | 616 | 19,000 | 152 | 10,387 |
| `lambda-0` | 4931.6 | 5192.9 | 568 | 80,100 | 219 | 10,995 |
| `marginal` | — | — | — | — | — | see §5 |

From [`step3_drift_spectrum.csv`](data/step3_drift_spectrum.csv).

![Left: six spectra of mu-1 against direction rank on a log axis, falling from 1e9 through a dashed line at 1 near rank 4,500 and then off a cliff, with the cumulative d_eff drawn over them flattening near 4,900. Right: drift degrees of freedom per career against decade, rising from about 0.2 before 1700 to 5-7 after 1950, with a marked line at 1774.](figures/step-3/f52_drift_spectrum_light.png)

**Figure f52** — The spectrum and what it decomposes into. Left: the arms lie on top of one another
except `prior-mean`, and every one of them falls off a cliff at the same place — the record simply
stops saying anything past about 5,000 directions. Right: the same total resolved in time, and the
panel that actually matters, because a knot spacing is a per-career number and the global integer is
not one.

## 3. The resolution profile — **retracted**, and what it really shows

| era | observer-years | careers | d_eff | **per observer-year** | **per career** |
|---|---|---|---|---|---|
| 1610–1700 | 141 | 21 | 20.0 | **0.142** | 0.95 |
| 1701–1774 | 200 | 35 | 42.1 | **0.211** | 1.20 |
| 1775–1850 | 450 | 52 | 155.1 | **0.345** | 2.98 |
| 1851–1900 | 890 | 84 | 651.4 | **0.732** | 7.75 |
| 1901–1950 | 752 | 103 | 591.1 | **0.786** | 5.74 |
| 1951–2026 | 3552 | 272 | 3195.7 | **0.900** | 11.75 |

From [`step3_drift_resolution_by_decade.csv`](data/step3_drift_resolution_by_decade.csv). The drift
*scales* carry 249.8 of 507 and the innovations 4655.4 of 5985.

**This document first read that as a six-fold span in drift resolution, and argued it was the part
worth keeping. The calibration gate says it is not.** Against the per-slot observing day count the
same shares give:

| observing days in the slot | mean share |
|---|---|
| 0–10 | 0.182 |
| 10–50 | 0.495 |
| 50–150 | 0.762 |
| 150–300 | 0.872 |
| 300–1000 | 0.876 |

Spearman **+0.41** against `n_days`, and the era table above is that relationship wearing a date
axis: the eras with a share of 0.19 have a **median of 18 observing days per observer-year**, and
the ones at 0.90 have **226**. "The early record resolves less drift" and "the early record has
fewer observations" are not two findings here, and only the second is established.

A quantity that rises with how much data an observer-year holds is a reasonable thing for a
curvature to do. It is simply not a measurement of **drift**, which is what the knot spacing needed,
and §7 shows directly that it is not: on a world with no drift it returns the same kind of number.

## 4. Why the gate fails: the settle does not settle

The headline arm was supposed to differ from `repaired` by fitting the drift block to its own mode
first. It ran, and it moved nothing:

```
drift_settle: 3 iterations, ABNORMAL
grad_max  18759.326  ->  18759.316
```

L-BFGS-B stalls inside the drift subspace after **three** iterations. That is risk R1 materialising
and its mitigation failing, and it is the same failure the weak-mode note recorded for
`patient-200`: with the bounds in place this is no longer an overflow, it is the line search unable
to find a decrease. The other arms behave the same way — `mu-0` managed 370 iterations for a 3.6%
gradient reduction, `lambda-0` hit its 600-iteration cap having cut 236,211 to 80,100.

So `repaired` and `repaired-settled` are the same vector, to the tenth significant figure, and the
three-point stability test was one point scored twice. **This is not a defect in the measurement; it
is the measurement finding the thing it was built to look for.** The drift subspace is flat enough
that a quasi-Newton method cannot move in it — which is the argument for reparameterizing, made
directly rather than inferred from a diverging series.

## 5. Three risks answered, two of them in the plan's favour

**R3 is wrong, and that is the biggest surprise.** `d_eff` was expected to scale with `σ²`, because
the ζ-block's likelihood information does. Across `μ_σ ∈ {−5, −2, 0}` — a factor of **22,000** in
`σ²` — it moves **0.76%** (4920.0 / 4905.2 / 4942.7). The answer is not a function of where the
drift prior sits, so no `d_eff(μ_σ)` curve is needed and the integer is not a prior artefact.

**R7 is wrong too.** Turning the activity smoothness penalty off entirely moves `d_eff` by **0.5%**
(4931.6 against 4905.2). The penalty being counted as data (§1) does not inflate the answer, so the
redefinition is safe as well as more correct.

**R5 is right, and the marginal number is unavailable.** The `marginal` arm computed its full
7,507-dimensional Hessian and then could not Schur-complement the levels away, because that block has
**283 of 1,015 directions non-positive** (smallest eigenvalue −9.14×10³) — against the 280 the plan
predicted. The conditional number therefore stands unqualified, and it **overstates** by an unknown
amount wherever drift and level are confounded, which a career-long drift very nearly is.

That arm also produced the strongest available check on the machinery. Its 7,507-dim Hessian,
restricted to the drift block, gives `d_eff = 4905.211286`; the separate 6,492-dim Hessian gives
`4905.211286`. **Two independently computed Hessians agreeing to 0.0000.**

A fourth item is not a risk but a finding: `n_clipped_slots` runs 101–219 across the arms and **0**
at the prior mean. These are observer-years pinned on the hard `[1, 500] MSH` acuity clip (the clip these fits were done at; the default ceiling moved to 200 MSH on 2026-12-13, [ADR-016](../06_decisions/ADR-016-linear-step-drift-and-a-run-parameter-clip.md)), where the
gradient is identically zero — degrees of freedom the *clip* removed rather than ones the data failed
to constrain. `n_at_bound` cannot see them, because the clip is applied to `log_threshold + drift`
and not to an entry of θ. They grow as a fit converges.

## 6. What this means — the retraction

By the rule fixed in the plan, a failed gate selects **freeze drift**: report its effect entirely as
prior sensitivity (A20 already asks for that) and withdraw A21, since a break detector reading a
frozen trajectory has no mechanism. **That is where this lands**, and the rule's second rider is the
operative one: *a number from an uncalibrated instrument is worse than no number, so no branch is
taken and the measurement is debugged first.*

**An earlier draft of this section argued the opposite** — that the scalar was untrustworthy while
the profile survived, and that an era-dependent basis could be read off it. That was written before
§7 ran, and §7 refutes it: on a world with **no drift whatsoever** the statistic returns half its
block, and per observer it is uncorrelated with the drift the truth actually gave them. The profile
is substantially the observing-density profile (§3). The argument was exactly the kind the
pre-commitment existed to catch, and it caught it.

What is left standing from this work:

- **the machinery**, which is correct: the analytic prior is bit-exact, two independently computed
  Hessians agree on `d_eff` to 0.0000, and the resumability is tested;
- **the diagnosis of the optimizer**, which is now unambiguous (§4): L-BFGS-B stalls in the drift
  subspace after three iterations, on the real record and on every synthetic world;
- **the clip as a silent parameter sink** (§5, §7), which is new and matters beyond this measurement;
- **two negative risk results** (§5), which remain valid as statements about the statistic's
  dependence on `μ_σ` and `λ` whatever the statistic turns out to measure.

What is **not** left standing is any number for how many drift degrees of freedom the record
supports. That question is still open, and the next attempt needs a statistic that can tell a
drifting world from a still one — which this one demonstrably cannot.

## 7. The calibration gate, and why it is decisive

S7 and S8 are the same modern-span world with drift switched off and with every drift scale
multiplied by four. Thresholds, seeing and MNAR are **bit-identical** between them; 374 observers
each; `drift_sigma` 0.000 against 0.334, and 0 career breaks against 54. Two worlds each.

| arm | seed | block | `d_eff` | share of block | non-positive | clipped slots |
|---|---|---|---|---|---|---|
| `bench-zero` | …8122 | 4937 | 2887.6 | **0.585** | 683 | 0 |
| `bench-zero` | …8123 | 4920 | 2397.7 | **0.487** | 1075 | 0 |
| `bench-large` | …8122 | 4938 | 1876.2 | 0.380 | 818 | 160 |
| `bench-large` | …8123 | 4930 | **96.8** | 0.020 | 92 | **3460** |

From [`step3_drift_calibration.csv`](data/step3_drift_calibration.csv). All three tests fail:

- **T1, the null — the disqualifying one.** A world where no observer's acuity ever moves returns
  **49–58%** of its block, against a ceiling of 1%. The statistic does not need drift to exist in
  order to report a lot of it.
- **T2, monotonicity — fails, and backwards.** Quadrupling the drift *lowers* the mean from 2643 to
  986. The mechanism is visible in the last column: in the arm that collapsed to 96.8, **3,460 of
  4,930 observer-years are pinned on the acuity clip**, where the gradient is identically zero. More
  drift drove the fitted thresholds through the then-`[1, 500] MSH` bounds and the clip deleted 70% of
  the parameter space. So this is not "more drift, less resolution" — it is the fit diverging and
  the clip eating the measurement.
- **T3, attribution — no signal.** Per observer, the share's Spearman correlation with the truth's
  own `drift_sigma` is **−0.026** and **−0.003**. The thing being apportioned is not drift.

Two worlds of the same scenario differing by a factor of **19** (1876 against 97) is the other half
of the story, and it is the same one as §4: **no fit anywhere in this experiment reached a mode.**
Non-positive directions run 92–1,075 and gradients 8×10³–2.6×10⁵ on the synthetic worlds, exactly as
they do on the real record. A curvature read at an arbitrary non-stationary point is not an
information matrix, and nothing downstream of it can be trusted.

**The clip finding deserves to outlive this measurement.** `n_clipped_slots` was added here as a
diagnostic and it caught a 70% parameter loss that `n_at_bound` reports as **0**, because the clip
is applied to `log_threshold + drift` and not to an entry of θ. Any future fit of this model should
carry it.

## 8. Reproducing

```bash
conda activate gn-next-gen
pytest && pytest -m slow
python scripts/run_drift_spectrum_experiment.py --detach --jobs 7   # ~10 h on 64 cores
python scripts/run_drift_spectrum_experiment.py --status
python scripts/run_drift_spectrum_experiment.py --report

python scripts/generate_benchmark.py --scenarios S7 S8
python scripts/run_drift_calibration_gate.py
```

Arms live under git-ignored `outputs/step3/drift_spectrum/`, including each arm's 337 MB Hessian,
which is kept deliberately: recomputing `d_eff` under a different accounting is then seconds rather
than twenty minutes, and §5's cross-check and the marginal arm's answer were both obtained from a
checkpoint after the arm itself had failed. Committed: f52 in both modes and the two CSVs above.

**Timing, measured rather than planned.** The plan budgeted ~1.5 h for seven arms in parallel on the
basis of 209 ms per tangent on an idle box. It took **10 hours**: seven arms sharing 64 cores is
seven times less machine each, and JAX's CPU thread pool ignores `OMP_NUM_THREADS`, so the arms
oversubscribed to a load average of 219 until they were pinned to disjoint cores mid-run. The
per-arm figures in §2 are therefore contended wall clock, not the cost of one arm alone.
