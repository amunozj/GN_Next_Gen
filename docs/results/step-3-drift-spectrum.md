# Step 3 — how many drift degrees of freedom the record constrains

- Plan: [`docs/plans/step-3-drift-identifiability.md`](../plans/step-3-drift-identifiability.md)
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
> **Under the pre-committed rule, a failed gate selects "freeze drift".** But the rule assumed a
> failed gate meant an uninformative measurement, and that is not what happened: the scalar is
> untrustworthy while the *resolution profile* is strongly structured and robust to both
> sensitivities. That case is not in the rule, and §6 puts it to the PI rather than deciding it.

## 1. What was asked, and why a new statistic was needed

Step 3 failed verification and every failure sits downstream of a fit that never converged. The
[weak-mode experiment](step-3-weak-mode-experiment.md) found why — 5,985 `zeta` drift innovations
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

## 3. The resolution profile — the part that is usable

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

**A factor of six in per-observer-year resolution, and the story is the same whichever way it is
read.** After 1850 the record resolves 0.73–0.90 of a degree of freedom per observer-year, so an
annual walk is close to honest. Before 1774 it resolves 0.14–0.21, and a whole career supports
**about one** drift parameter — so the published annual walk was fitting 5,985 innovations where the
record supports roughly 4,900 in total and almost none of them early. That is the quantitative form
of what the weak-mode note could only say qualitatively.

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
at the prior mean. These are observer-years pinned on the hard `[1, 500] MSH` acuity clip, where the
gradient is identically zero — degrees of freedom the *clip* removed rather than ones the data failed
to constrain. `n_at_bound` cannot see them, because the clip is applied to `log_threshold + drift`
and not to an entry of θ. They grow as a fit converges.

## 6. What this means, and the one decision that is the PI's

By the rule fixed in the plan, a failed stability gate selects **freeze drift** — report its effect
entirely as prior sensitivity (A20 already asks for that) and withdraw A21, since a break detector
reading a frozen trajectory has no mechanism.

**The rule should probably not be applied as written, and that is the PI's call rather than mine.**
It assumed a failed gate meant an uninformative measurement. What actually happened is narrower:

- the **scalar** is untrustworthy, because the vector is not a mode;
- the **profile** is strongly structured, monotone, and moves by under 1% across a factor of 22,000
  in the drift prior and the complete removal of the smoothness penalty.

A measurement that is insensitive to both of its nuisance knobs and highly sensitive to era is not
behaving like noise. The honest reading is that the *shape* of the answer survives the defect even
though its level does not — and the shape is what a basis needs.

Three options, in the PI's hands:

1. **Freeze drift**, as the rule says. Safe, and discards a real finding.
2. **Take the profile and not the scalar**: an era-dependent basis, roughly one knot per career
   before 1774, two or three to 1850, and annual after. Uses what survived; needs the level to be
   re-derived once the mode problem is solved.
3. **Fix the mode first.** The settle failing after three iterations says L-BFGS-B is the wrong
   instrument in this subspace, not that the subspace is empty. A method that does not depend on a
   line search — a trust region, or solving the drift block's normal equations directly, which is
   affordable now that the Hessian is on disk — would settle whether a mode exists at all.

Option 3 is the one this document would argue for, because it is the only one that would let the
scalar be published, and because the Hessian needed for it has already been computed and kept.

## 7. Still outstanding

The **calibration gate has not returned**. S7 and S8 — the same modern-span world with drift
switched off and with drift multiplied by four, thresholds and seeing and MNAR bit-identical between
them — are generated and fitting. Until they land, the instrument is unvalidated in the one direction
that could disqualify it entirely: if `d_eff` does not fall to near zero on a world with no drift at
all, it is counting the parameterization and nothing above should be read.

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
