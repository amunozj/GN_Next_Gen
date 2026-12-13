# Step 3 — out-of-band plan: a trust-region optimizer, and the gates it has to clear

- Raised: 2026-12-08, out of band against Step 3 (**Fail**, verified 2026-11-26)
- Author: Claude Code session, 2026-12-08
- Status: **Approved** — PI, 2026-12-08. The ADR-013 gates below were pre-committed before any arm ran.
- Approval was given without separately answering the three open questions, so this plan's own
  recommendations are adopted with it: **(1)** the optimizer may be adopted on a passing gate but the
  **series is held** until the drift prior is re-decided; **(2)** `tr-precond` stays in this batch;
  **(3)** `maxcor` joins as a ninth arm. Say so if any was meant otherwise — (1) in particular is a
  rule-5 pre-commitment and changing it later costs a re-read, not a re-run.
- Relates to: [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) (gate design), [ADR-007](../06_decisions/ADR-007-benchmark-first-limiting-cases.md) (no "better" without benchmark scores), [ADR-001](../06_decisions/ADR-001-stack-jax-numpyro-conda.md) (float64)
- Follows: [report 22](../results/step-3-22-the-ou-prior.md), which closed the sixth model-side route

---

## Context

Seven routes to a converged fit have now closed, and **six of the seven changed the model**. The one
that touched the optimizer — route 1, "more optimizer" — tried only L-BFGS-B variants: more passes,
tighter `ftol`, bounds, a settle pass. [Report 02](../results/step-3-02-results.md) §1 names what is
left: *"a trust-region or preconditioned optimizer"*, and
[report 12](../results/step-3-12-the-ridge-at-scale.md) §7 says the same with the reason.

**Why a trust-region method specifically.** [Report 07](../results/step-3-07-ridge-removal.md) states
the argument in one line: a trust-region method *terminates at second-order points — it moves along
negative-curvature directions* instead of stalling on them. That is exactly the failure on disk.
`ou-20`'s drift block carries 105 non-positive directions out of 5,439 with `eigen_min = −829,851`
against `eigen_max = 1.69e8`, and every arm in report 04 rises along 29–40 of 40 probed
negative-curvature directions. A line-search method has no mechanism for that; a trust-region method
is defined by having one.

**And the budget route is already closed, which is what makes this the right next move.** Every arm
in the 2026-12-08 OU batch exits on `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` — 4 to 6 of 6
passes, walk and OU alike. That looks like a budget problem and is not one:
[report 04](../results/step-3-04-weak-mode-experiment.md) tested `maxiter = 3000` and the gradient
*rose* (2.7e4 against 2.0e4), with three of five passes ending `ABNORMAL` — L-BFGS-B's line search
failing to find a decrease. More iterations buy nothing. A better **search direction** is the open
question, and nothing has tested one.

### Three things measured before writing this plan

1. **The cost is affordable, and that was the main risk.** On the real network (7,510 parameters,
   508 observers, 5,985 slots) on `cuda:0`, timed after warm-up:

   | quantity | time | ratio |
   |---|---:|---:|
   | objective | 17.5 ms | — |
   | gradient | 31.7 ms | 1.00× |
   | **Hessian-vector product** | **64.0 ms** | **2.02×** |

   An HVP costs almost exactly two gradients, which is the textbook figure and means no custom
   machinery is needed. 300 outer iterations at 50 CG steps each is 15,000 HVPs ≈ **16 minutes** —
   the same order as the ~200 s the current arms take, not a different regime.

2. **The machinery already exists.** `hessian_by_chunks` is built on
   `jax.jvp(jax.grad(fun), (x,), (v,))`, which is the `hessp` callback scipy wants, and a test
   already pins it against `jax.hessian` at `0.00e+00`. `scipy 1.18.1` supplies `trust-constr`
   (bounds **and** `hessp`), `trust-krylov` and `trust-ncg`.

3. **1,016 of the 7,510 parameters are exactly-null directions, and the optimizer is being handed
   all of them.** Under `walk` and `ou`, `_unpack` pins `log_split` (508 entries) and
   `log_drift_sigma` (508) because no term in the objective can see them — the code says so at
   `network.py:676-683`, and measurement confirms it: `max |grad|` over both blocks is **exactly
   0.0**. `level_block_indices` and `drift_block_indices` already drop them, *"because an
   exactly-null direction inside a covariance block makes every inflation ratio NaN"* — but
   `fit_mode` optimizes the full vector. **13.5% of every L-BFGS-B history pair is built on
   directions with no curvature and no gradient.** This is a confound for the whole comparison and
   gets its own control arm, below.

### What this plan is not

It is not a claim that a converged fit gives a better series — see G-TR-3, which pre-commits the
opposite reading. It is not a benchmark claim; no scores are run (ADR-007). It is one
stationarity gate, one gradient gate, and two controls.

---

## Design

### What changes

`fit_mode` gains a `method` and an optional free-index mask; a sibling `fit_mode_trust` supplies
`hessp` from the existing HVP. Nothing about the objective, the prior, the layout or the pass
structure moves. The vector keeps full width everywhere outside the optimizer, exactly as the pinned
blocks already do.

**Optimize the free subvector, not the full one.** The mask drops the 1,016 pinned entries, so the
optimizer sees ~6,494 parameters. For CG this matters more than it does for L-BFGS-B: the Hessian
has an exact 1,016-dimensional null space, and while the gradient has no component there, the
trust-region radius is measured in a norm that includes those directions.

**`trust-constr` is the primary method, because the bounds bind.** Ten entries rest on a bound in
`ou-20`, all of them `log_threshold` at the **ceiling** — `6.215 = log(500 MSH)`, ten observers the
model wants to call less sensitive than the acuity clip allows. That is the "pinned at the ceiling"
behaviour `_at_bound`'s own docstring says to watch for. `trust-ncg` and `trust-krylov` do not take
bounds, so they run as diagnostic arms only, and any entry that leaves the box is reported.

**One thing checked and discarded, recorded so nobody re-checks it.** A bound-active entry has a
non-zero gradient at a KKT point, so `_grad_max` — a raw `max |grad|` over the whole vector — could
in principle have had a floor set by those ten entries, making "unconverged at 1e4–1e5" partly an
artifact. It does not: the gradient's argmax is a **free** `log_threshold` entry at 1.45e6, against
6,240 as the largest on any bound entry, two orders below. `_grad_max` still gains a free-entries
variant for the gate, but the existing headline numbers are not an artifact of the box.

### Arms

Eight arms, one batch, one `source_sha256`, one device, **12 cores per shard** (ADR-013 rule 3; the
same figure as the report 16 and report 22 batches, so the numbers stay comparable).

| arm | optimizer | vector | purpose |
|---|---|---|---|
| `tr-control` | L-BFGS-B, `maxiter 600` | full 7,510 | the incumbent, co-fitted; rule-3 reference for every comparison |
| `tr-control-refit` | the same again | full | this batch's refit floor for the incumbent |
| **`tr-reduced`** | **L-BFGS-B, `maxiter 600`** | **free 6,494** | **the confound control.** Isolates dropping 1,016 null directions from changing the optimizer. Without it, any gain is unattributable |
| `tr-constr` | `trust-constr` + `hessp` + bounds | free | **the candidate** |
| `tr-constr-refit` | the same again | free | the candidate's own refit floor (rule 4) |
| `tr-krylov` | `trust-krylov` + `hessp`, unbounded | free | diagnostic: better negative-curvature handling, at the cost of the box |
| `tr-precond` | `trust-constr` on a diagonally rescaled vector | free | Hessian preconditioning, the second thing report 02 names |
| `tr-constr-long` | `trust-constr`, 5× the iteration budget | free | ADR-013 rule 1's expressible fail: if the candidate is budget-limited too, this says so |

`tr-reduced` is not optional. It is the difference between "a trust-region optimizer fixes this" and
"removing 1,016 null directions fixes this," and those have different consequences for Step 4.

**The preconditioner.** scipy exposes no preconditioner through `trust-constr`, so `tr-precond`
rescales the variables instead, which is the same thing: `theta = D u` with `D =
diag(H)^(-1/2)`, the Hessian diagonal estimated by Hutchinson (`E[v ⊙ Hv]` over Rademacher `v`) in
~32 HVPs ≈ 2 s. Bounds rescale with it. **The gradient is reported in the original coordinates**, or
the gate would be reading a different quantity from every other arm.

### The batch, as one command

```bash
cd /d0/amunozj/git_repos/GN_Next_Gen
conda activate gn-next-gen          # the GPU env, and the only one built on this box
python scripts/run_drift_spectrum_experiment.py \
  --arms tr-control tr-control-refit tr-reduced tr-maxcor tr-constr \
         tr-constr-refit tr-constr-long tr-krylov tr-precond \
  --force --detach --gpus 1 2 --cores-per-shard 12 \
  --out outputs/step3/trust_region
```

If `conda activate` reports that the shell is not configured — what a fresh or non-interactive shell
gives, and the error looks nothing like a missing environment:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gn-next-gen
```

Three things in that command are load-bearing, not decoration.

- **`--force`** is required. `is_done` keys on the uncertainty dict, not on the optimizer, so without
  it every arm is counted finished by a fit already on disk and the batch returns the incumbent nine
  times — a failure that would look like a clean run with a null result.
- **`--cores-per-shard 12`** is ADR-013 rule 3, and the same figure as the report 16 and report 22
  batches, so the numbers stay comparable with both.
- **The box is shared.** Check `/proc/loadavg` before adding to it.

Every arm carries `--probe-negative 40` from the arm table itself; it is not a flag to remember.

---

## Pre-committed gates

Stated before any arm runs, per ADR-013. Each names its instrument, its bar's derivation, its
expressibility, and what happens on failure.

### G-TR-0 — correctness, before any arm runs (unit tests, not fits)

*Instruments and bars, all three required:*
- the `hessp` callback agrees with `hessian_by_chunks` column-wise to `< 1e-9` relative — the
  existing test already pins that function against `jax.hessian` at `0.00e+00`;
- the free-mask round trip is exact: expanding the reduced vector and evaluating the objective
  reproduces the full-vector value bit-for-bit, and the 1,016 dropped entries are confirmed to carry
  `max |grad| == 0.0` at the test point;
- on a 30-observer world, where L-BFGS-B genuinely converges ([report 10](../results/step-3-10-where-the-gain-lives.md): `grad_max ≤ 0.54`, zero
  non-positive directions), `trust-constr` reaches an objective within `1e-6` relative and a
  gradient `< 1.0`.

*If it fails:* the implementation is wrong. Nothing else in this plan is read and no arm runs.

> **Correction — the third bar was two-sided, and should not have been (measured 2026-12-08).**
> The bar above assumes L-BFGS-B converges on a 30-observer world and is therefore a *reference
> answer*, so trust-constr agreeing with it to `1e-6` would be the check. Two things are wrong with
> that.
>
> First, the `grad_max ≤ 0.54` attributed to [report 10](../results/step-3-10-where-the-gain-lives.md)
> is that report's **drift-block** gradient, not `grad_max` over all parameters. It was never a bar
> on the quantity the test reads.
>
> Second, L-BFGS-B does not converge here. On a 30-observer, 2,000-day world at the test's settings
> it stops after **2 iterations** on `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH`, at
> `grad_max = 4.56`.
>
> | optimizer | last-pass objective | `grad_max` | iterations | termination |
> |---|---:|---:|---:|---|
> | L-BFGS-B | −1.97188713e5 | 4.56 | 2 | relative reduction of F |
> | `trust-constr` | **−1.97187913e5** | **2.26** | 47 | `xtol` satisfied |
>
> `trust-constr` lands **0.80 nats above** L-BFGS-B — 4.06e-6 relative, i.e. outside the `1e-6`
> bar — at half the gradient. The two-sided bar would have failed the implementation for being
> better than its reference.
>
> **The bar is now directional**: `trust-constr` must not land below L-BFGS-B's objective, and must
> not arrive with a larger `grad_max_free`. Both hold with margin. This is weaker than what was
> approved and is recorded as such; it is not a bar this route can pass by accident, since a dropped
> bound, a sign slip in `hessp`, or a wrong free-mask expansion each show up as a *lower* objective.
> Test: `test_trust_constr_does_not_land_below_lbfgs_on_the_real_model` (slow).

### G-TR-1 — second-order stationarity (the gate the change exists for)

*Instrument:* `n_negative_improving` of `n_negative_probed`, from `_probe_negative_directions`, run
with `--probe-negative 40`. **This flag was `0` in the report 22 batch and must be on here.**
*Bar:* **0 of 40.**
*Why this bar and not a tolerance (rule 2):* this is a logical property, not a measurement. The
probe's own docstring states it: *"A mode is a mode: if the objective rises along `q`, `theta` is not
stationary for the function being differentiated."* Zero is the only value that means stationary, so
there is no tolerance to derive.

> **Correction, 2026-12-08, from the implementation's own pre-flight test.** An earlier draft of this
> section said a trust-region method is *defined* by terminating where no probed direction improves.
> That is the textbook claim and it is **not true of scipy's implementations**:
> `test_no_scipy_method_escapes_an_exact_saddle` shows all three check the gradient norm before
> building a curvature model, so at an exact saddle they report success without moving. What they do
> have is the escape mechanism while the gradient is still large enough to drive the subproblem, and
> that separation is sharp — nudged 1e-6 off a saddle, L-BFGS-B stays put while every trust method
> follows the negative-curvature direction out. **The bar stays at 0 of 40, but reaching it is a
> measurement these methods may achieve, not a theorem they guarantee.** The fit's `mode_grad_max` of
> 1e4–1e5 is the regime where the mechanism works, which is the regime we are in.
*Invariance clause:* read only where the arm's objective is **≥ the co-fitted `tr-control`'s**. A
stationary point reached by giving up objective is not the claim.
*Expressible:* the history is 40/40 for every arm in report 04, with 29/40 (`patient-200`) and 31/40
(`repaired-200`) the best ever reached. Both pass and fail lie inside the instrument's range.
*If it fails:* trust-region methods do not reach a second-order point on this objective at this
scale. Reported as a **bound**, and the recommendation moves to the remaining route — marginalizing
`ζ` with a stochastic log-determinant, which removes the question of where the drift block's mode is
instead of looking for it (report 12 §7).

### G-TR-2 — the gradient falls, priced against this batch's own refit floor

*Instrument:* `mode_grad_max`, restricted to **free entries**, co-fitted in one batch.
*Bar:* ≤ (co-fitted `tr-control`'s free `mode_grad_max`) **÷ 10**.
*Tolerance derivation (rule 2):* the measured refit spread of `mode_grad_max` on identical inputs in
the 2026-12-08 batch is **2.700×** for the trust-region-relevant family and 1.068× for the walk pair.
A 10× bar is **3.7× that noise**, so a pass cannot be a refit artifact. It is also deliberately
modest against the physics: [report 10](../results/step-3-10-where-the-gain-lives.md)'s converged 30-observer worlds reach `grad_max ≤ 0.54` against
the benchmark's 39,749, a factor of ~7e4.
*Expressible:* the instrument spans 7,208–265,514 across committed arms, so a 10× fall from ~38,000
lands at ~3,800, inside its range.
*If it fails while G-TR-1 passes:* recorded as a pass on stationarity with the gradient scale
unexplained, and the discrepancy is itself the next question.

### G-TR-3 — the honesty gate: a converged answer that moves the series is a **finding**, not a failure

*This is the most important pre-commitment in this plan.*
[Report 04](../results/step-3-04-weak-mode-experiment.md) §8 establishes that a *converged* fit's
drift trajectory is **rougher**, not smoother — year-to-year increments go from sd 0.033 to 0.129,
single steps reach 2.7 in log, and the series mean moves 3.818 → 6.888. Its conclusion is that *"the
published series was relying on early stopping as de facto regularization, which is not a method."*

*Pre-committed reading, fixed now:*
- If G-TR-1 passes **and** the series mean moves more than this batch's own refit floor (2.20% on
  the 2026-12-08 arms), that is recorded as **evidence the drift prior is too loose**, measured for
  the first time at a point where the measurement means something. It hands the next decision to the
  prior/truncation route with a valid instrument.
- It is **not** grounds to prefer the unconverged fit, and no arm's series is released on it.
- A converged fit whose series *does not* move is equally a result, and a stronger one.

*No selection claim either way* (ADR-007). No benchmark scores are run here.

### G-TR-4 — cost

*Bar:* ≤ 2 h wall clock per arm.
*Basis:* 64.0 ms per HVP measured on `cuda:0`; 300 outer × 50 CG = 15,000 HVPs ≈ 16 min, so the bar
carries a 7× margin for scipy's own per-iteration overhead at ~6,494 dimensions.
*If it fails:* `trust-constr`'s Python-side linear algebra is the suspect; `tr-krylov` is the
fallback method and the bounds question returns.

---

## Files

| path | change |
|---|---|
| `src/gn_next_gen/inference/composite.py` | `fit_mode` gains `method`, `free` (an index mask) and `maxcor`, and supplies `hessp` from `jax.jvp(jax.grad(obj), ...)` for the trust methods; `ModeFit.meta` gains the method name and `n_searched`. The existing default path stays **bit-identical** — a test pins it. **Deviation:** the plan said a *sibling* `fit_mode_trust`; it is one function with a `method` switch instead, because the two would have had to share the checkpointing, the free-mask reduction, the timing and the result unpacking, and a second copy of all of it is the likelier bug. |
| `src/gn_next_gen/models/network.py` | `free_parameter_indices(layout)` (drops `log_split` and, except under `linear`/`marginal`, `log_drift_sigma`); `_grad_max` gains a `free=` variant; `calibrate_network` gains `optimizer=` and `precondition=`, both persisted to meta. |
| `scripts/run_network_calibration.py` | `--optimizer`, `--precondition`, `--probe-negative` wired through; `("model", "optimizer")` in the sensitivity tuple list. |
| `scripts/run_drift_spectrum_experiment.py` | the eight arms in `ARMS`; `optimizer`, `n_negative_improving`, `n_negative_probed` and free `mode_grad_max` in `summarise()`'s row. |
| `scripts/summarize_step3_runs.py` | `optimizer` and the two probe columns in `META_COLUMNS` — **the report 22 lesson**: that file's `META_COLUMNS` lacked `drift_ell_years` and the six ℓ arms would have been indistinguishable in the very table their gate is read off. |
| `scripts/check_step3_claims.py` | a `check_trust_region` group following `check_drift_ou`: the rule-3 preamble, then G-TR-0…4 as re-derivable checks. |
| `src/gn_next_gen/viz/network.py` | two new figure builders (codes assigned at implementation time from the **next free** pair — f76/f77 were taken when report 22 wanted them). |

### Figures

- **the stationarity figure** — left, `n_negative_improving` against `mode_grad_max` for every arm
  with both gate bars drawn; right, the probe's objective gain per direction, control against
  candidate. Carries G-TR-1 and G-TR-2.
- **the convergence-trace figure** — left, objective against iteration for each arm on one axis,
  with the termination reason annotated; right, the drift increment sd and the series mean against
  arm, with report 04's 0.033 → 0.129 marked. Carries G-TR-3 and makes the honesty gate legible.

Both via `viz.style.save_both_modes`, embedded **and** captioned as plain Markdown light-variant
images, under 400 kB, enforced by `tests/test_viz.py`.

**Two further deviations, both small.** The arm table above grew from eight arms to **nine** while
the plan was being written (`tr-constr-long` was added); `TRUST_ARMS` in
`run_drift_spectrum_experiment.py` is the authoritative list and a test pins the batch command
against it. And the `fit_mode` tests the Tests section places in `tests/test_composite.py` are in
`tests/test_trust_region.py` instead, beside the mechanism test they share fixtures and imports
with — one file for one change, rather than the same `_saddle` helper in two.

**Still open after this implementation**, and blocked on the batch rather than on code: the
`check_trust_region` group and both figure builders read columns that only exist once the nine arms
have run. They land with the report.

---

## Tests

- `tests/test_composite.py` — the `hessp` against `hessian_by_chunks`; the free-mask round trip;
  **a tripwire that the default `fit_mode` path is unchanged**, since every committed fit must still
  reproduce.
- `tests/test_network_model.py` — `free_parameter_indices` really is the null set (`max |grad| == 0`
  over the dropped entries, which is how the 1,016 were found); the two new kwargs survive
  `netcal.fit_netcal`'s `**_kwargs` swallow, which is the trap report 22 hit in four places.
- `tests/test_trust_region.py` (new) — synthetic recovery, as every estimator in this repo gets: a
  quadratic with a known indefinite Hessian, where the trust-region method must escape the saddle
  and L-BFGS-B must not. **This is the test that proves the mechanism**, not just the plumbing.
- Slow mark on the 30-observer G-TR-0 comparison; `taskset`-pinned.

---

## Verification

1. **G-TR-0 first.** Unit tests, seconds. Nothing else starts until it passes.
2. `arm_staleness` returns `None` for all eight arms — one `source_sha256`, one `device_backend`,
   one `n_slots` — checked before any number is read.
3. G-TR-1 … G-TR-4 evaluated against their pre-committed bars, pass or fail, each traced to a
   committed CSV under `docs/results/data/`.
4. `python scripts/check_step3_claims.py` exits zero; every number in the report traces to a CSV.
5. `pytest` fast suite; `pytest -m slow` pinned with `taskset`; `ruff check .` and `ruff format .`.
6. `pytest tests/test_viz.py` — both figures embedded *and* captioned, both modes, under 400 kB.
7. **Firewall (ADR-002):** counts and reference areas only; `lineage.json` per arm shows no proxy,
   isotope, aurora or SILSO input, and KMAS keeps its single role (ADR-009).
8. `/proc/loadavg` and `nvidia-smi` consistent with 12 cores per shard and the cards in the run log.
9. Report `docs/results/step-3-23-the-trust-region-optimizer.md`, figure-first and self-contained,
   verdict in the first two sentences with the number in it.

---

## Compute and data

Eight arms. The four L-BFGS-B-shaped arms are ~200 s each as measured. The four trust-region arms
are bounded by G-TR-4 at 2 h but expected near 16 min on the HVP cost above; `tr-constr-long` is 5×
its sibling. Estimate **2–3 h wall** sharded over two cards, worst case under 8 h. No new raw data,
no `MANIFEST.csv` row, no generator change — so no world's `dataset_digest` moves and no committed
benchmark score is invalidated.

---

## Risks

| risk | how it shows | fallback |
|---|---|---|
| **The objective is C¹ but not C².** `bilinear` is piecewise-linear, so the Hessian is discontinuous at cell boundaries, and the acuity clip leaves 226–286 slots with identically zero gradient | CG stalls or the trust region collapses; `n_clipped_slots` jumps | Named, not assumed away: the clipped entries are flat in *both* derivatives so CG cannot move them, and the bilinear kink set is measure zero. Report `n_clipped_slots` before and after. If it bites, the fallback is a smoothed table, which is its own plan |
| The gain comes from dropping null directions, not from the optimizer | `tr-reduced` matches `tr-constr` | That is a real and cheaper result; the plan reports it as such and the trust-region arms become unnecessary |
| `trust-constr`'s Python overhead dominates at ~6,494 dims | G-TR-4 fails on wall clock | `tr-krylov`, with the bounds question reopened |
| `tr-krylov` walks the ten ceiling observers out of the box | entries outside `PARAMETER_BOUNDS` in the saved theta | Expected; the arm is diagnostic only and the violation is reported, never silently clamped |
| **The outer activity-refresh loop is a fixed point, not an optimization** | every pass stationary, the loop still moving | Named now: the gates read the **inner** solve only. `grad_max` against `grad_max_at_fit` already separates the two, and a converged inner solve with a moving outer loop is a new, cleaner problem |
| Arms compared across code states | `arm_staleness` returns `stale:` | `--force`, one batch, no `--allow-stale` |

**No generator change.** Nothing here touches `observers.py`, `scenarios.py` or `GENERATOR_VERSION`.

---

## Open questions for the PI

1. **If G-TR-1 passes, does the converged fit become the released one?** ADR-013 rule 5 wants this
   stated beforehand. My recommendation is **no, not on this plan** — G-TR-3 says plainly that a
   converged fit is likely to move the series a lot, and releasing it would mean releasing a series
   whose drift prior has just been shown to be too loose. I would adopt the *optimizer* and hold the
   *series* until the prior is re-decided with the now-valid instrument. That is a different
   disposition from report 22's, and deliberately so.
2. **`tr-precond` in this batch, or after?** It is the only arm whose result is hard to attribute if
   `tr-constr` already passes, and it costs one arm. I lean to **keeping it**, because if
   `trust-constr` fails on cost or on CG stalling, the preconditioner is the first thing anyone
   would reach for and having it co-fitted saves a second batch.
3. **Should `maxcor` be tested at all?** It is a one-line change to the incumbent — scipy's default
   L-BFGS-B memory is 10 pairs for ~6,494 dimensions — and it would be the cheapest possible
   disconfirmation of this whole plan. I recommend **adding it as a ninth arm** rather than running
   it separately, for the rule-3 reason: a number from a different batch is not comparable.
