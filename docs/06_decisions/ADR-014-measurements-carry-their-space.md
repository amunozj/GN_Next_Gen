# ADR-014: A measurement that sets a model constant is reported in that constant's own space, with the conversion published beside it

- Status: Accepted (2026-12-04, PI)
- Relates to: [ADR-011](ADR-011-group-area-law.md) (the area law the conversion runs through),
  [ADR-013](ADR-013-gate-design-at-one-core-count.md) (which this does not supersede; that ADR is
  about gates, this one about units)

## Context

On 2026-12-04 `DRIFT_LOG_SIGMA_MEAN` was moved from −2.0 to −3.4 on the strength of
[report 14](../results/step-3-14-the-drift-scale.md), which measured observer drift from 1,506
overlapping observer pairs. The measurement was careful: three activity controls, a 48-variant
cut-off sweep, a bootstrap, an intercept checked against counting statistics, and a lineage audit of
its own code state. **It was also in the wrong units**, and none of that machinery could see it.

The model's `σ_o` is the innovation sd of an observer's **log acuity threshold**. The variogram
measures `log(Σcount_a) − log(Σcount_b)`: **log count**. They differ by `∂log k/∂log T`, the
detection table's own slope, which over the record's observers has a median of **0.253** and a range
of **0.03 to 1.2**. Applying it moves the answer by about a log-unit, and at the value that was
declared the model produces a variogram rise of 1.22× over thirteen years against the record's 2.82×
and a drift-free world's 1.07× — i.e. the declared value sat inside the region the data cannot
distinguish from no drift at all.

**Three things made it invisible, and each is the thing to fix.**

1. **The factor was known and uncomputed.** [`network.py:195`](../../src/gn_next_gen/models/network.py)
   had carried `|d log k / d log T| ~ 0.22` in a comment since before the measurement, used there to
   size a threshold shift. Nothing in `src/` or `scripts/` computed it, so nothing connected it.
2. **One name served both spaces.** `sigma_rms` and `mu_sigma` are what the estimator returns and
   `DRIFT_LOG_SIGMA_MEAN` is what they were compared to. The names are equally plausible for either
   quantity, so the comparison reads as correct at every point it appears.
3. **The synthetic check did not go through the pipeline.** Report 14's recovery tests used
   `simulate_pairs`, a toy that generates pair ratios directly. It bypasses detection, splitting,
   MNAR omission, day matching and graph construction — which is to say, it bypasses every stage
   where the units change. The estimator passed every test it was given and recovered **0.31–0.44**
   of the planted truth the first time it was run on a world the generator had drifted.

## Decision

A measurement taken to set or move a model constant satisfies all four of the following, stated in
the plan that commits it and in the report that publishes it.

1. **The space is named, in the name.** The reported quantity carries the space it is measured in
   where a reader cannot miss it — a module docstring, a column header, a report's own table heading.
   Where a measurement's natural space differs from the constant's, the two are never given the same
   name, and the report quotes both.
2. **The conversion is computed, not quoted.** Where a measurement and a constant live in different
   spaces, the Jacobian between them is **code in the package with a test**, evaluated at the
   population the measurement describes. A factor that exists only in a comment does not count, and
   a factor derived from a different object than the one the fit calls — a parametric law where the
   deployed table is empirical — is the derivative of the wrong thing.
3. **A scalar conversion is justified or abandoned.** The conversion's spread over the population is
   reported. Where it varies by more than its own median, the division is done per unit and pooled
   afterwards; a pooled measurement divided by a pooled derivative is published as an approximation
   or not at all.
4. **Synthetic recovery runs through the whole pipeline.** An estimator that will set a constant is
   tested on a world whose truth the generator planted, read through every stage the deployed
   estimator reads through, and against a **null** as well as a signal. A toy that reproduces the
   estimator's own algebra tests the algebra and nothing else.

## Alternatives considered

- *Rename the estimator's outputs across the corpus* (`sigma_rms` → `sigma_count_rms` in five
  committed CSVs and the reports that cite them). Right in principle and **deliberately not done
  yet**: it churns published tables and the claim checks that read them, for a benefit rule 1 mostly
  delivers through docstrings and headings. Recorded as a follow-up rather than quietly dropped.
- *Require every measurement to be taken in the model's own parameterization.* Rejected: the whole
  value of the pair variogram is that it writes down **no model** — no optimizer, no mode, no
  Hessian, nothing the identifiability ridge can touch. Forcing it into the model's space would cost
  exactly the independence that makes it worth having.
- *Treat this as a one-off slip and fix the number.* Rejected for the reason ADR-012 gives about
  gates: this project keeps finding the same class of defect, and a correction that does not name
  the class does not prevent the next one. The unused `~0.22` comment is the evidence that the
  knowledge was present and the connection was not.

## Consequences

- Report 14's §4 measurement stands and is relabelled `μ_count`; its §8 declaration is withdrawn.
  [Report 17](../results/step-3-17-the-drift-conversion.md) carries the conversion and the
  corrected reading.
- `DRIFT_LOG_SIGMA_MEAN` is **−2.5** since 2026-12-04, converted — and **provisional** since
  2026-12-05, when both of its routes' gates failed (below). It was −2.0 before, and −3.4 for
  part of that day. **Every Step 3 number on record was fitted at −2.0 or −3.4**; a run's
  `lineage.json` carries the digest that tells them apart.
- `models/detection_elasticity.py` exists and is tested; rule 2 is satisfied for this constant and
  for nothing else yet. Any other constant set from a measurement should be audited against rule 1.
- Rule 4 is the expensive one and it is the one that would have caught this. The drift ladder
  (S11/S12/S13, between S7's zero and S9's 1.75×) exists so that the next drift estimator has a
  world to be wrong on cheaply. **It earned its cost immediately**: run on 2026-12-05, it fails its
  own pre-committed gate in 7 of 8 arms, and shows that the inverse route's conversion factor is not
  a constant across the planted range — rule 3 answered against the route, on planted truth
  ([report 17](../results/step-3-17-the-drift-conversion.md) §5). Rule 4 is satisfied for the
  inverse route.
- **Rule 4 is open, not satisfied, for the forward route** (2026-12-05). Run on the same five
  planted worlds the forward matcher first recovered **0 of 8** rungs, reading "no drift resolvable"
  on 7 of them — and the cause was upstream of the estimator. Its noise model was wrong twice: the
  pair's counting noise was drawn as two *independent* Poisson terms, which measured on the days
  overstates the real floor by **2.8–3.1×** on the planted worlds and **3.8×** on the record, and
  there was no term at all for the white year-level variance that is **71%** of the record's own
  variogram intercept. Repaired, the route recovers **3 of 8** with its null restored, and on the
  real record it returns **−2.500 unchanged** ([report 17](../results/step-3-17-the-drift-conversion.md)
  §6). **This is rule 4 working as intended twice over**: the planted worlds found a defect in the
  estimator that the real record could not, because on the record the two halves of the error nearly
  cancel and the output looks right.
- **This ADR's own rule 4 earned its keep twice.** Report 17 §4 published a *direction* for the
  forward route's bias — "toward too little drift" — reasoned from the record's variogram intercept
  sitting just below Poisson. Measuring the floor on a planted world is what showed that the
  intercept is not the floor: 0.0048 against 0.0167. The sentence is withdrawn.
- **Follow-up, open:** the rename in alternative 1; an audit of the other model constants set from
  measurements rather than from priors; and a **composition control on the forward route**, which is
  what now stands between it and rule 4. The inverse route reads its slope under a fixed edge set or
  a fixed per-edge weighting; the forward matcher has no equivalent, and on one of the ladder's two
  realizations the uncontrolled pooled slope is flat while the planted drift quadruples — that
  realization fails all four rungs and the other passes three.
  [ADR-015](ADR-015-per-observer-drift-scale.md) is the other fallout, pre-committed before the
  result was seen.
