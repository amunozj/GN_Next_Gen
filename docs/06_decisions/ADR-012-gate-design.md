# ADR-012: A pre-committed gate must be expressible, tolerant, and fitted at one code state

- Status: **Superseded by [ADR-013](ADR-013-gate-design-at-one-core-count.md) (2026-12-04)**;
  accepted 2026-12-03, PI. The three rules below are carried forward unchanged in substance. What
  did not survive is the *rationale* for rule 3: it cites a 0.5% device floor and a ~1% drift
  spread, both since measured at 6.70% and 68%, and it does not know that a same-device refit moves
  an arm up to 9.28% -- larger than the device floor it argues from. ADR-013 corrects those figures
  and adds two rules: a spread must clear the refit, and a gate whose model moves keeps both
  readings. **This text is left exactly as accepted**, because an argument quietly corrected after
  the fact is the defect this project keeps finding in its own reports.
- Context: Step 3 pre-committed its gates, which is the practice ADR-007 asks for, and three of them
  then returned readings that could not have come out any other way. The
  [logical audit](../results/step-3-13-logical-audit.md) findings J1, K1 and A1 are the three, and
  none of them is a mistake about the science — each is a gate that was unanswerable as written, so
  the measurement it gated was spent for nothing.
  - **J1.** [10](../results/step-3-10-the-ridge.md) §4 required the centred arm's no-drift ratio to
    stay "at or below 4.94×". 4.94× was the *measured point estimate* of that same statistic from
    the previous report, with no tolerance, for a ratio whose denominator `d_eff` is provably not
    invariant under the very re-centring being tested. The arm returned 5.14× on 10 of 10 seeds, and
    the report's own diagnosis shows why: Δ moved +0.06% and `d_eff` −4.30%, so the ratio moved
    +4.2% through its denominator alone. The seed ranges overlap almost entirely, 3.45–6.17 against
    3.65–6.43. It was booked as a half-failure of the arm; it was a defect of the criterion.
  - **K1.** [12](../results/step-3-12-the-marginal-scale.md)'s T2 required a median `σ̂` ratio
    **≥ 3×**, read off a grid whose nodes are `[-6, -5, -4, -3, -2.5, -2, -1.5, -1.2]`. From the
    drift-free median peak at −2.0 the grid's ceiling at −1.2 is 0.8 log-units away, so the largest
    ratio expressible from that baseline is `exp(0.8)` = 2.23×. **3× was unreachable whatever the
    objective did.** The route is closed on other grounds and the finding stands; the threshold
    still measured nothing.
  - **A1.** The 112× sensitivity ordering set three arms fitted 2026-11-27 beside three fitted
    2026-12-02. The ridge removal landed between them, unconditionally, so one family carried a
    6,492-parameter drift block and the other 5,439. The flags were byte-identical and were pinned
    as a literal on purpose, which is exactly why review did not catch it: **flag equality is not
    model equality when the model can change without a flag.** `lineage.json` recorded the release,
    the seed and the Python version, and not the code. The six arms were refitted at one code state
    on 2026-12-03 and **the conclusion did not survive**: the drift spread read 68% rather than
    0.96%, against the fingerprint weight's 106%, so the ordering it supported is withdrawn. This is
    the case for the rule at its strongest — the defect was not a loss of precision, it was a
    published claim with the wrong sign of emphasis.
- Decision: A pre-committed gate in this project satisfies all three of the following, stated in the
  plan that commits it, and a gate that does not is recorded as a criterion defect rather than as a
  result about whatever it was pointed at.
  1. **Expressible.** The threshold must be attainable at the resolution and *within the bounds* of
     the instrument that will read it. A bar outside a grid's range, or finer than its spacing, is
     not a bar. Where a gate is read off a grid, the plan states the grid and the nearest
     expressible pass and fail.
  2. **Tolerant, and never a prior point estimate.** A bar may not be set at a previously measured
     value of a quantity the intervention is expected to move, without a stated tolerance derived
     from that quantity's own spread across seeds. Where the mechanism of movement is known in
     advance — a denominator that is not invariant under the change — the gate is defined on the
     part that *is* invariant, or it is not a gate.
  3. **One code state, one device.** Arms compared to each other must be fitted at one recorded code
     state and one device, and every run records both. `lineage.json` carries the commit, the
     dirty flag and a `source_sha256` over `src/` and `scripts/`, because the commit alone cannot
     describe a fit made from a working tree; it also carries the JAX backend and
     `CUDA_VISIBLE_DEVICES`, because the mode of this model is device-dependent at the 0.5% level
     (R1's mean moved 3.8176 → 3.7994) while the drift-scale spread being measured is ~1%. A
     comparison whose arms differ in either is reported as not comparable, whatever its arithmetic
     says.
- Alternatives considered:
  - *Loosen gates after the fact when they turn out unmeetable* — this is the failure ADR-007 exists
    to prevent, and it cannot be told apart from fitting the bar to the answer.
  - *Refuse to fit from a dirty tree* — would force a commit in order to measure, which is worse
    than the rule it replaces; the source digest pins the state exactly instead.
  - *Assert in code that a comparison's arms share a code state* — considered and deliberately not
    taken (PI, 2026-12-03). The provenance is recorded and the staleness is reported, so the
    violation is visible; a hard refusal would block legitimate exploratory comparisons.
- Consequences: Step 4's gates must be written against this ADR, and its plan states each gate's
  instrument and resolution alongside its threshold. `run_drift_spectrum_experiment.arm_staleness`
  refuses to reuse an arm fitted at a different `source_sha256` unless `--allow-stale` is passed, so
  the default behaviour is a refit rather than a silent mismatch; that costs compute during
  development and is the intended trade. Three Step 3 readings are reclassified as criterion
  defects: 10 §4's third criterion, 12's T2 threshold, and the 112× ordering — the last of which,
once refitted under rule 3, returned **1.6×** against a 3× bar and so fails the gate it had
appeared to clear by a wide margin.
