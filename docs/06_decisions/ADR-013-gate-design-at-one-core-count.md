# ADR-013: A pre-committed gate is expressible, tolerant, fitted at one code state — and at one core count

- Status: Accepted (2026-12-04, PI)
- Supersedes: [ADR-012](ADR-012-gate-design.md), whose three rules are carried forward unchanged in
  substance. It is superseded rather than amended because its rule-3 rationale cites three figures
  that are now all measured and all wrong by a wide margin, and because two further rules were
  earned after it was written.

## Context

ADR-012 was accepted on 2026-12-03 and was right. Within two days three things happened to the
numbers it was argued from, and two situations arose that its rules did not cover.

**Its rationale is stale, and in the direction that matters.** Rule 3 justified "one code state, one
device" with *"the mode of this model is device-dependent at the 0.5% level (R1's mean moved
3.8176 → 3.7994) while the drift-scale spread being measured is ~1%."* Both halves have since been
measured properly:

| quantity | ADR-012's rationale | measured | source |
|---|---:|---:|---|
| cross-device floor | 0.5% | **6.70%** | `step3_device_probe.csv` |
| drift-scale spread | ~1% | **68%** | `step3_sensitivity_ordering.csv` |
| same-device refit | — | **up to 9.28%** | `step3_drift_reproducibility.csv` |

The 0.5% was measured on the *pre-removal* fit and does not describe the current model. Anyone
reading ADR-012 to size a Step 4 gate would inherit a floor **13× too small**.

**And the floor it names is not the binding one.** Four arms refitted on the *same* device, with
nothing changed but the cores per shard, moved up to **9.28%** — larger than the cross-device
figure. A second pair at a fixed core count moved at most **3.24%**. The thread count changes the
reduction order in a parallel sum, which changes the floating-point result and so the path the
optimizer takes. A gate that clears the device floor and not the refit spread has cleared nothing.

**Two readings of one gate.** On 2026-12-04 the declared drift scale moved from −2.0 to −3.4
([14](../results/step-3-14-the-drift-scale.md)), which changes the model that the pre-committed 3×
ordering rule is read at. ADR-012 says nothing about what happens to a gate when the model moves
underneath it, and "re-read it and see" is not distinguishable from re-rolling unless the handling
is fixed in advance.

## Decision

A pre-committed gate in this project satisfies all five of the following, stated in the plan that
commits it. A gate that does not is recorded as a criterion defect rather than as a result about
whatever it was pointed at.

1. **Expressible.** The threshold must be attainable at the resolution and *within the bounds* of
   the instrument that will read it. A bar outside a grid's range, or finer than its spacing, is not
   a bar. Where a gate is read off a grid, the plan states the grid and the nearest expressible pass
   and fail. *(ADR-012 rule 1, unchanged.)*
2. **Tolerant, and never a prior point estimate.** A bar may not be set at a previously measured
   value of a quantity the intervention is expected to move, without a stated tolerance derived from
   that quantity's own spread. Where the mechanism of movement is known in advance — a denominator
   that is not invariant under the change — the gate is defined on the part that *is* invariant, or
   it is not a gate. *(ADR-012 rule 2, unchanged.)*
3. **One code state, one device, and one core count.** Arms compared to each other are fitted at one
   recorded `source_sha256`, one JAX backend, and **one cores-per-shard setting**; every run records
   the first two and the plan records the third. A comparison whose arms differ in any of them is
   reported as not comparable, whatever its arithmetic says.
4. **A spread clears the refit, not only the device.** Before a spread across arms is read as a
   measurement, it is compared against how far *one* arm moves when refitted with nothing changed.
   Below that, it is reported as a bound. The current figures are **3.24%** at a fixed core count
   and **9.28%** across core counts; both are larger than they look and the second is larger than
   the 6.70% cross-device floor.
5. **When the model moves under a gate, both readings survive.** If a declared value or any other
   model choice changes such that a pre-committed gate would be read at a different model, the plan
   states **beforehand** which reading governs and records that the earlier reading is retained, not
   withdrawn. Reports and the methods paper name the gate, both readings, and the value each was
   read at. "Authoritative" means *this is the reading that describes the configuration we release*
   — never *the earlier measurement did not happen*.

## Alternatives considered

- *Amend ADR-012 in place.* Rejected: the three stale figures are in its **argument**, and an
  argument silently corrected after the fact is the thing this project keeps finding in its own
  reports. A superseding ADR leaves both visible.
- *Loosen gates after the fact when they turn out unmeetable.* Still rejected, for ADR-012's reason:
  it cannot be told apart from fitting the bar to the answer. Rule 5 is not this — it covers a gate
  whose *model* changed, pre-commits the handling, and keeps both readings.
- *Pin the core count in code rather than in the plan.* Considered and not taken, consistent with
  ADR-012's decision not to assert code-state equality: the provenance is recorded and the violation
  is visible, and a hard refusal would block legitimate exploratory work.
- *Treat the 9.28% as a defect to fix rather than a floor to price.* The reduction order of a
  parallel sum is not a defect, and making it deterministic would cost more than the comparison is
  worth. Pricing it is the cheaper and more honest trade.

## Consequences

- Step 4's gates are written against this ADR, and its plan states each gate's instrument,
  resolution, tolerance, **and the core count its arms are fitted at**.
- The first application of rule 5 is already on record: the 3× ordering rule was read at μ = −2
  (1.56×, not met) and re-read at μ = −3.4 (2.27×, not met). Both readings stand; the second governs
  the released configuration. The rule fails at both values, so nothing turned on the choice —
  which is luck, not design, and is why rule 5 exists.
- `run_drift_spectrum_experiment.arm_staleness` continues to refuse an arm fitted at a different
  `source_sha256` unless `--allow-stale` is passed. It does **not** check the core count; rule 3
  therefore relies on the plan and the log until someone adds it.
- ADR-012's three reclassified Step 3 readings stand as reclassified.
