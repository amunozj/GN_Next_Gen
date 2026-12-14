# Architecture decision records

Decisions are numbered and never rewritten; supersede them with a new ADR (template:
[../templates/adr.md](../templates/adr.md)).

| ADR | Decision |
|---|---|
| [001](ADR-001-stack-jax-numpyro-conda.md) | Python + JAX/NumPyro; conda envs, GPU default (WSL2/Linux), CPU variant |
| [002](ADR-002-two-variants-and-firewall.md) | Sunspot-only and proxy-informed variants; data-lineage firewall |
| [003](ADR-003-reference-equivalent-target.md) | Estimand = reference-equivalent count; no SILSO in calibration. **Anchor amended by 009: two epochs, not one** |
| [004](ADR-004-data-scope.md) | Counts + partial metadata + occasional blanket statements; no drawings/positions |
| [005](ADR-005-legacy-as-text-snapshot.md) | Legacy code as read-only text snapshot in `legacy/` |
| [006](ADR-006-data-immutability-and-storage.md) | `data/raw` immutable, plain git, checksum manifest. **Amended by 010** for correction releases |
| [007](ADR-007-benchmark-first-limiting-cases.md) | Blind benchmark before claims; existing methods as limiting cases |
| [008](ADR-008-deliverables.md) | Full GN series as posterior ensemble + methods paper; MM calibrated, not the focus |
| [009](ADR-009-reference-survey-and-anchored-epochs.md) | Reference = five per-survey catalogues (native areas); two co-equal anchors: Debrecen 21–23, RGO 15–19 |
| [010](ADR-010-in-place-release-supersession.md) | A correction release may supersede its predecessor in place, if every release's source artifact is retained and regenerable. **Amends 006** |
| [011](ADR-011-group-area-law.md) | Group areas are Weibull + log-normal, calibrated upstream and not refitted; the log-normal component depends on activity level |
| [012](ADR-012-gate-design.md) | A pre-committed gate must be expressible at its instrument's resolution, carry a tolerance rather than a prior point estimate, and compare arms fitted at one code state and device. **Builds on 007** · **superseded by 013** |
| [013](ADR-013-gate-design-at-one-core-count.md) | 012's three rules, with its rationale corrected — the device floor is 6.70% and not 0.5% — plus two more: a spread must clear the **same-device refit** (up to 9.28%, larger than the device floor), and a gate whose model moves keeps **both** readings with the governing one named in advance. **Supersedes 012** |
| [014](ADR-014-measurements-carry-their-space.md) | A measurement taken to set a model constant is reported in **that constant's own space**, with the Jacobian between them computed in the package and tested — not quoted in a comment — done **per unit** where it varies, and validated on a planted world read through the **whole** pipeline, against a null as well as a signal. **Accepted 2026-12-04**, after `DRIFT_LOG_SIGMA_MEAN` was moved on a count-space measurement of a threshold-space quantity |
| [015](ADR-015-per-observer-drift-scale.md) | **Proposed, not accepted.** The drift scale becomes **per observer**, drawn from a population prior, instead of one declared scalar — proposed because the detection table's elasticity runs **0.03 to 1.2**, so a population homogeneous in threshold space cannot be homogeneous in the count space the data see. Written because the PI pre-committed to writing it if the forward route's gate failed, which it did (0 of 8 rungs). **Blocked on identifiability**: the `(σ, ζ)` ridge is exact in the scalar case and a per-observer version must first be shown to pass a drift-free null. **Weakened the same day**: the forward matcher's noise model was 3.8× wrong on the real record, repairing it took the ladder to 3 of 8 without touching the model, and the misses that remain split by realization — a composition artifact, not a parameterization |
| [016](ADR-016-linear-step-drift-and-a-run-parameter-clip.md) | **Proposed.** The drift step may be declared in **MSH per √year** rather than in log MSH — `σ_o = σ_lin / max(T_o, floor)`, so every observer gets its own scale as a **deterministic function of a parameter already in the vector**, with nothing new to fit and the `(σ, ζ)` ridge still closed. Answers 015's motivation by a mechanism 015 did not consider, and **does not unblock 015**, which asks for a *fitted* per-observer scale. Also makes the **acuity clip a run parameter** and moves its default ceiling **500 → 200 MSH**: it binds on nothing in the record (R1's coarsest observer is 205 MSH) but costs representability on the benchmark, so the generator's tolerance rises **1% → 5%** and the ~3% of planted truth now out of reach in the scored worlds is stated rather than absorbed |
