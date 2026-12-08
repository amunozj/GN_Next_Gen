# Step 3 — out-of-band plan: earn the declared drift scale

- Raised: 2026-12-04, out of band against `step-3-marginal-scale`
- Decided: PI, 2026-12-04 — *"earn it: measure, then declare"*
- Changes behaviour, so it gets a plan (CLAUDE.md): a new config sweep, a new
  measurement module, and a change to what the lineage digest covers.

## Why

Step 3's re-run and Step 4's plan are both blocked on one decision: the declared
drift scale `μ_σ`. The ridge removal pinned `log σ_o` at the declared value, so it
is the model now rather than a prior the fit can slide along, and three routes to
identifying it from the calibration likelihood have closed
([12](../results/step-3-12-the-marginal-scale.md), T2 = 1.00×).

Scoping it turned up two things that reframed the decision.

**The 68% spans values the cited source rejects.** `network.py:144` records that
Uto (2023) *"recommends −2; −5 over-shrinks real change and 0 is unstable"*, and
`configs/step3_network.yaml` annotated its own two-point sweep **"Uto's two
failure modes"**. The sweep therefore measured the distance between two rejected
settings: the −5 → −2 leg moves the series **4.01%**, the −2 → 0 leg **68.06%**.
In career terms the top end is absurd — at `μ_σ = 0` an observer's threshold
random-walks by a factor of **558** over forty years, against 2.4 at −2. No arm
existed anywhere between −3 and −1.5.

**The declared value has no sunspot basis.** Uto is a psychometrics simulation on
essay raters. The benchmark worlds' own `drift_sigma ~ |N(0.08, 0.04)|` has no
stated basis in real data either. The `increment_sd` column is not evidence — it
runs 0.033 → 0.140 across weak-mode policies *at the same declared scale*, so it
measures the optimizer's stopping point. Nothing in the project had measured
observer drift on the Sun.

## What was done

1. **Resolve the curve inside the defensible range.** Added `−3.0, −2.5, −1.5` to
   the `drift_prior` sweep in `configs/step3_network.yaml` and three arms to
   `scripts/run_drift_spectrum_experiment.py`, fitted beside the existing −2 at
   one code state and one device.
2. **Measure the scale directly, from pairs rather than from a fit.**
   `src/gn_next_gen/graph/drift_variogram.py` plus
   `scripts/measure_observer_overlap_drift.py`.

   Two observers watching the same Sun on the same days give a count ratio that
   cancels the Sun, and the variogram of that ratio against year lag separates
   drift from noise *by shape*:

   ```
   V(tau) = 2 sigma_white^2 + 2 sigma^2 * tau
   ```

   Noise sets the intercept, drift sets the slope, so sampling error — however
   large — cannot be mistaken for drift. No optimizer, no mode, no Hessian, and
   nothing the identifiability ridge can touch: the ridge is a property of the
   joint objective and this never writes one down.

   Three activity covariates are run and all three reported, because two
   observers with different thresholds respond differently to the cycle
   (ADR-011) and that signal could manufacture a slope: `none`, the record's own
   yearly median daily count, and the reference surveys' area-based activity
   level. **KMAS is used once** — observer counts here, so it supplies no areas
   (ADR-009).

3. **Synthetic recovery before the real record.** `tests/test_drift_variogram.py`
   requires the estimator to return a known `σ`, to return ~0 from pure white
   noise, and to return ~0 from an 11-year activity cycle once controlled.

## What it cost to get right

**The provenance defect recurred, from my own hand.** Writing
`drift_variogram.py` while the four arms were running gave them **three**
different `source_sha256` values: `src/gn_next_gen` is in the fit-path scope
wholesale, so creating and then reformatting an analysis module mid-sweep split
one comparison across three recorded code states — the exact defect A1 was about.

Fixed twice over: the module is added to `_FIT_PATH_EXCLUDED` (nothing in the fit
imports it, proved by moving it aside and showing the digest *identical*, and
pinned by `test_a_measurement_module_is_not_part_of_the_fit`, which also walks
the fit path's ASTs to assert no in-scope file imports it), and all four arms
were refitted at one settled state. The general hazard is now written into
`lineage.py`: **write the module first, or fit first; do not interleave.**

## What it found

Written up in [report 14](../results/step-3-14-the-drift-scale.md); the two results in one line
each.

1. **The 68% is the span of a sweep, not of a defensible range.** The −5 → −2 leg moves 4.01% and
   the −2 → 0 leg 68.06%, and the second leg *is* the published spread. Four arms inside
   `[−3, −1.5]` span **9.71%**, while refitting one arm with nothing changed but the core count
   moves it **9.28%** — so inside the defensible range the declared scale's effect is an upper
   bound. The `μ = −2` null arm reproduced to 0.013%, which is what makes that reading safe.
2. **`μ_σ = −3.42`**, 95% CI [−3.46, −3.38], σ = 0.0327 per √year, from 1,506 overlapping pairs and
   40,299 edge-years. The two activity controls agree to 0.004 while sharing no inputs; all 48
   cut-off variants land in [−3.83, −3.24]. The declared −2 is **4.1× larger**, a factor of 17 in
   variance.

**The declaration:** `DRIFT_LOG_SIGMA_MEAN` moves −2.0 → **−3.4**, in `models/network.py` and
`configs/step3_network.yaml`, with `DRIFT_LOG_SIGMA_MEASURED = −3.42` recorded beside it. Nothing is
retro-fitted — every Step 3 number on record was fitted at −2 and the digests tell them apart. The
`drift_prior` sweep gains −3.5 and −2.0 so the new default is bracketed by fitted points, and three
tuples in `run_drift_spectrum_experiment.py` that named `repaired-settled` as the −2 centre of a
sweep now name `mu-2`, because the baseline moved under them.

**The limitation that governs how far this generalises:** the kept edge-years have an interquartile
range of **1983–2000** and only **2.3%** fall before 1900, so declaring the value for 1610–present
is an extrapolation. Common-mode drift also cancels in a pair ratio and stays unidentified. Both are
in the report's §5 and in the constant's own docstring.

**Two further code defects found and fixed beyond the two scoped:** `benchmark/projection.py` read
the module constant where the fit reads `static["drift_sigma"]`, so a non-default declared scale
would have broken the round trip; and `--help` on the production runner crashed on an unescaped `%`.

## Verification

- Synthetic recovery passes before the estimator touches the record.
- The four arms agree on `n_block`, `layout_size`, `source_sha256` and
  `device_backend`; refitting `μ = −2` at a new digest reproduces the old mean,
  which is a null test on the provenance machinery itself.
- `check_step3_claims.py` re-derives the leg decomposition, the career-walk
  conversion and the measured bound.
- Fast suite, slow suite pinned, `ruff check`, `ruff format`, `test_viz.py`.
- Firewall: counts and reference areas only; KMAS's single role recorded in
  `lineage_overlap_drift.json`.

All of it ran. `check_step3_claims.py` grew from 90 to **120** checks, all passing, including the
leg decomposition, the career-walk conversion, the bound, the reproducibility and the epoch
coverage. The two figures (f72, f73) are embedded and captioned, both modes, under 400 kB.

## Out of scope

- Step 3's **Fail** verdict, and any attempt to reach a mode.
- Re-reading the 3× ordering gate as passing — it was read and failed at 1.6×,
  and ADR-012 is explicit that loosening a gate afterwards "cannot be told apart
  from fitting the bar to the answer".
- The co-equal-ensemble treatment of the scale (the ADR-009 anchor pattern),
  revisited at Step 4.
