# Step 3 — logical audit of the twelve reports

*Renumbered 2026-12-13 — this report was **13**. The explainer became 01 and everything after it moved up one ([the map](step-3-00-reading-guide.md#the-renumbering-2026-12-13)).*

**Date:** 2026-12-03 · **Branch:** `step-3-marginal-scale` · **Scope:** every claim in
[02](step-3-02-results.md)–[13](step-3-13-the-marginal-scale.md) and the ten plans behind them,
read against each report's own tables and the committed CSVs under [`data/`](data/).

> **This audit re-measures nothing and changes no verdict.** Step 3 stays **Fail**. It checks
> whether the twelve reports say what they mean, agree with their own tables, and agree with each
> other — the failure mode a three-week sequence of documents that retract one another is most
> exposed to. **One finding (A1) blocked a number from being quoted** until a check was run; the
> check was run the same day and the number did not survive it. The rest
> are wrong as written and fixable in prose, or are rule-design notes.
>
> Each affected report carries a one-line dated correction banner pointing here. **No original
> prose was rewritten**, following the convention
> [03](step-3-03-global-network-calibration.md) set when the verification disagreed with it:
> *"Nothing in this document was edited to match."*

**Nineteen findings as first written; eighteen stand.** Severity: **A** needs a measurement before
the number is quoted again; **B–I** are wrong as written; **J–K** are gates that could not have
passed as specified; **L–N** are imported numbers and mechanics.

> **This audit has itself been corrected — see [Corrections to this audit](#corrections-to-this-audit).**
> **K2 is withdrawn** (the grid it assumed uniform is not), **K1 is restated** with different
> numbers, **E1's accounting is completed**, and **D1 turns out to understate itself** — a new **D2**.
> Every finding's status is tabulated there.

| | Finding | Where | What it costs |
|---|---|---|---|
| **A1** | The 112× sensitivity ordering rests on arms the committed CSV says are not comparable | 02 §3 | **The 112× and "`w` is the most consequential open choice"** — both withdrawn after the refit; the replacement is 1.6× |
| B1 | "Neither block helps alone" is false on one of the four worlds | 10 §1, 11, 08 | A phrase; the ridge reading survives |
| B2 | One world's nat gain attached to "all four worlds" | 11 | A phrase |
| C1 | The superseded Godambe pair (107×, 278,891×) quoted as current | 11 §8 | Two numbers |
| C2 | f55's caption says 4,294× where its table says 4,289× | 08 | A caption |
| D1 | The ridge removal's level comparison swaps its baseline | 07 §2 | "Roughly doubled" → +15% |
| E1 | Three ridges remove 1,013 drift parameters; the block falls by 1,053 | 07 §1 | 40 parameters unexplained |
| E2 | "The **free** vector now has 7,510 entries" — 7,510 is the full length | 07 §1 | A word or a number |
| F1 | The 58/42 real-vs-invented split does not follow from its own inputs | 09 §2 | A derived share, quoted onward two ways |
| G1 | One KS test, three critical values (0.074 / 0.092 / 0.11 / "near 0.09") | 10 §4, 02 §4 | Which bar the test is read against |
| G2 | "4.4× worse calibrated" is a ratio to its own critical value, not to CEA17 | 10 §4 | A factor of 1.8 in a comparison |
| H1 | A retracted rule re-read without a pointer to the retraction | 12 §3 | A revived "misspecification" |
| I1 | An inference its own successor removed, left unretracted | 08 §1 | A paragraph of evidence |
| J1 | A pre-committed bar set at the previous point estimate, with no tolerance | 11 §4 | A criterion recorded as failed that could not pass |
| K1 | T2 requires 3×; the grid can only express 1.00, 1.65, 2.72, 4.48 | 13 | The gate's reading, not its answer |
| K2 | "0.8 log-units away" on a grid spaced 0.5 | 13 | A number |
| L1 | A 30-observer number given as the real record's verdict | 02 §3, §5 | 0.161 vs 0.137, and a retracted 35% |
| L2 | "~5,100 drift parameters" matches no quantity in the corpus | 02 §4 | A number with no source |
| M1 | The marginal arm's "three of seven" imported into the optimizer route | 02 §1 | A statistic from a different experiment |
| N1–N7 | Mechanical defects, one of them a broken link | 04, 07, 08, 11, 12 | Fixed or flagged below |

---

## A1 — the 112× sensitivity ordering rests on arms the committed CSV says are not comparable

**This is the one finding that blocks a number.**

[02](step-3-02-results.md) §3 is the newest substantive claim in Step 3: that across five e-folds of
the declared drift scale the series mean moves **0.96%**, across the fingerprint weight's range it
moves **107%**, and so the unidentifiable parameter is the one that matters least — **by 112×**. The
section is explicit that this comparison is only legitimate because the two axes were put on one
footing:

> Until 2026-12-02 these two numbers were **not comparable**: the drift sweep had been re-measured
> on repaired fits and the fingerprint ablation had not, so a 1% repaired spread was being set
> against a 101% unrepaired one — which measures the repair, not the axis. The three fingerprint
> arms were therefore re-fitted with flags **byte-identical** to the drift sweep's […] and the two
> axes **share their centre point**.

It also states what the arms are: "post-repair but **pre-ridge-removal** (6,492-parameter drift
block, no sandwich)."

**`data/step3_sensitivity_ordering.csv` does not support that.** The three drift arms and the three
fingerprint arms split cleanly on six columns, and the split is not a property the fingerprint
weight could produce:

| column | `mu-5` / `repaired` / `mu-0` | `w-0` / `w-0.5` / `w-2` |
|---|---|---|
| `drift_model` | *empty* | `walk` |
| `layout_size` | *empty* | `7510` |
| `anchor_row` | *empty* | `507` |
| `has_theta` | `False` | `True` |
| `spectrum_n_nonpositive` | 604 / 636 / 616 | 168 / 231 / 139 |
| `spectrum_d_eff` | 4,920 / 4,905 / 4,943 | 4,066 / 4,049 / 4,323 |

The drift arms' `d_eff` and non-positive counts reproduce
[06](step-3-06-drift-spectrum.md) §2 **to the digit** — they are the pre-ridge-removal fits of
2026-11-27. The fingerprint arms carry a 3–4× lower non-positive count, a `d_eff` about 700 lower, a
persisted `theta`, and a recorded `layout_size = 7510`. All four are the **post**-ridge-removal
signature: [07](step-3-07-ridge-removal.md) reports `d_eff` 4,261 and `n_nonpositive` 143 after the
removal, and 7,510 is the post-removal vector length.

`scripts/run_sensitivity_ordering_experiment.py` pins the **flags** as a literal, deliberately, and
its docstring explains why ("if that module's flags ever change, these arms must *not* follow
silently"). It does not pin the **code state**, and the ridge removal landed between the two
families of fits.

**If that is what happened, §3 reproduces one level up exactly the non-comparability it was written
to remove** — and both of its conclusions rest on it: the 112× ordering, and the statement that
"`w` is now the most consequential open choice in the step" ([02](step-3-02-results.md) §3, §6
item 2). The nine arm means themselves are correct: every value in §3's table reproduces from the
CSV, and both spreads (0.96%, 107%) and their ratio (112×) follow from those values. **What is in
question is not the arithmetic but whether the two columns may be set beside each other.**

**The check that settles it.** Compare the two families' run directories under
`outputs/step3/drift_spectrum/` and `outputs/step3/sensitivity_ordering/`: the `meta.json`
provenance, `layout_size`, and whether `theta.npy` exists. If the code states differ, re-fit the
three `w` arms at the drift arms' state — or, better, re-fit all six at the current state, since
neither family is the released configuration. **Until then the 112× should not be quoted**, and the
f70 caption's claim that "the ringed marker is the *same fit* in both panels" needs the same check:
the shared centre point is `repaired-settled`, which belongs to the drift family.

Note what this does **not** touch. That the drift block still invents drift is supported
independently by [09](step-3-09-drift-recovery.md), [10](step-3-10-where-the-gain-lives.md) and
[12](step-3-12-the-ridge-at-scale.md), and nothing here disturbs it. It is the **ratio**, and the
ranking built on it, that needs the check.

### A1 resolved, 2026-12-03 — the refit, and what it changed

The check was run and the families' code states do differ, exactly as the `n_block` split implied.
All six arms were then refitted together: one commit, one semantic source digest, one device (two
A100s, 16 host cores pinned each), `maxiter 600`, `--no-correct`, with the centre point
`repaired-settled` refitted as part of the set rather than carried over. Every row of the
regenerated `data/step3_sensitivity_ordering.csv` carries `code_source_sha256` and
`device_backend`, and all six agree. Twenty minutes of wall time.

**The refit did not restore the ordering. It reversed what the ordering says:**

| axis | before (mixed states) | after (one state) |
|---|---|---|
| declared drift scale `μ_σ` | 6.9543 / 6.8881 / 6.9537 → **0.96%** | 7.3841 / 7.6800 / 4.5699 → **68%** |
| *the same axis inside `[−3, −1.5]`* (added 2026-12-04) | — | 8.0710 / 8.3674 / 7.6809 / 7.6268 → *9.71%, a bound* |
| *both axes re-read at the declared −3.4* (2026-12-04) | — | drift *59.90%*, fingerprint *136.05%*, ratio ***2.27×*** |
| fingerprint weight `w` | 3.7087 / 4.7388 / 6.8881 / 7.6849 → **107%** | 3.7212 / 4.6118 / 7.6800 / 7.3914 → **106%** |
| ratio | **112×** | **1.6×** |

The fingerprint axis barely moved; the drift axis moved by a factor of seventy. That asymmetry is
the diagnosis, not a surprise: the fingerprint arms were already at the post-removal state, so only
the drift arms changed model. And the change is the one the removal was *designed* to make. Before
it, `μ_σ` was a prior mean on a free `log σ_o` and the joint likelihood was exactly invariant under
(σ, ζ) → (cσ, ζ/c), so the sweep slid a prior along a ridge the fit escaped. After it, `_unpack`
pins `log σ_o` at `μ_σ`, so the sweep sets the per-year innovation sd itself, from `exp(−5)` to
`exp(0)`. The accompanying `d_eff` — **770 / 4,279 / 4,730** — shows the block going from almost
entirely prior-dominated to free.

**Three consequences, all booked:**

- The 112× and "`w` is the most consequential open choice" are **withdrawn**. The 3× gate on the
  drift spread is **not met** at 1.6×.
- The declared drift scale is **first-order for the series**, and
  [13](step-3-13-the-marginal-scale.md)'s finding therefore costs more rather than less: the
  marginal likelihood is confident and wrong about a parameter that moves the mean by a third.
- The drift spread is **resolvable**, which the retired one was not. The device floor was then
  measured *on this very fit* rather than inherited: the same arm refitted on CPU lands 6.70% away
  (7.6800 → 8.1949, `step3_device_probe.csv`,
  [05](step-3-05-verification.md#cpu-vs-gpu--measured-2026-12-03)). So 68% is about **10×** the
  floor and stands, while the old **0.96% sat below it** — a second reason that number carried more
  confidence than it had earned. (04's 0.5% was measured on the *pre-removal* fit and does not
  apply here; an earlier draft of this section quoted it as though it did.)

**Qualified 2026-12-04, without withdrawing anything** ([15](step-3-15-the-drift-scale.md)). A1
established that the two axes are comparable and that the drift axis is not flat. It did not ask
*which values* the drift axis was swept over, and that turns out to matter. The arms are
`μ_σ ∈ {−5, −2, 0}`, and [network.py:144](../../src/gn_next_gen/models/network.py#L144) records
that the source they trace to recommends −2 and calls −5 and 0 its two failure modes; at
`μ_σ = 0` an observer's threshold random-walks by a factor of **558** over forty years. Split on
A1's own convention, **−5 vs −2 is 4.01%** and **−2 vs 0 is 68.06%**: the 68% *is* the second leg.
Three arms were added at −3, −2.5 and −1.5 and fitted beside −2 at one code state and one device;
they span **9.71%**, and refitting one arm with nothing changed but the core count moves it
**9.28%**. Inside the defensible range, therefore, the drift axis is a **bound and not a
measurement** — which is a weaker statement than A1's and in the same direction. The 1.6× ratio,
the withdrawal of the 112× and the failed 3× gate are all unaffected: they are read off the
published sweep, which is unchanged.

**Re-read at the new centre, 2026-12-04** ([16](step-3-16-the-drift-shape.md) §2). The declared
scale moved to −3.4, which changes the model the 3× rule is read at, so the six arms were refitted
with the baseline there: drift **59.90%**, fingerprint **136.05%**, ratio **2.27×**. **The rule is
not met at either declared value**, so A1's conclusion — the two axes are the same order of
magnitude and the drift scale is not a footnote — holds at both. Both readings are retained and the
newer one governs the released configuration; the handling was fixed in the plan before the arms
ran, and is now [ADR-013](../06_decisions/ADR-013-gate-design-at-one-core-count.md) rule 5.

**What this finding cost, as a lesson rather than a number.** Nothing was wrong with the
arithmetic, the flags, or the care taken: `run_sensitivity_ordering_experiment.py` pinned the flags
as a literal *on purpose*, with a docstring explaining why. It pinned the one thing that cannot be
pinned by copying a list — the code. The guards added alongside this correction record a git SHA,
a docstring-insensitive digest of the fit path, and the device in every `lineage.json`, and refuse
to reuse an arm fitted at a different state.

---

## B — claims contradicted by their own tables

### B1 — "neither block helps on its own" is false on one of the four worlds

[10](step-3-10-where-the-gain-lives.md) §1 leads with "neither the level block nor the drift block
helps on its own — **each one alone makes the fit worse**", and its headline repeats it. Its own
table does not:

| world | levels alone | drift alone | interaction | gap |
|---|---:|---:|---:|---:|
| S7 20268122 | −445,040 | −2,048,411 | +3,640,120 | 1,146,669 |
| S7 20268123 | **+3,783,553** | −4,040,135 | +5,393,426 | 5,136,844 |
| S9 20268122 | −1,004,061 | −3,375,668 | +5,093,279 | 713,550 |
| S9 20268123 | −3,642,714 | −3,048,005 | +10,094,960 | 3,404,241 |

On S7/20268123 the level block alone gains **3.78 million nats**. The claim is repeated in
[11](step-3-11-the-ridge.md)'s short version ("on all four benchmark worlds neither block gains
anything alone") and in [08](step-3-08-benchmark-truth.md)'s second correction banner.

**The defensible claim, which supports the ridge reading just as well:** *drift alone is strongly
negative on all four worlds; levels alone is negative on three of four; and on all four the gain
lives overwhelmingly in the interaction.* The four row sums reproduce exactly, so the decomposition
itself is sound — it is the summary sentence that over-reaches.

### B2 — one world's gain attached to all four

[11](step-3-11-the-ridge.md)'s short version: "on all four benchmark worlds neither block gains
anything alone, and the whole **1,146,669**-nat gain is interaction." 1,146,669 is S7/20268122
alone; the four gaps are 1.15M, 5.14M, 0.71M and 3.40M. The sentence reads as though one number
described four worlds.

---

## C — stale numbers presented as current

### C1 — the superseded Godambe pair

[11](step-3-11-the-ridge.md) §8 justifies its floor sweep with: "this project has been burned by a
near-null denominator before — the Godambe correction read **107×** on one seed and **278,891×** on
its twin." Every other document, and the roadmap's claim ledger, give **75×** and **201,510×**.

The 107 / 278,891 pair is the **pre-fix** reading, recorded at
[`docs/plans/step-3-09-drift-recovery.md:242`](../plans/step-3-09-drift-recovery.md); line 252 of
that same plan records that *after the fix* the seeds read 75× and 201,510×. The published report in
[09](step-3-09-drift-recovery.md) §4 carries 75.0× and 201,510× in its table and its figure. So 11
§8 quotes a superseded pair as the current one. The sweep's justification is unaffected — the point
is that the ratio differed by three orders of magnitude between twin seeds, which is true of both
pairs.

### C2 — f55's caption disagrees with f55's table

[08](step-3-08-benchmark-truth.md) f55's caption: "both bars sit between 775× and **4,294×** the
noise expectation." Its own table, its verdict box, and every other document give **4,289×**.

4,294 is the **common-map** arm's ratio (5,136,892 / 1,196.2 = 4,294.5); 4,289 is the **profiled**
arm's (5,130,671 / 1,196.2 = 4,289.3). The caption does not say which arm it draws, so the two
figures read as a discrepancy rather than as two arms that agree to 0.1%.

---

## D1 — the ridge removal's level comparison swaps its baseline

[07](step-3-07-ridge-removal.md) §2's column headed "committed (pre-removal)" mixes two different
fits:

- `mean GN = 3.818` is the committed **GPU R1** — the *unrepaired* fit, from before the bounds fix;
- `n_nonpositive = 636`, `d_eff = 4,920` and `mode_grad_max = 20,039` are the drift spectrum's
  **`repaired`** arm, which reproduces in `data/step3_sensitivity_ordering.csv`.

The repaired fit's mean is **6.888** ([04](step-3-04-weak-mode-experiment.md), and the same CSV). So
the ridge removal's own effect on the level is **6.888 → 7.920, +15%** — not the "roughly doubled"
§2 reports. The doubling is the **repair**, measured two reports earlier in
[04](step-3-04-weak-mode-experiment.md), where it is correctly attributed.

The same substitution is in `scripts/run_sensitivity_ordering_experiment.py`'s docstring
("ridge removal 3.818 -> 7.920 +107%").

§2's governing caveat is unaffected and worth restating, because it is why this is a bookkeeping
error and not a wrong conclusion: the report declines to say which value is closer to the truth, on
the ground that the real record has no sealed truth to check against.

---

## E — parameter arithmetic that does not close

### E1 — forty parameters unaccounted for

[07](step-3-07-ridge-removal.md) §1 removes three ridges at 506 + 507 + 507 = **1,520** parameters.
Two of the three are drift-block parameters — R-drift's 506 `σ_o` and R-start's 507 first-slot `ζ`,
**1,013** — while R-split's 507 `log_split` sit in the level block. So the drift block should go
6,492 → **5,479**. The table says **5,439**.

### E2 — "the free vector now has 7,510 entries"

7,510 is the **full** vector length: 508 `log_threshold` + 508 `log_split` + 508 `log_drift_sigma` +
1 `log_kappa0` + 5,985 `zeta`, as tabulated in [02](step-3-02-results.md) §5 and recorded as
`layout_size = 7510` in `data/step3_sensitivity_ordering.csv`. It is the length *including* the
~1,520 entries the ridge removal pinned — which is the design the same section describes, pinning
"applied inside `_unpack` so the vector keeps full width". Removing 1,520 free parameters cannot
raise the free count from 7,507 to 7,510. Either "free" is the wrong word or the number is.

---

## F1 — the 58/42 split does not follow from its own inputs

[09](step-3-09-drift-recovery.md) §2:

> On S9 the fitted slope is 0.347, so of a true median range of 0.363 the fit returns about
> **0.126** as signal, while the residual scatter around that line has a median of **0.090**.
> Roughly **58% of the recovered trajectory is real and 42% is invented**.

0.126 + 0.090 = 0.216. The measured median recovered range, in the same report's §1 table, is
**0.1723**. The split adds a fitted *amplitude* to a residual *scatter* and normalizes by a total
that is neither of the measured quantities, so 58/42 is not a decomposition of the recovered
trajectory.

It is then carried onward two incompatible ways: "**42%** of a recovered trajectory is invented"
(§6) and "roughly **a third** signal by amplitude" (§2, two paragraphs later). The underlying
measurements — slope 0.347, partial ρ = 0.322, invented residual median 0.090 — all reproduce from
`data/step3_drift_recovery.csv` and are not in question. What should be reported is the attenuation
and the residual, each in its own units, without a share.

---

## G — one KS test, three critical values

### G1 — which bar is the test read against?

[10](step-3-10-where-the-gain-lives.md) §4 states the bar explicitly:

> The 5% critical KS distance for ~153 yearly values is `1.36/√153` ≈ **0.11**.

Its table's `× critical` column does not use 0.11. NetCal at `pit_ks` 0.324 is given as **4.4×**,
which implies a critical value of 0.074; CEA17 at 0.136 is given as **1.5×**, implying 0.092. Those
are exactly the two values [02](step-3-02-results.md) §4 tabulates per method. And
[02](step-3-02-results.md) §4's prose gives a third: "a critical value near **0.09**".

A method-specific critical value is defensible — it means the methods cover different numbers of
years, n ≈ 338 and n ≈ 219 for 0.074 and 0.092 — but then "~153 yearly values" is wrong, and the
single number in the prose is wrong for at least one method. One of the three has to go, and the
reports should say which n each method's bar is computed from.

### G2 — "4.4× worse calibrated" is not a comparison to CEA17

Same section: "NetCal […] being **4.4× worse calibrated**" sits in a sentence whose subject is the
comparison with CEA17 ("NetCal has the same CRPS as the best-calibrated method on the same
worlds […] while being 4.4× worse calibrated"). 4.4× is NetCal's distance over **its own** critical
value. Against CEA17 the ratio is 0.324 / 0.136 = **2.4×**.

The conclusion is unaffected — NetCal's PIT KS exceeds its own critical value and CEA17's does not
by much, which is the existence proof the section needs — but the stated factor is 1.8× larger than
the comparison the sentence makes.

---

## H1 — a retracted rule re-read without a pointer to the retraction

[12](step-3-12-the-ridge-at-scale.md) §3 applies `run_benchmark_truth.verdict`'s unchanged
≤ 10× / > 100× rule to the centred arm's S7 ratios and reports "**misspecification**"; f65's caption
says "every cell stays far above the 100× **misspecification floor** under both arms".

That reading of that statistic was **withdrawn on 2026-11-29**, two days before this report, in
[10](step-3-10-where-the-gain-lives.md) §3 — on the ground that the ratio is not interpretable at
non-stationary points. That is also §2 of **this same report**'s premise: "Every statistic in f64 is
defined at a non-stationary point."

Nothing numerical is wrong: the rule is reported for continuity, the section is explicit that
re-centring changes nothing about the diagnosis, and ADR-007 is invoked. What is missing is one
sentence saying the diagnosis the rule names **does not stand**, with a link to its withdrawal. A
reader who lands on 12 first takes "misspecification" as Step 3's reading, which it has not been
since 2026-11-29.

---

## I1 — an inference its own successor removed, left unretracted

[08](step-3-08-benchmark-truth.md) §1:

> **The world where both arms report clean convergence has the *larger* gap**, by a factor of 5.5.
> […] it points away from the optimizer reading, which would have predicted the gap to be largest
> where the optimizer struggled, not smallest.

[09](step-3-09-drift-recovery.md) §4, consequence 3, shows this is backwards and says so
explicitly: `CONVERGENCE: RELATIVE REDUCTION OF F` is a statement about step size, not about the
gradient, and seed 20268123 — the one that reported it — is *further* from a mode on all four
indicators. That report closes with "it removes that observation's force as evidence against the
optimizer reading."

08 carries **three** correction banners and none of them reaches this paragraph, which is still
present as an argument. The paragraph's own hedge ("with n = 2 worlds that is suggestive rather than
decisive") is the right instinct and does not go far enough: the direction of the inference, not its
strength, is what later work refuted.

---

## J1 — a pre-committed bar set at the previous point estimate

[11](step-3-11-the-ridge.md) §4's third criterion required the centred arm's "no-drift ratio" to
stay **at or below 4.94×**. 4.94× is the *measured point estimate* of the same statistic from
[10](step-3-10-where-the-gain-lives.md), with no tolerance attached — for a quantity the
intervention was known in advance to shift, because `d_eff` is not invariant under re-centring. The
report's own diagnosis says exactly that: Δ moved **+0.06%** and `d_eff` **−4.30%**, so the ratio
moved +4.2% through its denominator alone.

The arm returned 5.14× on 10 of 10 seeds and the criterion is booked as half-failed. The mechanism
is correctly identified, and the report says "it is not a reason to prefer the walk" — but a bar
pinned to a prior point estimate of a quantity the change provably moves is **unmeetable as
written**, and should be recorded that way rather than as a failure of the arm. The seed ranges
overlap almost entirely (3.45–6.17 against 3.65–6.43), which the report also notes.

## K — a gate whose resolution cannot express its own threshold

### K1 — T2 requires 3× from a grid spaced 0.5 in log σ

[13](step-3-13-the-marginal-scale.md)'s T2 requires "median `σ̂` on the drifting world **≥ 3×** the
drift-free world's" — that is, ≥ **1.10** in log σ. It is read off a **1-D grid spaced 0.5 apart in
log σ** (96 points over twelve cells, eight each; ten of the twelve peak on the single node
log σ = −2.0, the other two at −1.5 and −2.5).

The only ratios that grid can return are `exp(0.5k)`: **1.00, 1.65, 2.72, 4.48**. **3× is not
attainable.** The nearest expressible pass is 4.48×, two grid steps.

The measured **1.00×** is still the honest answer, and the route is genuinely closed: the peaks
coincide, which is the finding, and the report's strongest statement — the marginal likelihood is
"confident and wrong" — needs no threshold at all. But the gate is read as though it had a
continuous range, and a future version should either state the grid-expressible bar (one step,
1.65×) or be read off a finer grid.

### K2 — "0.8 log-units away" on a grid spaced 0.5

Same report, "What this means for Step 4": "the peak **13-60 nats** clear of the grid point
**0.8 log-units** away". 0.8 is not a multiple of the grid's 0.5 spacing, so it names no grid point.

---

## L–M — numbers imported across scales and experiments

### L1 — a 30-observer number given as the real record's verdict

[02](step-3-02-results.md) §5's per-block handoff table gives the real record's `zeta` block
(**5,985** parameters) the verdict: "Does not reach a mode; invents a median **0.161** of drift
range on a world whose truth is exactly 0.000; recovers only ~**35%** of real drift."

Those are two numbers from two different scales, and one of them is retracted by the report the
other comes from:

- **0.161** is the **30-observer** small-world walk arm
  ([10](step-3-10-where-the-gain-lives.md) §2). The ~355-observer benchmark walk invents **0.137**
  ([08](step-3-08-benchmark-truth.md) §3, [12](step-3-12-the-ridge-at-scale.md) §4).
- **35%** is the ~355-observer benchmark attenuation
  ([09](step-3-09-drift-recovery.md) §1) — and the same §2 that supplies 0.161 reports **92%**
  recovery at 30 observers and concludes the 35% "is, on this evidence, also a convergence artifact
  rather than a property of the model."

So one table row pairs a small-world number with a benchmark number, and with a figure its own
source calls an artifact. [02](step-3-02-results.md) §3 repeats 0.161 in a paragraph about the real
series ("it invents a median 0.161 of drift range on a world with none").

The row's **verdict** — `do not inherit` — is not in question; three independent arguments support
it. The two numbers beside it should be labelled with the scale each was measured at.

### L2 — "~5,100 drift parameters" matches no quantity in the corpus

[02](step-3-02-results.md) §4: "all **~5,100** drift parameters sit outside the covariance". The
measurement it cites — [09](step-3-09-drift-recovery.md) §5 and
`data/step3_coverage_with_drift.csv` — is **4,170**, on a benchmark world (4,525 indices with drift
minus 355 levels). The real record's post-removal block is **5,439** and `zeta` alone is **5,985**.
~5,100 is none of these. The roadmap's ledger and 09 both say 4,170.

### M1 — the marginal arm's "three of seven" imported into the optimizer route

[02](step-3-02-results.md) §1, route 1 ("More optimizer — L-BFGS-B, more passes, tighter `ftol`,
bounded and settled arms"): "Gradient stalls at 2×10⁴–2×10⁵; **three of seven cells** report
`CONVERGENCE: RELATIVE REDUCTION`".

The only "three of the seven" in the corpus is [13](step-3-13-the-marginal-scale.md)'s
**per-observer marginal** arm — seven fitted cells, stopped early, which failed for a bounds bug on
`log_drift_sigma` and are reported there as *not measured*. That is a different experiment from the
passes/`ftol`/bounded arms this row describes.

The nine arms this row's gradient range does come from
(`data/step3_sensitivity_ordering.csv`) report `ABNORMAL` or
`STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` and **no `CONVERGENCE` exit at all**. The point the
row makes is sound and is made elsewhere without the borrowed statistic: 09 §4 establishes that
L-BFGS-B's `CONVERGENCE` does not mean stationary, on a cell where it does appear.

---

## N — mechanical defects

- **N1 — fixed in this pass.** `docs/plans/step-3-08-benchmark-truth.md:13` linked to
  `../../../d0/amunozj/git_repos/GN_Next_Gen/docs/results/step-3-ridge-removal.md` — an absolute
  working-directory path rewritten as a relative one, which resolved nowhere. It was the **only**
  broken relative link in the twenty-two Step 3 documents. Now `../results/step-3-07-ridge-removal.md`.
- **N2 — fixed in this pass.** [02](step-3-02-results.md) read "Eleven reports and **3,562** lines". The eleven are
  **3,585** lines; 3,562 was carried over from
  [`docs/plans/step-3-02-results-and-handoff.md:192`](../plans/step-3-02-results-and-handoff.md)
  rather than measured at write time. A self-counting number cannot stay true, so the count is dropped.
- **N3.** [12](step-3-12-the-ridge-at-scale.md) §2: "It stopped *later* **everywhere** — more
  iterations on **three of four** cells." The two halves contradict each other in one sentence
  (S9/20268122 ran 2,428 iterations against the walk's 3,086). Wall time *is* longer on all four,
  by 1.8× to 29×, which is the defensible form and is what the rest of the paragraph uses.
- **N4.** Same §2: "The two cells where re-centring lowered `grad_max` **by more than 2×** are
  exactly the two where the walk terminated on its own convergence test." Only **one** cell exceeds
  2× — S9/20268123 at 6.75×. The other `CONVERGENCE` cell is S7/20268123 at **1.70×**, which the
  same report places *inside* the no-effect band and describes as "the generous seed". The lead
  survives as "both cells where re-centring lowered `grad_max` at all"; as written it is false
  against the report's own table.
- **N5.** [11](step-3-11-the-ridge.md): the walk's worst condition number is **339** in §1 and
  **338** in §3; re-centring is **31** in §1 and **34** in §3; so the headline reduction is **11×**
  in §1 and **10×** in §3's table. These are two different computations — §1 measured, §3 priced
  from the same matrix with `tilt = 0` as a control — and §3 says so. Neither says which is which at
  the point of use, and the 11× that travels into the roadmap and into
  [12](step-3-12-the-ridge-at-scale.md)'s title is §1's.
- **N6.** [04](step-3-04-weak-mode-experiment.md) f48's caption: "Only the probed arms appear; the
  four earliest predate the probe." The arm named `probe-200` is where the probe was introduced, and
  the arm table carries no per-arm rise count, so a reader cannot identify which four are excluded
  or check the "40/40 rise" annotation against anything.
- **N7.** [08](step-3-08-benchmark-truth.md) §3 reports the walk's invented-drift analysis on
  **n = 705** observers (both S7 seeds pooled, anchor excluded);
  [12](step-3-12-the-ridge-at-scale.md) §4 breaks the same walk arm out over **n = 574**
  (158+72+121+112+111). Neither says why the population differs, which matters because §4's table is
  a walk-against-centred comparison and the walk column is the one quoted elsewhere at 705.

---

## Corrections to this audit

**Dated 2026-12-03, written while the findings were being applied.** The convention this audit
invoked for the reports — a correction is recorded, not quietly folded in — applies to the audit
itself, and four items need it. Two of the nineteen findings were wrong, one was arithmetically
short, and one understated what it had found.

### K2 is withdrawn: the grid is not uniform

K2 said that *"the peak 13-60 nats clear of the grid point 0.8 log-units away"* names no point on a
grid spaced 0.5. **`data/step3_marginal_profile.csv` says the grid is not spaced 0.5.** Its nodes
are

```
[-6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.2]
```

so −1.2 **is** a node, exactly 0.8 log-units from the −2.0 peak. The sentence
[13](step-3-13-the-marginal-scale.md) wrote was correct, and the banner this audit added to that
report introduced an error into a clean document. The banner has been rewritten and K2 is withdrawn.
**The audit therefore stands at eighteen findings**, not nineteen.

### K1 stands, with a different reason and different numbers

K1's conclusion — T2's 3× was unreachable — survives, and the premise under it does not. "A 1-D grid
spaced 0.5", "the only ratios that grid can return are 1.00, 1.65, 2.72, 4.48" and "the nearest
expressible pass is 4.48×, two grid steps" are all wrong, because they assume a uniform grid.

The real constraint is the grid's **ceiling**. The drift-free median peak is log σ = −2.0 and the
highest node is −1.2, so the largest ratio expressible *from that baseline* is `exp(0.8)` =
**2.23×**, and the nearest expressible pass is **one** node, 1.65× at −1.5. 3× is unreachable, as
K1 said, but because the grid stops 0.8 above the baseline rather than because of its spacing. Note
that 3× is not unattainable in principle on this grid — −2.5 → −1.2 would give 3.67× — so the
statement has to be conditioned on where the drift-free arm actually peaked.

This is the finding that made the applying pass re-check every premise before editing, which is how
the next two were found.

### E1's arithmetic closes, and the audit's own accounting was short

E1 reported 1,013 drift-block parameters removed against a block falling by 1,053, and left 40
unexplained. **The 40 are the anchor's**, and the full accounting closes exactly. From
`drift_block_indices`, which excludes `documented | run_start | anchor_slot`, and from `meta.json`'s
`n_slots = 5985`, `anchor_slots = 39` and `break_opportunities = 5477`:

| | pre | post | removed |
|---|---:|---:|---:|
| free `log_drift_sigma` | 507 | 0 | **507** |
| `zeta` | 5,985 | 5,439 | **546** |
| **drift block** | **6,492** | **5,439** | **1,053** |

and 546 is a union rather than a sum: there are exactly **508** run starts (5,985 − 5,477) and the
anchor holds **39** slots, one of which is its own run start, so 508 + 38 = 546. The audit's 1,013
came from crediting R-drift with 506 instead of 507, R-start with 507 instead of 546, and omitting
the anchor's remaining 38 slots.

Two smaller corrections inside E1. R-drift removes **507**, not 506 — the free `log_drift_sigma`
block is 508 stations less the anchor's, which was already pinned at −50. And the audit said
"R-split's 507 `log_split` sit in the level block"; after the removal they sit in **neither** block,
because `level_block_indices` drops them for the same reason it drops the anchor's rows. Before the
removal the level block was 507 + 507 + 1 = **1,015**, and after it 508, which is where the other
507 of the 1,560 removed parameters went.

### D1 understated itself: the column mixes three fits, not two

D1 said [07](step-3-07-ridge-removal.md) §2's "committed (pre-removal)" column mixes two fits, and
attributed `n_nonpositive = 636`, `d_eff = 4,920` and `mode_grad_max = 20,039` to the `repaired` arm.
**`d_eff = 4,920` is not the `repaired` arm's.** `repaired` and `repaired-settled` both read
**4,905.2** — which is [06](step-3-06-drift-spectrum.md)'s headline and the figure it is quoted at —
while **4,920.0 is `mu-5`'s**. So the column mixed three fits: the unrepaired GPU R1's mean, the
repaired arm's curvature, and the `mu-5` arm's `d_eff`. Recorded here as **D2**, and fixed in place
along with D1.

### Status of each finding

| | finding | status |
|---|---|---|
| **A1** | the 112× rests on non-comparable arms | **Confirmed, and the refit overturned the claim.** `meta.json` settled the defect without any measurement: the drift arms record `n_block = 6492` and the fingerprint arms **5439**, and commit `aa83c6b` (2026-11-27 18:53) removed the ridges between the two families. All six arms were refitted 2026-12-03 at one code state on one device at `maxiter 600`; **the drift spread went from 0.96% to 68%** against the fingerprint weight's 106%, so the 112× is **withdrawn**, the 3× rule is **not met**, and the declared drift scale becomes a first-order decision — see [02](step-3-02-results.md) §3 |
| B1, B2 | the decomposition's summary over-reaches | Fixed in 10, 11, 08 and the ledger |
| C1, C2 | stale numbers as current | Fixed; the pre-fix pair is retained and labelled |
| **D1, D2** | §2's column mixes fits | Fixed; **D2 is new, found while applying D1** |
| E1, E2 | parameter arithmetic | Fixed, and the audit's own accounting corrected above |
| F1 | the 58/42 share | Withdrawn in 09 and the ledger; the measurements stand |
| G1, G2 | one KS bar for methods with different n | Fixed per method from `step3_coverage_diagnosis.csv`, which already carried `n_years` and `ks_critical` |
| H1 | a withdrawn diagnosis re-read | Fixed in 12 §3 and f65's caption |
| I1 | an inference its successor refuted | Fixed in 08 §1 |
| **J1** | a bar at a prior point estimate | Reclassified as a criterion defect; now [ADR-012](../06_decisions/ADR-012-gate-design.md) rule 2 |
| **K1** | a threshold the grid cannot express | **Restated above**; now ADR-012 rule 1 |
| **K2** | "0.8 log-units" names no grid point | **Withdrawn — the finding was wrong** |
| L1, L2 | numbers imported across scales | Fixed in 02 and the covdrift script |
| M1 | "three of seven" from another experiment | Fixed in 02; the nine arms report no `CONVERGENCE` exit at all |
| N1, N2 | a broken link, a self-counting line count | Fixed in the audit pass itself |
| N3–N7 | mechanical defects | Fixed in 04, 11, 12 |

## What this audit checked and did not find

Stated so the findings above are not read as a general indictment. Each of these was re-derived from
the committed CSVs in this session and reproduces:

| Checked | Result |
|---|---|
| [02](step-3-02-results.md) §4's covariance-drift table against `data/step3_covdrift_coverage.csv` and `step3_covdrift_cost.csv` | **Exact.** All eight pooled coverage rows, all eight deviations, both pass counts per method per arm, and all three cost ratios (1.83×, 1.45×, 1.06×) |
| [02](step-3-02-results.md) §3's nine arm means and both spreads against `data/step3_sensitivity_ordering.csv` | **Exact as published.** 0.96%, 107%, 112×, and the `mode_grad_max` range 19,712–378,965 all reproduced from the CSV of the day. A1 is about comparability, not arithmetic — which is why arithmetic alone could not catch it, and why the refit moved the numbers so far (68%, 106%, 1.6×) |
| [10](step-3-10-where-the-gain-lives.md) §1's 2×2 factorial | **All four row sums close** (levels + drift + interaction = gap) |
| [06](step-3-06-drift-spectrum.md) §7's T2 means | **Exact.** 2,643 → 986 from the four world shares |
| [08](step-3-08-benchmark-truth.md) §1's ratios | **Exact.** 775× and 4,289× from Δ and `d_eff/2`; the penalized-scale cross-check agrees to 0.05% as claimed |
| [09](step-3-09-drift-recovery.md) §4's rule re-reading | **Exact.** 775/75.0 = 10.3× and 4,289/201,510 = 0.02× |
| Relative links across all 22 documents | **One broken** (N1, fixed); the other 21 resolve |
| `docs/results/figures/step-3/` | **80 files, 40 figures, both modes each**, every one embedded and captioned in some report |

The three disagreements [02](step-3-02-results.md) §7 names between
[03](step-3-03-global-network-calibration.md) and [05](step-3-05-verification.md) — F2's 1682 vs
1660, F3's whole-record vs per-era anchor spread, F6's prose-median vs figure-mean — were re-read and
the verification's side is right in all three. They are **deliberately unreconciled** and already
documented as such; they are not counted among the nineteen.

## What should happen next

**All of it was done the same day.** Recorded here as written, with what each item became:

1. **Run A1's check** before the 112× or the fingerprint-weight ranking is used in the methods paper
   or in Step 4's plan. It is a directory comparison, not a refit, unless the comparison fails.
   → *The comparison failed, so the refit ran: six arms, one code state, one device, 20 min on two
   A100s. The 112× is withdrawn and §3 of [02](step-3-02-results.md) is rewritten.*
2. **Everything else is prose.** B–N can be corrected in place at the next edit of each report; the
   banners added today name them so a reader of one report alone is not misled meanwhile.
   → *Corrected in place; each banner is now a past-tense record of what changed.*
3. **Two rule-design notes for Step 4** (J1, K1): a pre-committed bar should not be a prior point
   estimate of a quantity the intervention moves, and a gate's threshold must be expressible at the
   resolution it will be read at. Both are cheap to honour and both cost a readable result here.
   → *Written up, with A1 as a third rule, in
   [ADR-012](../06_decisions/ADR-012-gate-design.md).*
4. **Three guards**, added because every one of these defects was findable mechanically:
   `lineage.json` now records a git SHA, a docstring-insensitive digest of the fit path, and the
   device (A1); `arm_done()` refuses to reuse an arm fitted at a different code state; and
   [`scripts/check_step3_claims.py`](../../scripts/check_step3_claims.py) re-derives this audit's
   verification table from the CSVs on every `pytest` run.

## Provenance

| | |
|---|---|
| Method | Every claim in 02–13 read against that report's own tables, then against the committed CSV it cites; cross-document numbers traced to the first report that published them |
| Sources | `docs/results/step-3-{01..12}-*.md`, `docs/plans/step-3-*.md`, `docs/results/data/step3_*.csv` (33 files), `docs/05_roadmap/README.md` |
| Changed by this audit | One broken link (N1) and one self-counting line count (N2). **No measurement, no refit, no verdict, and no original prose rewritten** |
| Not audited | The 1,122 lines of [03](step-3-03-global-network-calibration.md) §9's benchmark tables against `outputs/step2/scores/`, which are git-ignored and were verified independently in [05](step-3-05-verification.md) |
| Firewall | ADR-002 and ADR-003 respected: this audit reads documents and committed summary CSVs only |
