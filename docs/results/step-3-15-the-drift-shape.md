# Step 3 — The drift curve refitted, and the directional model fitted for the first time

> **Report 15 of 15 in the Step 3 sequence.** [14](step-3-14-the-drift-scale.md) measured the drift
> scale and moved the declared default from −2.0 to −3.4. That left two things open and created a
> third: the declared value had never been fitted, the arms that justified it were at a code state
> the declaration itself killed, and the PI asked whether drift is directional at all. This closes
> all three. Start from [the reading guide](step-3-00-reading-guide.md).

> ### ⚠ Correction, 2026-12-04 — the scale these arms are fitted at is wrong on units
>
> [14](step-3-14-the-drift-scale.md)'s −3.4 is a **count-space** measurement placed in a
> **threshold-space** constant; see that report's correction banner. Every reading here is at
> `μ = −3.4` and stays valid *as a reading at that value* — ADR-013 rule 5 — but it is no longer the
> value the model is expected to release at. §2's re-read of the 3× rule gains a third reading when
> the corrected scale lands. §4's refit-noise figures are about the optimizer and are **unaffected**.
>
> **§3's *"`c < 0` … the curvature is the wrong sign for a trend"* is contested, not withdrawn.**
> This banner first said it was withdrawn, on the reasoning that a concave `log k(log T)` bends the
> variogram down by itself. Measured, the detection table does the opposite: a pure unbounded walk
> pushed through it returns a curvature share of **+0.113** against the record's **−0.226**. But the
> *whole* pipeline can produce the negative sign — S9's planted truth is an unbounded walk and reads
> `c` between −0.64 and +0.09 — so the discriminant is not clean, and the table is not the reason.

**Verdict: the declared −3.4 is usable (G1 passes). The pre-committed 3× ordering rule is still
not met — 2.27× at the new centre against 1.6× at the old, so it fails at both declared values. And
the drift *shape* moves the series mean 101%, more than the drift *scale* does.**

| gate | bar | reading | outcome |
|---|---|---:|---|
| **G1** | `d_eff(−3.4) ≥ 0.80 × d_eff(−3)` = 2,701 | **2,805** | **Pass**, by 4% |
| **G2** | fingerprint spread ÷ drift spread ≥ 3× | **2.27×** | **Not met** — as at μ = −2, where it read 1.6× |

Thirteen arms, one code state (`source_sha256 b901fb3b41`), one device (`gpu`), one `n_slots`
(5,985), twelve cores per shard. Both gates were written into
[the plan](../plans/step-3-15-drift-shape.md) before any arm ran.

---

## 1. The cliff was an unmeasured gap

Before this run the `d_eff` curve had arms at −3 and −5 and **nothing between them** — and the
declaration had just been placed at −3.4, inside that gap. The drop from 3,376 to 778 across two
log-units looked like a cliff, and whether the declared value sat on the shoulder or had already
gone over it was the first thing this run had to settle.

| `μ_σ` | −5 | **−4** | **−3.5** | **−3.4** | −3 | −2.5 | −2 | −1.5 | 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d_eff` of 5,985 | 778 | **1,859** | **2,661** | **2,805** | 3,376 | 3,960 | 4,260 | 4,526 | 4,758 |
| mean GN | 7.562 | 7.133 | 8.382 | **7.734** | 8.004 | 8.096 | 7.704 | 7.780 | 4.837 |

**Filling the gap removes the cliff.** The decline is smooth and roughly linear in `μ_σ` between −4
and −2; there is no threshold anywhere, and the apparent one was an artifact of having measured at
two points two log-units apart. At the declared −3.4 the record still constrains **2,805 of 5,985**
drift slots beyond the prior — 47%, against 56% at −3. **G1 passes**, by 4%.

I should say plainly that I introduced the cliff reading myself, in the plan for this work, from the
three-point curve. It did not survive its own measurement.

![Two panels. Left, d_eff against the declared drift scale from -5 to 0, rising smoothly from 778 to 4,758 with no threshold, a dotted vertical line at the declared -3.4 where d_eff is 2,805, and a dashed green horizontal line at the pre-committed G1 bar of 2,701 just below it. Right, paired bars for the random walk and the linear trend at the same declared scale: mean GN 7.73 against 3.85, and d_eff 2,805 against 283.](figures/step-3/f75_drift_scale_v2_light.png)

**Figure f75** — left, the gate and how close it came: the declared value clears its bar but sits
only 4% above it, which is worth knowing before anyone treats −3.4 as comfortable. Right, the drift
shape at one declared scale, and the reason §3 below reports a bound rather than a conclusion: the
two bars differ in what they are allowed to express as well as in shape.

## 2. The ordering gate, re-read at the new centre

**PI decision, taken before the run:** re-read the 3× rule at μ = −3.4 and treat the new reading as
authoritative. I argued against it on the grounds that re-reading a gate after moving the model it
is read at cannot easily be told from re-rolling until it passes ([ADR-012](../06_decisions/ADR-012-gate-design.md)'s
rejected alternative). The PI decided otherwise, the bar and the arms were pre-committed before any
arm ran, and **the question turned out to be moot: the gate fails at the new centre too.**

| reading | drift spread | fingerprint spread | ratio | 3× rule |
|---|---:|---:|---:|---|
| at μ = −2 (published, [01](step-3-01-results.md) §3) | 68.06% | 106.39% | 1.56× | **not met** |
| at μ = −3.4 (authoritative for the released configuration) | **59.90%** | **136.05%** | **2.27×** | **not met** |

Both readings stand in the record. The new one governs the configuration we would release; the old
one remains the correct reading at the value declared at the time, and is not withdrawn. The methods
paper states that the gate was read at two declared values, with both results.

The ratio moved from 1.56× to 2.27× — closer to the bar but not over it, and the move is within the
range two refits of the same arms can produce (§4). **The conclusion is unchanged in substance:
the two sensitivity axes are the same order of magnitude, and the declared drift scale is not a
footnote beside the fingerprint weight.**

## 3. The directional model, fitted for the first time

The PI asked whether observer drift is random in either direction or always toward worse acuity. In
the model it is symmetric: the step is `σ·ζ·√gap` with `ζ ~ N(0,1)` and **no mean term**, so an
observer is as likely to improve as to deteriorate and the career-length figure quoted in
[14](step-3-14-the-drift-scale.md) §2 is a magnitude, not a direction.

The model carries the directional alternative as a registered drift shape — `linear`, one constant
rate per observer for life — and **across every `meta.json` under `outputs/` it had never been
fitted**: 14 `walk`, 4 `centred`, **0 `linear`**. Both reasons were defects fixed on 2026-12-04: it
was unreachable from the production runner, and a silent no-op under a declared-scale sweep because
it read the module constant instead of `static["drift_sigma"]`.

Two independent readings now exist and they point the same way.

**The model-free one.** A random walk gives `V(τ) = a + b·τ`; a per-observer constant rate gives
`V(τ) = a + c·τ²`. Fitting both over lags 1–13 on the real pairs returns **`c < 0`** under all three
activity controls (−10% of `V(13)` with a control on, −73% without), where a directional trend
requires `c > 0`. The curvature is the wrong sign for a trend, and sub-linear growth with the
saturation past lag 13 is what bounded wandering looks like.

**The fitted one, and it is not clean.** At the same declared scale:

| drift shape | mean GN | `d_eff` | free drift parameters |
|---|---:|---:|---:|
| `walk` (symmetric) | 7.734 | 2,805 | ~4,170 innovations |
| `linear` (directional) | **3.852** | **283** | ~506 trends |

The series mean moves **101%** between the two — more than the declared scale moves it (59.90%).
But the two blocks are **not the same size**: `drift_block_indices` returns the `zeta` slice for the
walk and the trend slice for `linear`, so the directional arm has roughly an eighth of the
parameters. This is a sensitivity to shape **and** flexibility together, and the drop in `d_eff`
from 2,805 to 283 says the linear block is largely prior-dominated rather than fitting the record.

**What may and may not be concluded.** [ADR-007](../06_decisions/ADR-007-benchmark-first-limiting-cases.md) requires benchmark scores before
any method is called better. There is no benchmark world with a directional truth — the generator
draws `rng.normal(0.0, σ·√gap)`, zero-mean, so every synthetic world drifts as a walk — and
`benchmark/projection.py` writes only the `zeta` slice, so projecting a known truth into a `linear`
layout would yield zero drift. **Synthetic recovery for the directional model does not exist**, and
until it does, this table bounds the question rather than settling it.

What can be said: **the drift shape is first-order for the series**, larger than the scale, and it
has never been validated. That is a Step 4 input, and the measured curvature is the only evidence
currently bearing on which shape is right.

## 4. How much of any of this is noise

Four arms were fitted twice more, giving a second refit pair beside the one
[14](step-3-14-the-drift-scale.md) §3 reported. The two pairs separate cleanly, and the separating
variable is the **core count**:

| pair | what differed | max | median |
|---|---|---:|---:|
| first | 16 → 12 cores per shard | **9.28%** | 4.80% |
| second | 12 → 12 cores, digest change only | **3.24%** | 1.42% |

*(`docs/results/data/step3_drift_reproducibility.csv`.)* Changing the thread count changes the
reduction order in the parallel sum, which changes the floating-point result and so the optimizer's
path. **At a fixed core count a refit moves an arm at most 3.24%; changing it costs up to 9.28%.**
Pin the core count for any comparison — this is a tighter rule than "one device" and it is new.

Against the same-core figure:

| span | arms | spread | against 3.24% |
|---|---|---:|---:|
| `μ_σ ∈ [−4, −3]` | 4 | **17.51%** | 5.4× — **resolvable** |
| `μ_σ ∈ [−3, −1.5]` | 4 | 5.09% | 1.6× — a bound |

So the declared scale's effect is **not** uniformly a bound, as [14](step-3-14-the-drift-scale.md)
§3 concluded from the −3…−1.5 arms alone. It is a bound in the middle of the range and resolvable
at the low end, which is exactly where `d_eff` is changing fastest and where the declaration now
sits. **[14](step-3-14-the-drift-scale.md) §3's "a bound, not a measurement" holds for the range it
was measured over and does not extend to [−4, −3].**

## 5. What this does not touch

- **Step 3 stays Fail.** Every arm here is unconverged — `mode_grad_max` runs 7,208 to 265,514
  against a small-world bar of 1.0 — and all thirteen are sensitivities, not released series.
- **The mode.** No attempt is made on it; five routes remain closed.
- **The two unmeasured criteria.** `NetCal-H` (0 of **51** cells — the 102 written here was the
  job size, not the cell count) and A21's plumbing gap are untouched. **`NetCal-H` was measured the
  same day**, [16](step-3-16-the-godambe-correction.md).

## 6. Reproducing this

```bash
python scripts/run_drift_spectrum_experiment.py \
  --arms mu-5 mu-4 mu-3.5 repaired-settled mu-3 mu-2.5 mu-2 mu-1.5 mu-0 \
         w-0 w-0.5 w-2 linear-3.4 \
  --force --gpus 1 2 --cores-per-shard 12 --out outputs/step3/drift_scale_v2
python scripts/summarize_step3_runs.py --roots outputs/step3/drift_scale_v2 \
  --out docs/results/data/step3_drift_scale_v2.csv
python scripts/make_step3_drift_reproducibility.py
python scripts/make_step3_drift_scale_v2_figure.py
python scripts/check_step3_claims.py
```

| file | what |
|---|---|
| `docs/results/data/step3_drift_scale_v2.csv` | the thirteen arms, with digest, device, `drift_model` and `d_eff` |
| `docs/results/data/step3_drift_reproducibility.csv` | both refit pairs |
