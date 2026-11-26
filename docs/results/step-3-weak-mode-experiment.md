# Step 3 — why a released series' ensemble is wider than the series

**Status:** measured, 2026-11-26. Four fits of R1, one per hypothesis, nothing else changed.
**Verdict:** the defect is understood and only partly fixed. **Do not re-run the benchmark cells yet.**

Step 3's f36 shows the Debrecen-anchored release with a 2-sigma band that, after 1930, is wider
than the series it surrounds. §8 of [the Step 3 report](step-3-global-network-calibration.md) says
that band is a property of the Godambe sandwich and not of the Sun. This note is the measurement
behind that sentence, and the record of one hypothesis of mine that turned out to be wrong.

## What was measured

Four fits of the *same* run — R1, Debrecen 21–23, 508 observers, 1610–2026 — differing only in how
`inference/composite.py` treats the curvature directions the likelihood does not constrain.
Reproduce with `python scripts/run_weak_mode_experiment.py --arms --jobs 4 --report`; the numbers
below are [`step3_weak_mode_arms.csv`](data/step3_weak_mode_arms.csv).

| arm | what it isolates | mean GN | obs. with sd(log k) > 1 | max | rel. sd 1950+ | rel. sd 1750–1900 |
|---|---|---|---|---|---|---|
| committed R1 (GPU) | the published fit | 3.8176 | 263 | 825 | 1.398 | 0.229 |
| `keep-200` | the same, on the CPU | 3.7994 | 110 | 192 | 1.026 | 0.240 |
| `keep-1000` | 5× the bootstrap | 3.7994 | 139 | 208 | 1.044 | 0.241 |
| `prior-200` | weak modes projected out | 3.7994 | **47** | 100 | **0.699** | 0.242 |
| `dominated-200` | a wider cut for "weak" | 3.7994 | **42** | 100 | **0.690** | 0.226 |

"rel. sd" is the mean ensemble sd over the mean series, so **1.0 means the interval is as wide as
the quantity it brackets**.

![Left: ensemble sd over mean against year on a log axis for four arms; all four sit near 0.2 through the 18th and 19th centuries and climb above 1.0 after 1950, the two projected arms topping out near 0.8 and the two kept arms above 1.0. Right: survival curves of per-observer sd of log k; the projected arms fall away earlier but all four carry a tail past 100.](figures/step-3/f48_weak_modes_light.png)

**Figure f48** — The defect, and what each treatment does to it. Left: the released series'
own interval is a fifth of the series through the 18th and 19th centuries and then **climbs to the
size of the series after 1950** — the era with the most observers, the densest overlap, and the
anchor itself, which is the opposite of where a correction should widen. Projecting the weak modes
out lowers that plateau but does not remove it. Right: the tail is the whole story — a handful of
observers carry sd(log k) past 100, which is a factor of e¹⁰⁰ and not a wide interval but a broken
one. **No arm has yet produced an ensemble that could be published.**

## What each arm settles

**It is not the GPU.** Moving to the CPU cuts the worst inflation 17× (62,531 → 3,726) and more than
halves the blown-up observers, so the GPU made it worse — but the modern interval is still the size
of the signal. Worth recording separately: **the mode itself moves 0.5% between devices**, 3.8176 →
3.7994, so R1's published mean is device-dependent at that level. The two anchorings still agree to
2.5%, so no conclusion in §8 changes.

**It is not bootstrap noise.** Five times the resamples moves nothing (median inflation 7.99 → 8.22,
relative sd 1.026 → 1.044) and is slightly worse, which is noise. This was predictable and is worth
stating as a rule: every resampled score is a weighted sum of the per-year block scores, so the meat
has **rank at most the number of year blocks (417)** however many resamples are drawn, inside a
**1,015-dimensional** parameter block (507 thresholds, 507 splits, κ₀). Raising `--n-bootstrap`
cannot fill a subspace the block structure cannot see.

**Projecting the weak modes out is a real improvement and not a fix.** 271 of the 1,015 directions
have **non-positive curvature** — the optimizer did not arrive at a minimum along them — and the
default inverts them through `pinv` at machine `rcond` and then squares them. Removing them from the
bread and restoring the prior's own width cuts the blown-up observers 110 → 47 and the modern
interval 1.03 → 0.70. It is still 0.70.

**The hypothesis that failed.** I expected the residual to be nearly-flat *positive* directions
passing the 1e-8 ratio test — R1's smallest positive eigenvalue is 2.8×10⁻⁷ of its largest, two
orders above the cut — and cutting instead at `λ < q'H_prior q` (equivalently, wherever the
likelihood's own curvature is negative) should have swept them up. It does not: only **302**
directions are prior-dominated against 271 already weak, 31 more, and the arm moves 47 → 42
observers and 0.699 → 0.690. **The remaining width is not coming from prior-dominated directions.**

Also recorded because it cost a cycle: restoring the prior curvature *into* the bread rather than
projecting out gives median inflation **408** against the default's 8.0. A flat direction is where
the score scatters most, so inverting a small prior curvature and squaring it through the sandwich
multiplies the blow-up. "Projected out **and then** restored" is an order, not a phrase.

## What is left, and the one thing worth trying next

The arms have eliminated the device, the resample count, and two readings of the weak-mode recipe.
What survives is the rank argument above: **a 1,015-dimensional meat cannot be estimated from 417
blocks**, and no treatment of the bread repairs a meat that was never estimable.

The config already names the knob — `params.uncertainty.block: year` — and shortening the block is
the direct attack, because the block count *is* the rank ceiling. The constraint on how short is
Step 1's measured autocorrelation (f07): a 13-day transit trough and a 27-day recurrence bump, so a
block has to outlast roughly a month for the terms in it to be exchangeable. Quarters give ~1,670
blocks and months ~5,000, both above 1,015. **This is a PI decision, not a numerical one** — a
shorter block asserts something about where the pairwise terms decorrelate — which is why it is
written here rather than tried.

Two alternatives if that is unattractive: shrink the meat toward a structured target, or drop the
split rate from the covariance block, since §5 already measured `d log k / d log T ≈ −0.24` and
calls the pair jointly weakly identified. Both reduce the dimension rather than raise the rank.

## It reaches the benchmark cells too

The arms above are all R1, but the defect is not confined to the real-data runs.
Across the 51 `NetCal` benchmark cells: **41 of 51** show the non-positive-curvature
signature, the median cell has **282** weak directions in a covariance block of
about **827**, and the benchmark's `n_bootstrap: 100` caps the meat's rank at
**99** of those 827 — a worse ratio than R1's 199 of 1,015. Median inflation
across cells runs **1.95 to 68.95**.

That matters for one acceptance criterion and no other. The point scores — cRMSE,
bias, amplitude slope, reach, Maunder level, acuity recovery — read the mode and
are untouched. The **coverage criterion reads the covariance**, so f33 and every
number in it wait on this.

## What this does not change

Every committed number stands. `weak_mode_policy` defaults to `keep`, so `godambe_correction`
behaves exactly as it did; no benchmark cell, no score and no published series has moved. The arms
live in git-ignored `outputs/step3/weak_mode/`; only the summary CSV and f48 are committed.

And the ensemble defect does not touch the means: all four arms agree on 3.7994, because
`n_bootstrap` and the weak-mode policy enter only after the mode is fit. **f36's means are usable
and its bands are not**, which is what §8 now says.
