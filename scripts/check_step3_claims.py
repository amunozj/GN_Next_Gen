#!/usr/bin/env python
"""Re-derive Step 3's quoted numbers from the committed CSVs, and fail if they moved.

**Why this exists.** The [logical audit](../docs/results/step-3-14-logical-audit.md) read every
claim in twelve reports against their own tables and found eighteen defects, several of which were
a number quoted in prose that its own CSV contradicted: a caption reading 4,294x where the table
said 4,289x, a "58% real / 42% invented" split that did not follow from its inputs, one KS critical
value standing in for four methods that cover different spans, a parameter count that did not close.
Every one of those was findable by arithmetic alone, and none of them was found for three weeks,
because the arithmetic lived in a session rather than in a file.

So the audit's own verification table is a script. It checks *identities* -- sums that must close,
ratios that must reproduce from their parts, bars that must equal ``1.36/sqrt(n)`` -- rather than
re-stating literals, except where a literal is the published claim and its drifting is the thing to
catch. Run it after editing a Step 3 report, and in CI via ``tests/test_step3_claims.py``.

Usage::

    python scripts/check_step3_claims.py          # one line per check
    python scripts/check_step3_claims.py --quiet   # only failures

Exit status is 1 if any check fails, so it can gate a commit.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"

#: Relative tolerance for a number quoted to four significant figures.
TOL = 5e-4


class Checks:
    """Collects results so one failure does not hide the rest."""

    def __init__(self) -> None:
        self.rows: list[tuple[bool, str, str]] = []

    def record(self, ok: bool, name: str, detail: str = "") -> None:
        self.rows.append((bool(ok), name, detail))

    def close(self, name: str, got: float, want: float, *, tol: float = TOL) -> None:
        """An identity: ``got`` must equal ``want`` to ``tol`` relative."""
        scale = max(abs(want), 1e-12)
        ok = abs(got - want) / scale <= tol
        self.record(ok, name, f"got {got:.6g}, want {want:.6g}")

    def report(self, *, quiet: bool = False) -> int:
        failed = [r for r in self.rows if not r[0]]
        for ok, name, detail in self.rows:
            if quiet and ok:
                continue
            print(f"{'ok  ' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
        print(f"\n{len(self.rows) - len(failed)} of {len(self.rows)} checks pass")
        return 1 if failed else 0


def check_parameter_counts(c: Checks) -> None:
    """E1/E2: the ridge removal's arithmetic has to close exactly.

    It did not for five days: three ridges were reported as removing 1,013
    drift-block parameters against a block that fell by 1,053, and the 40 in
    between were the anchor's slots.
    """
    n_slots, anchor_slots, break_opportunities = 5985, 39, 5477
    run_starts = n_slots - break_opportunities
    c.close("E1 run starts are one per station", run_starts, 508)
    zeta_excluded = run_starts + (anchor_slots - 1)
    c.close("E1 excluded zeta is run_start union anchor_slot", zeta_excluded, 546)
    c.close("E1 drift block before = 5,985 zeta + 507 sigma", 5985 + 507, 6492)
    c.close("E1 drift block after = 5,985 - 546", n_slots - zeta_excluded, 5439)
    c.close("E1 drift block falls by 507 + 546", 507 + zeta_excluded, 6492 - 5439)
    c.close("E1 level block before = 507 + 507 + 1", 507 + 507 + 1, 1015)
    c.close("E1 level block after = 507 + 1", 507 + 1, 508)
    c.close("E1 free parameters 7,507 -> 5,947", (6492 + 1015) - (5439 + 508), 1560)
    c.close("E2 the vector is wider than the free count", 508 * 3 + 1 + 5985, 7510)


def check_gain_factorial(c: Checks) -> None:
    """B1/B2: the decomposition closes, and the summary must not over-reach."""
    frame = pd.read_csv(DATA / "step3_gain_blocks.csv")
    wide = frame.pivot_table(index=["scenario", "seed"], columns="block", values="gain")
    gaps = frame.groupby(["scenario", "seed"])["gap"].first()
    for key, row in wide.iterrows():
        total = row["levels_only"] + row["drift_only"] + row["interaction"]
        c.close(f"B1 factorial closes on {key[0]}/{key[1]}", total, gaps[key])
    # The claim the audit corrected, as a property rather than a sentence.
    c.record(
        bool((wide["drift_only"] < 0).all()),
        "B1 drift alone is negative on all four worlds",
    )
    c.record(
        int((wide["levels_only"] < 0).sum()) == 3,
        "B1 levels alone is negative on three of four, not four",
        f"{int((wide['levels_only'] < 0).sum())} of {len(wide)} negative",
    )
    c.record(
        bool((wide["interaction"] > 0).all()),
        "B1 the gain is in the interaction on all four",
    )
    c.record(
        gaps.nunique() == 4,
        "B2 the four worlds have four different gaps",
        ", ".join(f"{v:,.0f}" for v in gaps),
    )


def check_benchmark_ratios(c: Checks) -> None:
    """C2 and 08 §1: the published ratios come from Delta and d_eff/2."""
    frame = pd.read_csv(DATA / "step3_benchmark_truth.csv").set_index(["scenario", "seed"])
    for key, row in frame.iterrows():
        c.close(
            f"07 ratio_profiled reproduces on {key[0]}/{key[1]}",
            row["delta_profiled"] / (row["d_eff"] / 2.0),
            row["ratio_profiled"],
        )
    s7 = frame.loc[("S7", 20268123)]
    c.close("C2 f55's profiled bar is 4,289x", s7["ratio_profiled"], 4289.3, tol=1e-4)
    c.close("C2 the common-map arm is 4,294x", s7["ratio_common"], 4294.5, tol=1e-4)
    c.record(
        abs(s7["ratio_common"] / s7["ratio_profiled"] - 1) < 2e-3,
        "C2 the two arms agree to 0.1%, so the caption's 4,294 was an arm and not an error",
    )
    c.close(
        "07 775x on the other seed", frame.loc[("S7", 20268122), "ratio_profiled"], 775.1, tol=1e-4
    )


def check_godambe(c: Checks) -> None:
    """C1: the published Godambe pair is 75x and 201,510x, not the pre-fix pair."""
    path = DATA / "step3_godambe.csv"
    if not path.is_file():
        c.record(True, "C1 skipped: no step3_godambe.csv")
        return
    frame = pd.read_csv(path)
    column = next((x for x in frame.columns if "ratio" in x or "inflation" in x), None)
    if column is None:
        c.record(True, f"C1 skipped: no ratio column in {list(frame.columns)}")
        return
    values = sorted(frame[column].dropna())
    c.record(
        not any(abs(v - 107.0) < 1.0 or abs(v - 278891.0) < 10.0 for v in values),
        "C1 the pre-fix 107x / 278,891x pair is not what the CSV carries",
        f"{[f'{v:.3g}' for v in values]}",
    )


def check_coverage_bars(c: Checks) -> None:
    """G1/G2: the KS bar is 1.36/sqrt(n) and n is per method."""
    frame = pd.read_csv(DATA / "step3_coverage_diagnosis.csv").set_index("method")
    for method, row in frame.iterrows():
        c.close(
            f"G1 {method}'s critical value is 1.36/sqrt(n)",
            1.36 / math.sqrt(row["n_years"]),
            row["ks_critical"],
        )
        if math.isnan(row["pit_ks"]):
            # naive-mean and naive-median score no PIT: they emit a point, not a
            # predictive distribution, so there is no ratio to reproduce.
            c.record(
                math.isnan(row["pit_over_critical"]),
                f"G1 {method} has no PIT, so no x-critical is quoted",
            )
            continue
        c.close(
            f"G1 {method}'s x-critical reproduces",
            row["pit_ks"] / row["ks_critical"],
            row["pit_over_critical"],
        )
    c.record(
        frame["ks_critical"].nunique() > 1,
        "G1 the bar genuinely differs by method, so one quoted value was wrong",
        f"{frame['ks_critical'].nunique()} distinct bars",
    )
    netcal, cea17 = frame.loc["NetCal"], frame.loc["CEA17"]
    c.close("G2 NetCal against CEA17 is 2.4x", netcal["pit_ks"] / cea17["pit_ks"], 2.386, tol=2e-3)
    c.close("G2 NetCal against its own bar is 4.4x", netcal["pit_over_critical"], 4.40, tol=2e-3)


def check_covdrift(c: Checks) -> None:
    """02 §4: the covariance-drift re-score's cost ratios."""
    frame = pd.read_csv(DATA / "step3_covdrift_cost.csv")
    widths = frame[frame["metric"] == "interval_width_90"]
    for _, row in widths.iterrows():
        c.close(
            f"01 {row['method']} width ratio reproduces",
            row["after"] / row["before"],
            row["ratio_after_over_before"],
        )
    coverage = pd.read_csv(DATA / "step3_covdrift_coverage.csv")
    for column, nominal in (
        ("empirical_before", "deviation_before"),
        ("empirical_after", "deviation_after"),
    ):
        got = (coverage[column] - coverage["nominal"]).to_numpy()
        c.record(
            bool(abs(got - coverage[nominal].to_numpy()).max() < 1e-9),
            f"01 covdrift {column} deviations reproduce",
        )


def check_covariance_pair(c: Checks) -> None:
    """20: the contrast read off one job, and the control that reads it.

    The identities here are a shape, not a value: every ``t`` reproduces from its
    own mean and standard error, the point-error rows do **not** resolve (no
    covariance block can move a point estimate), and every interval row does.
    """
    cost = pd.read_csv(DATA / "step3_covpair_cost.csv")
    for _, row in cost.iterrows():
        c.close(
            f"20 {row['method']} {row['metric']} ratio reproduces",
            row["drift"] / row["levels"],
            row["ratio_drift_over_levels"],
        )

    coverage = pd.read_csv(DATA / "step3_covpair_coverage.csv")
    for empirical, deviation, passes in (
        ("empirical_levels", "deviation_levels", "passes_levels"),
        ("empirical_drift", "deviation_drift", "passes_drift"),
    ):
        got = (coverage[empirical] - coverage["nominal"]).to_numpy()
        c.record(
            bool(abs(got - coverage[deviation].to_numpy()).max() < 1e-9),
            f"20 covpair {empirical} deviations reproduce",
        )
        c.record(
            bool(((coverage[deviation].abs() <= 0.10).to_numpy() == coverage[passes]).all()),
            f"20 covpair {passes} is the 0.10 bar applied",
        )

    paired = pd.read_csv(DATA / "step3_covpair_paired.csv")
    c.record(
        bool((paired["n_worlds"] == 30).all()),
        "20 every contrast is paired over the 30 pooled worlds",
        f"{sorted(set(paired['n_worlds']))}",
    )
    for _, row in paired.iterrows():
        c.close(
            f"20 t reproduces for {row['metric']} on {row['contrast'][:18]}",
            row["mean_difference"] / row["standard_error"],
            row["t"],
        )
        c.record(
            bool(row["resolves"]) == bool(abs(row["t"]) > 2.0),
            f"20 resolves follows |t| > 2 for {row['metric']}",
        )

    controls = paired[paired["metric"].isin(("crmse_yearly", "bias_yearly"))]
    c.record(
        not controls["resolves"].any(),
        "20 no point-estimate contrast resolves -- the control holds",
        f"max |t| {controls['t'].abs().max():.2f}",
    )
    intervals = paired[paired["metric"].str.startswith(("coverage", "interval", "crps"))]
    c.record(
        bool(intervals["resolves"].all()),
        "20 every interval contrast resolves on both readings",
        f"min |t| {intervals['t'].abs().min():.2f}",
    )

    one_job = paired[paired["contrast"].str.startswith("drift block")].set_index("metric")
    cross = paired[paired["contrast"].str.startswith("same arm")].set_index("metric")
    shared = sorted(set(one_job.index) & set(cross.index) - {"crmse_yearly", "bias_yearly"})
    c.record(
        all((one_job.loc[m, "t"] > 0) == (cross.loc[m, "t"] > 0) for m in shared),
        "20 the clean contrast and the published one agree in sign",
        f"on {len(shared)} shared interval metrics",
    )


def check_drift_recovery(c: Checks) -> None:
    """F1: the share was not a decomposition, and must not come back."""
    frame = pd.read_csv(DATA / "step3_drift_recovery.csv").set_index("scenario")
    s9 = frame.loc["S9"]
    c.close("F1 attenuation slope is 0.347", s9["attenuation"], 0.3473, tol=2e-3)
    c.close(
        "F1 invented residual median is 0.090", s9["invented_residual_median"], 0.0896, tol=2e-3
    )
    c.close("F1 recovered median is 0.1723", s9["drift_range_median"], 0.17231, tol=2e-3)
    c.close("F1 partial rho is 0.322", s9["partial_spearman"], 0.32177, tol=2e-3)
    # The arithmetic that did not follow: a slope times a range plus a residual
    # is not the measured recovered range, which is why no share is reported.
    implied = s9["attenuation"] * s9["true_drift_range_median"] + s9["invented_residual_median"]
    c.record(
        abs(implied - s9["drift_range_median"]) / s9["drift_range_median"] > 0.2,
        "F1 slope*range + residual does NOT equal the recovered range, so a share is unfounded",
        f"{implied:.4f} against a measured {s9['drift_range_median']:.4f}",
    )
    c.close(
        "L1 the benchmark walk invents 0.137",
        frame.loc["S7", "drift_range_median"],
        0.13702,
        tol=2e-3,
    )


def check_marginal_grid(c: Checks) -> None:
    """K1/K2: the gate's threshold against the grid that reads it."""
    profile = pd.read_csv(DATA / "step3_marginal_profile.csv")
    nodes = sorted(profile["log_sigma"].unique())
    spacings = sorted({round(b - a, 9) for a, b in zip(nodes[:-1], nodes[1:], strict=True)})
    c.record(
        len(spacings) > 1,
        "K2 the grid is NOT uniformly spaced, which is why K2 was withdrawn",
        f"spacings {spacings}",
    )
    c.record(
        any(abs(n - (-1.2)) < 1e-9 for n in nodes),
        "K2 -1.2 is a grid node, 0.8 from the -2.0 peak, so 12's sentence stands",
    )
    peaks = pd.read_csv(DATA / "step3_marginal_profile_peaks.csv")
    drift_free = peaks[peaks["world"] == "no-drift"]["log_sigma"].median()
    c.close("K1 the drift-free median peak is -2.0", drift_free, -2.0, tol=1e-9)
    ceiling = max(nodes)
    c.close(
        "K1 the grid's ceiling caps the ratio at 2.23x",
        math.exp(ceiling - drift_free),
        2.2255,
        tol=1e-3,
    )
    c.record(
        math.exp(ceiling - drift_free) < 3.0,
        "K1 3x was unreachable from that baseline, so the bar measured nothing",
    )


def check_sensitivity_ordering(c: Checks) -> None:
    """A1: the ordering's two spreads, and the provenance that makes them comparable.

    The provenance half is the point.  Every number in the old 112x reading also
    reproduced from its CSV; what the CSV could not say was that its two halves
    came from different models.  So this checks the arithmetic *and* that the six
    arms agree on code state, device and block size.
    """
    frame = pd.read_csv(DATA / "step3_sensitivity_ordering.csv").set_index("arm")
    drift = frame.loc[["mu-5", "repaired-settled", "mu-0"], "gn_mean"]
    weight = frame.loc[["w-0", "w-0.5", "repaired-settled", "w-2"], "gn_mean"]

    def spread(values: pd.Series) -> float:
        return (values.max() - values.min()) / values.min() * 100.0

    c.close("A1 drift-scale spread is 68%", spread(drift), 68.06, tol=2e-3)
    c.close("A1 fingerprint-weight spread is 106%", spread(weight), 106.39, tol=2e-3)
    c.close("A1 the axes differ by 1.6x, not 112x", spread(weight) / spread(drift), 1.563, tol=2e-3)
    c.record(
        spread(weight) / spread(drift) < 3.0,
        "A1 the pre-committed 3x rule is NOT met, which is the published conclusion",
        f"ratio {spread(weight) / spread(drift):.2f}x against a 3x bar",
    )
    # The three properties A1 cost a headline to establish.
    for column, label in (
        ("code_source_sha256", "code state"),
        ("device_backend", "device"),
        ("n_slots", "parameter-vector shape"),
    ):
        values = frame[column].dropna()
        c.record(
            len(values) == len(frame) and values.nunique() == 1,
            f"A1 all six arms share one {label}",
            f"{values.nunique()} distinct across {len(values)} of {len(frame)} rows",
        )
    floor = _device_floor_pct()
    c.record(
        spread(drift) > 2.0 * floor,
        f"A1 the drift spread clears the {floor:.1f}% device floor measured on this fit",
        f"{spread(drift) / floor:.0f}x the floor",
    )


def _device_floor_pct() -> float:
    """How far the same arm's mean moves between CPU and GPU, in percent.

    Read rather than written down, because this is the yardstick A1's spread is
    judged against and the two must not drift apart.  Report 04's earlier 0.5%
    was measured on the *pre-removal* fit and does not apply here.
    """
    probe = pd.read_csv(DATA / "step3_device_probe.csv")
    return float(abs(probe["mean_delta_pct"]).max())


def check_device_probe(c: Checks) -> None:
    """The CPU-vs-GPU probe: one arm, two devices, everything else held fixed.

    The halves pull in opposite directions and the scoping matters.  The
    *reported* ``d_eff`` agrees to 0.005%, but it is a clamped statistic -- each
    per-direction share is forced into [0, 1] -- so agreement there is weaker
    evidence than it looks.  The unclamped ``d_eff_raw`` differs by 7.8% and
    ``eigen_max`` by 2.7x.  By ``composite.py``'s own reading, the gap between
    the two is how far the vector is from a mode; that gap is 135 on the GPU and
    480 on the CPU, so even the not-a-mode diagnostic is device-dependent.
    Checking all three keeps the published sentence inside what was measured.
    """
    probe = pd.read_csv(DATA / "step3_device_probe.csv").set_index("device")
    c.record(
        probe["code_source_sha256"].nunique() == 1,
        "probe both devices ran one code state",
        f"{probe['code_source_sha256'].nunique()} distinct digests",
    )
    c.record(
        probe["n_block"].nunique() == 1 and probe["n_slots"].nunique() == 1,
        "probe both devices fitted the same parameter vector",
        f"n_block {sorted(probe['n_block'].unique())}, n_slots {sorted(probe['n_slots'].unique())}",
    )
    c.close("probe the mean moves 6.70% between devices", _device_floor_pct(), 6.705, tol=2e-3)
    c.close(
        "probe d_eff agrees to 0.005%",
        abs(probe["d_eff_delta_pct"]).max(),
        0.005384,
        tol=2e-3,
    )
    c.record(
        abs(probe["d_eff_delta_pct"]).max() * 100 < _device_floor_pct(),
        "probe the reported d_eff is device-insensitive where the mean is not",
        f"d_eff {abs(probe['d_eff_delta_pct']).max():.4g}% against mean {_device_floor_pct():.3g}%",
    )
    # The clamp is doing the agreeing, so the unclamped spectrum is checked too.
    raw_gap = (probe["d_eff_raw"] / probe["d_eff_raw"].min() - 1.0).max() * 100.0
    c.close("probe d_eff_raw differs 7.8% between devices", raw_gap, 7.8264, tol=2e-3)
    c.close(
        "probe eigen_max differs 2.66x between devices",
        probe["eigen_max"].max() / probe["eigen_max"].min(),
        2.6602,
        tol=2e-3,
    )
    clamp_gap = probe["d_eff_raw"] - probe["d_eff"]
    c.record(
        clamp_gap.min() > 0.0 and clamp_gap.max() / clamp_gap.min() > 3.0,
        "probe neither vector is a mode, and the distance from one is device-dependent",
        f"d_eff_raw - d_eff = {clamp_gap.iloc[0]:.0f} (gpu) and {clamp_gap.iloc[1]:.0f} (cpu)",
    )
    c.close("probe the GPU is 20.2x faster end to end", probe["speedup"].max(), 20.158, tol=2e-3)


def _ordering_spread(frame: pd.DataFrame, arms: list[str]) -> float:
    """A family's spread in percent: ``(max - min) / min``, A1's convention."""
    values = frame.loc[arms, "gn_mean"]
    return float((values.max() - values.min()) / values.min() * 100.0)


def check_drift_leg_decomposition(c: Checks) -> None:
    """Report 15: which leg of the drift sweep the 68% actually comes from.

    The sweep's arms are -5, -2 and 0, and ``network.py:119`` records that the
    source they trace to recommends -2 while calling -5 and 0 its two failure
    modes.  So the headline spread is the distance between two rejected
    settings, and splitting it is the whole point: the leg *inside* the
    defensible range is small and the leg into the rejected endpoint is the
    68%.  Both legs are recomputed from the same CSV A1 reads, so neither can
    drift away from the spread it decomposes.
    """
    frame = pd.read_csv(DATA / "step3_sensitivity_ordering.csv").set_index("arm")
    mu5, mu2, mu0 = (float(frame.loc[a, "gn_mean"]) for a in ("mu-5", "repaired-settled", "mu-0"))

    def leg(a: float, b: float) -> float:
        """A pair's spread on A1's own convention: the gap over the smaller arm."""
        return abs(a - b) / min(a, b) * 100.0

    c.close("14 the -5 vs -2 leg spans 4.01%", leg(mu5, mu2), 4.0067, tol=2e-3)
    c.close("14 the -2 vs 0 leg spans 68.06%", leg(mu2, mu0), 68.0565, tol=2e-3)
    c.close(
        "14 the -2 vs 0 leg IS the whole 68% spread, so the sweep measured one leg",
        leg(mu2, mu0),
        _ordering_spread(frame, ["mu-5", "repaired-settled", "mu-0"]),
        tol=1e-9,
    )
    c.record(
        leg(mu2, mu0) > 10.0 * leg(mu5, mu2),
        "14 the spread is the leg into the rejected endpoint, not the defensible one",
        f"{leg(mu2, mu0) / leg(mu5, mu2):.0f}x the -5..-2 leg",
    )
    c.record(
        mu0 < mu5 < mu2,
        "14 the mu=0 arm moves the series DOWN, so 68% is a drop and not a rise",
        f"mu=0 {mu0:.3f} against mu=-2 {mu2:.3f} and mu=-5 {mu5:.3f}",
    )
    # What mu_sigma means where a reader can feel it: a career-length walk.
    for mu, want in ((-5.0, 1.0434), (-2.0, 2.3539), (0.0, 557.97)):
        c.close(
            f"14 at mu={mu:+.1f} a 40-year career walks the threshold x{want:.4g}",
            math.exp(math.exp(mu) * math.sqrt(40.0)),
            want,
            tol=2e-3,
        )


def check_drift_scale_range(c: Checks) -> None:
    """Report 15: the defensible range is a bound, because a refit moves as far.

    Four arms spanning ``mu_sigma`` in [-3, -1.5] were fitted at one code state
    and one device, and the same four were fitted a second time with nothing
    changed but the core count.  The second run is what says how to read the
    first: if one arm moves as far on a plain refit as the whole range moves
    across arms, the range is an upper bound on the scale's effect and not a
    measurement of it.  The null arm is the control -- the digest changed under
    it and the mean did not.
    """
    arms = pd.read_csv(DATA / "step3_drift_scale_range.csv").set_index("arm")
    for column, label in (
        ("code_source_sha256", "code state"),
        ("device_backend", "device"),
        ("n_slots", "parameter-vector shape"),
    ):
        values = arms[column].dropna()
        c.record(
            len(values) == len(arms) and values.nunique() == 1,
            f"14 all four range arms share one {label}",
            f"{values.nunique()} distinct across {len(values)} of {len(arms)} rows",
        )
    means = arms["gn_mean"]
    spread = (means.max() - means.min()) / means.min() * 100.0
    c.close("14 the defensible-range spread is 9.71%", spread, 9.7108, tol=2e-3)

    repro = pd.read_csv(DATA / "step3_drift_reproducibility.csv").set_index("arm")
    null = float(repro.loc["repaired-settled", "abs_delta_pct"])
    moved = repro.drop(index="repaired-settled")["abs_delta_pct"]
    c.close("14 the null arm reproduces to 0.013%", null, 0.012651, tol=5e-3)
    c.close("14 run-to-run moves up to 9.28%", moved.max(), 9.2790, tol=2e-3)
    c.record(
        moved.max() > 0.75 * spread,
        "14 run-to-run noise is the size of the range spread, so the spread is a BOUND",
        f"refit {moved.max():.2f}% against a {spread:.2f}% spread across arms",
    )
    c.record(
        null < 0.1 * moved.min(),
        "14 the digest change could not move a number, so the rest is run-to-run",
        f"null {null:.4f}% against the smallest moved arm {moved.min():.2f}%",
    )


def check_overlap_drift(c: Checks) -> None:
    """Report 15: the scale measured from overlapping observers, with no fit.

    The estimator is a variogram of the pairwise log count-ratio against year
    lag: noise sets the intercept and drift sets the slope, so what is checked
    here is that the slope is positive and stable.  Stability is the claim that
    could fail quietly -- two activity controls sharing no inputs agreeing to
    0.01 in ``mu_sigma`` is the evidence the control did not manufacture the
    slope, and the full sweep staying inside one narrow window is the evidence
    that neither cut-off chose the answer.
    """
    frame = pd.read_csv(DATA / "step3_overlap_drift.csv")
    head = frame[frame["headline"]].set_index("covariate")
    c.record(len(head) == 3, "14 three activity controls are reported", f"{len(head)} rows")
    c.close(
        "14 the headline reads mu_sigma = -3.42",
        float(head.loc["areas", "mu_sigma"]),
        -3.4205,
        tol=2e-3,
    )
    c.close(
        "14 the headline sigma is 0.0327 per sqrt(year)",
        float(head.loc["areas", "sigma_rms"]),
        0.032698,
        tol=2e-3,
    )
    gap = abs(float(head.loc["areas", "mu_sigma"]) - float(head.loc["network", "mu_sigma"]))
    c.record(
        gap < 0.01,
        "14 two independent activity controls agree to 0.01 in mu_sigma",
        f"areas and network differ by {gap:.4f}",
    )
    c.record(
        (frame["slope"] > 0).all(),
        "14 every variant has a positive slope, so drift is detected, not assumed",
        f"min slope {frame['slope'].min():.2e} over {len(frame)} variants",
    )
    lo, hi = float(frame["mu_sigma"].min()), float(frame["mu_sigma"].max())
    c.record(
        hi < -3.0 and lo > -4.0,
        "14 all 48 cut-off variants land inside [-4, -3], well below the declared -2",
        f"mu_sigma spans [{lo:.2f}, {hi:.2f}]",
    )
    factor = math.exp(-2.0 - float(head.loc["areas", "mu_sigma"]))
    c.close("14 the declared -2 is 4.14x the measured scale", factor, 4.1385, tol=2e-3)
    # The CI is on sigma, so it is converted here rather than quoted in log units.
    ci = (
        math.log(float(head.loc["areas", "sigma_lo"])),
        math.log(float(head.loc["areas", "sigma_hi"])),
    )
    c.record(
        ci[1] < -3.0,
        "14 the bootstrap CI excludes the old declared -2 by a wide margin",
        f"95% CI [{ci[0]:.2f}, {ci[1]:.2f}] against -2",
    )
    # The check that used to sit here asserted the declared constant lay inside
    # this interval.  It is a **count-space** interval and the constant is in log
    # threshold, so the check encoded the units error rather than catching it.
    # Removed 2026-12-04; ADR-014 rule 1 is what replaces it.
    # The limitation, checked rather than asserted: this is a modern measurement.
    row = head.loc["areas"]
    c.record(
        float(row["frac_before_1900"]) < 0.05,
        "14 the measurement is a MODERN one, which the report must say and does",
        f"edge-years IQR {int(row['year_q1'])}-{int(row['year_q3'])}, "
        f"{100 * float(row['frac_before_1900']):.1f}% before 1900",
    )
    c.close(
        "14 only 2.31% of edge-years fall before 1900",
        float(row["frac_before_1900"]) * 100.0,
        2.3127,
        tol=2e-3,
    )
    # The coincidence report 15 reports as a coincidence: where the fit is best
    # behaved its realized drift is what the pairs measure.  Checked so that if
    # either side moves, the sentence does not quietly stop being true.
    weak = pd.read_csv(DATA / "step3_weak_mode_arms.csv")["increment_sd"]
    modal = float(weak.mode().iloc[0])
    c.close("14 five weak-mode arms realize increment_sd 0.0325", modal, 0.0325, tol=2e-3)
    c.record(
        abs(modal - float(row["sigma_rms"])) / modal < 0.02,
        "14 that realized drift and the pair measurement agree to within 2%",
        f"fit {modal:.4f} against pairs {float(row['sigma_rms']):.4f} "
        "(both count space; not comparable to the declared constant)",
    )
    c.record(
        float(weak.max()) / modal > 4.0,
        "14 and the column still cannot settle anything: its arms span 4x",
        f"{modal:.4f} to {float(weak.max()):.4f} at one declared scale",
    )


def check_drift_cohort(c: Checks) -> None:
    """G0: is the measured drift real, or an artifact of edge composition?

    Report 15's variogram pools over ``(edge, year)`` pairs, and the pair count
    falls 37,410 -> 20,298 *inside* the fitted range -- so the population of
    edges changes with the lag, and a rise in ``V(tau)`` could be composition
    rather than drift.  The first version of the report flagged this past lag 20
    and assumed the fitted range was safe.  This checks the test that replaced
    the assumption.

    Two composition-free estimators run beside the pooled one: ``fixed`` holds
    the edge set *and* the per-edge weight constant across lags, ``peredge``
    never compares two edges at all.  ``simulate_composition_artifact`` plants a
    drift-free world that fools the pooled estimator and does not fool either of
    them, so the agreement checked here is agreement between instruments that
    could have disagreed.
    """
    frame = pd.read_csv(DATA / "step3_overlap_drift_cohort.csv")
    free = frame[frame["cohort"] != "all"]
    tolerance = float(frame["mu_tolerance"].iloc[0])
    pooled = float(frame["pooled_mu_reference"].iloc[0])

    c.record(
        bool((free["slope"] > 0).all()),
        "G0(a) every composition-free slope is positive -- drift exists",
        f"min slope {free['slope'].min():.3e} over {len(free)} readings",
    )
    # The direct form of "the interval excludes zero": a draw with a
    # non-positive slope yields no sigma and drops out of the percentile, so the
    # count is the test and the endpoint is only a summary of it.
    short = int((free["n_boot"] - free["n_boot_finite"]).sum())
    c.record(
        short == 0,
        "G0(a) no bootstrap draw anywhere produced a non-positive slope",
        f"{short} of {int(free['n_boot'].sum())} draws",
    )
    worst = (free["mu_sigma"] - pooled).abs().max()
    c.record(
        worst <= tolerance,
        f"G0(b) every composition-free reading is within {tolerance} of the pooled value",
        f"largest gap {worst:.3f} against the pooled {pooled:+.3f}",
    )

    # The two facts that say the agreement is informative rather than vacuous.
    head = frame[frame["min_years"] == 20]
    fixed_head = head[head["cohort"] == "fixed"]
    c.record(
        bool((fixed_head["n_edges_used"] == fixed_head["n_edges_offered"]).all()),
        "G0 at the headline cut-off every edge already reaches every lag",
        f"{int(fixed_head['n_edges_used'].iloc[0])} of "
        f"{int(fixed_head['n_edges_offered'].iloc[0])} kept, so composition cannot act",
    )
    loose = frame[(frame["min_years"] == 10) & (frame["cohort"] == "fixed")]
    c.record(
        bool((loose["n_edges_used"] < loose["n_edges_offered"]).all()),
        "G0 at the looser cut-off the cohort filter does bite, so it is not a no-op",
        f"{int(loose['n_edges_used'].iloc[0])} of {int(loose['n_edges_offered'].iloc[0])} kept",
    )
    # And the three estimators have to agree where the confound cannot act.
    spread = head.groupby("covariate")["mu_sigma"].agg(lambda s: s.max() - s.min()).max()
    c.record(
        spread < 0.05,
        "G0 the three estimators agree at the headline cut-off",
        f"largest spread across cohorts {spread:.3f} in mu_sigma",
    )


def check_drift_scale_v2(c: Checks) -> None:
    """Report 16: G1, G2 and the walk-against-linear reading, at one code state.

    All three are read off thirteen arms fitted together, so the first thing
    checked is that they really were -- a mixed code state is what cost A1 a
    headline, and this is the comparison that replaced it.
    """
    arms = pd.read_csv(DATA / "step3_drift_scale_v2.csv").set_index("arm")
    for column, label in (
        ("code_source_sha256", "code state"),
        ("device_backend", "device"),
        ("n_slots", "parameter-vector shape"),
    ):
        values = arms[column].dropna()
        c.record(
            len(values) == len(arms) and values.nunique() == 1,
            f"15 all thirteen arms share one {label}",
            f"{values.nunique()} distinct across {len(values)} of {len(arms)} rows",
        )

    walk = arms[(arms["drift_model"] == "walk") & (arms["fingerprint_weight"] == 1.0)]
    at_three = float(walk[walk["drift_mu"] == -3.0]["spectrum_d_eff"].iloc[0])
    # **-3.4, pinned as a literal.**  Report 16's readings were taken at that
    # value and stay read there (ADR-013 rule 5); following the live constant
    # would silently re-point them at whatever is declared today.
    READ_AT = -3.4
    at_declared = float(walk[walk["drift_mu"] == READ_AT]["spectrum_d_eff"].iloc[0])
    c.close("15 d_eff at the declared scale is 2,805", at_declared, 2804.727, tol=2e-3)
    c.record(
        at_declared >= 0.80 * at_three,
        "G1 the declared scale clears 0.80 x d_eff(-3), so the drift block still works",
        f"{at_declared:.0f} against a bar of {0.80 * at_three:.0f}, "
        f"{100 * (at_declared / (0.80 * at_three) - 1):.0f}% clear",
    )
    # The claim that replaced the "cliff": the decline has no threshold in it.
    ordered = walk.sort_values("drift_mu")
    c.record(
        bool((ordered["spectrum_d_eff"].diff().dropna() > 0).all()),
        "15 d_eff rises monotonically with the declared scale -- no cliff",
        f"{len(ordered)} arms from {ordered['spectrum_d_eff'].min():.0f} "
        f"to {ordered['spectrum_d_eff'].max():.0f}",
    )

    def spread(values: pd.Series) -> float:
        return float((values.max() - values.min()) / values.min() * 100.0)

    drift = arms.loc[["mu-5", "repaired-settled", "mu-0"], "gn_mean"]
    weight = arms.loc[["w-0", "w-0.5", "repaired-settled", "w-2"], "gn_mean"]
    ratio = spread(weight) / spread(drift)
    c.close("G2 the drift spread at the new centre is 59.90%", spread(drift), 59.8975, tol=2e-3)
    c.close("G2 the fingerprint spread is 136.05%", spread(weight), 136.0523, tol=2e-3)
    c.close("G2 the ratio is 2.27x", ratio, 2.2714, tol=2e-3)
    c.record(
        ratio < 3.0,
        "G2 the pre-committed 3x rule is NOT met at the new centre either",
        f"{ratio:.2f}x at mu=-3.4, against 1.56x at mu=-2",
    )

    # Walk against linear, and the caveat that keeps it a bound.
    pair = arms[(arms["drift_mu"] == READ_AT) & (arms["fingerprint_weight"] == 1.0)]
    pair = pair.set_index("drift_model")
    gap = spread(pair["gn_mean"])
    c.close("15 drift shape moves the series mean 101%", gap, 100.8225, tol=2e-3)
    c.record(
        gap > spread(drift),
        "15 the drift SHAPE moves the series more than the drift SCALE does",
        f"shape {gap:.0f}% against scale {spread(drift):.0f}%",
    )
    c.record(
        float(pair.loc["linear", "spectrum_d_eff"])
        < 0.2 * float(pair.loc["walk", "spectrum_d_eff"]),
        "15 and the linear block is largely prior-dominated, so this bounds rather than settles",
        f"d_eff {float(pair.loc['linear', 'spectrum_d_eff']):.0f} against "
        f"{float(pair.loc['walk', 'spectrum_d_eff']):.0f}",
    )


def check_drift_ou(c: Checks) -> None:
    """Report 22: the OU prior's four readable gates, at one code state.

    The gates were fixed in ``docs/plans/step-3-22-ou-drift-prior.md`` before
    any arm ran, and the point of re-deriving them here is that a *failed* gate
    is as easy to drift as a passed one.  G-OU-1 failed; if a later change makes
    it pass, this group has to notice rather than quietly agree.
    """
    arms = pd.read_csv(DATA / "step3_ou_prior_arms.csv").set_index("arm")
    c.record(len(arms) == 10, "21 ten arms", f"{len(arms)} rows")

    # Rule 3's preamble: read nothing until the arms are comparable.
    for column, label in (
        ("code_source_sha256", "code state"),
        ("device_backend", "device"),
        ("n_slots", "parameter-vector shape"),
    ):
        values = arms[column].dropna()
        c.record(
            len(values) == len(arms) and values.nunique() == 1,
            f"21 all ten arms share one {label}",
            f"{values.nunique()} distinct across {len(values)} of {len(arms)} rows",
        )
    c.record(
        not bool(arms["code_dirty"].any()),
        "21 no arm was fitted from a dirty tree",
        f"{int(arms['code_dirty'].sum())} dirty",
    )

    grad = arms["mode_grad_max"]
    d_eff = arms["spectrum_d_eff"]
    gn = arms["gn_mean"]
    walk = arms[arms["drift_model"] == "walk"]
    ou = arms[arms["drift_model"] == "ou"]

    def spread(values) -> float:
        values = np.asarray(values, dtype=float)
        return (values.max() - values.min()) / values.min() * 100.0

    # --- G-OU-1.  The bar is the better walk arm over 1.924, the measured
    # spread of this instrument across a NON-drift axis.  Both are literals so
    # that neither can follow a live constant (rule 5).
    TOLERANCE = 1.924
    reference = float(walk["mode_grad_max"].min())
    bar = reference / TOLERANCE
    c.close("21 G-OU-1 walk reference is 38,197", reference, 38196.7394, tol=2e-3)
    c.close("21 G-OU-1 bar is 19,853", bar, 19852.7751, tol=2e-3)
    c.record(
        bool((d_eff >= 2700.0).all()),
        "21 G-OU-1's invariance clause holds -- every arm clears d_eff 2,700",
        f"min {d_eff.min():.0f}",
    )
    c.record(
        bool((ou["mode_grad_max"] > bar).all()),
        "21 G-OU-1 FAILS: no OU arm is under the bar",
        f"best {ou['mode_grad_max'].min():.0f} at {ou['mode_grad_max'].min() / bar:.3f}x",
    )
    c.close("21 the candidate ell=20 is 9.59x the bar", grad["ou-20"] / bar, 9.5858, tol=2e-3)
    # The tie, and the number that settles it.  ou-40 misses by 0.02%; the OU
    # refit pair differs by 170% on identical inputs.  Without the second
    # number the first reads like a near-pass.
    c.close("21 the best arm ell=40 is 1.000x the bar", grad["ou-40"] / bar, 1.0002, tol=2e-3)
    ou_refit = spread(grad[["ou-20", "ou-20-refit"]]) / 100.0 + 1.0
    c.close("21 the OU refit spread is 2.700x", ou_refit, 2.6996, tol=2e-3)
    c.record(
        ou_refit > TOLERANCE,
        "21 the OU refit spread EXCEEDS the bar's own tolerance, so the tie is noise",
        f"{ou_refit:.3f}x refit against {TOLERANCE}x tolerance",
    )

    # OU did not fail by allowing less drift: d_eff barely moves with ell.
    sweep = ["ou-10", "ou-15", "ou-20", "ou-25", "ou-40"]
    c.close("21 d_eff moves 4.34% across the ell sweep", spread(d_eff[sweep]), 4.3422, tol=2e-3)
    c.close(
        "21 the d_eff refit floor is 0.33%",
        spread(d_eff[["ou-20", "ou-20-refit"]]),
        0.3265,
        tol=2e-3,
    )

    # --- G-OU-3.  A bound, not a measurement: between the refit floor and the
    # sigma sweep's 59.90%.
    series_spread = spread(gn[sweep])
    c.close("21 G-OU-3 ell moves the series mean 44.92%", series_spread, 44.9155, tol=2e-3)
    c.close(
        "21 the series refit floor is 2.20%", spread(gn[["ou-20", "ou-20-refit"]]), 2.1955, tol=2e-3
    )
    c.record(
        2.1955 < series_spread < 59.8975,
        "21 G-OU-3 is a BOUND -- above the refit floor, below the sigma sweep",
        f"{series_spread:.2f}% between 2.20% and 59.90%",
    )
    # And it is shape, not amount: the amplitude-matched arm lands on its twin.
    c.close(
        "21 the amplitude-matched arm sits 0.56% from its twin",
        spread(gn[["ou-20", "ou-20-matched"]]),
        0.5640,
        tol=2e-3,
    )

    # --- G-OU-0 at scale.  The walk is OU's ell -> infinity limit, so ou-inf
    # has to reproduce the co-fitted walk to the refit floor and not to zero.
    walk_refit = spread(gn[["ou-walk-control", "ou-walk-refit"]])
    nesting = abs(gn["ou-inf"] - gn["ou-walk-control"]) / gn["ou-walk-control"] * 100.0
    c.close("21 ou-inf reproduces the walk to 0.77%", nesting, 0.7735, tol=2e-3)
    c.record(
        nesting < walk_refit,
        "21 G-OU-0 holds at scale -- nesting is inside the walk's own refit floor",
        f"{nesting:.2f}% against {walk_refit:.2f}%",
    )

    # --- G-OU-4.  Model-free: no fit, no mode, no world enters this table.
    length = pd.read_csv(DATA / "step3_drift_correlation_length.csv").set_index("covariate")
    FLOOR = 10.0
    for covariate, want_lo in (("areas", 19.875), ("network", 15.0)):
        row = length.loc[covariate]
        c.record(
            bool(row["excludes_floor"]) and row["ell_lo"] > FLOOR,
            f"21 G-OU-4 passes under {covariate} -- the 95% CI excludes ell <= 10",
            f"ell_hat {row['ell_hat']:.0f}, CI [{row['ell_lo']:.3g}, {row['ell_hi']:.0f}]",
        )
        c.close(f"21 G-OU-4 {covariate} CI lower edge", float(row["ell_lo"]), want_lo, tol=2e-3)
    c.record(
        not bool(length.loc["none", "excludes_floor"]),
        "21 G-OU-4 does NOT pass without an activity control, and the report says so",
        f"ell_hat {length.loc['none', 'ell_hat']:.0f}, CI upper {length.loc['none', 'ell_hi']:.0f}",
    )
    # The caveat that keeps ell a declared constant: the saturating and the
    # quadratic shapes are tied, so the curve does not pick OU on fit alone.
    c.record(
        abs(float(length.loc["areas", "rss_quadratic"]) - 1.0) < 0.05,
        "21 the trend shape TIES the OU shape on the curve, so the preference is physical",
        f"trend {length.loc['areas', 'rss_quadratic']:.3f}x against walk "
        f"{length.loc['areas', 'rss_linear']:.3f}x",
    )


def check_refit_pairs(c: Checks) -> None:
    """Report 16 section 4: the core count is the binding reproducibility term.

    ADR-013 rule 4 says a spread must clear the refit before it is read as a
    measurement, and rule 3 adds the core count to what a comparison must hold
    fixed.  Both numbers come from here, so neither can drift from the rule it
    justifies.
    """
    repro = pd.read_csv(DATA / "step3_drift_reproducibility.csv")
    first = repro[(repro["comparison"] == "first_refit") & (repro["arm"] != "repaired-settled")]
    second = repro[repro["comparison"] == "range_v1_vs_v2"]
    c.close(
        "15 changing the core count moves an arm up to 9.28%",
        first["abs_delta_pct"].max(),
        9.279,
        tol=2e-3,
    )
    c.close(
        "15 at a fixed core count it moves at most 3.24%",
        second["abs_delta_pct"].max(),
        3.2391,
        tol=2e-3,
    )
    c.record(
        second["abs_delta_pct"].max() < first["abs_delta_pct"].max(),
        "ADR-013 r3 the core count is a real term, not a formality",
        f"{second['abs_delta_pct'].max():.2f}% fixed against "
        f"{first['abs_delta_pct'].max():.2f}% changed",
    )
    c.record(
        first["abs_delta_pct"].max() > _device_floor_pct(),
        "ADR-013 r4 the same-device refit exceeds the cross-device floor",
        f"{first['abs_delta_pct'].max():.2f}% against {_device_floor_pct():.2f}%",
    )

    # The spread this bar is applied to, and the correction to report 15 section 3.
    arms = pd.read_csv(DATA / "step3_drift_scale_v2.csv")
    walk = arms[(arms["drift_model"] == "walk") & (arms["fingerprint_weight"] == 1.0)]
    noise = float(second["abs_delta_pct"].max())
    for lo, hi, want, verdict in ((-4.0, -3.0, 17.5075, True), (-3.0, -1.5, 5.0936, False)):
        block = walk[(walk["drift_mu"] >= lo) & (walk["drift_mu"] <= hi)]["gn_mean"]
        spread = float((block.max() - block.min()) / block.min() * 100.0)
        c.close(f"15 the span [{lo}, {hi}] is {want:.2f}%", spread, want, tol=2e-3)
        c.record(
            (spread > 2.0 * noise) == verdict,
            f"15 [{lo}, {hi}] is {'resolvable' if verdict else 'a bound'} against the refit",
            f"{spread:.2f}% against {noise:.2f}% refit noise ({spread / noise:.1f}x)",
        )


def check_netcalh(c: Checks) -> None:
    """Report 17: the Godambe sandwich against the plain inverse Hessian.

    Every number in 16 is here, including the criterion defect -- the bar said
    "more than the grid's own method-to-method spread" without naming a
    statistic, and the three readings disagree.  That disagreement is checked
    rather than resolved, so nobody can quietly adopt the flattering one.
    """
    coverage = pd.read_csv(DATA / "step3_netcalh_coverage.csv")
    pooled = coverage[coverage["scenario"] == "pooled"].set_index("nominal")

    for nominal, sandwich, naive in (
        (0.50, 0.5774, 0.0424),
        (0.68, 0.6537, 0.0607),
        (0.90, 0.7606, 0.0979),
        (0.95, 0.7922, 0.1132),
    ):
        c.close(
            f"16 at nominal {nominal:.2f} the sandwich covers {sandwich:.4f}",
            float(pooled.loc[nominal, "empirical_sandwich"]),
            sandwich,
            tol=1e-3,
        )
        c.close(
            f"16 at nominal {nominal:.2f} the naive H^-1 covers {naive:.4f}",
            float(pooled.loc[nominal, "empirical_naive"]),
            naive,
            tol=1e-3,
        )

    c.close(
        "16 the correction is worth 0.663 of coverage at the 90% level",
        float(pooled.loc[0.90, "deficit"]),
        0.6628,
        tol=2e-3,
    )

    per_cell = coverage[coverage["scenario"] != "pooled"]
    c.record(
        len(per_cell) == 20 and bool((per_cell["deviation_naive"] < 0).all()),
        "16 the naive arm under-covers in all 20 scenario x level cells",
        f"{int((per_cell['deviation_naive'] < 0).sum())} of {len(per_cell)}, worst "
        f"{per_cell['deviation_naive'].min():.4f}",
    )
    c.record(
        int(pooled["passes_naive"].sum()) == 0 and int(pooled["passes_sandwich"].sum()) == 2,
        "16 the sandwich clears the 0.10 bar at 2 levels of 4 and the naive arm at none",
        f"sandwich {int(pooled['passes_sandwich'].sum())}, naive "
        f"{int(pooled['passes_naive'].sum())}",
    )

    # The co-fit was not a formality: the released NetCal does not reproduce.
    released = coverage[coverage["scenario"] != "pooled"].dropna(subset=["empirical_released"])
    lower = int((released["empirical_sandwich"] < released["empirical_released"]).sum())
    c.record(
        lower == 16,
        "16 the co-fitted NetCal sits below the released one in 16 of 20 cells",
        f"{lower} of {len(released)}; co-fitting was not a formality",
    )

    cost = pd.read_csv(DATA / "step3_netcalh_cost.csv").set_index("metric")
    c.close(
        "16 the sandwich interval is 37.8x wider",
        float(cost.loc["interval_width_90", "ratio_sandwich_over_naive"]),
        37.8299,
        tol=2e-3,
    )
    c.record(
        float(cost.loc["crps_yearly", "ratio_sandwich_over_naive"]) > 1.0
        and float(cost.loc["pit_ks", "ratio_sandwich_over_naive"]) < 1.0,
        "16 the naive arm wins on CRPS and loses on PIT KS, so neither panel stands alone",
        f"CRPS {float(cost.loc['crps_yearly', 'ratio_sandwich_over_naive']):.2f}x, "
        f"PIT KS {float(cost.loc['pit_ks', 'ratio_sandwich_over_naive']):.2f}x",
    )

    spread = pd.read_csv(DATA / "step3_netcalh_method_spread.csv").set_index("reading")
    deficit = float(pooled.loc[0.90, "deficit"])
    verdicts = {name: deficit > float(spread.loc[name, "value"]) for name in spread.index}
    c.record(
        set(verdicts.values()) == {True, False},
        "16 the pre-committed bar reads three ways and they DISAGREE (criterion defect)",
        ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in verdicts.items()),
    )
    c.record(
        not verdicts["range"] and verdicts["sd"] and verdicts["iqr"],
        "16 specifically: not met as a range, met as an sd and as an IQR",
        f"range {float(spread.loc['range', 'value']):.4f}, "
        f"sd {float(spread.loc['sd', 'value']):.4f}, "
        f"iqr {float(spread.loc['iqr', 'value']):.4f}, deficit {deficit:.4f}",
    )


#: **G-C1, as committed in ``3f7581c``** before any ladder rung was generated.
#: Pinned as a literal here so the gate cannot drift with the script that reads
#: it (ADR-013 rule 5, and the reason report 16's readings are pinned too).
LADDER_BAR = 0.20


def check_break_skill(c: Checks) -> None:
    """Criterion A21: the break columns are finite, and say the skill is ~0.

    The two halves are checked separately on purpose. A21's bar is finiteness,
    so the first is the criterion; the second is what the number turned out to
    be, and quoting either without the other would misrepresent the result.
    """
    frame = pd.read_csv(DATA / "step3_break_skill.csv")
    pooled = frame[frame["pool"] == "pooled_S2_S4"].set_index("method")
    every = frame[frame["pool"] == "all_scenarios"].set_index("method")

    c.record(
        bool((every["n_finite"] == 50).all()) and bool((every["n_worlds"] == 51).all()),
        "A21 the break columns are finite in 100 of 102 cells (the 2 are S5, which plants none)",
        f"{int(every['n_finite'].sum())} of {int(every['n_worlds'].sum())}",
    )
    # Pinned to the CSV's own precision; the report quotes these rounded.
    c.close("A21 NetCal POD is 0.0242 pooled", float(pooled.loc["NetCal", "break_pod"]), 0.0242464)
    c.close(
        "A21 NetCal-M POD is 0.0225 pooled", float(pooled.loc["NetCal-M", "break_pod"]), 0.0224667
    )
    c.close("A21 NetCal FAR is 0.9871", float(pooled.loc["NetCal", "break_far"]), 0.98708)
    c.close("A21 NetCal Heidke is 0.0027", float(pooled.loc["NetCal", "break_heidke"]), 0.00272091)
    c.record(
        bool((pooled["break_pod"] < 0.05).all()) and bool((pooled["break_far"] > 0.95).all()),
        "A21 and so both arms sit where a detector has no skill",
        f"POD {pooled['break_pod'].max():.3f} max, FAR {pooled['break_far'].min():.3f} min",
    )
    # Restricting to the breaks the record could carry does not rescue it, which
    # is what rules out small-jump dilution as the explanation.
    c.record(
        bool((pooled["break_pod_large"] < 0.05).all()),
        "A21 and restricting to detectable jumps does not move it",
        f"POD_large {pooled['break_pod_large'].min():.4f}-{pooled['break_pod_large'].max():.4f}",
    )
    c.record(
        bool((pooled["break_n_detected"] > pooled["break_n_truth"]).all()),
        "A21 the detector raises about twice as many detections as there are breaks",
        f"{pooled['break_n_detected'].mean():.1f} against {pooled['break_n_truth'].mean():.1f}",
    )


def check_forward_ladder(c: Checks) -> None:
    """Report 18 section 6: the forward route under each of its three noise models.

    Each reading is checked on its own.  Pooling them would let a repair hide a
    regression and a regression hide a repair, which is the whole reason
    ADR-013 rule 5 keeps every reading rather than the latest one.
    """
    rungs = pd.read_csv(DATA / "step3_forward_ladder.csv")
    floor = pd.read_csv(DATA / "step3_forward_floor.csv")
    noise = pd.read_csv(DATA / "step3_pair_noise_floor.csv").set_index("case")
    serial = pd.read_csv(DATA / "step3_serial_inflation.csv")
    record = pd.read_csv(DATA / "step3_forward_record.csv").set_index("reading")

    def gate(reading: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        own = rungs[rungs["reading"] == reading]
        return own[own["above_floor"]], own[own["true_sigma_rms"] == 0.0]

    # --- the three readings of G-F1, each on its own ---
    for reading, expected in (("poisson", 0), ("measured", 3), ("measured+white", 3)):
        scored, _null = gate(reading)
        passing = int(scored["passes_gf1"].sum())
        c.record(
            len(scored) == 8 and passing == expected,
            f"17 G-F1 under {reading}: {expected} of 8 rungs inside the committed {LADDER_BAR} bar",
            f"{passing} of {len(scored)}",
        )

    # The shape of the first failure: not a wrong number, no number at all.
    scored, _ = gate("poisson")
    silent = int((scored["mu_hat"] <= scored["mu_floor"]).sum())
    c.record(
        silent == 7,
        "17 under Poisson 7 of the 8 read at or below their own floor: no measurement at all",
        f"{silent} of {len(scored)}",
    )
    repaired, _ = gate("measured+white")
    c.record(
        bool(repaired["abs_error"].max() < scored["abs_error"].max()),
        "17 and the repair shrinks the worst miss from 2.49 to 1.53",
        f"{scored['abs_error'].max():.3f} -> {repaired['abs_error'].max():.3f}",
    )

    # --- G-F3, the null, which the half-repair breaks and the full one restores ---
    for reading, passes in (("poisson", True), ("measured", False), ("measured+white", True)):
        _scored, null = gate(reading)
        held = bool((null["mu_hat"] <= null["mu_floor"] + 1e-9).all())
        c.record(
            len(null) == 2 and held == passes,
            f"17 G-F3 under {reading}: the null {'holds' if passes else 'FAILS'}",
            f"mu_hat {list(null['mu_hat'])} against floors {list(null['mu_floor'])}",
        )

    # --- the residual is one realization's observed curve, not the simulator ---
    by_seed = repaired.groupby("seed")["passes_gf1"].sum()
    c.record(
        sorted(by_seed.to_numpy()) == [0, 3],
        "17 and the repaired misses split by realization, 3 of 4 against 0 of 4",
        f"{by_seed.to_dict()}",
    )

    # --- the noise model, measured ---
    planted = noise.drop(index="record")
    c.record(
        bool(planted["poisson_over_measured"].between(2.7, 3.2).all()),
        "17 Poisson overstates the measured pair floor by 2.8-3.1x on the planted worlds",
        f"{planted['poisson_over_measured'].min():.2f}-"
        f"{planted['poisson_over_measured'].max():.2f}x",
    )
    c.record(
        float(noise.loc["record", "poisson_over_measured"]) > 3.5,
        "17 and by 3.8x on the real record, so the error is not the worlds'",
        f"{float(noise.loc['record', 'poisson_over_measured']):.2f}x",
    )
    c.record(
        float(noise.loc["record", "measured_over_intercept"]) < 0.35
        and bool(planted["measured_over_intercept"].min() > 0.65),
        "17 the floor is 29% of the record's variogram intercept against 71-80% on the worlds",
        f"record {float(noise.loc['record', 'measured_over_intercept']):.0%}, worlds "
        f"{planted['measured_over_intercept'].min():.0%}-"
        f"{planted['measured_over_intercept'].max():.0%}",
    )
    c.close(
        "17 the record's own counting-noise floor is 0.0048",
        float(noise.loc["record", "floor_measured"]),
        0.00483211797558189,
    )
    c.close(
        "17 against a variogram intercept of 0.0167 -- not the same thing",
        float(noise.loc["record", "observed_intercept"]),
        0.016671508887973727,
    )

    # --- the estimator's one assumption, measured both ways ---
    headline = serial[serial["bandwidth_days"] == 10].set_index("case")
    c.record(
        bool(headline.drop(index="record")["inflation_median"].between(0.9, 1.15).all()),
        "17 day-to-day serial correlation is absent on the planted worlds (0.99 and 1.04)",
        f"{list(headline.drop(index='record')['inflation_median'].round(3))}",
    )
    c.record(
        float(headline.loc["record", "inflation_median"]) > 1.5,
        "17 and present on the real record, at 1.70 -- a benchmark-against-record difference",
        f"{float(headline.loc['record', 'inflation_median']):.3f}",
    )

    # --- the year-level term, and what the repair does to the declared value ---
    white = floor[floor["reading"] == "measured+white"]
    c.record(
        bool(white["year_level_variance"].between(0.0029, 0.0087).all()),
        "17 the white year-level term runs 0.0030 to 0.0086 over the ten worlds",
        f"{white['year_level_variance'].min():.4f}-{white['year_level_variance'].max():.4f}",
    )
    # As a share of each intercept, which is the form the report quotes. V(tau)
    # differences two years, so the term enters it at twice the per-year variance.
    share = 2 * white["year_level_variance"] / white["observed_intercept"]
    c.record(
        bool(share.between(0.16, 0.33).all()),
        "17 which is 16% to 32% of each world's intercept, against 71% of the record's",
        f"worlds {share.min():.0%}-{share.max():.0%}, record "
        f"{1 - float(noise.loc['record', 'measured_over_intercept']):.0%}",
    )
    c.close(
        "17 the record reads -2.500 under Poisson, as released",
        float(record.loc["poisson", "mu"]),
        -2.5,
        tol=1e-6,
    )
    c.close(
        "17 and -2.500 again once both halves of the noise model are repaired",
        float(record.loc["measured+white", "mu"]),
        -2.5,
        tol=1e-6,
    )
    c.record(
        float(record.loc["measured", "mu"]) == -2.3
        and float(record.loc["measured+inflated", "mu"]) == -2.4,
        "17 while correcting only the counting half moves it to -2.3, and -2.4 inflated",
        f"measured {float(record.loc['measured', 'mu']):+.1f}, "
        f"inflated {float(record.loc['measured+inflated', 'mu']):+.1f}",
    )
    c.close(
        "17 the repaired simulated floor equals the observed intercept by construction",
        float(record.loc["measured+white", "simulated_floor"]),
        float(record.loc["measured+white", "observed_intercept"]),
        tol=1e-9,
    )


def check_drift_ladder(c: Checks) -> None:
    """Report 18 section 5: the ladder, and the gate it fails.

    The checks that matter are the two shapes, not the verdict: the top rung is
    recovered and the middle ones are not, and the implied conversion factor is
    not a constant.  A future estimator that passed G-C1 by shifting everything
    uniformly would still be wrong, and these would still catch it.
    """
    rungs = pd.read_csv(DATA / "step3_ladder_rungs.csv")
    rungs = rungs[rungs["cohort"] != "all"]
    calibration = pd.read_csv(DATA / "step3_ladder_calibration.csv")
    calibration = calibration[calibration["cohort"] != "all"]

    passing = int(calibration["passes"].sum())
    c.record(
        passing == 1 and len(calibration) == 8,
        "17 G-C1 fails: 1 of 8 arms recover every rung inside the committed 0.20 bar",
        f"{passing} of {len(calibration)} at +/-{LADDER_BAR}",
    )
    c.record(
        bool((calibration["max_abs_error"] > LADDER_BAR).sum() == 7),
        "17 and the seven that fail miss by up to 0.53",
        f"worst {float(calibration['max_abs_error'].max()):.3f}",
    )

    # The top rung is recovered; nothing below it is.  This is the finding, and
    # it is why the failure is not an offset a better constant would absorb.
    top = rungs[rungs["scenario"] == "S9"]["error"]
    middle = rungs[rungs["scenario"].isin(["S11", "S12", "S13"])]["error"]
    c.record(
        bool(top.abs().max() < 0.05) and len(top) == 8,
        "17 S9, the top rung, is recovered to within 0.03 in every arm",
        f"|error| max {float(top.abs().max()):.3f} over {len(top)} arms",
    )
    c.record(
        bool(middle.abs().max() > 0.5),
        "17 while the rungs below it are missed by up to half a log-unit",
        f"|error| max {float(middle.abs().max()):.3f} over {len(middle)} readings",
    )
    s13 = rungs[rungs["scenario"] == "S13"]["error"]
    c.record(
        bool((s13 < 0).all()),
        "17 S13 reads low in all eight arms, so the miss has a direction",
        f"error {float(s13.min()):+.3f} to {float(s13.max()):+.3f}",
    )

    # ADR-014 rule 3, answered on planted truth: one factor or none.
    implied = (
        np.sqrt(np.clip(rungs["sigma_count"] ** 2 - rungs["floor"] ** 2, 0.0, None))
        / rungs["true_sigma_rms"]
    )
    c.record(
        float(implied.max()) > 0.5 and float(implied.min()) < 0.15,
        "17 the implied conversion factor runs 0 to 0.56 across the rungs",
        f"{float(implied.min()):.3f} to {float(implied.max()):.3f}",
    )
    c.close(
        "17 against the generator's own analytic |s| of 0.273",
        float(calibration["s_analytic"].median()),
        0.2734,
        tol=5e-3,
    )
    c.record(
        bool((calibration["s_over_analytic"] > 1.1).all()),
        "17 and the ladder's pooled slope sits 1.16-1.47x above it in every arm",
        f"{float(calibration['s_over_analytic'].min()):.2f}x to "
        f"{float(calibration['s_over_analytic'].max()):.2f}x",
    )

    # G-C2 passes where G-C1 fails: the estimator sees the drift, it just does
    # not scale with it.  Reporting only the failure would misstate that.
    c.record(
        bool((calibration["slope"] > 0).all()),
        "17 G-C2 passes 8 of 8: every arm's regression slope is above zero",
        f"lowest {float(calibration['slope'].min()):.4f}",
    )

    # The record sits at a middle-rung magnitude, not at the one rung that works.
    conversion = pd.read_csv(DATA / "step3_drift_conversion.csv")
    record_sigma = float(
        conversion[(conversion["route"] == "inverse") & (conversion["summary"] == "rms")][
            "sigma_count"
        ].iloc[0]
    )
    middle_band = rungs[rungs["scenario"].isin(["S12", "S13"])]["sigma_count"]
    c.record(
        float(middle_band.min()) <= record_sigma <= float(middle_band.max()),
        "17 and the record's own sigma_count is a middle-rung magnitude, not S9's",
        f"{record_sigma:.4f} inside [{float(middle_band.min()):.4f}, "
        f"{float(middle_band.max()):.4f}]",
    )


def check_drift_conversion(c: Checks) -> None:
    """Report 18: the count-to-threshold conversion, and what it does to 15.

    The identity that matters most is the first one: this script rebuilds the
    count-space measurement from scratch, so if it ever stopped reproducing
    report 15's number the conversion would be measuring something else.
    """
    frame = pd.read_csv(DATA / "step3_drift_conversion.csv")
    # **Selected by run, not by position.** The table holds four fits and the
    # released reading is ``R1``'s; a re-run appends rather than replaces, so a
    # positional pick silently reads whichever fit happens to be written first.
    released = frame[frame["run"] == "R1"]
    inverse = released[(released["route"] == "inverse") & (released["summary"] == "rms")].iloc[0]
    mean_log = released[
        (released["route"] == "inverse") & (released["summary"] == "mean_log")
    ].iloc[0]
    forward = released[released["route"] == "forward"].iloc[0]

    c.close(
        "17 the count-space measurement still reads -3.42, so nothing else moved",
        float(inverse["mu_count"]),
        -3.4248,
        tol=2e-3,
    )
    c.close("17 the median elasticity is 0.253", float(inverse["s_median"]), 0.25308, tol=2e-3)
    c.record(
        abs(float(inverse["s_median"]) - 0.22) < 0.05,
        "17 and it is close to the 0.22 network.py:195 commented without computing",
        f"{float(inverse['s_median']):.4f} against 0.22",
    )
    c.close("17 the inverse route gives mu_rms = -2.034", float(inverse["mu"]), -2.0340, tol=2e-3)
    c.close(
        "17 the inverse route's mean-of-logs summary gives -2.399",
        float(mean_log["mu"]),
        -2.3989,
        tol=2e-3,
    )
    c.close("17 the forward route gives mu = -2.50", float(forward["mu"]), -2.5, tol=1e-6)

    # **-3.4 as a literal**: it is the value this report refuted, not whatever is
    # declared today.  The live constant is checked separately, below.
    REFUTED = -3.4
    declared = REFUTED
    c.record(
        float(forward["mu"]) > REFUTED and float(inverse["mu"]) > REFUTED,
        "17 BOTH routes put the scale above -3.4, the value this report refuted",
        f"inverse {float(inverse['mu']):.3f}, forward {float(forward['mu']):.3f}, "
        f"against {REFUTED}",
    )
    # **The bracket of point estimates stops just short of -2.0** -- it runs to
    # -2.034, which is 0.034 below it.  The inverse route's interval does reach
    # it.  Both are checked, because "the old value is back" and "the old value
    # is within reach of the new one" are different claims.
    c.record(
        not (float(forward["mu"]) <= -2.0 <= float(inverse["mu"])),
        "17 the bracket of point estimates does NOT quite reach -2.0",
        f"[{float(forward['mu']):.3f}, {float(inverse['mu']):.3f}], short by "
        f"{abs(float(inverse['mu']) + 2.0):.3f}",
    )
    c.record(
        float(inverse["mu_lo"]) <= -2.0 <= float(inverse["mu_hi"]),
        "17 but the inverse route's 95% interval does contain it",
        f"[{float(inverse['mu_lo']):.3f}, {float(inverse['mu_hi']):.3f}]",
    )

    # The shape: the map bends the variogram the OTHER way.  This is the check
    # that stops the saturation being blamed on the detection table again.
    c.record(
        float(forward["curvature_simulated"]) > 0.0 > float(forward["curvature_observed"]),
        "17 a walk through the table curves UP while the record curves DOWN",
        f"simulated {float(forward['curvature_simulated']):+.4f}, "
        f"observed {float(forward['curvature_observed']):+.4f}",
    )

    # The two reconstruction guards.  Either failing means the inputs are wrong
    # and every number above is about a different table.
    c.record(
        float(inverse["discretization_pooled"]) <= 0.02,
        "17 the autodiff slope and a six-cell difference agree to 2% pooled",
        f"{float(inverse['discretization_pooled']):.4%}",
    )
    c.record(
        float(inverse["activity_residual_median"]) <= 0.02,
        "17 the per-year activity inverts out of log_r at the grid's own resolution",
        f"{float(inverse['activity_residual_median']):.4f} in log k",
    )

    # The forward scan's left plateau: at the declared value the model is
    # indistinguishable from a world with no drift at all.
    curves = pd.read_csv(DATA / "step3_drift_forward_curves.csv")
    observed = curves[curves["mu"] == curves["mu"].min()].sort_values("lag")["observed"].to_numpy()
    rises = {}
    for mu in (-4.5, -3.4, -2.5):
        block = curves[np.isclose(curves["mu"], mu)].sort_values("lag")["simulated"].to_numpy()
        rises[mu] = float(block[12] / block[0])
    c.close(
        "17 the record's variogram rises 2.82x over 13 years",
        float(observed[12] / observed[0]),
        2.82,
        tol=5e-3,
    )
    c.close("17 at -3.4 the model rises only 1.22x", rises[-3.4], 1.22, tol=1e-2)
    c.close("17 against 1.07x for no drift at all", rises[-4.5], 1.07, tol=1e-2)
    c.record(
        rises[-3.4] - rises[-4.5] < 0.12 * (float(observed[12] / observed[0]) - rises[-4.5]),
        "17 so the declared value supplies under an eighth of the observed drift",
        f"{rises[-3.4] - rises[-4.5]:.3f} of {float(observed[12] / observed[0]) - rises[-4.5]:.3f}",
    )

    # The circularity, priced: how much the answer moves with the DECLARED scale
    # against how much it moves with WHICH FIT is asked.  The second is the one
    # that matters and it is ten times the first.
    arms = frame[(frame["summary"] == "rms") & (frame["run"] != "R1")]
    if len(arms) >= 3:
        declared_spread = float(arms["mu"].max() - arms["mu"].min())
        fit_gap = abs(float(arms["mu"].median()) - float(inverse["mu"]))
        c.close(
            "17 across a log-unit of DECLARED scale the answer moves 0.045",
            declared_spread,
            0.0448,
            tol=5e-2,
        )
        c.record(
            fit_gap > 8.0 * declared_spread,
            "17 but changing WHICH FIT is asked moves it ten times as far",
            f"{fit_gap:.3f} against {declared_spread:.3f} ({fit_gap / declared_spread:.0f}x)",
        )
        c.record(
            bool((arms["share_at_acuity_bound"] > 0.03).all())
            and float(inverse["share_at_acuity_bound"]) == 0.0,
            "17 and the fits that disagree are the ones with slots on the acuity clip",
            f"refit arms {arms['share_at_acuity_bound'].min():.2%}-"
            f"{arms['share_at_acuity_bound'].max():.2%}, R1 "
            f"{float(inverse['share_at_acuity_bound']):.2%}",
        )
        c.record(
            bool((arms["mu"] > REFUTED).all()),
            "17 every reading on every fit puts the scale above -3.4",
            f"lowest {float(arms['mu'].min()):.3f} against {REFUTED}",
        )
        # And the declaration that replaced it: it has to sit inside what the
        # readings support, or the report does not license it.
        readings = pd.concat([arms["mu"], frame.loc[frame["run"] == "R1", "mu"]])
        c.record(
            float(readings.min()) <= nw.DRIFT_LOG_SIGMA_MEAN <= float(readings.max()),
            "17 and the value now declared sits inside the span of the readings",
            f"declared {nw.DRIFT_LOG_SIGMA_MEAN} in "
            f"[{float(readings.min()):.3f}, {float(readings.max()):.3f}]",
        )

    scan = pd.read_csv(DATA / "step3_drift_forward_scan.csv")
    best = float(scan["sse"].min())
    at_declared = float(scan.loc[np.isclose(scan["mu"], declared), "sse"].iloc[0])
    c.record(
        at_declared / best > 20.0,
        "17 the declared value fits 45x worse than the best scale on the scan",
        f"{at_declared / best:.0f}x",
    )
    plateau = scan[scan["mu"] <= declared]["sse"]
    c.record(
        float(plateau.max() / plateau.min()) < 2.0,
        "17 and sits on a plateau the data cannot tell apart from zero drift",
        f"{float(plateau.max() / plateau.min()):.2f}x across {len(plateau)} nodes below {declared}",
    )


def check_threshold_drift_slope(c: Checks) -> None:
    """ADR-016: the drift-vs-threshold slope is inside what a zero-slope world gives.

    The claim being pinned is a *retraction*, so the checks are on the thing that
    retracted it: the null band has to stay wide enough, and the record's reading
    has to stay inside it.  If a future change narrowed the band or moved the
    record out of it, the ADR's conclusion would need re-reading, not re-wording.
    """
    frame = pd.read_csv(DATA / "step3_threshold_drift_slope.csv")
    nulls = frame[frame["kind"] == "planted null"]
    record = frame[frame["kind"] == "record"].set_index("world")
    c.record(
        bool((nulls["true_slope"] == 0.0).all()) and len(nulls) >= 4,
        "ADR-016 the null worlds all plant a true slope of zero",
        f"{len(nulls)} worlds, true slopes {sorted(set(nulls['true_slope']))}",
    )
    lo, hi = float(nulls["slope_log_threshold"].min()), float(nulls["slope_log_threshold"].max())
    c.record(
        hi > 0.3,
        "ADR-016 a zero-drift world still yields a slope above +0.3",
        f"null band [{lo:+.3f}, {hi:+.3f}], widest {hi:+.3f}",
    )
    if "A-walk-200" in record.index:
        walk = float(record.loc["A-walk-200", "slope_log_threshold"])
        c.record(
            lo <= walk <= hi,
            "ADR-016 the record's slope sits inside the null band",
            f"A-walk-200 {walk:+.3f} in [{lo:+.3f}, {hi:+.3f}]",
        )
        c.record(
            hi - lo > float(record.loc["A-walk-200", "slope_se"]),
            "ADR-016 the null band is wider than the record's own error bar",
            f"band {hi - lo:.3f} vs se {float(record.loc['A-walk-200', 'slope_se']):.3f}",
        )


def check_curvature_trace(c: Checks) -> None:
    """The sentinel that looked like a share, and the sign it was hiding.

    ``prior_information_share`` was ``trace(H_prior) / max(trace(H), 1e-300)``.
    The clamp only binds when ``trace(H) <= 0``, and then it returns about
    ``1e+303``.  Three runs on disk wrote one.  These checks pin the two facts a
    future change could quietly undo: that a sentinel is recognisable as one, and
    that the arms it appeared on really do have a negative curvature trace when
    the trace is measured instead of inferred.
    """
    frame = pd.read_csv(DATA / "step3_curvature_trace.csv").set_index("arm")
    walk = frame.loc["A-walk-500"]
    c.record(
        float(walk["trace_curvature"]) > 0.0 and float(walk["trace_sigmas_from_zero"]) > 3.0,
        "the walk control's curvature trace is positive",
        f"{float(walk['trace_curvature']):.3e} "
        f"({float(walk['trace_sigmas_from_zero']):+.1f} sigma)",
    )
    for arm in ("A-linear-500", "A-linear-200-sigma2.24"):
        if arm not in frame.index:
            continue
        row = frame.loc[arm]
        c.record(
            float(row["trace_curvature"]) < 0.0 and float(row["trace_sigmas_from_zero"]) < -3.0,
            f"{arm}'s curvature trace is negative, measured not inferred",
            f"{float(row['trace_curvature']):.3e} "
            f"({float(row['trace_sigmas_from_zero']):+.1f} sigma)",
        )
        c.record(
            float(row["share_in_meta"]) > 1e100,
            f"{arm}'s released share is a clamp sentinel, not a measurement",
            f"{float(row['share_in_meta']):.3e}",
        )
    # The prior's trace is the stable half: it has to stay positive and roughly
    # equal across arms, or the comparison above is between different things.
    priors = frame["trace_prior_curvature"].to_numpy(dtype=float)
    c.record(
        bool((priors > 0).all()) and float(priors.max() / priors.min()) < 1.5,
        "the prior curvature trace is positive and comparable across arms",
        f"{priors.min():.0f} to {priors.max():.0f}",
    )


def check_tolerance_lag_reach(c: Checks) -> None:
    """How far defect 1 reached, per tolerance, and in which unit.

    The trap: 27.0% and 9.7% are shares of *rows*, and the pair table is
    collapsed, so they overstate how much data the defect touched by about 2.6x.
    Report 01 states both; report 24's first draft quoted only the row share.
    """
    frame = pd.read_csv(DATA / "step3_tolerance_lag_reach.csv").set_index("day_tolerance")
    rows = float(frame.loc[2, "share_rows_wrong_rho"])
    obs = float(frame.loc[2, "share_obs_wrong_rho"])
    c.record(
        abs(rows - 0.270) < 0.002,
        "defect 1 gave 27.0% of pair ROWS the wrong rho at the deployed tolerance",
        f"{rows:.2%} of {int(frame.loc[2, 'n_pair_rows']):,} rows",
    )
    c.record(
        abs(obs - 0.102) < 0.002 and rows / obs > 2.5,
        "the same defect reached only 10.2% of pair OBSERVATIONS, a 2.6x smaller share",
        f"rows {rows:.2%} against observations {obs:.2%}, ratio {rows / obs:.2f}x",
    )
    sim_rows = float(frame.loc[2, "share_rows_simultaneous"])
    c.record(
        abs(sim_rows - 0.097) < 0.002,
        "9.7% of rows were scored as exactly simultaneous at tolerance 2",
        f"{sim_rows:.2%}",
    )
    # The confound report 24's follow-up is about: the two halves of the defect
    # move in OPPOSITE directions as the tolerance widens, so it cannot act as a
    # single offset on a sweep.
    wide = frame["share_rows_wrong_rho"]
    narrow = frame["share_rows_simultaneous"]
    c.record(
        wide.is_monotonic_increasing and narrow.is_monotonic_decreasing,
        "widening the tolerance puts more rows on a shifted rho and fewer on the 1.0 fill",
        f"wrong rho {wide.iloc[0]:.1%} -> {wide.iloc[-1]:.1%}, "
        f"simultaneous {narrow.iloc[0]:.1%} -> {narrow.iloc[-1]:.1%}",
    )


def check_tolerance_sweep(c: Checks) -> None:
    """The day-tolerance sweep's slope, before and after the lag fix.

    Read the slopes, not the levels: the pre-fix arms were fitted at
    ``drift_log_sigma_mean = -2.0`` and the corrected ones at -2.5, so a level
    difference prices two changes at once.  Each arm is normalized to its own
    state's tolerance-2 point.
    """
    frame = pd.read_csv(DATA / "step3_tolerance_sweep.csv")
    rise = {}
    for state, group in frame.groupby("state"):
        group = group.sort_values("tolerance")
        rise[state] = float(group["gn_mean_rel_tol2"].iloc[-1]) - 1.0
    if "pre-fix" in rise and "corrected" in rise:
        c.record(
            rise["pre-fix"] > 0.05,
            "fitted through defect 1, the series rose with day tolerance",
            f"{rise['pre-fix']:+.1%} from tolerance 2 to 10",
        )
        c.record(
            abs(rise["corrected"]) < 0.02,
            "corrected, the series is flat across day tolerance",
            f"{rise['corrected']:+.1%} from tolerance 2 to 10",
        )
        c.record(
            abs(rise["corrected"]) < 0.3 * abs(rise["pre-fix"]),
            "the sweep's slope was mostly the defect, not a real tolerance sensitivity",
            f"pre-fix {rise['pre-fix']:+.1%} against corrected {rise['corrected']:+.1%}",
        )
    # Two independent fits of R1 at today's defaults: this sweep's tolerance-2
    # arm and batch A's A3-both.  They are the same configuration, so a
    # disagreement would mean the solver is not reproducible run to run.
    arms = pd.read_csv(DATA / "step3_corr_arms.csv").set_index("arm")
    a3 = float(arms.loc["A3-both", "gn_mean"])
    corrected = frame[(frame["state"] == "corrected") & (frame["tolerance"] == 2)]
    if len(corrected):
        tol2 = float(corrected["gn_mean"].iloc[0])
        c.record(
            abs(tol2 - a3) / a3 < 0.001,
            "two independent fits of R1 at today's defaults agree",
            f"tolerance sweep {tol2:.4f} against batch A's A3-both {a3:.4f}, "
            f"{abs(tol2 - a3) / a3:.3%} apart",
        )


def check_two_corrections(c: Checks) -> None:
    """Report 24's three headline numbers, each from its own batch.

    The trap this guards is the interaction: report 01 asserted the two defects
    interact, and the arms say they barely do.  Read ``gn_mean`` across the four
    arms only -- against the released series it measures accumulated repair, not
    this batch.
    """
    arms = pd.read_csv(DATA / "step3_corr_arms.csv").set_index("arm")
    a0 = float(arms.loc["A0-neither", "gn_mean"])
    a2 = float(arms.loc["A2-binning", "gn_mean"])
    inter = float(arms.loc["interaction", "gn_mean"])
    c.record(
        abs((a0 - a2) - 4.26) < 0.05,
        "the binning defect was worth 4.26 groups of fitted level",
        f"A0 {a0:.3f} -> A2 {a2:.3f}, delta {a0 - a2:.3f}",
    )
    c.record(
        abs(inter) < 0.1 * abs(a0 - a2),
        "the two defects do not interact: the cross term is under a tenth of the main effect",
        f"interaction {inter:.3f} against main effect {a0 - a2:.3f}",
    )
    lo = float(arms.loc["A2-binning", "threshold_median_msh"])
    hi = float(arms.loc["A0-neither", "threshold_median_msh"])
    c.record(
        hi / lo > 1.9,
        "the binning defect doubled the median observer threshold",
        f"{hi:.1f} -> {lo:.1f} MSH, ratio {hi / lo:.2f}",
    )
    rel0 = float(arms.loc["A0-neither", "gn_sd_mean"]) / a0
    rel3 = float(arms.loc["A3-both", "gn_sd_mean"]) / float(arms.loc["A3-both", "gn_mean"])
    c.record(
        rel3 > 2.0 * rel0,
        "the corrected series is relatively less certain, not more",
        f"ensemble sd {rel0:.1%} of the level -> {rel3:.1%}, a {rel3 / rel0:.1f}x widening",
    )

    noisefree = pd.read_csv(DATA / "step3_corr_noisefree.csv").set_index("arm")
    passing = noisefree.index[noisefree["passes_one_percent"].astype(bool)].tolist()
    c.record(
        passing == ["A3-both"],
        "only the fully corrected arm clears the 1% noise-free recovery bar",
        f"passing arms {passing}, A3 |bias| {abs(float(noisefree.loc['A3-both', 'abs_bias'])):.4f}",
    )

    card = pd.read_csv(DATA / "step3_corr_card.csv")
    n_sig = int((card["p_sign"] < 0.05).sum())
    c.record(
        n_sig <= 1,
        "no benchmark card criterion moves distinguishably under the correction",
        f"{n_sig} of {len(card)} sign tests below p=0.05, against ~0.9 expected by chance",
    )
    netcal = card[card["method"] == "NetCal"]
    netcal_m = card[card["method"] == "NetCal-M"]
    if len(netcal) and len(netcal_m):
        c.record(
            float(netcal["pooled_rel_delta"].median())
            > 0.0
            > float(netcal_m["pooled_rel_delta"].median()),
            "the two methods move in opposite directions, which is what no signal looks like",
            f"median rel delta NetCal {float(netcal['pooled_rel_delta'].median()):+.1%}, "
            f"NetCal-M {float(netcal_m['pooled_rel_delta'].median()):+.1%}",
        )


def check_prior_span_quantile(c: Checks) -> None:
    """The objection, read against each observer's own prior instead of a bar.

    A population p95 of career *spans* against "0.68" compares two different
    things: 0.68 is the ratio exp(0.519), and a span is not an endpoint move.
    The well-posed statement is the quantile of each fitted span inside that
    observer's own prior, and these pin what it says -- that the prior is loose,
    and that the linear step shrinks the over-dispersed minority toward 5%.
    """
    frame = pd.read_csv(DATA / "step3_adr016_prior_quantile.csv")
    shares = {}
    for arm, rows in frame.groupby("arm"):
        q = rows["quantile"].to_numpy(dtype=float)
        shares[arm] = (float(np.mean(q > 0.95)), float(np.mean(q < 0.05)), float(np.median(q)))
    for arm in ("A-walk-500", "A-linear-500"):
        if arm not in shares:
            continue
        above, below, middle = shares[arm]
        c.record(
            below > 0.4 and middle < 0.2,
            f"{arm} is fitted far below its own drift prior",
            f"median quantile {middle:.3f}, {below:.1%} below own p5",
        )
    if "A-walk-500" in shares and "A-linear-500" in shares:
        walk, linear = shares["A-walk-500"][0], shares["A-linear-500"][0]
        c.record(
            walk > 0.05 > linear,
            "the linear step moves the over-dispersed share across 5%, from above to below",
            f"walk {walk:.1%} -> linear {linear:.1%}, against 5% for a correct prior",
        )
    # The unit the objection is written in: "+68% of base" is a ratio.
    c.record(
        abs(float(np.log(1.68)) - 0.519) < 0.002,
        "the objection's +68% is 0.519 in log threshold, not 0.68",
        f"log(1.68) = {float(np.log(1.68)):.4f}",
    )


def check_period_criteria(c: Checks) -> None:
    """Report 20: the acceptance card cut on connectivity.

    Two kinds of claim need checking here and they fail differently.  The
    *numbers* are re-derived from the committed CSV.  The *bars* are checked for
    who set them and on what share of the period, because a pass against a
    frontier bar means nothing without that, and the report's central warning is
    exactly that a weaker bar is not a stronger method.
    """
    card = pd.read_csv(DATA / "step3_period_criteria.csv")
    # An absolute bar has no setter, and an empty CSV field reads back as NaN.
    card["bar_source"] = card["bar_source"].fillna("").astype(str)
    periods = ("connected", "disconnected-early", "disconnected-late")

    def near(got: float, want: float, tol: float = 2e-3) -> bool:
        return abs(float(got) - want) <= tol * max(abs(want), 1e-12)

    c.record(
        len(card) == 429 and card["period"].nunique() == 3,
        "19 the card is 3 periods x 13 methods x 11 criteria",
        f"{len(card)} rows, {card['period'].nunique()} periods, "
        f"{card['method'].nunique()} methods, {card['key'].nunique()} criteria",
    )
    c.record(
        set(card["period"]) == set(periods),
        "19 the three scored periods, and no 'absent' or 'unmatched' among them",
        f"{sorted(set(card['period']))}",
    )

    # --- the partition ----------------------------------------------------
    from gn_next_gen.benchmark.connectivity import first_connected_year, period_table

    table = period_table()
    counts = table["state"].value_counts()
    for state, want in (
        ("connected", 6968),
        ("disconnected-early", 2979),
        ("disconnected-late", 480),
        ("absent", 561),
    ):
        c.record(
            int(counts.get(state, 0)) == want,
            f"19 the partition holds {want} {state} year-rows",
            f"{int(counts.get(state, 0))}",
        )
    walls = first_connected_year(table)
    c.record(
        int((walls["first_connected"] == 1774).sum()) == 28
        and int((walls["first_connected"] == 1841).sum()) == 2,
        "19 28 worlds wall at 1774 and two at 1841",
        f"{walls['first_connected'].value_counts().to_dict()}",
    )
    c.record(
        sorted(set(walls["n_disconnected_late"])) == [16],
        "19 the late block is exactly 16 years in all 30 worlds",
        f"{sorted(set(walls['n_disconnected_late']))}",
    )

    # The artifact claim: the same years are connected on the real record.
    real = pd.read_parquet(Path("outputs/step3/graph/resistance_by_year_rgo_15_19.parquet"))
    extension = real[(real["year"] >= 2011) & (real["year"] <= 2026)]
    c.record(
        bool(extension["anchored"].all()) and near(extension["resistance"].max(), 5.10e-06, 2e-3),
        "19 2011-2026 is connected on the real record at 5.10e-06: the late block is an artifact",
        f"anchored {extension['anchored'].all()}, max resistance "
        f"{extension['resistance'].max():.4g}",
    )

    # --- the frontier bars, with their setters ---------------------------
    want_bars = {
        ("connected", "point_error"): (0.335196, "HoSc98", 0.947),
        ("connected", "width_90"): (2.486239, "CEA17", 0.944),
        ("disconnected-early", "point_error"): (0.982278, "UEA21", 0.826),
        ("disconnected-early", "width_90"): (4.676719, "UEA21", 0.826),
        ("disconnected-late", "point_error"): (0.488716, "GRP", 1.0),
        ("disconnected-late", "width_90"): (4.105394, "GRP", 1.0),
    }
    for (period, key), (bar, source, share) in want_bars.items():
        row = card[(card["period"] == period) & (card["key"] == key)].iloc[0]
        c.record(
            near(row["bar"], bar)
            and str(row["bar_source"]) == source
            and near(row["bar_source_coverage"], share),
            f"19 {period} {key} bar is {bar:.4g} set by {source} on {share:.0%}",
            f"{float(row['bar']):.6g} by {row['bar_source']} on "
            f"{float(row['bar_source_coverage']):.4g}",
        )
    c.record(
        set(card[card["bar_kind"] == "frontier"]["key"]) == {"point_error", "width_90"},
        "19 only point error and 90% width take a frontier bar",
        f"{sorted(set(card[card['bar_kind'] == 'frontier']['key']))}",
    )
    c.record(
        not set(card["bar_source"]) - {"", "HoSc98", "CEA17", "UEA21", "GRP"},
        "19 no bar was set by NetCal, NetCal-M or a floor",
        f"{sorted(set(card['bar_source']))}",
    )

    # --- the headline: point error across the wall ------------------------
    measured = card[card["key"] == "point_error"].pivot(
        index="method", columns="period", values="measured"
    )
    for method, period, want in (
        ("NetCal", "connected", 0.436),
        ("NetCal", "disconnected-early", 0.430),
        ("NetCal", "disconnected-late", 0.393),
        ("NetCal-M", "connected", 0.520),
        ("NetCal-M", "disconnected-early", 0.467),
        ("naive-median", "connected", 0.295),
        ("naive-median", "disconnected-early", 0.459),
        ("UEA21", "connected", 0.854),
        ("GRP", "disconnected-early", 1.027),
    ):
        got = float(measured.loc[method, period])
        c.record(
            near(got, want),
            f"19 {method} point error is {want} in {period}",
            f"{got:.4g}",
        )
    early = float(measured.loc["naive-median", "disconnected-early"])
    conn = float(measured.loc["naive-median", "connected"])
    c.record(
        near(early / conn, 1.56, tol=5e-3),
        "19 the raw median's error grows 56% crossing the wall",
        f"{early / conn:.4g}",
    )

    # --- the floor-win reversal, the report's thesis statement ------------
    wins = card[card["key"] == "floor_win"].pivot(
        index="method", columns="period", values="measured"
    )
    for period, want in (
        ("connected", 4),
        ("disconnected-early", 16),
        ("disconnected-late", 18),
    ):
        c.record(
            int(wins.loc["NetCal", period]) == want,
            f"19 NetCal beats the raw median in {want} of 30 worlds, {period}",
            f"{wins.loc['NetCal', period]}",
        )

    # --- the five chained methods reach nothing past the wall -------------
    chained = ["HoSc98", "SvSc16", "VHS24", "CEA17", "Pathfinding"]
    past = card[
        (card["period"] != "connected")
        & (card["method"].isin(chained))
        & (card["status"].isin(["pass", "fail"]))
    ]
    c.record(
        past.empty,
        "19 no chained method is scored on any disconnected criterion",
        f"{len(past)} scored cells: {sorted(set(past['key']))}",
    )
    reach = card[card["key"] == "a14_reach"]
    early_reach = reach[reach["period"] == "disconnected-early"].set_index("method")
    c.record(
        near(early_reach.loc["UEA21", "measured"], 0.826)
        and near(early_reach.loc["GRP", "measured"], 0.985)
        and near(early_reach.loc["NetCal", "measured"], 0.937),
        "19 the disconnected field: UEA21 83%, GRP 99%, NetCal 94%",
        f"UEA21 {float(early_reach.loc['UEA21', 'measured']):.4g}, "
        f"GRP {float(early_reach.loc['GRP', 'measured']):.4g}, "
        f"NetCal {float(early_reach.loc['NetCal', 'measured']):.4g}",
    )

    # --- A15, A16, A18 ----------------------------------------------------
    a15 = card[(card["key"] == "a15_maunder") & (card["period"] == "disconnected-early")]
    a15 = a15.set_index("method")
    for method, want in (
        ("NetCal", 0.940),
        ("NetCal-M", 0.973),
        ("UEA21", 25.94),
        ("GRP", 24.10),
        ("naive-median", 0.944),
    ):
        c.record(
            near(a15.loc[method, "measured"], want),
            f"19 A15: {method} recovers {want}x the true Maunder level",
            f"{float(a15.loc[method, 'measured']):.4g}",
        )
    c.record(
        (
            card[(card["key"] == "a15_maunder") & (card["period"] != "disconnected-early")][
                "status"
            ]
            == "not-applicable"
        ).all(),
        "19 A15 is posed only in the disconnected-early period",
        "some A15 cell outside disconnected-early carries a ratio",
    )
    for key in ("a16_confound", "a18_vs_chained"):
        blocked = card[(card["key"] == key) & (card["period"] != "connected")]
        c.record(
            (blocked["status"] == "not-applicable").all(),
            f"19 {key} cannot be asked in either disconnected period",
            f"{sorted(set(blocked['status']))}",
        )

    # --- the eligibility rule never fired --------------------------------
    c.record(
        "thin" not in set(card["status"]),
        "19 no method scored between 0% and 80% of a period, so 'thin' never fired",
        f"{int((card['status'] == 'thin').sum())} thin cells",
    )

    # --- HoSc98's connected score is its pooled score --------------------
    pooled = pd.read_csv(Path("outputs/step2/scores/headline.csv"))
    row = pooled[
        (pooled["pool"] == "pooled")
        & (pooled["method"] == "HoSc98")
        & (pooled["metric"] == "crmse_yearly")
    ]
    connected = float(measured.loc["HoSc98", "connected"])
    c.record(
        near(connected, float(row["value"].iloc[0]), tol=1e-9),
        "19 HoSc98's connected cRMSE equals its pooled headline value exactly",
        f"connected {connected:.9g} vs pooled {float(row['value'].iloc[0]):.9g}",
    )


def check_all_method_criteria(c: Checks) -> None:
    """Report 19: Step 3's acceptance card, read for all thirteen methods.

    The three no-ratio statuses are checked as carefully as the passes, because
    the report's claim is partly about them: a method that cannot be asked a
    question has not failed it, and the five chained methods' empty Maunder cells
    are the finding, not a gap in the table.
    """
    card = pd.read_csv(DATA / "step3_all_method_criteria.csv")
    posed = card[card["status"].isin(["pass", "fail"])]
    transferable = card[~card["key"].isin(["runtime_mode", "runtime_bootstrap"])]
    posed_t = transferable[transferable["status"].isin(["pass", "fail"])]

    c.record(
        len(card) == 169,
        "18 the card is 13 methods x 13 criteria",
        f"{len(card)} rows, {card['method'].nunique()} methods, {card['key'].nunique()} criteria",
    )
    c.record(
        "NetCal-H" not in set(card["method"]),
        "18 NetCal-H is not on the card (it was fitted in a separate job)",
        f"{sorted(set(card['method']))}",
    )

    # No method clears the card.
    per_method = posed_t.groupby("method")["status"].value_counts().unstack(fill_value=0)
    clears_all = [m for m in per_method.index if per_method.loc[m].get("fail", 0) == 0]
    c.record(
        not clears_all,
        "18 no method clears every criterion it is posed",
        f"methods with zero failures: {clears_all}",
    )

    # The four posed all eleven transferable criteria, and their pass counts.
    counts = posed_t.groupby("method").size()
    full = sorted(counts[counts == 11].index)
    c.record(
        full == ["GRP", "NetCal", "NetCal-M", "UEA21"],
        "18 four methods are posed all eleven transferable criteria",
        f"{full}",
    )
    passes = per_method["pass"] if "pass" in per_method else per_method.get("pass", 0)
    for method, want in (("NetCal", 5), ("NetCal-M", 3), ("GRP", 1), ("UEA21", 0)):
        c.record(
            int(passes.get(method, 0)) == want,
            f"18 {method} passes {want} of its eleven",
            f"{int(passes.get(method, 0))}",
        )

    # Section 1's table, every row.
    table = {
        "HoSc98": (8, 3, 5),
        "SvSc16": (9, 1, 8),
        "VHS24": (9, 1, 8),
        "CEA17": (8, 4, 4),
        "UEA21": (11, 0, 11),
        "GRP": (11, 1, 10),
        "Pathfinding": (8, 2, 6),
        "NetCal": (11, 5, 6),
        "NetCal-M": (11, 3, 8),
        "null-prior": (9, 4, 5),
        "null-segmentation": (9, 3, 6),
        "naive-mean": (4, 2, 2),
        "naive-median": (4, 2, 2),
    }
    for method, (n_posed, n_pass, n_fail) in table.items():
        rows = transferable[transferable["method"] == method]
        got = (
            int((rows["status"].isin(["pass", "fail"])).sum()),
            int((rows["status"] == "pass").sum()),
            int((rows["status"] == "fail").sum()),
        )
        c.record(
            got == (n_posed, n_pass, n_fail),
            f"18 {method} is posed {n_posed}, passes {n_pass}, fails {n_fail}",
            f"{got}",
        )

    # Point error: nobody clears HoSc98's own score, and HoSc98 does not pass it.
    point = card[card["key"] == "point_error"]
    c.record(
        int((point["status"] == "pass").sum()) == 0,
        "18 point error is 0 of 12: nobody clears the bar",
        f"{int((point['status'] == 'pass').sum())} passes, "
        f"{int((point['status'] == 'fail').sum())} fails, "
        f"{int((point['status'] == 'defines-bar').sum())} tautology",
    )
    hosc = point[point["method"] == "HoSc98"].iloc[0]
    c.record(
        hosc["status"] == "defines-bar",
        "18 HoSc98's own point-error cell is a tautology, not a pass",
        f"{hosc['status']}, ratio {float(hosc['ratio']):.4f}",
    )
    c.close("18 HoSc98 measures 0.3352 against a bar of 0.335", float(hosc["measured"]), 0.335196)
    point_scored = point[point["status"].isin(["pass", "fail"])].set_index("method")
    closest = point_scored["measured"].idxmin()
    c.record(
        closest == "naive-median",
        "18 the closest any scored method comes to the point-error bar is the raw median",
        f"{closest} at {float(point_scored.loc[closest, 'measured']):.4f}",
    )
    c.close(
        "18 naive-median's pooled cRMSE is 0.398",
        float(point_scored.loc["naive-median", "measured"]),
        0.3980,
        tol=1e-3,
    )
    cea = card[(card["key"] == "width_90") & (card["method"] == "CEA17")].iloc[0]
    c.record(
        cea["status"] == "defines-bar",
        "18 CEA17's own width cell is a tautology, not a pass",
        f"{cea['status']}, measured {float(cea['measured']):.4f}",
    )

    # A18 is passed by HoSc98, not by NetCal.
    a18 = card[card["key"] == "a18_vs_chained"].set_index("method")
    for method, wins in (
        ("HoSc98", 24.0),
        ("NetCal", 9.0),
        ("naive-median", 18.0),
        ("naive-mean", 15.0),
    ):
        c.close(
            f"18 {method} beats Pathfinding in {wins:.0f} of 30",
            float(a18.loc[method, "measured"]),
            wins,
        )
    winners = sorted(a18[a18["status"] == "pass"].index)
    c.record(
        winners == ["HoSc98"],
        "18 HoSc98 is the only method to pass A18",
        f"{winners}",
    )
    c.record(
        a18.loc["Pathfinding", "status"] == "not-applicable",
        "18 Pathfinding is not asked to beat itself",
        f"{a18.loc['Pathfinding', 'status']}",
    )

    # The five chained methods reach no Maunder estimate: a result, not a gap.
    maunder = card[card["key"] == "a15_maunder"].set_index("method")
    silent = sorted(maunder[maunder["status"] == "no-estimate"].index)
    c.record(
        silent == ["CEA17", "HoSc98", "Pathfinding", "SvSc16", "VHS24"],
        "18 the five chained methods return no Maunder estimate",
        f"{silent}",
    )
    for method, level in (
        ("NetCal", 0.940038),
        ("NetCal-M", 0.973),
        ("UEA21", 25.94),
        ("GRP", 24.10),
        ("naive-median", 0.9436),
    ):
        c.close(
            f"18 {method}'s Maunder level is {level:.3g}x truth",
            float(maunder.loc[method, "measured"]),
            level,
            tol=1e-3,
        )

    # Reach splits the field in two.
    reach = card[card["key"] == "a14_reach"].set_index("method")
    chained = ["HoSc98", "SvSc16", "VHS24", "CEA17", "Pathfinding"]
    c.record(
        bool((reach.loc[chained, "measured"] < 0.65).all()),
        "18 the five chained methods estimate under 65% of observation-bearing years",
        f"{reach.loc[chained, 'measured'].round(3).to_dict()}",
    )
    others = [m for m in reach.index if m not in chained]
    c.record(
        bool((reach.loc[others, "measured"] >= 0.94).all()),
        "18 every other method reaches 94% or more",
        f"min {float(reach.loc[others, 'measured'].min()):.3f}",
    )

    # A16: NetCal is the only pass of four posed.
    confound = card[card["key"] == "a16_confound"].set_index("method")
    asked = sorted(confound[confound["status"].isin(["pass", "fail"])].index)
    c.record(
        asked == ["GRP", "NetCal", "NetCal-M", "UEA21"],
        "18 only the four threshold-estimating methods are asked A16",
        f"{asked}",
    )
    c.record(
        sorted(confound[confound["status"] == "pass"].index) == ["NetCal"],
        "18 NetCal is the only method to clear the activity confound",
        f"{sorted(confound[confound['status'] == 'pass'].index)}",
    )

    # The widest real interval, and null-prior passing coverage by being vacuous.
    width = card[card["key"] == "width_90"].set_index("method")
    c.close(
        "18 NetCal's 90% interval is 4.20 groups", float(width.loc["NetCal", "measured"]), 4.202877
    )
    c.close(
        "18 null-prior's is 9.94 groups",
        float(width.loc["null-prior", "measured"]),
        9.9354,
        tol=1e-3,
    )
    c.close(
        "18 NetCal-M's is 5.06, so NetCal's is not the widest",
        float(width.loc["NetCal-M", "measured"]),
        5.0616,
        tol=1e-3,
    )
    scored_width = width[width["status"].isin(["pass", "fail", "defines-bar"])]
    wider = sorted(scored_width[scored_width["measured"] > 4.202877].index)
    c.record(
        wider == ["NetCal-M", "null-prior"],
        "18 only NetCal-M and the returned prior have a wider interval than NetCal",
        f"{wider}",
    )
    prior_cov = card[(card["method"] == "null-prior") & card["key"].str.startswith("coverage_")]
    c.record(
        int((prior_cov["status"] == "pass").sum()) == 3,
        "18 null-prior clears three coverage levels, on an interval 4x the width bar",
        f"{int((prior_cov['status'] == 'pass').sum())} of 4",
    )

    # f85's reading: the deepest misses are in interval calibration, not point error.
    floors = {"null-prior", "null-segmentation", "naive-mean", "naive-median"}
    real = posed[~posed["method"].isin(floors)]
    worst = real.groupby("key")["ratio"].max()
    c.close(
        "18 the worst coverage miss among real methods is VHS24's 5.45x at 95%",
        float(worst["coverage_95"]),
        5.4527,
        tol=1e-3,
    )
    c.close(
        "18 the worst point-error miss is GRP's 3.33x",
        float(worst["point_error"]),
        3.3300,
        tol=1e-3,
    )
    c.close(
        "18 the worst width miss is NetCal-M's 2.03x",
        float(worst["width_90"]),
        2.0334,
        tol=1e-3,
    )
    worst_coverage = float(
        worst[["coverage_50", "coverage_68", "coverage_90", "coverage_95"]].max()
    )
    c.record(
        worst_coverage > float(worst["point_error"]),
        "18 interval calibration carries deeper misses than point error does",
        f"coverage {worst_coverage:.2f}x against point error {float(worst['point_error']):.2f}x",
    )

    # Every posed cell agrees with the ratio rule it was scored by.
    agree = (posed["status"] == "pass") == (posed["ratio"] <= 1.0)
    c.record(
        bool(agree.all()),
        "18 every posed cell's verdict agrees with its own ratio",
        f"{int(agree.sum())} of {len(posed)}",
    )


#: Every check group, so ``tests/test_step3_claims.py`` can run them one at a
#: time and name the group that broke rather than reporting one opaque failure.
CHECK_GROUPS = (
    check_parameter_counts,
    check_gain_factorial,
    check_benchmark_ratios,
    check_godambe,
    check_coverage_bars,
    check_covdrift,
    check_covariance_pair,
    check_drift_recovery,
    check_marginal_grid,
    check_sensitivity_ordering,
    check_device_probe,
    check_drift_leg_decomposition,
    check_drift_scale_range,
    check_overlap_drift,
    check_drift_cohort,
    check_drift_scale_v2,
    check_drift_ou,
    check_refit_pairs,
    check_netcalh,
    check_drift_conversion,
    check_drift_ladder,
    check_forward_ladder,
    check_threshold_drift_slope,
    check_curvature_trace,
    check_prior_span_quantile,
    check_two_corrections,
    check_tolerance_lag_reach,
    check_tolerance_sweep,
    check_break_skill,
    check_all_method_criteria,
    check_period_criteria,
)


def run_all() -> Checks:
    """Run every group, collecting failures rather than raising on the first."""
    c = Checks()
    for group in CHECK_GROUPS:
        try:
            group(c)
        except Exception as error:  # noqa: BLE001 - one broken group must not hide the rest
            c.record(False, f"{group.__name__} raised", repr(error))
    return c


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="print only failures")
    args = parser.parse_args(argv)
    return run_all().report(quiet=args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
