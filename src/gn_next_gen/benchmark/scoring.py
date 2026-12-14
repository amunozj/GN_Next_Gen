"""Scoring: point error at four time scales, and whether the intervals are honest.

ADR-007 asks for coverage, not only point errors, and the research notes are
specific about why.  Every one of the three approaches this project compares fails
in a way that shows up as a coverage failure before it shows up as a bias: the
joint model through misspecification, the global network through double-counted
days, simulation-based inference through extrapolation.  A157 scores RMS, mean,
relative and maximum-absolute difference and never scores an interval, so this is
the axis on which the comparison is new.

Metrics, per (scenario, realization, method):

* **centred RMSE** at daily, monthly, yearly and cycle-mean scales, beside the
  plain bias, because HOME scores at several averaging scales and a method can be
  unbiased daily and badly wrong per cycle;
* **cycle amplitude error** and **cycle-to-cycle ratio error** -- the quantity
  A157 found the linear methods skew, amplifying strong cycles and suppressing
  weak ones;
* **secular trend error** over 1610-, 1700- and 1850-present;
* **Maunder-Minimum mean level**, for S3;
* **CRPS** and **PIT** on yearly means, and empirical **interval coverage** at
  50/68/90/95%, aggregated by :func:`_yearly_sd`, which keeps the correlated and
  day-level parts of a method's uncertainty apart -- the single choice that decides
  whether the coverage figure is a measurement or an artifact;
* **observer acuity recovery**, where a method estimates one.

Coverage is reported at four levels because the sources disagree -- the spec says
50 and 90, the 7-step design says 68 and 95, the SBI note says 50/68/95 -- and
computing all four costs nothing.  The spec's 50 and 90 are the headline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kstest, norm

from gn_next_gen.baselines.base import CalibrationResult
from gn_next_gen.benchmark.observers import CASE_STUDY_KINDS
from gn_next_gen.benchmark.truth import Truth

#: Nominal central-interval levels.  The first two are the spec's headline.
COVERAGE_LEVELS = (0.50, 0.90, 0.68, 0.95)

#: Trend windows, as start years.  The record ends at the scenario's last day.
TREND_START_YEARS = (1610, 1700, 1850)

#: The Maunder Minimum, for the S3 level metric.
MAUNDER_YEARS = (1645, 1715)

#: The record cut into eras, as ``(label, first_year, last_year)`` inclusive.
#:
#: Pooled scores say which method is best overall and hide which method is best
#: *when*.  These nine windows are the grain the era tables and ``f41``'s winner
#: ribbon use, and every boundary is drawn from something in this repository
#: rather than from solar history -- the truth here is a replay of RGO cycles, so
#: only the observing *calendars* are real, and an era named for a real observer
#: would claim more than the benchmark can support.
ERAS: tuple[tuple[str, int, int], ...] = (
    # Almost no observers survive the 50-day minimum on the transplanted calendars.
    ("pre-network", 1610, 1644),
    # MAUNDER_YEARS, and where S3 inserts its grand minimum.
    ("maunder-window", 1645, 1715),
    # The overlap graph has zero edges across 1727-1745 (f28), so no chain crosses it.
    ("first-disconnection", 1716, 1748),
    # The second cut with zero edges, 1777-1798 (f28).
    ("second-disconnection", 1749, 1798),
    # Ends where S1's modern sub-network begins.
    ("pre-modern", 1799, 1873),
    # Dense network, but no overlap with the anchor's own epoch yet.
    ("pre-anchor", 1874, 1911),
    # RGO cycles 15-19 -- the anchoring itself (ADR-009, ``rgo_15_19``).
    ("anchor-epoch", 1912, 1969),
    # To the last year the v1.3 observation database covers.
    ("post-anchor", 1970, 2010),
    # Only gn_observer_extension_2026-10 reports here; v1.3 has ended.
    ("extension-only", 2011, 2026),
)

#: Era labels in record order, for a categorical axis.
ERA_ORDER: tuple[str, ...] = tuple(label for label, _, _ in ERAS)

#: **The** pool.  Every pooled number in Step 2 and Step 3 -- the headline table,
#: f18/f32, the coverage figures, the floor comparison, the yearly curve and the era
#: table -- runs over these three and no others, because they share a span
#: (1610-2026) and therefore share an estimand.
#:
#: S1 begins in 1874 and holds 20 of the 51 worlds, so pooling it with the rest
#: both steps a year-resolved curve at 1874 from the pool changing rather than from
#: any method's behaviour, and lets the easiest scenario carry 39% of a
#: whole-record claim.  S5 switches detection error off, so an exact method is
#: exactly right there: including it gives HoSc98 a coverage-50 of 0.495 against a
#: nominal 0.50 where S2-S4 give 0.388, which would invert the report's central
#: calibration claim on one degenerate world.
#:
#: Both are scored, and both keep their own rows in every table and their own
#: markers in ``pooling_figure``.  They are excluded from the *pool*, not from the
#: benchmark -- see ``docs/plans/step-2-pooling-unification.md``, decision 2.
POOLED_SCENARIOS: tuple[str, ...] = ("S2", "S3", "S4")

#: The two scenarios reported independently as the realism pair (PI, 2026-11-26).
#:
#: Neither is the realistic world by itself, which is why there are two.  S2
#: replays real cycles over the whole record and therefore has **no** grand
#: minimum where the real Sun had one; S3 puts one there, but at an imposed depth
#: (amplitudes divided by 30 over 1645-1715).  Each is a different counterfactual
#: about the era this project exists to reconstruct, so the report carries both and
#: lets the reader see which one a method is good at.
#: **The pair is S2 and S3p, not S2 and S3** (changed 2026-11-26, when S3p was
#: built).  S3's seeds are its own, so an S2/S3 difference mixes the grand minimum
#: with a different truth draw and a different observer population -- which is why
#: the 1.8-sigma coverage gap §9 first read as a scenario effect had to be
#: disowned.  S3p is S2's world with the minimum imposed on it, so the pair is a
#: paired test.  S3 stays in :data:`POOLED_SCENARIOS` and every pooled number with
#: it.
REALISM_PAIR: tuple[str, ...] = ("S2", "S3p")

#: Worlds built to be realistic rather than to stress a method, whatever their
#: seeding.  Wider than :data:`REALISM_PAIR`, which is the *contrast*: S3 belongs
#: here and not there.
REALISTIC_SCENARIOS: tuple[str, ...] = ("S2", "S3", "S3p")

#: The pure stress arm: an era-wide 1850 acuity jump applied to every observer at
#: once.  Pooled, because it is a world the methods have to survive; never called
#: realistic, because it is a designed trap.
STRESS_SCENARIOS: tuple[str, ...] = ("S4",)

#: The only scenario with a grand minimum in it, and therefore the only one on
#: which a Maunder-level number means anything.
#:
#: ``maunder_truth`` is finite on S2, S4 and S5 too -- 1645-1715 is a window of
#: dates, and every full-span world has one -- but there the window holds ordinary
#: replayed cycles, so a ratio near 1 is an easy claim about a normal era rather
#: than a hard one about a minimum.  Pooling the four gives GRP 2.3x where S3
#: alone gives 24.1x, which is the difference between a method that works and one
#: that does not.
GRAND_MINIMUM_SCENARIO = "S3"

#: Scored, reported, never pooled.  S1 is the development scenario (a short span
#: and the easy network); S5 is the scorer's own correctness check, where the
#: floors landing on 0.000 is what proves scorer and floors agree about truth.
#: S7, S8 and S9 are the drift-measurement calibration arms and are not scored as
#: baselines at all; they are listed here so every scenario has a pool kind.  S9
#: replaced S8 as the monotonicity arm when S8's truth was found to leave the
#: fitting model's acuity clip; S8 stays listed because its worlds stay on disk.
DIAGNOSTIC_SCENARIOS: tuple[str, ...] = (
    "S1",
    "S5",
    "S7",
    "S8",
    "S9",
    # The drift ladder: calibration arms for a drift measurement, never
    # pooled and never scored as baselines.
    "S11",
    "S12",
    "S13",
    # The linear-step ladder (ADR-016), the same thing for the MSH-per-sqrt-year
    # constant.  Also never pooled and never scored.
    "L1",
    "L2",
    "L3",
    "L4",
)

#: What a pool is for, carried in ``headline.csv`` so a pooled number can be
#: decomposed by a reader who has only the CSV.
POOL_KINDS: dict[str, str] = {
    "pooled": "pooled",
    **{scenario: "realistic" for scenario in REALISTIC_SCENARIOS},
    **{scenario: "stress" for scenario in STRESS_SCENARIOS},
    **{scenario: "diagnostic" for scenario in DIAGNOSTIC_SCENARIOS},
}

#: The pooled label, kept in one place because three tables and two figures filter
#: on it.
POOLED_LABEL = "pooled"


def score_pools(
    present, *, scenarios: tuple[str, ...] = POOLED_SCENARIOS
) -> dict[str, tuple[str, ...]]:
    """Every pool a score table reports, as ``{label: scenarios}``.

    The pooled label comes first and carries the intersection of ``scenarios``
    with what actually ran, so a ``--quick`` grid of two scenarios still produces
    a coherent table instead of a pool with a missing third.  Every scenario
    present then gets a pool of its own, which is what makes the pooled number
    decomposable.

    Parameters
    ----------
    present
        The scenario labels in the frame being scored.
    scenarios
        The scenarios the pooled label is built from.

    Returns
    -------
    dict
        ``{label: scenarios}``, pooled label first, then one label per scenario in
        the order they appear in :data:`POOL_KINDS` and then any unknown label.
    """
    seen = set(present)
    pools: dict[str, tuple[str, ...]] = {}
    inside = tuple(s for s in scenarios if s in seen)
    if inside:
        pools[POOLED_LABEL] = inside
    known = [s for s in POOL_KINDS if s != POOLED_LABEL and s in seen]
    for scenario in [*known, *sorted(seen - set(known))]:
        pools[scenario] = (scenario,)
    return pools


def era_of(year: int | np.ndarray) -> str | np.ndarray:
    """The era a year falls in, or ``"outside"`` beyond :data:`ERAS`."""
    years = np.asarray(year)
    out = np.full(years.shape, "outside", dtype=object)
    for label, first, last in ERAS:
        out[(years >= first) & (years <= last)] = label
    return out if out.ndim else str(out.item())


#: 1970-01-01 as a proleptic-Gregorian ordinal.
UNIX_EPOCH_ORDINAL = 719_163


def _calendar(date_ord: np.ndarray) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(date_ord, dtype=np.int64) - UNIX_EPOCH_ORDINAL, unit="D")


def align(truth: Truth, result: CalibrationResult) -> pd.DataFrame:
    """Truth beside estimate on the days both have, with the calendar attached."""
    reference = truth.reference_counts()
    frame = result.series.set_index("date_ord")
    common = frame.index.intersection(reference.index)
    out = pd.DataFrame(
        {
            "date_ord": common,
            "truth": reference.loc[common].to_numpy(dtype=float),
            "estimate": frame.loc[common, "gn"].to_numpy(dtype=float),
            "sd": frame.loc[common, "gn_sd"].to_numpy(dtype=float),
        }
    )
    # The decomposition, when the method supplies it.  A series written before the
    # columns existed falls back to the old independent-days rule, which
    # `uncertainty_scores` states in its own output as `sd_decomposed = 0`.
    for column in ("gn_sd_factor", "gn_sd_spread"):
        if column in frame.columns:
            out[column.removeprefix("gn_")] = frame.loc[common, column].to_numpy(dtype=float)
    calendar = _calendar(out["date_ord"].to_numpy())
    out["year"] = calendar.year
    out["month"] = calendar.year * 12 + calendar.month
    return out


def _bias_and_crmse(truth: np.ndarray, estimate: np.ndarray) -> tuple[float, float]:
    """Bias, and RMSE after removing it -- HOME's centred RMSE."""
    if len(truth) == 0:
        return np.nan, np.nan
    error = estimate - truth
    bias = float(error.mean())
    return bias, float(np.sqrt(((error - bias) ** 2).mean()))


def scale_errors(aligned: pd.DataFrame) -> dict[str, float]:
    """Bias and centred RMSE at daily, monthly and yearly scales."""
    out: dict[str, float] = {}
    bias, crmse = _bias_and_crmse(aligned["truth"].to_numpy(), aligned["estimate"].to_numpy())
    out["bias_daily"], out["crmse_daily"] = bias, crmse

    for label, key in (("monthly", "month"), ("yearly", "year")):
        grouped = aligned.groupby(key)[["truth", "estimate"]].mean()
        bias, crmse = _bias_and_crmse(grouped["truth"].to_numpy(), grouped["estimate"].to_numpy())
        out[f"bias_{label}"], out[f"crmse_{label}"] = bias, crmse
    return out


def cycle_boundaries(yearly: pd.Series, *, min_length: int = 7) -> list[tuple[int, int]]:
    """Cycle edges found as minima of the smoothed yearly truth.

    Derived from the truth itself rather than from a published cycle list, so the
    scorer never needs a date table the firewall would have to vet, and so it
    works on synthetic cycles whose timing is jittered by construction.
    """
    if len(yearly) < 2 * min_length:
        return []
    smoothed = yearly.rolling(3, center=True, min_periods=1).mean()
    values = smoothed.to_numpy()
    years = smoothed.index.to_numpy()

    minima = [0]
    for index in range(1, len(values) - 1):
        window = values[max(0, index - 3) : index + 4]
        if values[index] == window.min() and years[index] - years[minima[-1]] >= min_length:
            minima.append(index)
    minima.append(len(values) - 1)
    return [(int(years[minima[i]]), int(years[minima[i + 1]])) for i in range(len(minima) - 1)]


def cycle_errors(aligned: pd.DataFrame) -> dict[str, float]:
    """Amplitude and cycle-to-cycle ratio error -- A157's headline quantity."""
    yearly = aligned.groupby("year")[["truth", "estimate"]].mean()
    cycles = cycle_boundaries(yearly["truth"])
    if len(cycles) < 2:
        return {
            "n_cycles": 0,
            "cycle_amplitude_bias": np.nan,
            "cycle_amplitude_crmse": np.nan,
            "cycle_ratio_error": np.nan,
            "amplitude_slope": np.nan,
        }

    truth_amp, estimate_amp = [], []
    for start, end in cycles:
        window = yearly.loc[start:end]
        if window.empty:
            continue
        truth_amp.append(float(window["truth"].max()))
        estimate_amp.append(float(window["estimate"].max()))
    truth_amp, estimate_amp = np.array(truth_amp), np.array(estimate_amp)

    bias, crmse = _bias_and_crmse(truth_amp, estimate_amp)
    ratio_error = np.nan
    if len(truth_amp) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            truth_ratio = truth_amp[1:] / truth_amp[:-1]
            estimate_ratio = estimate_amp[1:] / estimate_amp[:-1]
        finite = np.isfinite(truth_ratio) & np.isfinite(estimate_ratio)
        if finite.any():
            ratio_error = float(np.mean(estimate_ratio[finite] - truth_ratio[finite]))

    # The A157 signature: does the method amplify strong cycles relative to weak
    # ones?  A positive slope of (estimate - truth) against truth amplitude is
    # exactly the secular bias they attribute to the linear scalings.
    slope = np.nan
    if len(truth_amp) > 2 and np.ptp(truth_amp) > 0:
        slope = float(np.polyfit(truth_amp, estimate_amp - truth_amp, 1)[0])

    return {
        "n_cycles": len(truth_amp),
        "cycle_amplitude_bias": bias,
        "cycle_amplitude_crmse": crmse,
        "cycle_ratio_error": ratio_error,
        "amplitude_slope": slope,
    }


def trend_errors(aligned: pd.DataFrame) -> dict[str, float]:
    """Error in the linear trend, per century, over several start years."""
    yearly = aligned.groupby("year")[["truth", "estimate"]].mean()
    out: dict[str, float] = {}
    for start in TREND_START_YEARS:
        window = yearly[yearly.index >= start]
        key = f"trend_error_{start}"
        if len(window) < 20:
            out[key] = np.nan
            continue
        years = window.index.to_numpy(dtype=float)
        truth_slope = np.polyfit(years, window["truth"].to_numpy(), 1)[0]
        estimate_slope = np.polyfit(years, window["estimate"].to_numpy(), 1)[0]
        out[key] = float((estimate_slope - truth_slope) * 100.0)
    return out


def maunder_level(aligned: pd.DataFrame) -> dict[str, float]:
    """Mean level over the Maunder window, truth and estimate."""
    low, high = MAUNDER_YEARS
    window = aligned[(aligned["year"] >= low) & (aligned["year"] <= high)]
    if window.empty:
        return {"maunder_truth": np.nan, "maunder_estimate": np.nan, "maunder_error": np.nan}
    truth = float(window["truth"].mean())
    estimate = float(window["estimate"].mean())
    return {
        "maunder_truth": truth,
        "maunder_estimate": estimate,
        "maunder_error": estimate - truth,
    }


def crps_gaussian(truth: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of a Gaussian predictive distribution."""
    sd = np.where(sd > 0, sd, np.nan)
    z = (truth - mean) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def _yearly_sd(block: pd.DataFrame) -> float:
    r"""The sd of a year's *mean*, respecting which part of the error averages down.

    A year's daily errors are not independent.  The dominant term in a chained
    method's uncertainty is the observer's calibration factor, which is the same on
    every day of that observer's career: averaging 300 days of it removes none of
    it.  Pooling the whole daily ``sd`` as ``sqrt(mean(sd^2) / n_days)`` -- which is
    what this scorer did until 2026-11-24 -- therefore shrinks a yearly interval by
    up to ``sqrt(365) ~ 19`` and reports an overconfidence the method never claimed.

    So the two parts are pooled differently.  The correlated part carries at its
    mean, because a constant error survives averaging unchanged; the day-level part
    divides by ``sqrt(n_days)``, because that part genuinely is independent:

    .. math::

        \sigma_{\rm year} = \sqrt{\langle\sigma_{\rm factor}\rangle^2
                                  + \langle\sigma_{\rm spread}^2\rangle / n}

    A method that supplies no decomposition keeps the old rule, so its number stays
    comparable with what was published, and ``sd_decomposed`` records which of the
    two was used.
    """
    n = max(len(block), 1)
    if not np.isfinite(block["sd"]).any() and not (
        "sd_factor" in block and np.isfinite(block["sd_factor"]).any()
    ):
        # A method that reports no uncertainty at all -- the naive floors, by
        # design.  NaN keeps it out of the coverage table instead of warning.
        return float("nan")
    if "sd_factor" in block and np.isfinite(block["sd_factor"]).any():
        factor = float(np.nanmean(block["sd_factor"]))
        spread = float(np.nanmean(np.square(block["sd_spread"])))
        return float(np.sqrt(factor**2 + spread / n))
    return float(np.sqrt(np.nanmean(np.square(block["sd"])) / n))


def yearly_frame(aligned: pd.DataFrame) -> pd.DataFrame:
    """One row per year: the means, the day count, and the sd of the year's mean.

    Both the pooled uncertainty scores and the per-era tables are built from this,
    deliberately.  They were two code paths once, and they drifted: the era-stratified
    coverage reported as finding F5 on 2026-11-22 was computed by hand and never
    recomputed after the 2026-11-24 fix to :func:`_yearly_sd`, so it went on quoting
    pre-fix numbers that the pooled table contradicted.  One frame, one aggregation
    rule, and the two cannot disagree again.
    """
    columns = ["sd"] + [c for c in ("sd_factor", "sd_spread") if c in aligned.columns]
    grouped = aligned.groupby("year")
    yearly = grouped.agg(
        truth=("truth", "mean"),
        estimate=("estimate", "mean"),
        n_days=("truth", "size"),
    )
    yearly["sd"] = grouped[columns].apply(_yearly_sd)
    return yearly


def uncertainty_scores(aligned: pd.DataFrame) -> dict[str, float]:
    """Coverage, CRPS and PIT on yearly means.

    Yearly rather than daily because that is the scale the series is used at, and
    because daily counts are integers whose Gaussian intervals would be scored
    against a discreteness the methods never claimed to model.  :func:`_yearly_sd`
    is where the aggregation lives, and it is the load-bearing choice in this
    module.
    """
    decomposed = "sd_factor" in aligned.columns and bool(np.isfinite(aligned["sd_factor"]).any())
    yearly = yearly_frame(aligned)
    out: dict[str, float] = {"n_years": int(len(yearly)), "sd_decomposed": int(decomposed)}

    valid = yearly[np.isfinite(yearly["sd"]) & (yearly["sd"] > 0)]
    if valid.empty:
        for level in COVERAGE_LEVELS:
            out[f"coverage_{int(level * 100)}"] = np.nan
        out |= {"crps_yearly": np.nan, "pit_ks": np.nan, "interval_width_90": np.nan}
        return out

    truth = valid["truth"].to_numpy()
    mean = valid["estimate"].to_numpy()
    sd = valid["sd"].to_numpy()

    for level in COVERAGE_LEVELS:
        half = norm.ppf(0.5 + level / 2) * sd
        inside = np.abs(truth - mean) <= half
        out[f"coverage_{int(level * 100)}"] = float(inside.mean())

    out["interval_width_90"] = float(np.mean(2 * norm.ppf(0.95) * sd))
    out["crps_yearly"] = float(np.nanmean(crps_gaussian(truth, mean, sd)))
    pit = norm.cdf((truth - mean) / sd)
    out["pit_ks"] = float(kstest(pit, "uniform").statistic)
    return out


def yearly_errors(
    aligned: pd.DataFrame, *, scenario: str = "", seed: int = 0, method: str = ""
) -> pd.DataFrame:
    """The per-year residual of one cell, with its era and its interval flags.

    :func:`score` reduces a cell to a single row, which is what the pooled tables
    need and is also why nothing in Step 2 could say *when* a method is wrong.  This
    keeps the year axis.  ``within_50`` and friends are the same central-interval
    tests :func:`uncertainty_scores` applies, on the same :func:`yearly_frame`, so an
    era's coverage and the pooled coverage are the same measurement at two grains.
    """
    yearly = yearly_frame(aligned)
    out = pd.DataFrame(
        {
            "scenario": scenario,
            "seed": seed,
            "method": method,
            "year": yearly.index.to_numpy(dtype=int),
            "era": era_of(yearly.index.to_numpy(dtype=int)),
            "n_days": yearly["n_days"].to_numpy(dtype=int),
            "truth": yearly["truth"].to_numpy(dtype=float),
            "estimate": yearly["estimate"].to_numpy(dtype=float),
            "sd": yearly["sd"].to_numpy(dtype=float),
        }
    )
    out["error"] = out["estimate"] - out["truth"]
    usable = np.isfinite(out["sd"]) & (out["sd"] > 0)
    for level in COVERAGE_LEVELS:
        half = norm.ppf(0.5 + level / 2) * out["sd"].to_numpy()
        inside = np.abs(out["error"].to_numpy()) <= half
        out[f"within_{int(level * 100)}"] = np.where(usable, inside, np.nan)
    return out


def _error_moments(block: pd.DataFrame) -> pd.Series:
    """Mean squared error, bias and level over whatever rows are handed in."""
    error = block["error"].to_numpy(dtype=float)
    finite = np.isfinite(error)
    if not finite.any():
        return pd.Series({"mse": np.nan, "bias": np.nan, "truth": np.nan, "n_years": 0})
    return pd.Series(
        {
            "mse": float(np.mean(np.square(error[finite]))),
            "bias": float(np.mean(error[finite])),
            "truth": float(np.nanmean(block["truth"].to_numpy(dtype=float)[finite])),
            "n_years": int(finite.sum()),
        }
    )


def _pool_scenarios(per_scenario: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Average per-scenario moments with equal weight per scenario.

    Equal weight, not equal weight per *world*: S1 holds 20 of the 51 worlds and S5
    holds one, so pooling rows would let one scenario's observer network decide the
    answer.  Squared error is averaged and then rooted, so the result is the RMSE of
    a scenario-balanced pool rather than the mean of three RMSEs.
    """
    grouped = per_scenario.groupby(keys, dropna=False)
    out = grouped.agg(
        mse=("mse", "mean"),
        bias=("bias", "mean"),
        truth=("truth", "mean"),
        n_scenarios=("scenario", "nunique"),
        n_worlds=("n_worlds", "sum"),
        n_years=("n_years", "sum"),
    ).reset_index()
    out["rmse"] = np.sqrt(out["mse"])
    return out


def pool_yearly(yearly: pd.DataFrame, *, scenarios: tuple[str, ...] = POOLED_SCENARIOS):
    """Per method and calendar year, the scenario-balanced RMSE, bias and level.

    One row per ``(method, year)``.  A method that emitted no day in a year has no
    row, so a curve drawn from this stops where the method's reach stops instead of
    reading as zero error -- which is :func:`score`'s reach result made continuous.
    """
    frame = yearly[yearly["scenario"].isin(scenarios)]
    if frame.empty:
        return pd.DataFrame(
            columns=["method", "year", "mse", "rmse", "bias", "truth", "n_scenarios", "n_worlds"]
        )
    per_scenario = (
        frame.groupby(["scenario", "method", "year"], dropna=False)
        .apply(_error_moments, include_groups=False)
        .reset_index()
    )
    counts = (
        frame.groupby(["scenario", "method", "year"], dropna=False)["seed"]
        .nunique()
        .rename("n_worlds")
        .reset_index()
    )
    per_scenario = per_scenario.merge(counts, on=["scenario", "method", "year"])
    return _pool_scenarios(per_scenario, ["method", "year"]).sort_values(["method", "year"])


def era_errors(yearly: pd.DataFrame, *, scenarios: tuple[str, ...] = POOLED_SCENARIOS):
    """Error, coverage and reach per method and era, per scenario and pooled.

    Every scenario gets its own rows and ``scenario = "pooled"`` carries the
    scenario-balanced average over ``scenarios``.  Keeping S1 and S5 as their own
    rows rather than dropping them is what makes the pooling checkable: if S1's
    ranking in an era disagrees with the pooled one, the table says so.

    ``reached`` is the share of the scenario's worlds in which the method emitted
    any day in that era -- the quantity that turns f41's gaps into a number, and
    the reason a 0.0 RMSE cell is never mistaken for a perfect one.
    """
    worlds = yearly.groupby("scenario")["seed"].nunique()

    moments = (
        yearly.groupby(["scenario", "method", "era"], dropna=False)
        .apply(_error_moments, include_groups=False)
        .reset_index()
    )
    extra = yearly.groupby(["scenario", "method", "era"], dropna=False).agg(
        n_worlds=("seed", "nunique"),
        **{
            f"coverage_{int(level * 100)}": (f"within_{int(level * 100)}", "mean")
            for level in COVERAGE_LEVELS
        },
    )
    per_scenario = moments.merge(extra.reset_index(), on=["scenario", "method", "era"])
    per_scenario["reached"] = per_scenario["n_worlds"] / per_scenario["scenario"].map(worlds)
    per_scenario["rmse"] = np.sqrt(per_scenario["mse"])

    pooled = _pool_scenarios(
        per_scenario[per_scenario["scenario"].isin(scenarios)], ["method", "era"]
    )
    for level in COVERAGE_LEVELS:
        key = f"coverage_{int(level * 100)}"
        pooled = pooled.merge(
            per_scenario[per_scenario["scenario"].isin(scenarios)]
            .groupby(["method", "era"], dropna=False)[key]
            .mean()
            .reset_index(),
            on=["method", "era"],
        )
    pooled = pooled.merge(
        per_scenario[per_scenario["scenario"].isin(scenarios)]
        .groupby(["method", "era"], dropna=False)["reached"]
        .mean()
        .reset_index(),
        on=["method", "era"],
    )
    pooled["scenario"] = "pooled"

    out = pd.concat([per_scenario, pooled], ignore_index=True)
    out["era"] = pd.Categorical(out["era"], categories=[*ERA_ORDER, "outside"], ordered=True)
    return out.sort_values(["scenario", "method", "era"]).reset_index(drop=True)


#: The period label :func:`period_errors` gives a year that the connectivity table
#: does not cover.  Carried as its own period rather than dropped: the year axis
#: differs world to world, and a silent drop would quietly shrink a denominator.
UNMATCHED_PERIOD = "unmatched"


def period_errors(
    yearly: pd.DataFrame,
    periods: pd.DataFrame,
    *,
    scenarios: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Error, coverage, width and reach per world and connectivity period.

    One row per ``(scenario, seed, method, period)`` -- the shape of
    ``scores.csv``, so that :func:`headline_scores` pools it under the step's own
    convention rather than a second one invented here.

    Three numbers are computed rather than borrowed, and the reasons are the
    traps:

    * **cRMSE, not RMSE.**  :func:`era_errors`' ``rmse`` is un-centred, and the
      acceptance card's point error is a *centred* RMSE.  Reusing the era table's
      column would silently change what the criterion means, so
      :func:`_bias_and_crmse` is applied to the period's own pairs.
    * **Width has no per-era analogue at all**, so it is rebuilt here exactly as
      :func:`uncertainty_scores` builds it: ``mean(2 * z(0.95) * sd)`` over the
      years whose ``sd`` is finite and positive.
    * **Reach's denominator is the period's observed years**, from ``periods``,
      not the years this method happens to have rows for.  A method with no row
      in a year scores no reach there, which is the whole point of the number.

    Parameters
    ----------
    yearly
        ``yearly_errors.csv``: one row per ``(scenario, seed, method, year)``,
        carrying ``truth, estimate, sd, error`` and the ``within_*`` flags.
    periods
        :func:`~gn_next_gen.benchmark.connectivity.period_table`'s output: one row
        per ``(scenario, seed, year)`` with a ``state``.  Years it does not cover
        land in :data:`UNMATCHED_PERIOD`; years it marks absent keep that label
        and are not a scoring period.
    scenarios
        Restrict to these scenarios first.  ``None`` keeps every scenario, which
        is what a caller pooling later wants.

    Returns
    -------
    pandas.DataFrame
        ``scenario, seed, method, period`` and the metrics ``bias_yearly,
        crmse_yearly, coverage_{50,68,90,95}, interval_width_90, reach,
        n_years, n_years_observed, n_years_interval``.
    """
    frame = yearly if scenarios is None else yearly[yearly["scenario"].isin(scenarios)]
    labelled = frame.merge(
        periods[["scenario", "seed", "year", "state"]].rename(columns={"state": "period"}),
        on=["scenario", "seed", "year"],
        how="left",
    )
    labelled["period"] = labelled["period"].fillna(UNMATCHED_PERIOD)

    observed = (
        periods.groupby(["scenario", "seed", "state"], dropna=False)
        .size()
        .rename("n_years_observed")
        .reset_index()
        .rename(columns={"state": "period"})
    )

    rows = []
    keys = ["scenario", "seed", "method", "period"]
    for (scenario, seed, method, period), block in labelled.groupby(keys, dropna=False, sort=True):
        error = block["error"].to_numpy(dtype=float)
        finite = np.isfinite(error)
        truth = block["truth"].to_numpy(dtype=float)[finite]
        estimate = block["estimate"].to_numpy(dtype=float)[finite]
        bias, crmse = _bias_and_crmse(truth, estimate)

        sd = block["sd"].to_numpy(dtype=float)
        usable = np.isfinite(sd) & (sd > 0)
        width = float(np.mean(2 * norm.ppf(0.95) * sd[usable])) if usable.any() else np.nan

        row = {
            "scenario": scenario,
            "seed": int(seed),
            "method": method,
            "period": str(period),
            "bias_yearly": bias,
            "crmse_yearly": crmse,
            "interval_width_90": width,
            "n_years": int(finite.sum()),
            "n_years_interval": int(usable.sum()),
        }
        for level in COVERAGE_LEVELS:
            flags = block[f"within_{int(level * 100)}"].to_numpy(dtype=float)
            scored = np.isfinite(flags)
            row[f"coverage_{int(level * 100)}"] = (
                float(flags[scored].mean()) if scored.any() else np.nan
            )
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.merge(observed, on=["scenario", "seed", "period"], how="left")
    out["reach"] = out["n_years"] / out["n_years_observed"]
    ordered = [
        *keys,
        "bias_yearly",
        "crmse_yearly",
        *[f"coverage_{int(level * 100)}" for level in sorted(COVERAGE_LEVELS)],
        "interval_width_90",
        "reach",
        "n_years",
        "n_years_observed",
        "n_years_interval",
    ]
    return out[ordered].sort_values(keys, ignore_index=True)


#: Columns of ``scores.csv`` that identify a cell rather than score it.
_SCORE_KEYS: tuple[str, ...] = ("scenario", "seed", "method", "anchoring", "perturbation")

#: The metrics the committed headline table carries.  The full table in
#: ``outputs/`` pools every numeric column; this is the subset the reports quote,
#: kept short so the committed CSV stays a summary.
HEADLINE_METRICS: tuple[str, ...] = (
    "bias_daily",
    "crmse_daily",
    "bias_monthly",
    "crmse_monthly",
    "bias_yearly",
    "crmse_yearly",
    "crps_yearly",
    "coverage_50",
    "coverage_90",
    "interval_width_90",
    "amplitude_slope",
    "cycle_amplitude_crmse",
    "trend_error_1610",
    "trend_error_1850",
    "maunder_error",
    "acuity_rmse",
)


def headline_scores(
    scores: pd.DataFrame,
    *,
    scenarios: tuple[str, ...] = POOLED_SCENARIOS,
    metrics: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """The pooled score table, long, with every scenario also on its own.

    One row per ``(pool, method, metric)``.  **Long rather than wide, because the
    denominators differ per metric**: ``maunder_error`` is scored in 62% of S2-S4
    cells and in none of S1's, since a method that never reaches 1645-1715 emits
    nothing to score there.  A wide table gives every column the same apparent
    pool; this one carries ``n_worlds`` and ``n_scenarios`` beside each value, so
    "the pooled Maunder error" can never be read as resting on 30 worlds when it
    rests on 19.

    Weighting is **equal per scenario**, not equal per world: the value is the
    mean over scenarios of each scenario's mean over its worlds.  Inside
    :data:`POOLED_SCENARIOS` that is identical to the row mean -- S2, S3 and S4
    hold exactly ten worlds each -- and it stays correct if a count ever changes,
    which is the whole reason the old convention went wrong.

    The statistic is the **mean** of a per-world score, never the median.  The
    two were mixed in Step 3 §9 (medians in the prose, means in f32 and in the
    acceptance bar); see ``docs/plans/step-2-pooling-unification.md``, F6.

    Parameters
    ----------
    scores
        ``scores.csv`` as written by ``score_benchmark.py``: one row per
        ``(scenario, seed, method)``.  Structural-ensemble rows, which carry a
        non-empty ``perturbation``, are dropped -- they perturb a method's own
        free choices and belong to f22, not to a world pool.

        A re-score **arm** is not a perturbation and is **not** dropped: it is
        the whole grid refitted under a different code state, and it pools
        exactly like the released one.  Its tag rides in ``arm``.  Until
        2026-12-14 ``score_benchmark.py --tag`` wrote that tag into
        ``perturbation`` instead, so every tagged arm's headline table came out
        empty and nothing said why; ``scores.csv`` files written before that
        date carry the old shape.
    scenarios
        The scenarios the ``"pooled"`` label is built from.
    metrics
        The metrics to pool.  ``None`` pools every numeric column that is not a
        key, which is what the full table in ``outputs/`` wants;
        :data:`HEADLINE_METRICS` is the committed subset.

    Returns
    -------
    pandas.DataFrame
        Columns ``pool``, ``pool_kind``, ``method``, ``metric``, ``value``,
        ``n_worlds``, ``n_scenarios``.  A metric a pool never scored keeps its row
        with a NaN value and ``n_worlds = 0``, because a missing row and a missing
        measurement are different things.
    """
    frame = scores
    if "perturbation" in frame.columns:
        tagged = frame["perturbation"].astype("string").fillna("")
        frame = frame[tagged == ""]
    if frame.empty:
        return pd.DataFrame(
            columns=["pool", "pool_kind", "method", "metric", "value", "n_worlds", "n_scenarios"]
        )

    if metrics is None:
        chosen = [
            column
            for column in frame.columns
            if column not in _SCORE_KEYS and pd.api.types.is_numeric_dtype(frame[column])
        ]
    else:
        chosen = [column for column in metrics if column in frame.columns]

    out = []
    for label, members in score_pools(frame["scenario"].unique(), scenarios=scenarios).items():
        block = frame[frame["scenario"].isin(members)]
        per_scenario = block.groupby(["scenario", "method"], dropna=False)[chosen]
        # `mean` skips a world that did not score the metric and `count` is how
        # many did, so the two together say what the value rests on.
        value = per_scenario.mean().groupby("method").mean()
        counts = per_scenario.count()
        worlds = counts.groupby("method").sum()
        contributing = (counts > 0).groupby("method").sum()

        def _long(wide: pd.DataFrame, name: str) -> pd.DataFrame:
            return wide.reset_index().melt(id_vars="method", var_name="metric", value_name=name)

        merged = (
            _long(value, "value")
            .merge(_long(worlds, "n_worlds"), on=["method", "metric"])
            .merge(_long(contributing, "n_scenarios"), on=["method", "metric"])
        )
        merged.insert(0, "pool", label)
        merged.insert(1, "pool_kind", POOL_KINDS.get(label, "scenario"))
        out.append(merged)

    table = pd.concat(out, ignore_index=True)
    table["metric"] = pd.Categorical(table["metric"], categories=chosen, ordered=True)
    return table.sort_values(["pool", "method", "metric"], ignore_index=True)


def acuity_recovery(result: CalibrationResult, parameters: pd.DataFrame) -> dict[str, float]:
    """How well a method recovered each observer's true acuity threshold.

    Only UEA21 and GRP estimate an acuity at all; the scalings report NaN, which
    the score table shows rather than hides.  That absence is informative: a
    method that never estimates an observer's acuity cannot report how uncertain
    it is about one.
    """
    if result.observers.empty or "recovered_threshold_msh" not in result.observers:
        return {"n_acuity": 0, "acuity_bias": np.nan, "acuity_rmse": np.nan}
    merged = result.observers.merge(
        parameters[["station", "base_threshold_msh", "kind"]], on="station", how="inner"
    )
    merged = merged[np.isfinite(merged["recovered_threshold_msh"])]
    merged = merged[merged["kind"] != "reference"]
    if merged.empty:
        return {"n_acuity": 0, "acuity_bias": np.nan, "acuity_rmse": np.nan}
    error = merged["recovered_threshold_msh"] - merged["base_threshold_msh"]
    return {
        "n_acuity": int(len(merged)),
        "acuity_bias": float(error.mean()),
        "acuity_rmse": float(np.sqrt((error**2).mean())),
    }


#: Smallest break, in log scale, that a fitted observer-year trajectory could be
#: expected to show.  Per-observer sd of ``log k`` runs 0.1-0.3 on a real network
#: (Step 3 §8), so a jump below ~0.2 is inside the noise of the quantity a
#: detector reads.  Used only to *report* POD twice, never to drop a break from
#: the pooled number.
DETECTABLE_JUMP = 0.2


def break_detection_skill(
    detections: pd.DataFrame | None,
    truth_breaks: pd.DataFrame | None,
    *,
    tolerance_days: int = 365,
    n_opportunities: int | None = None,
) -> dict[str, float]:
    """Contingency skill for break detection, HOME-style.

    None of the seven ported baselines detects breaks, so this returns NaN for
    all of them -- which is the point.  Break attribution is one of the things a
    joint model adds, and the benchmark has to be able to score it when Steps 3-4
    produce a method that tries.

    **NaN here has two distinct causes and the column cannot tell them apart.**
    Either the method emitted no ``break_detections``, or the world predates
    ``sealed/observer_breaks.parquet`` and there is no truth to score against.
    Both are honest absences; neither is a skill of zero, which is why this
    returns NaN rather than 0.0.

    **The Heidke score needs a sample space, and that was the defect here.**  Its
    first version set correct rejections to zero, which makes
    ``HSS = -2 b c / [(a+b) b + (a+c) c]``: never positive, and NaN for a
    *perfect* detector, because ``b = c = 0`` empties the denominator.  Measured
    on three breaks: a detector that finds all three and raises no false alarm
    scored NaN, and one that finds one of three with one false alarm scored -0.5.
    Criterion A21 asks for a finite number, and under that arithmetic the only way
    to get one was to be wrong.  So ``n_opportunities`` -- how many observer-years
    the detector actually examined -- is now what defines ``d``, and a method
    reports it beside its detections.  Without it POD and FAR are still returned
    and the Heidke score is NaN, because a skill score against an undefined
    sample space is not a measurement.

    ``break_pod_large`` is POD restricted to breaks the record could plausibly
    show.  Jumps are drawn ``N(0, 0.35)`` in log, so a good fraction are
    arbitrarily close to zero; pooling them bounds POD below for a reason that is
    the generator's and not the method's.  Both numbers are reported, with the
    count behind each, so neither can be quoted without the other.
    """
    missing = {
        "break_pod": np.nan,
        "break_far": np.nan,
        "break_heidke": np.nan,
        "break_pod_large": np.nan,
        "break_n_truth": np.nan,
        "break_n_detected": np.nan,
    }
    if detections is None or detections.empty:
        return missing
    if truth_breaks is None or truth_breaks.empty:
        return missing

    found = np.zeros(len(truth_breaks), dtype=bool)
    for position, (station, day) in enumerate(
        zip(truth_breaks["station"], truth_breaks["date_ord"], strict=True)
    ):
        near = detections[
            (detections["station"] == station)
            & (np.abs(detections["date_ord"] - day) <= tolerance_days)
        ]
        found[position] = not near.empty
    hits = int(found.sum())
    misses = int(len(truth_breaks) - hits)
    false_alarms = max(len(detections) - hits, 0)
    pod = hits / max(hits + misses, 1)
    far = false_alarms / max(hits + false_alarms, 1)

    # POD over the breaks a fitted trajectory could carry at all.  ``jump`` comes
    # from ``observer_breaks.parquet``; a caller that supplies days alone gets NaN
    # here rather than a silent stratification over a column that is not there.
    pod_large = np.nan
    if "jump" in truth_breaks.columns:
        large = np.abs(np.asarray(truth_breaks["jump"], dtype=float)) >= DETECTABLE_JUMP
        if large.any():
            pod_large = float(found[large].mean())

    heidke = np.nan
    if n_opportunities is not None:
        # ``d``: observer-years the detector examined that held no break and drew
        # no detection.  Clipped at zero because a method may raise more
        # detections than it had opportunities if its own bookkeeping disagrees,
        # and a negative cell would silently produce a plausible-looking score.
        correct = max(int(n_opportunities) - hits - misses - false_alarms, 0)
        denominator = (hits + misses) * (misses + correct) + (hits + false_alarms) * (
            false_alarms + correct
        )
        if denominator:
            heidke = 2.0 * (hits * correct - misses * false_alarms) / denominator

    return {
        "break_pod": float(pod),
        "break_far": float(far),
        "break_heidke": float(heidke),
        "break_pod_large": pod_large,
        "break_n_truth": float(len(truth_breaks)),
        "break_n_detected": float(len(detections)),
    }


def score(
    truth: Truth,
    result: CalibrationResult,
    parameters: pd.DataFrame,
    *,
    scenario: str = "",
    seed: int = 0,
    aligned: pd.DataFrame | None = None,
    truth_breaks: pd.DataFrame | None = None,
) -> dict:
    """Every metric for one (scenario, realization, method) cell.

    ``aligned`` lets a caller that also wants the per-year table (:func:`yearly_errors`)
    hand in the frame it already built, so the join runs once per cell rather than twice.
    """
    if aligned is None:
        aligned = align(truth, result)
    row: dict = {
        "scenario": scenario,
        "seed": seed,
        "method": result.name,
        "anchoring": truth.anchoring,
        "n_days_scored": int(len(aligned)),
    }
    if aligned.empty:
        return row
    row |= scale_errors(aligned)
    row |= cycle_errors(aligned)
    row |= trend_errors(aligned)
    row |= maunder_level(aligned)
    row |= uncertainty_scores(aligned)
    row |= acuity_recovery(result, parameters)
    row |= break_detection_skill(
        result.meta.get("break_detections"),
        truth_breaks,
        n_opportunities=result.meta.get("break_opportunities"),
    )
    return row


def _spread(values: pd.Series, total: int, prefix: str) -> dict[str, float]:
    """Median, quartiles and full range of the finite values, with their count."""
    finite = values[np.isfinite(values)]
    if prefix == "scale":
        finite = finite[finite > 0]
    if finite.empty:
        return {
            f"{prefix}_n_finite": 0,
            f"{prefix}_n_replicates": total,
            f"{prefix}_median": np.nan,
            f"{prefix}_q1": np.nan,
            f"{prefix}_q3": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
        }
    return {
        f"{prefix}_n_finite": int(len(finite)),
        f"{prefix}_n_replicates": total,
        f"{prefix}_median": float(finite.median()),
        f"{prefix}_q1": float(finite.quantile(0.25)),
        f"{prefix}_q3": float(finite.quantile(0.75)),
        f"{prefix}_min": float(finite.min()),
        f"{prefix}_max": float(finite.max()),
    }


def _off_by(ratio: float) -> float:
    """How far a scale factor sits from the truth, as a factor in either direction."""
    if not np.isfinite(ratio) or ratio <= 0:
        return np.nan
    return float(max(ratio, 1.0 / ratio))


def summarise_case_studies(cases: pd.DataFrame) -> pd.DataFrame:
    """One row per case-study observer and method, across all replicates.

    ``case_study_observers.csv`` holds one row per (scenario, seed, observer,
    method) -- fifty replicates behind every point `f25`/`f26` draw.  Reading a
    single one of them would put an arbitrary draw in the figure and let a claim
    about typical behaviour rest on it, so the figure and the committed table are
    both built here: median, interquartile range, full range, and how many
    replicates produced a finite answer at all.

    ``scale_off_by_median`` and ``scale_off_by_worst`` are the typical and
    worst-case distance from the truth, as a factor in whichever direction the
    method erred, so a "this method is off by more than 2x" count is checkable
    from the table without re-deriving it.

    Parameters
    ----------
    cases
        Per-replicate rows, as ``score_benchmark.py`` writes them.

    Returns
    -------
    pandas.DataFrame
        One row per ``(kind, method)``, ordered by case-study kind.
    """
    rows = []
    for (kind, method), block in cases.groupby(["kind", "method"], sort=False):
        true_acuity = block["true_threshold_msh"].dropna().unique()
        row = {
            "kind": kind,
            "method": method,
            "true_threshold_msh": float(true_acuity[0]) if len(true_acuity) else np.nan,
        }
        row |= _spread(block["recovered_threshold_msh"], len(block), "acuity")
        row |= _spread(block["factor_ratio"], len(block), "scale")
        row["scale_off_by_median"] = _off_by(row["scale_median"])
        worst = [_off_by(value) for value in (row["scale_min"], row["scale_max"])]
        row["scale_off_by_worst"] = float(np.nanmax(worst)) if np.isfinite(worst).any() else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    order = {kind: index for index, kind in enumerate(CASE_STUDY_KINDS)}
    summary["_kind"] = summary["kind"].map(lambda k: order.get(k, len(order)))
    return summary.sort_values(["_kind", "method"]).drop(columns="_kind").reset_index(drop=True)
