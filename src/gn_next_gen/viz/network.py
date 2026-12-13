"""Step 3's figures, f29-f40.

Figure-first, per ``CLAUDE.md``: the results doc has to be readable without
opening a file, so every claim names a figure and every figure carries a caption
that states the claim rather than labelling the axes again.

One caption rule specific to this step and repeated in several of these panels:
**effective resistance is the random part of the scale uncertainty and nothing
else.**  Ranked idea 7's own cost column says so -- "Captures random error only;
systematic bias adds coherently" -- so a resistance panel must never be read as
the 17th century's total scale uncertainty.  What probes the systematic part is
the loop closure in f30 and the two-kernel disagreement in f38.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from gn_next_gen.graph.overlap import decimal_year
from gn_next_gen.viz.style import STATUS, caption, figure_style, sequential_colors

#: Resistance spans many decades, so every resistance axis is symlog with one
#: shared threshold -- comparability across panels matters more than filling each.
RESISTANCE_LINTHRESH = 1e-6


def _years(ordinals) -> np.ndarray:
    return np.asarray(decimal_year(np.asarray(ordinals, dtype=float)))


def _unreachable_marker(ax, values: np.ndarray, finite_max: float, theme, label: str):
    if len(values) == 0:
        return
    ax.scatter(
        values,
        np.full(len(values), finite_max * 3.0),
        s=18,
        marker="^",
        color=STATUS["critical"],
        label=label,
        zorder=3,
    )


def resistance_figure(
    diagnostics: pd.DataFrame,
    by_year: dict[str, pd.DataFrame],
    anchor_pairs: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    """f29 -- how far each observer, and each year, sits from each anchor."""
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.5))
        names = [
            c[len("resistance_") :] for c in diagnostics.columns if c.startswith("resistance_")
        ]

        ax = axes[0]
        finite_max = 1.0
        for slot, name in enumerate(names):
            column = f"resistance_{name}"
            values = diagnostics[column].to_numpy()
            good = np.isfinite(values)
            if good.any():
                finite_max = max(finite_max, float(np.nanmax(values[good])))
            ax.scatter(
                diagnostics.loc[good, "first_year"],
                values[good],
                s=12,
                alpha=0.7,
                color=theme["categorical"][slot],
                label=f"{name} ({int(good.sum())} reachable)",
            )
        unreachable = diagnostics[~diagnostics["anchored"]]
        _unreachable_marker(
            ax,
            unreachable["first_year"].to_numpy(),
            finite_max,
            theme,
            f"no path to any anchor ({len(unreachable)})",
        )
        ax.set_yscale("symlog", linthresh=RESISTANCE_LINTHRESH)
        ax.set_xlabel("observer's first year")
        ax.set_ylabel("effective resistance to the anchor")
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.set_title("per observer", fontsize=9)

        ax = axes[1]
        for slot, (name, table) in enumerate(sorted(by_year.items())):
            inside = table[table["anchored"]]
            ax.plot(
                inside["year"],
                inside["resistance"],
                lw=1.2,
                color=theme["categorical"][slot],
                label=name,
            )
            severed = table[~table["anchored"] & (table["n_active"] > 0)]
            if not severed.empty:
                ax.scatter(
                    severed["year"],
                    np.full(len(severed), RESISTANCE_LINTHRESH / 3.0),
                    s=5,
                    marker="x",
                    color=STATUS["critical"],
                )
        ax.set_yscale("symlog", linthresh=RESISTANCE_LINTHRESH)
        ax.set_xlabel("year")
        ax.set_ylabel("resistance from the year to the anchor")
        ax.legend(fontsize=7.5, frameon=False)
        ax.set_title("per year (x = severed)", fontsize=9)

        ax = axes[2]
        if anchor_pairs.empty:
            ax.text(0.5, 0.5, "no anchor pair", ha="center", va="center", fontsize=8)
            ax.set_axis_off()
        else:
            labels = [f"{row.anchor_a}\n{row.anchor_b}" for row in anchor_pairs.itertuples()]
            values = anchor_pairs["resistance"].to_numpy(dtype=float)
            drawn = np.where(np.isfinite(values), values, RESISTANCE_LINTHRESH / 3.0)
            colors = [
                theme["categorical"][2] if ok else STATUS["critical"]
                for ok in anchor_pairs["connected"]
            ]
            ax.bar(labels, drawn, color=colors)
            for index, (value, ok) in enumerate(
                zip(values, anchor_pairs["connected"], strict=True)
            ):
                ax.text(
                    index,
                    drawn[index],
                    f"{value:.2e}" if ok else "severed",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
            ax.set_yscale("symlog", linthresh=RESISTANCE_LINTHRESH)
            ax.set_ylabel("resistance between anchors")
        ax.set_title("between the two anchorings", fontsize=9)

        caption(
            fig,
            "Resistance is the random part of the scale uncertainty only; systematic "
            "per-link bias adds coherently and is not in these panels.",
            mode,
        )
    return fig


def reach_figure(
    diagnostics: pd.DataFrame,
    cut: pd.DataFrame,
    by_year: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    """f39 -- components, bridges, and the years no chain crosses."""
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.4))

        ax = axes[0]
        sizes = diagnostics.groupby("component").size().sort_values(ascending=False)
        ax.bar(
            np.arange(len(sizes)),
            sizes.to_numpy(),
            color=theme["categorical"][0],
        )
        ax.set_yscale("log")
        ax.set_xlabel("connected component (largest first)")
        ax.set_ylabel("observers")
        ax.set_title(f"{len(sizes)} components, largest {int(sizes.iloc[0])}", fontsize=9)

        ax = axes[1]
        anchored = diagnostics["anchored"].sum()
        floating = len(diagnostics) - anchored
        on_bridge = diagnostics["on_bridge"].sum()
        ax.bar(
            ["anchored", "fingerprint\nonly", "on a bridge"],
            [anchored, floating, on_bridge],
            color=[
                theme["categorical"][2],
                STATUS["critical"],
                theme["categorical"][3],
            ],
        )
        for index, value in enumerate([anchored, floating, on_bridge]):
            ax.text(index, value, f"{int(value)}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("observers")
        ax.set_title("who the anchor can reach", fontsize=9)

        ax = axes[2]
        usable = cut[(cut["n_before"] >= 10) & (cut["n_after"] >= 10)]
        ax.fill_between(
            usable["year"], usable["n_edges"], step="mid", color=theme["categorical"][0], alpha=0.8
        )
        severed = usable[usable["n_edges"] == 0]
        if not severed.empty:
            ax.scatter(
                severed["year"],
                np.zeros(len(severed)),
                s=10,
                marker="x",
                color=STATUS["critical"],
                label=f"{len(severed)} severed years",
                zorder=3,
            )
            ax.legend(fontsize=7.5, frameon=False)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlabel("year")
        ax.set_ylabel("edges crossing the year")
        ax.set_title("where the chain is severed", fontsize=9)

        caption(
            fig,
            "A floating component has one exact Laplacian null mode, so its level "
            "rests entirely on the smoothness prior rather than on any overlap.",
            mode,
        )
    return fig


def loop_closure_figure(
    closure: pd.DataFrame,
    comparison: pd.DataFrame | None = None,
    mode: str = "light",
) -> plt.Figure:
    """f30 -- path consistency, and whether concurrent beats chained with distance."""
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

        ax = axes[0]
        if closure.empty:
            ax.text(
                0.5,
                0.5,
                "no closed loop with an estimate on every edge",
                ha="center",
                va="center",
                fontsize=8,
            )
            ax.set_axis_off()
        else:
            ax.hist(
                closure["closure"],
                bins=40,
                color=theme["categorical"][0],
            )
            ax.axvline(0.0, color=theme["text_secondary"], lw=1.0, ls="--")
            median = float(closure["abs_closure"].median())
            ax.set_xlabel("loop closure in log scale")
            ax.set_ylabel("loops")
            ax.set_title(f"{len(closure)} loops, median |closure| {median:.3f}", fontsize=9)

        ax = axes[1]
        if comparison is None or comparison.empty:
            ax.text(
                0.5,
                0.5,
                "awaiting the benchmark grid\n(NetCal vs Pathfinding by resistance)",
                ha="center",
                va="center",
                fontsize=8,
                color=theme["text_secondary"],
            )
            ax.set_axis_off()
        else:
            ax.scatter(
                comparison["resistance"],
                comparison["advantage"],
                s=6,
                color=theme["categorical"][1],
                alpha=0.18,
                linewidths=0,
            )
            # Eleven thousand points show their outliers, not their trend, and
            # the trend is the whole criterion.  The binned median is what the
            # claim is actually read off; the cloud behind it is the spread.
            usable = comparison[comparison["resistance"] > 0]
            if len(usable) > 50:
                import pandas as _pd

                bins = _pd.qcut(np.log10(usable["resistance"]), 8, duplicates="drop")
                grouped = usable.groupby(bins, observed=True).agg(
                    x=("resistance", "median"), y=("advantage", "median")
                )
                ax.plot(
                    grouped["x"],
                    grouped["y"],
                    color=theme["categorical"][0],
                    lw=2.0,
                    marker="o",
                    ms=4,
                    label="binned median",
                )
                slope = np.polyfit(np.log10(usable["resistance"]), usable["advantage"], 1)[0]
                ax.annotate(
                    f"slope {slope:+.3f} / decade",
                    xy=(0.03, 0.04),
                    xycoords="axes fraction",
                    fontsize=8,
                    color=theme["categorical"][0],
                )
                ax.legend(fontsize=7.5, frameon=False, loc="upper left")
            ax.axhline(0.0, color=theme["text_secondary"], lw=1.0, ls="--")
            ax.set_xscale("symlog", linthresh=RESISTANCE_LINTHRESH)
            ax.set_xlabel("effective resistance to the anchor")
            ax.set_ylabel("chained error - concurrent error")
            # Clipped to the central 96%, and the count outside is printed rather
            # than dropped: a handful of observers off by a factor of twenty set
            # a range in which the trend -- the thing the criterion is about --
            # is a flat line near the axis.
            if len(comparison) > 50:
                lo, hi = np.percentile(comparison["advantage"], [2, 98])
                pad = 0.12 * (hi - lo)
                outside = int(
                    ((comparison["advantage"] < lo) | (comparison["advantage"] > hi)).sum()
                )
                ax.set_ylim(lo - pad, hi + pad)
                ax.annotate(
                    f"{outside} of {len(comparison)} outside",
                    xy=(0.97, 0.04),
                    xycoords="axes fraction",
                    ha="right",
                    fontsize=7,
                    color=theme["text_secondary"],
                )
            ax.set_title("concurrent's advantage against distance", fontsize=9)

        closing = (
            "A consistent set of per-observer scales closes every loop exactly, so a "
            "non-zero closure is misfit that no choice of scale can remove."
        )
        if comparison is not None and not comparison.empty:
            closing += (
                "  Right: the concurrent fit's deficit shrinks steadily with distance "
                "from the anchor, which is the mechanism effective resistance predicts "
                "-- it starts behind and catches up, rather than winning everywhere."
            )
        caption(
            fig,
            closing,
            mode,
        )
    return fig


def runtime_figure(stages: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f40 -- measured wall clock per stage, against the stated target."""
    with figure_style(mode) as theme:
        fig, ax = plt.subplots(figsize=(9.8, 4.0))
        order = stages.sort_values("seconds")
        colors = [
            STATUS["critical"] if row.seconds > row.budget else theme["categorical"][0]
            for row in order.itertuples()
        ]
        ax.barh(order["stage"], order["seconds"], color=colors)
        for index, row in enumerate(order.itertuples()):
            ax.text(
                row.seconds,
                index,
                f" {row.seconds:.1f}s",
                va="center",
                fontsize=7.5,
            )
        ax.set_xscale("log")
        ax.set_xlabel("wall clock (s), measured")
        caption(
            fig,
            "Measured on this machine, not estimated; a bar past its budget is drawn "
            "in the warning colour.",
            mode,
        )
    return fig


def parameter_figure(
    observers: pd.DataFrame, slots: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f37 -- the observer parameter table as a picture."""
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.4))

        ax = axes[0]
        ax.scatter(
            slots["year"],
            slots["threshold_msh"],
            s=4,
            alpha=0.25,
            color=theme["categorical"][0],
        )
        ax.set_yscale("log")
        ax.set_xlabel("year")
        ax.set_ylabel("fitted acuity threshold (MSH)")
        ax.set_title("acuity through time", fontsize=9)

        ax = axes[1]
        ax.hist(
            observers["drift_log_range"].dropna(),
            bins=40,
            color=theme["categorical"][1],
        )
        ax.set_xlabel("log range of the rate over a career")
        ax.set_ylabel("observers")
        ax.set_title("how much each career drifts", fontsize=9)

        ax = axes[2]
        finite = observers[np.isfinite(observers["factor"])]
        ax.scatter(
            finite["recovered_threshold_msh"],
            finite["factor"],
            s=14,
            alpha=0.7,
            color=theme["categorical"][2],
        )
        ax.set_xscale("log")
        ax.set_xlabel("fitted acuity threshold (MSH)")
        ax.set_ylabel("calibration factor 1/r")
        ax.set_title("the two are not independent", fontsize=9)

        caption(
            fig,
            "The acuity is weakly identified -- d log k / d log T is about -0.24 -- so "
            "the factor is the quantity to read, not the threshold.",
            mode,
        )
    return fig


def series_figure(
    series: dict[str, pd.DataFrame],
    sensitivity: dict[str, pd.DataFrame] | None = None,
    mode: str = "light",
) -> plt.Figure:
    """f36 -- the released series under both anchorings, and their difference."""
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.6), sharex=True)

        ax = axes[0]
        yearly = {}
        for slot, (name, table) in enumerate(sorted(series.items())):
            frame = table.copy()
            frame["year"] = np.floor(_years(frame["date_ord"]))
            grouped = frame.groupby("year")
            mean = grouped["gn"].mean()
            sd = grouped["gn_sd"].mean()
            yearly[name] = mean
            ax.plot(
                mean.index, mean.to_numpy(), lw=1.1, color=theme["categorical"][slot], label=name
            )
            ax.fill_between(
                mean.index,
                (mean - 2 * sd).clip(lower=0).to_numpy(),
                (mean + 2 * sd).to_numpy(),
                color=theme["categorical"][slot],
                alpha=0.18,
                lw=0,
            )
        ax.set_ylabel("reference-equivalent groups/day")
        ax.legend(fontsize=7.5, frameon=False)
        ax.set_title("the released series, with 2-sigma ensemble bands", fontsize=9)

        ax = axes[1]
        names = sorted(yearly)
        if len(names) >= 2:
            left, right = yearly[names[0]], yearly[names[1]]
            common = left.index.intersection(right.index)
            ax.plot(
                common,
                (left.reindex(common) - right.reindex(common)).to_numpy(),
                lw=1.0,
                color=theme["categorical"][3],
            )
            ax.axhline(0.0, color=theme["text_secondary"], lw=1.0, ls="--")
            ax.set_ylabel(f"{names[0]} - {names[1]}")
        else:
            ax.text(
                0.5,
                0.5,
                "awaiting the second anchoring",
                ha="center",
                va="center",
                fontsize=8,
                color=theme["text_secondary"],
            )
            ax.set_axis_off()
        ax.set_xlabel("year")

        caption(
            fig,
            "The two anchorings are reported side by side because their difference "
            "is the anchor-sensitivity result ADR-003 asks for, not a robustness check.",
            mode,
        )
    return fig


# ---------------------------------------------------------------------------
# The comparison against Step 2's methods
#
# Three of these reuse Step 2's own builders rather than re-implementing them.
# ``scores_figure``, ``coverage_figure`` and ``acuity_recovery_figure`` are
# method-generic: they read the score tables and draw whatever methods are in
# them, with colour and marker from ``METHOD_ORDER``/``METHOD_MARKERS``.  Now that
# ``NetCal`` and ``NetCal-M`` are registered there, those figures include them
# with no new plotting code -- and a second implementation would be a second thing
# to keep honest.  They are written under Step 3's own figure codes into
# ``figures/step-3/``, so Step 2's committed figures are never overwritten.
# ---------------------------------------------------------------------------


def reach_and_maunder_figure(
    scores: pd.DataFrame,
    era_scores: pd.DataFrame | None = None,
    mode: str = "light",
    *,
    scenarios: tuple[str, ...] | None = None,
    maunder_scenario: str | None = None,
) -> plt.Figure:
    """f34 — how far back each method reaches, and what it says about the Maunder.

    Step 2 reported both as tables.  As a figure the pairing is the point: the
    methods that cannot reach the era and the methods that reach it and are wrong
    by an order of magnitude are two different failures, and a reader should see
    which one each method commits.

    **The Maunder panel is one scenario, not the pool.** ``maunder_truth`` is
    finite wherever 1645-1715 was scored, which is every full-span world, but only
    S3 has a grand minimum in that window: pooling the four drew GRP at 2.3x while
    the report's prose quoted 24.1x from S3, so the figure understated the failure
    it exists to show.  The reach panel keeps the pool, because reach is a property
    of the overlap graph and every full-span scenario shares one.
    """
    from gn_next_gen.benchmark.scoring import (
        ERA_ORDER,
        GRAND_MINIMUM_SCENARIO,
        POOLED_SCENARIOS,
    )
    from gn_next_gen.viz.benchmark import (
        _method_colors,
        _method_markers,
        _order,
        is_floor,
    )

    pool = POOLED_SCENARIOS if scenarios is None else scenarios
    minimum = GRAND_MINIMUM_SCENARIO if maunder_scenario is None else maunder_scenario
    with figure_style(mode) as theme:
        methods = _order(scores["method"].unique())
        colors = _method_colors(methods, mode)
        markers = _method_markers(methods)
        if pool and "scenario" in scores.columns:
            scores = scores[scores["scenario"].isin(pool)]
        if era_scores is not None and "scenario" in era_scores.columns:
            era_scores = era_scores[era_scores["scenario"].isin(pool)]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

        ax = axes[0]
        if era_scores is not None and "era" in era_scores.columns:
            # Eras must be ordered in TIME, not alphabetically.  Sorting the
            # labels as strings puts "anchor-epoch" first for every method,
            # which silently drew thirteen identical bars.
            rank = {era: index for index, era in enumerate(ERA_ORDER)}
            reached = era_scores[era_scores["reached"].astype(bool)].copy()
            reached = reached[reached["era"].astype(str).isin(rank)]
            reach = (
                reached.assign(_rank=reached["era"].astype(str).map(rank))
                .groupby("method")["_rank"]
                .min()
            )
            labels = [m for m in methods if m in reach.index]
            # Bar length is how far back the method gets: the full span of eras
            # when it reaches the earliest one, nothing when it reaches only the
            # last.  Longer is further back.
            depth = [len(ERA_ORDER) - int(reach[m]) for m in labels]
            ax.barh(
                labels,
                depth,
                color=[colors[m] for m in labels],
                alpha=0.85,
            )
            for index, method in enumerate(labels):
                ax.text(
                    0.15,
                    index,
                    ERA_ORDER[int(reach[method])],
                    va="center",
                    fontsize=7.5,
                )
            ax.set_xticks([])
            ax.set_xlabel("earliest era reached (longer bar = further back)")
        else:
            earliest = scores.groupby("method")["trend_error_1610"].apply(
                lambda block: float(np.isfinite(block).mean())
            )
            labels = [m for m in methods if m in earliest.index]
            ax.barh(
                labels,
                [earliest[m] for m in labels],
                color=[colors[m] for m in labels],
                alpha=0.85,
            )
            ax.set_xlabel("fraction of worlds with an estimate back to 1610")
        ax.set_title("reach", fontsize=9)

        ax = axes[1]
        maunder = scores[np.isfinite(scores["maunder_truth"]) & (scores["maunder_truth"] > 0)]
        if minimum and "scenario" in maunder.columns and minimum in set(maunder["scenario"]):
            maunder = maunder[maunder["scenario"] == minimum]
        if maunder.empty:
            ax.text(
                0.5,
                0.5,
                "no world with a Maunder window scored",
                ha="center",
                va="center",
                fontsize=8,
                color=theme["text_secondary"],
            )
            ax.set_axis_off()
        else:
            ratio = (maunder["maunder_estimate"] / maunder["maunder_truth"]).rename("ratio")
            frame = maunder.assign(ratio=ratio)
            for method in methods:
                block = frame[frame["method"] == method]["ratio"].dropna()
                if block.empty:
                    continue
                ax.scatter(
                    [np.median(block)],
                    [method],
                    marker=markers[method],
                    s=60,
                    color=colors[method],
                    alpha=0.5 if is_floor(method) else 0.95,
                    zorder=3,
                )
                ax.plot(
                    [block.min(), block.max()],
                    [method, method],
                    color=colors[method],
                    lw=1.2,
                    alpha=0.6,
                )
            ax.axvline(1.0, color=theme["text_secondary"], ls="--", lw=1.0)
            ax.set_xscale("log")
            ax.set_xlabel("estimated / true Maunder level (median, with range)")
        ax.set_title(f"Maunder level ({minimum})", fontsize=9)

        caption(
            fig,
            "Not reaching the era and reaching it wrongly are different failures; "
            f"the dashed line is the truth, not a target. Reach is pooled over "
            f"{'-'.join((pool[0], pool[-1])) if pool else 'every scenario'}; the "
            f"Maunder level is {minimum} alone, the only scenario whose 1645-1715 "
            "holds a grand minimum rather than ordinary cycles.",
            mode,
        )
    return fig


def kernel_disagreement_figure(
    netcal: pd.DataFrame,
    marginal: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    """f38 — where the two pairwise kernels disagree, which is the misfit signal.

    Kernel A eliminates the latent level by conditioning on each pair's total;
    Kernel B integrates it against a prior.  Where both are valid they should
    agree, so a disagreement is informative about misspecification rather than
    about arithmetic -- which is why the equating section asks for both to be kept
    and for "disagreement between the two" to be treated as the signal.
    """
    with figure_style(mode) as theme:
        merged = netcal.merge(marginal, on="station", suffixes=("_a", "_b"))
        merged = merged[np.isfinite(merged["factor_a"]) & np.isfinite(merged["factor_b"])]
        merged = merged[(merged["factor_a"] > 0) & (merged["factor_b"] > 0)]
        difference = np.log(merged["factor_a"] / merged["factor_b"])

        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))

        ax = axes[0]
        if merged.empty:
            ax.text(0.5, 0.5, "no station in both arms", ha="center", va="center", fontsize=8)
            ax.set_axis_off()
        else:
            ax.hist(difference, bins=40, color=theme["categorical"][7])
            ax.axvline(0.0, color=theme["text_secondary"], ls="--", lw=1.0)
            ax.set_xlabel("log(factor, Kernel A / Kernel B)")
            ax.set_ylabel("observers")
            ax.set_title(
                f"median |disagreement| {float(np.abs(difference).median()):.3f}", fontsize=9
            )

        ax = axes[1]
        if merged.empty or "first_year" not in merged.columns:
            ax.text(
                0.5,
                0.5,
                "per-era disagreement needs the observer diagnostics",
                ha="center",
                va="center",
                fontsize=8,
                color=theme["text_secondary"],
            )
            ax.set_axis_off()
        else:
            ax.scatter(
                merged["first_year"],
                np.abs(difference),
                s=14,
                alpha=0.7,
                color=theme["categorical"][7],
            )
            ax.axhline(0.3, color=STATUS["serious"], ls=":", lw=1.0)
            ax.set_yscale("symlog", linthresh=0.01)
            ax.set_xlabel("observer's first year")
            ax.set_ylabel("|log factor disagreement|")
            ax.set_title("and when", fontsize=9)

        caption(
            fig,
            "Both kernels are valid at moderate counts, so a disagreement is "
            "misspecification rather than arithmetic; the dotted line is the 0.3 "
            "the plan declares a finding.",
            mode,
        )
    return fig


# ---------------------------------------------------------------------------
# The weak-mode experiment
# ---------------------------------------------------------------------------


def weak_mode_figure(
    series: dict[str, pd.DataFrame],
    observers: dict[str, pd.DataFrame],
    mode: str = "light",
    *,
    arms: pd.DataFrame | None = None,
    highlight: tuple[str, ...] = (),
) -> plt.Figure:
    """f48 -- why R1's ensemble was wider than R1, and what repaired it.

    Three panels, because the finding moved.  The first version of this figure
    drew every arm's ensemble width and every arm's observer tail, on the reading
    that the unconstrained curvature directions were a fact about the likelihood
    to be coped with.  They were not: the mode was not a mode.

    **Left is the diagnosis.**  Per arm, the largest gradient at the vector the
    covariance is computed at, on a log axis, annotated with how many of the
    probed negative-curvature directions the objective actually *rises* along.  A
    minimum has none, because a principal submatrix of a positive-definite matrix
    is positive definite -- so any bar with a count on it is a fit that did not
    arrive.

    **Middle is the consequence**: the median and worst inflation of the
    correction, which is what reaches f36's band.

    **Right is the released interval** for the arms worth comparing -- the
    committed run and the repair -- as a fraction of the series it brackets.
    Only a few lines, because ten is not a figure.

    ``arms`` is the summary table from ``run_weak_mode_experiment.py --report``;
    without it the left and middle panels are skipped rather than invented.
    """
    with figure_style(mode) as theme:
        wanted = [name for name in (highlight or tuple(series)) if name in series]
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.8))

        ax = axes[0]
        if arms is not None and not arms.empty and "grad_max" in arms:
            table = arms.dropna(subset=["grad_max"])
            positions = np.arange(len(table))
            ax.barh(
                positions,
                table["grad_max"].to_numpy(dtype=float),
                color=theme["categorical"][0],
                height=0.62,
            )
            ax.set_yticks(positions)
            ax.set_yticklabels(table["arm"].tolist(), fontsize=7.0)
            ax.invert_yaxis()
            ax.set_xscale("log")
            ax.set_xlabel("largest gradient at the fitted vector")
            for slot, (_, row) in enumerate(table.iterrows()):
                improving = row.get("n_negative_improving")
                probed = row.get("n_negative_probed")
                if improving is None or not np.isfinite(float(improving or np.nan)):
                    continue
                ax.annotate(
                    f"{int(improving)}/{int(probed)} rise",
                    xy=(float(row["grad_max"]), slot),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=6.5,
                    color=theme["text_secondary"],
                )
            ax.set_title("the mode was not a mode", fontsize=9)
        else:
            ax.set_axis_off()
            ax.set_title("no arm table", fontsize=9)

        ax = axes[1]
        if arms is not None and not arms.empty and "median_inflation" in arms:
            table = arms.dropna(subset=["median_inflation"])
            positions = np.arange(len(table))
            ax.barh(
                positions,
                table["median_inflation"].to_numpy(dtype=float),
                color=theme["categorical"][1],
                height=0.4,
                label="median",
            )
            if "max_inflation" in table:
                ax.barh(
                    positions + 0.34,
                    table["max_inflation"].to_numpy(dtype=float),
                    color=theme["categorical"][3],
                    height=0.28,
                    label="worst",
                )
            ax.set_yticks(positions)
            ax.set_yticklabels(table["arm"].tolist(), fontsize=7.0)
            ax.invert_yaxis()
            ax.set_xscale("log")
            ax.axvline(1.0, color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
            ax.set_xlabel("inflation of the corrected sd over the naive")
            ax.set_title("what that cost the interval", fontsize=9)
            ax.legend(fontsize=7.0, frameon=False, loc="lower right")
        else:
            ax.set_axis_off()
            ax.set_title("no arm table", fontsize=9)

        ax = axes[2]
        for slot, name in enumerate(wanted):
            frame = series[name].copy()
            frame["year"] = np.floor(_years(frame["date_ord"]))
            grouped = frame.groupby("year")
            ratio = grouped["gn_sd"].mean() / grouped["gn"].mean().clip(lower=1e-6)
            ax.plot(
                ratio.index,
                ratio.rolling(11, center=True, min_periods=1).median().to_numpy(),
                lw=1.3,
                color=theme["categorical"][slot % len(theme["categorical"])],
                label=name,
            )
        ax.axhline(1.0, color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
        ax.annotate(
            "interval as wide as the series",
            xy=(0.99, 1.0),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            fontsize=7.0,
            color=theme["text_secondary"],
        )
        ax.set_yscale("log")
        # Inside the Maunder window both the mean and its sd approach zero and the
        # ratio takes excursions that are a division, not a measurement.  Clamped
        # so the panel shows the comparison it exists for rather than four spikes.
        ax.set_ylim(2e-2, 3.0)
        ax.set_xlabel("year")
        ax.set_ylabel("ensemble sd / mean, 11-year median")
        ax.set_title("the released series' own interval", fontsize=9)
        ax.legend(fontsize=7.0, frameon=False, loc="lower left")

        caption(
            fig,
            "Every arm is the same 508-observer fit on the same record. The left "
            "two panels are read off the arm summary; the right draws only the "
            "arms worth putting side by side.",
            mode,
        )
    return fig


def drift_spectrum_figure(
    spectra: dict[str, pd.DataFrame],
    decades: pd.DataFrame | None = None,
    arms: pd.DataFrame | None = None,
    mode: str = "light",
) -> plt.Figure:
    """f52 -- how many drift degrees of freedom the record constrains, and where.

    Left: the prior-whitened spectrum.  The y axis is ``mu - 1``, the likelihood's
    own curvature in units of the prior's, so **zero is the line below which a
    direction is held by the prior rather than by the data** -- not a threshold
    chosen for the plot, but the point where the two contribute equally.  The
    cumulative information share is drawn over it, and ``d_eff`` is where that
    curve flattens.

    Right: the same total resolved by decade, per career.  This is the panel a
    knot spacing is read from: a decade resolving one degree of freedom per career
    cannot support annual drift, and saying so is the honest form of the claim
    that the record does not determine what the published series assumed.

    Both panels carry the caveat the number needs: ``d_eff`` is measured at a
    vector, and if the arms disagree the right answer is "not identified" rather
    than whichever arm is quoted.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
        names = [n for n in spectra if len(spectra[n])]
        colors = dict(zip(names, (theme["categorical"] * 4)[: len(names)], strict=True))

        ax = axes[0]
        twin = None
        for name in names:
            frame = spectra[name].sort_values("rank")
            ax.plot(
                frame["rank"],
                np.maximum(frame["likelihood_eigenvalue"], 1e-12),
                color=colors[name],
                lw=1.4,
                label=name,
            )
        ax.set_yscale("log")
        ax.set_xlabel("direction, strongest first")
        ax.set_ylabel(r"$\mu - 1$: likelihood curvature / prior")
        # mu - 1 = 1 is where the likelihood's curvature equals the prior's, so the
        # direction is exactly half data-held.  It is NOT the boundary of
        # "prior-dominated": that is mu - 1 = 0, which a log axis cannot draw, and
        # everything plotted is above it by construction.
        ax.axhline(1.0, color=theme["text_secondary"], lw=1.0, ls="--")
        ax.annotate(
            "likelihood = prior (half data-held)",
            xy=(0.98, 1.0),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=theme["text_secondary"],
        )
        if names:
            # twinx, not twiny: the running total is a second *y* scale and it is
            # linear.  Sharing the log y-axis silently plotted a count on a
            # curvature scale, which looked plausible and was meaningless.
            twin = ax.twinx()
            twin.grid(False)
            for name in names:
                frame = spectra[name].sort_values("rank")
                twin.plot(
                    frame["rank"],
                    frame["cumulative_d_eff"],
                    color=colors[name],
                    lw=1.0,
                    ls=":",
                    alpha=0.8,
                )
            twin.set_ylim(bottom=0)
            twin.set_ylabel("cumulative $d_{\\mathrm{eff}}$", fontsize=8)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left")
        ax.set_title("(a) the spectrum, and the running total", fontsize=9, loc="left")

        ax = axes[1]
        if decades is not None and len(decades):
            for name in names:
                block = decades[decades["arm"] == name].sort_values("decade")
                if block.empty:
                    continue
                ax.plot(
                    block["decade"],
                    block["d_eff_per_career"],
                    color=colors[name],
                    lw=1.4,
                    marker="o",
                    ms=2.5,
                    label=name,
                )
            # 1774 is where overlap reaches at all (section 2); before it any
            # resolution at all is the smoothness prior's doing, not the graph's.
            ax.axvline(1774, color=STATUS["critical"], lw=1.0, ls=":")
            ax.annotate(
                "1774: overlap reaches no earlier",
                xy=(1774, 0.97),
                xycoords=("data", "axes fraction"),
                rotation=90,
                ha="right",
                va="top",
                fontsize=7,
                color=STATUS["critical"],
            )
            ax.set_xlabel("decade")
            ax.set_ylabel("drift degrees of freedom per career")
        else:
            ax.text(
                0.5,
                0.5,
                "no per-slot shares on disk",
                ha="center",
                va="center",
                fontsize=8,
                color=theme["text_secondary"],
            )
            ax.set_axis_off()
        ax.set_title("(b) resolution through time, per career", fontsize=9, loc="left")

        subtitle = ""
        if arms is not None and len(arms):
            spread = arms["d_eff"].max() - arms["d_eff"].min()
            subtitle = (
                f"  d_eff spans {arms['d_eff'].min():.0f}-{arms['d_eff'].max():.0f}"
                f" across {len(arms)} arms (spread {spread:.0f})"
            )
        caption(
            fig,
            "Each direction contributes 1 - 1/mu, so the dashed line is where the "
            "record and the prior say the same amount and the cliff on the right is "
            "where the record stops saying anything. d_eff is the running total "
            "where it flattens; the right panel is what sets a knot spacing." + subtitle,
            mode,
        )
        return fig


def drift_curvature_figure(
    eigenvalues: pd.DataFrame,
    careers: pd.DataFrame,
    highlight: tuple[int, ...] = (73, 412),
    mode: str = "light",
) -> plt.Figure:
    r"""f53 -- why 151 non-convex observer-years report as 143 bad directions.

    Left: the non-positive tail of the drift block's prior-whitened spectrum, on a
    log axis of ``|mu|``.  One direction carries three orders of magnitude more
    negative curvature than the next, and the colour is each direction's
    participation ratio -- 1 means the direction is a single parameter, so the
    median of about 6 says these are short runs of consecutive years inside one
    career, not a global confounding of drift against level.

    Right: the mechanism, in the two careers that own the worst directions.
    Because ``drift_t = sum_{y<=t} sigma_y zeta_y``, the curvature obeys
    ``H[y,y'] = C_suffix(max(y,y'))``: every ``zeta`` earlier than a locally
    non-convex year inherits that year's curvature.  The diagonal is therefore
    flat and negative across the inheriting years and steps to a small positive
    value immediately after the offending one, and the markers show the year's own
    contribution.  **One bad observer-year becomes four bad directions**, which is
    why the count overstates how much of the record is involved.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))

        ax = axes[0]
        tail = eigenvalues[eigenvalues["rank"] >= 0].sort_values("eigenvalue")
        # The project's own single-hue ramp as a continuous map, rather than a
        # matplotlib default: an ordered quantity gets the ordered palette, and
        # the figure keeps the same two modes as every other one here.
        ramp = LinearSegmentedColormap.from_list("gn_sequential", sequential_colors(6, mode))
        scatter = ax.scatter(
            np.arange(len(tail)),
            np.abs(tail["eigenvalue"]),
            c=tail["participation_ratio"],
            cmap=ramp,
            s=22,
            edgecolor="none",
        )
        ax.set_yscale("log")
        ax.set_xlabel("non-positive direction, most negative first")
        ax.set_ylabel(r"$|\mu|$, prior-whitened curvature")
        bar = fig.colorbar(scatter, ax=ax, pad=0.02)
        bar.set_label("participation ratio", fontsize=8)
        bar.ax.tick_params(labelsize=7)
        ax.annotate(
            f"{len(tail)} directions\nmedian participation "
            f"{tail['participation_ratio'].median():.1f}",
            xy=(0.97, 0.93),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=7.5,
            color=theme["text_secondary"],
        )

        ax = axes[1]
        # Years *since the career began*, not calendar years: the two careers are
        # two centuries apart and the claim is that they have the same shape, which
        # a shared calendar axis hides by squeezing one of them into a margin.
        for index, station in enumerate(highlight):
            career = careers[careers["station"] == station].sort_values("year")
            if career.empty:
                continue
            colour = theme["categorical"][index % len(theme["categorical"])]
            elapsed = career["year"] - career["year"].min()
            ax.plot(
                elapsed,
                career["diagonal"],
                color=colour,
                lw=1.4,
                marker="o",
                ms=3.0,
                label=f"station {station} ({int(career['year'].min())}-)",
            )
            own = career[career["local_curvature"] < 0.0]
            ax.scatter(
                own["year"] - career["year"].min(),
                own["local_curvature"],
                color=colour,
                marker="v",
                s=40,
                facecolors="none",
                edgecolors=colour,
                linewidths=1.3,
            )
        ax.set_yscale("symlog", linthresh=1.0)
        ax.axhline(0.0, color=theme["text_secondary"], lw=1.0, ls="--")
        ax.set_xlabel("years since the career began")
        ax.set_ylabel(r"curvature of the penalized objective in $\zeta$")
        ax.annotate(
            "filled: what the slot reports\nhollow: the year's own contribution",
            xy=(0.97, 0.06),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=7.0,
            color=theme["text_secondary"],
        )
        ax.legend(fontsize=7.0, frameon=False, loc="center right")

        caption(
            fig,
            "The remaining non-positive curvature is local and amplified: one "
            "non-convex observer-year propagates back through the cumulative "
            "drift to every earlier year of that career.",
            mode,
        )
        return fig


def calibration_gate_figure(table: pd.DataFrame, mode: str = "light") -> plt.Figure:
    r"""f54 -- the gate's verdict, and which of its two statistics survives it.

    Left: ``d_eff`` as a share of its block, null worlds against 4x-drift worlds.
    **It reads backwards** -- quadrupling the drift lowers it -- and the clipped
    share printed on each bar prices part of that: a slot pinned on the acuity
    clip has identically zero gradient, so saturation removes degrees of freedom
    exactly where more drift puts them.  It does not price all of it, which is the
    point of printing it.

    Right: ``Z``, the excess-fit statistic, on a log axis.  It separates the two
    arms by a factor of four to six and the two null worlds agree with each other
    to within a tenth, so the ordering is real even though the absolute scale is
    not: the null it compares against is never re-maximized, and zeroing ``zeta``
    removes the documented breaks along with the drift.

    Every bar is hatched, because **no world passed the readability precondition**
    and the gate's own rule is that nothing below it is read.  The panel shows
    what the numbers would have said, not a verdict.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
        arms = ["bench-zero", "bench-large"]
        labels = {"bench-zero": "no drift (S7)", "bench-large": "4x drift (S8)"}
        colours = dict(zip(arms, theme["categorical"][:2], strict=True))
        table = table.copy()
        table["share_of_block"] = table["d_eff"] / table["n_block"]

        for panel, column, name, log in (
            (axes[0], "share_of_block", r"$d_{\mathrm{eff}}$ / block", False),
            (axes[1], "z", r"$Z$, excess fit over noise", True),
        ):
            position = 0
            ticks, tick_labels = [], []
            for arm in arms:
                rows = table[table["arm"] == arm].sort_values("seed")
                for _, row in rows.iterrows():
                    panel.bar(
                        position,
                        row[column],
                        color=colours[arm],
                        width=0.72,
                        hatch="///",
                        edgecolor=theme["surface"],
                        linewidth=0.0,
                    )
                    ticks.append(position)
                    tick_labels.append(str(int(row["seed"]))[-4:])
                    if column == "share_of_block":
                        panel.annotate(
                            f"{row['clipped_share']:.1%} clipped",
                            xy=(position, row[column]),
                            ha="center",
                            va="bottom",
                            fontsize=7.0,
                            color=theme["text_secondary"],
                        )
                    position += 1
                position += 0.6
            panel.set_xticks(ticks)
            panel.set_xticklabels(tick_labels, fontsize=7.5)
            panel.set_xlabel("world (seed)")
            panel.set_ylabel(name)
            if log:
                panel.set_yscale("log")

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=colours[arm], hatch="///", ec=theme["surface"])
            for arm in arms
        ]
        axes[0].legend(
            handles,
            [labels[a] for a in arms],
            fontsize=7.5,
            frameon=False,
            loc="upper right",
        )
        caption(
            fig,
            "Hatched because every world failed the readability precondition "
            "(0 of 4). d_eff falls when the drift quadruples; Z rises. The "
            "likelihood-ratio statistic discriminates, the dimension count does not.",
            mode,
        )
        return fig


def truth_comparison_figure(
    table: pd.DataFrame,
    optimizer_ceiling: float = 10.0,
    misspecification_floor: float = 100.0,
    mode: str = "light",
) -> plt.Figure:
    r"""f55 -- how much better the fit is than the truth, on a world with no drift.

    S7's ``drift_scale`` is 0, so the truth's drift block is the zero vector and
    the objective can simply be evaluated there.  A drift block absorbing noise
    alone gains ``d_eff / 2`` nats in expectation; anything far above that is the
    drift explaining something that is not drift, because on this world there is
    none to explain.

    Left: the gain of the free fit over the re-maximized null, in units of that
    expectation, against the two thresholds the plan fixed **before** the
    measurement -- at or under 10x the residual failure is the optimizer's, above
    100x it is the model's, and between them the rule says re-plan rather than
    choose afterwards.

    Right: the objective ladder, every point as a difference from the projected
    truth.  ``pinned`` and ``truth`` differ only in the level block, so their gap
    prices the level fit alone; ``free`` sits above both by the amount the left
    panel reads.  Both activity maps are drawn, because each fit re-estimates that
    nuisance and a conclusion that depends on which one is used is not a
    conclusion.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
        colors = theme["categorical"]

        ax = axes[0]
        labels = [str(int(s))[-4:] for s in table["seed"]]
        position = np.arange(len(table))
        for offset, column, name in (
            (-0.18, "ratio_profiled", "profiled (own activity map)"),
            (0.18, "ratio_common", "common (free arm's map)"),
        ):
            ax.bar(
                position + offset,
                np.abs(table[column].to_numpy(dtype=float)),
                width=0.34,
                color=colors[0] if offset < 0 else colors[1],
                label=name,
            )
        ax.set_yscale("log")
        ax.axhline(1.0, color=theme["text_secondary"], lw=1.0, ls=":")
        for value, text, status in (
            (optimizer_ceiling, f"{optimizer_ceiling:g}x: the optimizer", "good"),
            (misspecification_floor, f"{misspecification_floor:g}x: the model", "critical"),
        ):
            ax.axhline(value, color=STATUS[status], lw=1.2, ls="--")
            ax.annotate(
                text,
                xy=(0.99, value),
                xycoords=("axes fraction", "data"),
                ha="right",
                va="bottom",
                fontsize=7.5,
                color=STATUS[status],
            )
        ax.annotate(
            "1x = what noise alone would absorb",
            xy=(0.01, 1.0),
            xycoords=("axes fraction", "data"),
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=theme["text_secondary"],
        )
        ax.set_xticks(position)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_xlabel("world (seed)")
        ax.set_ylabel(r"(free $-$ pinned) / $(d_{\mathrm{eff}}/2)$")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")

        ax = axes[1]
        points = ("truth", "pinned", "free")
        # Everything is read against the **pinned** arm -- the re-maximized null --
        # not against the truth.  The truth point is the one that is not cleanly
        # readable (its activity map is a fit's, not its own), so anchoring the
        # ladder on it would put the whole figure on an unreliable zero.
        for index, (_, row) in enumerate(table.iterrows()):
            objectives = row.get("objectives")
            if not isinstance(objectives, dict):
                continue
            seed = str(int(row["seed"]))[-4:]
            for which, style, alpha in (("free", "-", 1.0), ("pinned", "--", 0.55)):
                base = objectives[f"pinned__under_{which}"]["likelihood"]
                values = [objectives[f"{p}__under_{which}"]["likelihood"] - base for p in points]
                ax.plot(
                    np.arange(len(points)) + 0.05 * index,
                    values,
                    style,
                    color=colors[index % len(colors)],
                    alpha=alpha,
                    marker="o",
                    ms=4.5,
                    lw=1.3,
                    label=f"seed {seed} ({which} arm's activity map)",
                )
            ax.scatter(
                [0 + 0.05 * index],
                [objectives["truth__under_free"]["likelihood"] - base],
                s=70,
                facecolor="none",
                edgecolor=STATUS["warning"],
                lw=1.4,
                zorder=5,
            )
            expected = float(row["expected_gain"])
            ax.plot(
                [2 + 0.05 * index],
                [expected],
                marker="_",
                ms=14,
                color=STATUS["good"],
                mew=2.0,
                zorder=6,
            )

        ax.axhline(0.0, color=theme["text_secondary"], lw=1.0)
        ax.set_yscale("symlog", linthresh=1e3)
        ax.set_xticks(np.arange(len(points)))
        ax.set_xticklabels(
            [
                "truth\n(projected)",
                "pinned\n(re-maximized null)",
                "free\n(drift fitted)",
            ],
            fontsize=7.5,
        )
        ax.set_xlim(-0.45, 2.45)
        ax.annotate(
            "green dash: what a noise-absorbing\ndrift block would have gained",
            xy=(0.97, 0.52),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=7,
            color=STATUS["good"],
        )
        ax.annotate(
            "amber ring: not cleanly readable --\nthe truth is scored on a fit's\n"
            "activity map, not its own",
            xy=(0.40, 0.04),
            xycoords="axes fraction",
            ha="left",
            va="bottom",
            fontsize=7,
            color=STATUS["warning"],
        )
        ax.set_ylabel("log likelihood relative to the re-maximized null (nats)")
        ax.legend(fontsize=6.6, frameon=False, loc="upper left")

        caption(
            fig,
            "On a world generated with no drift at all, the free fit still beats a "
            "re-maximized zero-drift null by this much. The dashed lines are the "
            "decision rule, fixed before the measurement.",
            mode,
        )
        return fig


def drift_absorption_figure(
    observers: pd.DataFrame,
    ranking: pd.DataFrame,
    walk: pd.DataFrame | None = None,
    mode: str = "light",
) -> plt.Figure:
    r"""f56 -- what the drift block soaks up where there is no drift to find.

    Left: the per-observer spread of recovered acuity on S7.  The truth's spread
    is **exactly zero** for every observer -- a sealed per-day threshold table
    with a per-station log range of 0.0000 -- so this whole distribution is error,
    and its width is how much acuity drift the fit invents out of nothing.

    Middle: how that error grows with career length, against the two shapes that
    mean different things.  A random walk's spread after ``n`` years grows as
    ``sqrt(n)`` (log-log slope 0.5); independent per-year error does not grow at
    all (slope 0).  The measured slope decides whether the drift block is
    *wandering* or merely *noisy*, and only the first is an identifiability
    problem.

    Right: what the error tracks, raw and net of career length.  The candidates
    are per-observer properties the generator draws and the fit has no parameter
    for, with the split rate first among them because the model *has*
    ``log_split`` and pins it at zero, making it a declared assumption rather than
    an omission.  A candidate's raw bar can be inherited from career length, which
    correlates with observing density too, so the partial is the bar that answers
    whether the candidate explains anything of its own.
    """
    with figure_style(mode) as theme:
        panels = 2 if walk is None else 3
        fig, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 4.7))
        colors = theme["categorical"]

        ax = axes[0]
        values = observers["drift_range"].to_numpy(dtype=float)
        ax.hist(values, bins=40, color=colors[0], edgecolor="none")
        ax.axvline(0.0, color=STATUS["good"], lw=1.4)
        ax.annotate(
            f"the truth, exactly\n(n = {len(values)} observers,\nmedian invented "
            f"{np.median(values):.3f} in log)",
            xy=(0.97, 0.93),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=7.5,
            color=theme["text_secondary"],
        )
        ax.set_xlabel("recovered acuity range within a career (log MSH)")
        ax.set_ylabel("observers")
        ax.set_title("invented out of nothing", fontsize=9)

        if walk is not None:
            ax = axes[1]
            position = np.arange(len(walk))
            ax.bar(
                position,
                walk["median_drift_range"].to_numpy(dtype=float),
                color=colors[0],
                width=0.68,
            )
            ax.set_xticks(position)
            ax.set_xticklabels(
                [str(label).replace(", ", "-") for label in walk["career_years"]],
                fontsize=7,
                rotation=20,
                ha="right",
            )
            slope = float(walk["loglog_slope"].iloc[0])
            ax.annotate(
                f"log-log slope {slope:.2f}\n"
                f"random walk = {float(walk['random_walk_slope'].iloc[0]):.1f}\n"
                f"per-year noise = {float(walk['white_noise_slope'].iloc[0]):.1f}",
                xy=(0.03, 0.95),
                xycoords="axes fraction",
                ha="left",
                va="top",
                fontsize=7.5,
                color=STATUS["critical"] if slope > 0.25 else theme["text_secondary"],
            )
            ax.set_xlabel("career length (years)")
            ax.set_ylabel("median invented range (log MSH)")
            ax.set_title("and it accumulates", fontsize=9)

        ax = axes[-1]
        ranking = ranking.dropna(subset=["spearman"]).iloc[::-1]
        position = np.arange(len(ranking))
        kinds = ranking.get("kind", pd.Series(["candidate"] * len(ranking)))
        raw_colors = [STATUS["warning"] if kind == "control" else colors[0] for kind in kinds]
        ax.barh(position + 0.19, ranking["spearman"], height=0.36, color=raw_colors, label="raw")
        if "partial_spearman" in ranking:
            ax.barh(
                position - 0.19,
                ranking["partial_spearman"].fillna(0.0),
                height=0.36,
                color=theme["text_secondary"],
                label="net of career length",
            )
        ax.set_yticks(position)
        ax.set_yticklabels(ranking["predictor"], fontsize=7.5)
        ax.axvline(0.0, color=theme["text_secondary"], lw=1.0)
        ax.set_xlim(-1.0, 1.0)
        ax.set_xlabel("Spearman with invented drift")
        ax.legend(fontsize=7, loc="lower right", frameon=False)
        ax.annotate(
            "amber: control, not a candidate",
            xy=(0.03, 0.04),
            xycoords="axes fraction",
            ha="left",
            fontsize=7.5,
            color=STATUS["warning"],
        )
        ax.set_title("but it tracks nothing the model is missing", fontsize=9)

        caption(
            fig,
            "S7's observers have a true acuity range of exactly zero, so every bar "
            "on the left is error; the rest of the figure asks how it grows and "
            "which unmodelled observer property it tracks.",
            mode,
        )
        return fig


def drift_recovery_figure(
    observers: pd.DataFrame,
    found: pd.DataFrame,
    gaps: pd.DataFrame | None = None,
    mode: str = "light",
) -> plt.Figure:
    r"""f57 -- does the drift block recover drift that is actually there?

    S7 and S9 are the **same two seeds**: the same observers, the same observing
    days, the same anchor.  They differ in whether the generator let acuity drift
    at all (``drift_scale`` 0 against 1.75), which makes the pair a controlled
    comparison rather than two measurements.

    Left: recovered against true per-observer drift range on S9, with the 1:1
    line a perfect block would sit on and the fitted slope beside it.  S7's
    observers are drawn as the column at true = 0 -- every one of them is
    invented, since their truth is flat -- and the gap between that column and
    the origin is the floor the S9 scatter has to be read against.

    Middle: the pre-committed decision statistic.  The **partial** correlation is
    the one the rule is written on, because recovered and true range both grow
    with career length and the raw bar inherits that shared trend.

    Right: the gain each world's free fit took over its own re-maximized null.
    If the block were responding to real drift this would be *larger* on S9 than
    on S7; the figure shows what it actually does.
    """
    with figure_style(mode) as theme:
        panels = 2 if gaps is None else 3
        fig, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 4.7))
        colors = theme["categorical"]

        ax = axes[0]
        null = observers[observers["scenario"] == "S7"]
        drifting = observers[observers["scenario"] == "S9"]
        ax.scatter(
            np.zeros(len(null)),
            null["drift_range"].to_numpy(dtype=float),
            s=9,
            alpha=0.35,
            color=STATUS["warning"],
            label="S7 (no true drift): all invented",
        )
        true = drifting["true_drift_range"].to_numpy(dtype=float)
        recovered = drifting["drift_range"].to_numpy(dtype=float)
        ax.scatter(true, recovered, s=9, alpha=0.4, color=colors[0], label="S9 (true drift 1.75x)")
        span = np.linspace(0.0, float(np.nanmax(true)) if len(true) else 1.0, 2)
        ax.plot(span, span, ls=":", lw=1.2, color=theme["text_secondary"], label="1:1, perfect")
        row = found[found["scenario"] == "S9"]
        if len(row) and np.isfinite(float(row["attenuation"].iloc[0])):
            slope = float(row["attenuation"].iloc[0])
            intercept = float(row["intercept"].iloc[0]) if "intercept" in row else 0.0
            ax.plot(
                span,
                slope * span + intercept,
                lw=1.6,
                color=STATUS["critical"],
                label=f"fitted slope {slope:.2f}",
            )
        ax.set_xlabel("true drift range over the career (log MSH)")
        ax.set_ylabel("recovered drift range (log MSH)")
        ax.legend(fontsize=6.8, frameon=False, loc="upper left")
        ax.set_title("recovered against the truth", fontsize=9)

        ax = axes[1]
        s9 = found[found["scenario"] == "S9"]
        values = [
            float(s9["spearman"].iloc[0]) if len(s9) else np.nan,
            float(s9["partial_spearman"].iloc[0]) if len(s9) else np.nan,
        ]
        bars = ax.bar(
            [0, 1],
            values,
            color=[theme["text_secondary"], colors[0]],
            width=0.55,
        )
        bars[0].set_alpha(0.45)
        for threshold, label, status in (
            (0.40, "0.40: signal", "good"),
            (0.10, "0.10: none", "critical"),
        ):
            ax.axhline(threshold, ls="--", lw=1.2, color=STATUS[status])
            ax.annotate(
                label,
                xy=(0.98, threshold),
                xycoords=("axes fraction", "data"),
                ha="right",
                va="bottom",
                fontsize=7.5,
                color=STATUS[status],
            )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["raw", "net of\ncareer length"], fontsize=8)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Spearman, recovered against true")
        ax.set_title("the rule, fixed before the measurement", fontsize=9)

        if gaps is not None:
            ax = axes[2]
            seeds = sorted(gaps["seed"].unique())
            position = np.arange(len(seeds))
            for offset, scenario, color in (
                (-0.18, "S7", STATUS["warning"]),
                (0.18, "S9", colors[0]),
            ):
                height = [
                    float(
                        gaps[(gaps["seed"] == s) & (gaps["scenario"] == scenario)][
                            "delta_profiled"
                        ].iloc[0]
                    )
                    if len(gaps[(gaps["seed"] == s) & (gaps["scenario"] == scenario)])
                    else np.nan
                    for s in seeds
                ]
                ax.bar(
                    position + offset,
                    height,
                    width=0.34,
                    color=color,
                    label=f"{scenario} ({'no drift' if scenario == 'S7' else 'real drift'})",
                )
            ax.set_xticks(position)
            ax.set_xticklabels([str(int(s))[-4:] for s in seeds], fontsize=8)
            ax.set_xlabel("world (seed)")
            ax.set_ylabel("free $-$ pinned (nats)")
            ax.legend(fontsize=7, frameon=False)
            ax.set_title("the gain, with and without real drift", fontsize=9)

        caption(
            fig,
            "S7 and S9 are the same seeds and the same observers; only the "
            "generator's drift differs. The dashed lines are the decision rule, "
            "fixed before the measurement.",
            mode,
        )
        return fig


def godambe_figure(
    corrected: pd.DataFrame,
    gaps: pd.DataFrame,
    optimizer_ceiling: float = 10.0,
    misspecification_floor: float = 100.0,
    mode: str = "light",
) -> plt.Figure:
    r"""f58 -- why the gate's expectation cannot be corrected at a point that is not a mode.

    The gate divides a gain by ``d_eff / 2``, a **Wilks** expectation that assumes
    a genuine likelihood.  This objective is a pairwise composite one, so the
    right denominator is the Godambe ``tr(J (H+P)^-1)``.  Measuring it is what
    this figure reports, and the report is a negative one.

    Left: the correction on each of two seeds of the *same* scenario.  They differ
    by three orders of magnitude.  That is not Monte Carlo noise -- each bar is
    stable to a few percent across 200 and 800 resamples -- it is ``J`` itself,
    whose trace differs 2,700-fold between two worlds that differ only in seed.

    Right: what the difference tracks.  Every indicator of how far a fit sits from
    a stationary point is worse on the seed with the larger correction -- but they
    are worse by only 2-4x, against 2,688x in the correction itself.  So the
    reading is not that the correction measures distance from a mode; it is that
    it **amplifies** it beyond any use.  A score variance taken where the gradient
    is still tens of thousands of nats is not an information matrix, and no amount
    of resampling fixes that.  **Both expectations are undefined here**; Wilks only
    looks well-behaved because ``d_eff`` is a dimension, bounded by construction.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
        colors = theme["categorical"]
        labels = [str(int(s))[-4:] for s in corrected["seed"]]
        position = np.arange(len(corrected))

        ax = axes[0]
        for offset, column, name, color in (
            (-0.18, "d_eff", r"$d_{\mathrm{eff}}$ (Wilks)", theme["text_secondary"]),
            (0.18, "d_eff_godambe", r"$d_{\mathrm{eff}}$ (Godambe)", colors[0]),
        ):
            if column in corrected:
                ax.bar(
                    position + offset,
                    corrected[column].to_numpy(dtype=float),
                    width=0.34,
                    color=color,
                    label=name,
                )
        ax.set_yscale("log")
        ax.set_xticks(position)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("world (seed), same scenario")
        ax.set_ylabel(r"expected gain $\times$ 2 (nats)")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        if "inflation" in corrected:
            for index, value in enumerate(corrected["inflation"].to_numpy(dtype=float)):
                ax.annotate(
                    f"{value:,.0f}x" if value >= 1000 else f"{value:.0f}x",
                    xy=(index + 0.18, float(corrected["d_eff_godambe"].iloc[index])),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=STATUS["critical"] if value > 1000 else colors[0],
                )
        ax.set_title("the same correction, two seeds", fontsize=9)

        ax = axes[1]
        # Each indicator on its own scale, as a ratio of the worse seed to the
        # better one, so four quantities in different units can share an axis.
        order = corrected.sort_values("inflation")
        if len(order) >= 2:
            low, high = order.iloc[0], order.iloc[-1]
            names, ratios = [], []
            for column, label in (
                ("inflation", "Godambe inflation"),
                ("grad_max", "gradient at the fit"),
                ("clamp_work", r"$d_{\mathrm{eff}}$ clamp work"),
                ("n_nonpositive", "non-positive directions"),
            ):
                if column in corrected and float(low[column]) > 0:
                    names.append(label)
                    ratios.append(float(high[column]) / float(low[column]))
            index = np.arange(len(names))
            ax.barh(
                index,
                ratios,
                color=[STATUS["critical"] if r > 100 else colors[0] for r in ratios],
            )
            ax.set_yticks(index)
            ax.set_yticklabels(names, fontsize=8)
            ax.set_xscale("log")
            ax.axvline(1.0, color=theme["text_secondary"], lw=1.0)
            ax.set_xlabel(f"seed {str(int(high['seed']))[-4:]} / seed {str(int(low['seed']))[-4:]}")
            for i, r in enumerate(ratios):
                ax.annotate(
                    f"{r:,.0f}x" if r >= 100 else f"{r:.1f}x",
                    xy=(r, i),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                    color=theme["text_secondary"],
                )
        ax.set_title("the indicators order the same way; the inflation amplifies", fontsize=9)

        caption(
            fig,
            "Two seeds of one scenario give corrections three orders of magnitude "
            "apart. The mode indicators order the same way but differ only 2-4x, "
            "so the correction amplifies them. It is not estimable here.",
            mode,
        )
        return fig


def gain_decomposition_figure(
    terms: pd.DataFrame,
    observers: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    r"""f59 -- what the million nats on a drift-free world are made of.

    Left: the 2x2 factorial.  The pinned arm does not only switch drift off, it
    re-maximizes the levels with drift off, so the gap confounds two blocks.  Four
    evaluations separate them without choosing a path: what re-fitted levels buy
    with no drift, what the fitted drift buys at the null's levels, and what only
    the two together buy.  **Drift alone is negative on every world** -- the
    fitted trajectory applied at the null's levels makes the fit much worse -- and
    the interaction exceeds the gap.  That is a ridge between the level block and
    the drift block, not drift explaining data.

    Middle: the same gap split by objective term.  The occupancy term was the
    standing suspect, running over 890,028 observer-days at weight one.  It is
    not the culprit; the pairwise kernels are essentially the whole gap.

    Right: how concentrated the drift leg is across observers, as a cumulative
    share.  Zeroing one observer's drift at a time is additive here -- the
    per-observer losses sum to within 4% of the leg -- so the curve is a real
    decomposition rather than an attribution, and it is steep: half the gain comes
    from a handful of observers out of about 355.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.6))
        colors = theme["categorical"]
        labels = [f"{r.scenario}\n{str(int(r.seed))[-4:]}" for r in terms.itertuples()]
        position = np.arange(len(terms))

        ax = axes[0]
        pieces = (
            ("levels_only", "levels alone", theme["text_secondary"]),
            ("drift_only", "drift alone", STATUS["critical"]),
            ("interaction", "interaction", colors[0]),
        )
        width = 0.26
        for index, (column, name, color) in enumerate(pieces):
            ax.bar(
                position + (index - 1) * width,
                terms[column].to_numpy(dtype=float),
                width=width,
                color=color,
                label=name,
            )
        ax.scatter(
            position,
            terms["gap"].to_numpy(dtype=float),
            marker="_",
            s=260,
            color=STATUS["good"],
            lw=2.2,
            zorder=5,
            label="the gap itself",
        )
        ax.axhline(0.0, color=theme["text_secondary"], lw=1.0)
        ax.set_xticks(position)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel("nats")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.set_title("the gain lives in the interaction", fontsize=9)

        ax = axes[1]
        for index, (column, name, color) in enumerate(
            (
                ("delta_pairwise", "pairwise kernels", colors[0]),
                ("delta_occupancy", "occupancy", STATUS["warning"]),
            )
        ):
            ax.bar(
                position + (index - 0.5) * 0.36,
                np.abs(terms[column].to_numpy(dtype=float)),
                width=0.36,
                color=color,
                label=name,
            )
        ax.set_yscale("log")
        ax.set_xticks(position)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel("|contribution| to the gap (nats)")
        ax.legend(fontsize=7.5, frameon=False, loc="center right")
        ax.set_title("the occupancy term is not the culprit", fontsize=9)

        ax = axes[2]
        for index, ((scenario, seed), group) in enumerate(observers.groupby(["scenario", "seed"])):
            ordered = np.sort(group["loss"].to_numpy(dtype=float))[::-1]
            total = ordered.sum()
            if total <= 0:
                continue
            share = np.cumsum(ordered) / total
            ax.plot(
                np.arange(1, len(share) + 1),
                share,
                lw=1.4,
                color=colors[index % len(colors)],
                label=f"{scenario} {str(int(seed))[-4:]}",
            )
        ax.axhline(0.5, ls="--", lw=1.0, color=theme["text_secondary"])
        ax.annotate(
            "half the gain",
            xy=(0.97, 0.5),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=theme["text_secondary"],
        )
        ax.set_xscale("log")
        ax.set_xlabel("observers, ranked by their own drift's worth")
        ax.set_ylabel("cumulative share of the drift leg")
        ax.set_ylim(0.0, 1.05)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        ax.set_title("and it sits on a handful of observers", fontsize=9)

        caption(
            fig,
            "S7 has no true drift at all and S9 has 1.75x the nominal scale; on "
            "every world the gain is an interaction between the level and drift "
            "blocks, concentrated on very few observers.",
            mode,
        )
        return fig


def small_scale_figure(
    arms: pd.DataFrame,
    ratios: pd.DataFrame | None = None,
    optimizer_ceiling: float = 10.0,
    misspecification_floor: float = 100.0,
    benchmark: tuple[float, ...] = (775.1, 4289.3),
    mode: str = "light",
) -> plt.Figure:
    r"""f60 -- the same comparison, at a mode the fit can actually reach.

    Every committed measurement of the drift block was taken where the gradient
    stood at tens of thousands of nats and hundreds of curvature directions were
    non-positive.  A 30-observer world has ~124 drift parameters instead of
    ~4,170, and L-BFGS-B converges on it.  So the question the benchmark could
    not answer -- *is the over-fit the optimizer or the model?* -- can be asked
    where the precondition holds.

    Left: the gain against what noise absorption predicts, per seed, with the
    pre-committed thresholds drawn and the benchmark's own ratios marked for
    scale.  **On a world with no drift the converged ratio is ~5x, not ~775x**,
    and it rises when there is real drift to find, which is the behaviour the
    benchmark's statistic never showed.

    Middle: why that comparison is admissible at all -- the drift-block gradient
    and the non-positive count, small world against benchmark, on a log axis.

    Right: what each arm recovers against the truth it was given.  A drift block
    on a drift-free world invents a trajectory whatever else is true; the
    question this figure settles is only what that costs in likelihood.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.6))
        colors = theme["categorical"]
        source = ratios if ratios is not None else arms

        ax = axes[0]
        groups = [
            ("no-drift", "walk"),
            ("drifting", "walk"),
            ("no-drift", "linear"),
            ("drifting", "linear"),
        ]
        for index, (world, arm) in enumerate(groups):
            block = source[(source["world"] == world) & (source["arm"] == arm)]
            if "converged" in block:
                block = block[block["converged"]]
            values = block["ratio"].to_numpy(dtype=float)
            if not len(values):
                continue
            jitter = (np.arange(len(values)) - len(values) / 2) * 0.03
            ax.scatter(
                np.full(len(values), index) + jitter,
                values,
                s=22,
                alpha=0.75,
                color=colors[0] if arm == "walk" else STATUS["warning"],
            )
            ax.plot(
                [index - 0.22, index + 0.22],
                [np.median(values)] * 2,
                lw=2.2,
                color=theme["text_primary"],
            )
        for value, text, status in (
            (optimizer_ceiling, f"{optimizer_ceiling:g}x: the optimizer", "good"),
            (misspecification_floor, f"{misspecification_floor:g}x: the model", "critical"),
        ):
            ax.axhline(value, ls="--", lw=1.2, color=STATUS[status])
            ax.annotate(
                text,
                xy=(0.99, value),
                xycoords=("axes fraction", "data"),
                ha="right",
                va="bottom",
                fontsize=7.5,
                color=STATUS[status],
            )
        for value in benchmark:
            ax.axhline(value, ls=":", lw=1.1, color=theme["text_secondary"])
        if benchmark:
            ax.annotate(
                "the benchmark, never at a mode",
                xy=(0.02, max(benchmark)),
                xycoords=("axes fraction", "data"),
                ha="left",
                va="bottom",
                fontsize=7.5,
                color=theme["text_secondary"],
            )
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels([f"{w}\n{a}" for w, a in groups], fontsize=7.5)
        ax.set_ylabel(r"(free $-$ pinned) / $(d_{\mathrm{eff}}/2)$")
        ax.set_title("the rule, read where it is admissible", fontsize=9)

        ax = axes[1]
        walk = arms[arms["arm"] == "walk"]
        labels = ["small world\n(this run)", "benchmark\n(committed)"]
        gradient = [float(walk["drift_grad_max"].max()), 39748.6]
        nonpositive = [int(walk["n_nonpositive"].max()), 807]
        position = np.arange(2)
        ax.bar(position - 0.18, gradient, width=0.34, color=colors[0], label="drift-block gradient")
        ax.bar(
            position + 0.18,
            np.maximum(nonpositive, 0.5),
            width=0.34,
            color=STATUS["critical"],
            label="non-positive directions",
        )
        for index, (g, n) in enumerate(zip(gradient, nonpositive, strict=True)):
            ax.annotate(
                f"{g:,.2f}" if g < 100 else f"{g:,.0f}",
                xy=(index - 0.18, g),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=colors[0],
            )
            ax.annotate(
                str(n),
                xy=(index + 0.18, max(n, 0.5)),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=STATUS["critical"],
            )
        ax.set_yscale("log")
        ax.set_xticks(position)
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        ax.set_title("worst case over every walk cell", fontsize=9)

        ax = axes[2]
        for world, arm in groups:
            block = arms[(arms["world"] == world) & (arms["arm"] == arm)]
            if not len(block):
                continue
            ax.scatter(
                block["true_drift_range_median"].to_numpy(dtype=float),
                block["recovered_drift_range_median"].to_numpy(dtype=float),
                s=26,
                alpha=0.8,
                color=colors[0] if arm == "walk" else STATUS["warning"],
                marker="o" if world == "drifting" else "s",
                label=f"{world}, {arm}",
            )
        limit = float(
            np.nanmax(
                [
                    arms["true_drift_range_median"].max(),
                    arms["recovered_drift_range_median"].max(),
                ]
            )
        )
        ax.plot([0, limit], [0, limit], ls=":", lw=1.2, color=theme["text_secondary"])
        ax.set_xlabel("true drift range, median per world (log MSH)")
        ax.set_ylabel("recovered range (log MSH)")
        ax.legend(fontsize=6.8, frameon=False, loc="upper left")
        ax.set_title("squares sit at a truth of exactly zero", fontsize=9)

        caption(
            fig,
            "Thirty observers rather than ~355: the drift block has ~124 "
            "parameters instead of ~4,170 and the fit reaches a mode, so the "
            "pre-committed rule can be read against a precondition that holds.",
            mode,
        )
        return fig


#: How the ridge figures split their cells: the walk and the re-centred walk on
#: the small worlds, where the measurement is taken at a mode, against the
#: benchmark, where it is not.  Keyed this way rather than by ``bed`` alone
#: because the walk-against-centred contrast *is* the result.
RIDGE_SERIES = (
    ("small", "walk", "walk, 30 observers"),
    ("small", "centred", "re-centred, 30 observers"),
    ("benchmark", "walk", "walk, benchmark (not a mode)"),
)

#: The joint-block gradient above which a cell is shown as unfilled.  Matched to
#: ``small_scale_arms.GRAD_BAR``, which every cell passes on the *drift* block --
#: so what this marks is residual gradient in the **level** block, which the
#: drift gate never looked at.
RIDGE_GRAD_BAR = 1.0


def _ridge_series(table: pd.DataFrame, theme: dict):
    """Yield ``(frame, colour, label)`` for the series present in ``table``."""
    colors = theme["categorical"]
    for index, (bed, arm, label) in enumerate(RIDGE_SERIES):
        block = table[(table["bed"] == bed) & (table["arm"] == arm)]
        if not block.empty:
            yield block, colors[index], label


def ridge_spectrum_figure(
    geometry: pd.DataFrame,
    directions: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    r"""f61 -- how confounded the two blocks are, where that can be measured at all.

    The 2x2 factorial priced the ridge at +3,640,120 nats of pure interaction and
    could not say which directions it ran along.  These are the canonical
    correlations between the level and drift blocks: :math:`\rho \in [0,1)`
    whenever the joint curvature is positive definite, with the 2x2 section a
    pair spans having condition number :math:`(1+\rho)/(1-\rho)`.

    **The first two panels are the small worlds only, and the third says why.**
    At the benchmark's fitted points the joint curvature is indefinite -- about
    99% of each block's curvature mass is non-positive -- so the floor leaves
    almost nothing, the singular values come back above 1, and they are not
    canonical correlations of anything.  Plotting them beside a measurement would
    be dressing a failed precondition as a result.

    Left: the walk's leading correlations sit flat against 1; re-centring the
    same walk pulls the spectrum down and gives it a slope.  Middle: each cell's
    worst section, with the two medians a factor of ~11 apart; open circles are
    cells whose *joint* gradient exceeds :data:`RIDGE_GRAD_BAR`, which every cell
    passes on the drift block alone.  Right: the two preconditions, small worlds
    against benchmark.  Both are **exactly zero** on every small-world cell and
    both fail on every benchmark cell -- which is the same obstruction that made
    the Godambe expectation unestimable, measured a second way.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.7))
        small_directions = directions[directions["bed"] == "small"]
        small_geometry = geometry[geometry["bed"] == "small"]

        ax = axes[0]
        for block, color, label in _ridge_series(small_directions, theme):
            for _, cell in block.groupby(["world", "seed"]):
                cell = cell.sort_values("rank")
                ax.plot(cell["rank"] + 1, cell["rho"], color=color, alpha=0.4, linewidth=1.1)
            ax.plot([], [], color=color, label=label)
        ax.axhline(1.0, color=theme["text_secondary"], linestyle=":", linewidth=1.0)
        ax.set_xlabel("direction, ranked by ill-conditioning mass")
        ax.set_ylabel(r"canonical correlation $\rho$")
        ax.set_title("how confounded each direction pair is")
        ax.set_ylim(0.0, 1.08)
        ax.legend(frameon=False, fontsize=8, loc="lower left")

        ax = axes[1]
        for block, color, label in _ridge_series(small_geometry, theme):
            finite = block[block["rho_max"] < 1.0]
            gated = (finite["gradient_max"] <= RIDGE_GRAD_BAR).to_numpy()
            position = np.arange(len(finite))
            ax.scatter(
                position[gated], finite["condition_max"][gated], color=color, s=30, label=label
            )
            ax.scatter(
                position[~gated],
                finite["condition_max"][~gated],
                facecolors="none",
                edgecolors=color,
                s=30,
            )
            ax.axhline(
                float(finite["condition_max"].median()), color=color, linestyle="--", linewidth=1.0
            )
        ax.set_yscale("log")
        ax.set_xlabel("cell")
        ax.set_ylabel(r"$(1+\rho)/(1-\rho)$ of the worst pair")
        ax.set_title("condition number of the flattest section")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[2]
        fields = [
            ("drift_trace_excluded", "drift curvature\nexcluded"),
            ("level_trace_excluded", "level curvature\nexcluded"),
        ]
        groups = [
            (
                geometry[(geometry["bed"] == "small") & (geometry["arm"] == "walk")],
                theme["categorical"][0],
                "walk, 30 observers",
            ),
            (
                geometry[(geometry["bed"] == "small") & (geometry["arm"] == "centred")],
                theme["categorical"][1],
                "re-centred, 30 observers",
            ),
            (
                geometry[geometry["bed"] == "benchmark"],
                theme["categorical"][2],
                "benchmark (not a mode)",
            ),
        ]
        groups = [g for g in groups if not g[0].empty]
        width = 0.8 / max(len(groups), 1)
        for index, (block, color, label) in enumerate(groups):
            offsets = np.arange(len(fields)) + (index - (len(groups) - 1) / 2) * width
            ax.bar(
                offsets,
                [float(block[f].median()) for f, _ in fields],
                width=width,
                color=color,
                label=label,
            )
        ax.set_xticks(np.arange(len(fields)))
        ax.set_xticklabels([name for _, name in fields], fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("fraction of curvature mass (median)")
        ax.set_title("is the measurement admissible?")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        bench = geometry[geometry["bed"] == "benchmark"]
        if not bench.empty:
            ax.annotate(
                r"benchmark $\rho_{max}$ = "
                f"{bench['rho_max'].min():.1f}-{bench['rho_max'].max():.1f}"
                "\n(above 1: not a correlation)",
                xy=(0.5, 0.42),
                xycoords="axes fraction",
                ha="center",
                fontsize=7,
                color=theme["text_secondary"],
            )

        fig.tight_layout()
    return fig


def ridge_content_figure(
    geometry: pd.DataFrame,
    directions: pd.DataFrame,
    gain_observers: pd.DataFrame | None = None,
    mode: str = "light",
) -> plt.Figure:
    r"""f62 -- what the ridge is made of, and so which repair could reach it.

    Three numbers decide between the candidate routes, and each is read off the
    singular vectors rather than argued for.

    Left: ``ramp_fraction``, the share of a direction's drift trajectory that a
    per-career straight line explains.  The intercept is free, because a constant
    offset *is* that observer's ``log_threshold`` -- so this measures shape and
    not level.  The pre-committed bands are drawn: above 0.7 the ridge is a
    career-length ramp, below 0.3 it is not.

    Middle: how few careers carry the drift side, beside the **independent**
    concentration the 2x2 gain decomposition measured on the benchmark.  Two
    different instruments on the same claim.

    Right: what the partner level direction is, as the effective number of
    thresholds carrying it.  **Near one means a single observer's level against
    a single career's drift**, which a reparameterization can reach; many would
    mean the confounding runs through the shared latent activity, which no change
    of drift coordinates could touch.  Re-centring moves this *up*, which is the
    expected signature of having removed the single-observer part and left the
    distributed residue.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.7))
        leading = directions[directions["rank"] < 6]

        ax = axes[0]
        for block, color, label in _ridge_series(leading, theme):
            ax.scatter(
                block["rho"].clip(upper=1.0),
                block["ramp_fraction"],
                color=color,
                s=18,
                alpha=0.55,
                label=label,
            )
        for level, style in ((0.7, "--"), (0.3, ":")):
            ax.axhline(level, color=theme["text_secondary"], linestyle=style, linewidth=1.0)
        ax.set_xlabel(r"$\rho$")
        ax.set_ylabel("ramp fraction of the drift trajectory")
        ax.set_title("is the ridge a career-length ramp?")
        ax.set_ylim(0.0, 1.02)
        ax.legend(frameon=False, fontsize=8, loc="lower left")

        ax = axes[1]
        labels, values, bar_colors = [], [], []
        for block, color, label in _ridge_series(geometry, theme):
            labels.append(label.replace(", ", "\n"))
            values.append(float(block["top3_observer_share"].median()))
            bar_colors.append(color)
        if gain_observers is not None and "loss" in gain_observers:
            # The gain decomposition reports per-observer ``loss`` in nats rather
            # than a share, so it is normalized within each world and then pooled;
            # a world with a larger total cannot dominate the comparison.
            shares = [
                float(block["loss"].nlargest(3).sum() / block["loss"].sum())
                for _, block in gain_observers.groupby(["scenario", "seed"])
                if float(block["loss"].sum()) > 0
            ]
            if shares:
                labels.append("benchmark\ngain decomposition")
                values.append(float(np.median(shares)))
                bar_colors.append(theme["text_secondary"])
        ax.bar(np.arange(len(values)), values, color=bar_colors)
        ax.set_xticks(np.arange(len(values)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("share of weight on the top 3 observers")
        ax.set_title("how few careers carry it")
        ax.set_ylim(0.0, 1.05)

        ax = axes[2]
        for block, color, label in _ridge_series(leading, theme):
            ax.scatter(
                block["rho"].clip(upper=1.0),
                block["level_participation"],
                color=color,
                s=18,
                alpha=0.55,
                label=label,
            )
        ax.axhline(1.0, color=theme["text_secondary"], linestyle="--", linewidth=1.0)
        ax.set_xlabel(r"$\rho$")
        ax.set_ylabel("effective number of thresholds")
        ax.set_title("one observer's level, or many?")
        ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=8)

        fig.tight_layout()
    return fig


def ridge_pricing_figure(
    pricing: pd.DataFrame,
    geometry: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    r"""f63 -- what each candidate repair does to the ridge, in condition numbers.

    Left: a spectral prior on the walk, priced analytically from the same matrix.
    The tilt tightens the prior on the low-frequency innovations -- the DCT
    component ``k = 0`` of the innovations is a linear ramp in the accumulated
    trajectory -- and is normalized to hold the prior's geometric mean at one
    within each career, so the *total* prior information is fixed and only its
    distribution across frequencies moves.  Without that normalization a tilt
    would shrink every correlation for a reason that had nothing to do with
    shape.  **``tilt = 0`` is the control and must return the measured value**;
    it does, to 2e-15.

    Right: the two repairs side by side, and the fact that they compose.
    Re-centring is *measured* rather than priced, because it is a joint
    unit-triangular shear of the level block by the drift block and no map on the
    drift block alone could represent it -- which is why it is implemented as
    ``drift_model="centred"`` and fitted rather than predicted.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

        ax = axes[0]
        for block, color, label in _ridge_series(pricing, theme):
            curve = block.groupby("tilt")["rho_max"].median()
            condition = (1.0 + curve) / (1.0 - curve)
            ax.plot(curve.index, condition.to_numpy(), "o-", color=color, label=label)
        ax.set_yscale("log")
        ax.set_xlabel("spectral tilt (tighter on low-frequency innovations)")
        ax.set_ylabel(r"predicted $(1+\rho)/(1-\rho)$")
        ax.set_title("a spectral prior, priced from the same matrix")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1]
        series = list(_ridge_series(geometry, theme))
        worlds = sorted(set(geometry["world"]))
        width = 0.8 / max(len(series), 1)
        for index, (block, color, label) in enumerate(series):
            heights = []
            for world in worlds:
                cells = block[(block["world"] == world) & (block["rho_max"] < 1.0)]
                heights.append(float(cells["condition_max"].median()) if len(cells) else np.nan)
            ax.bar(
                np.arange(len(worlds)) + (index - (len(series) - 1) / 2) * width,
                heights,
                width=width,
                color=color,
                label=label,
            )
        ax.set_xticks(np.arange(len(worlds)))
        ax.set_xticklabels(worlds, fontsize=8)
        ax.set_yscale("log")
        # A log bar has no natural base, so one is set: without it the bars start
        # at whatever the smallest value happens to be and the ratio between them
        # reads as far larger than it is.
        ax.set_ylim(bottom=10.0)
        ax.set_ylabel(r"$(1+\rho)/(1-\rho)$ of the worst pair")
        ax.set_title("re-centring, measured")
        ax.legend(frameon=False, fontsize=8)

        fig.tight_layout()
    return fig


#: The two arms of the benchmark-scale comparison, in the order they are drawn.
#: The walk is the committed baseline and the centred arm is the thing measured
#: against it, so the walk is always first and always the same colour.
SCALE_ARMS = (("walk", "walk (committed)"), ("centred", "re-centred"))

#: The pre-committed no-effect band (plan ``step-3-12-the-ridge-at-scale.md``): a
#: movement inside this factor sits inside the walk's own 1.8x seed-to-seed spread
#: on the S7 pair and cannot be told apart from which seed was drawn.
SCALE_NO_EFFECT = 2.0

#: And the factor at which the rule calls the ridge the obstruction -- the same
#: factor re-centring bought on the 30-observer worlds' worst section (339 -> 31).
SCALE_BROKEN = 10.0


def _scale_cells(table: pd.DataFrame) -> pd.DataFrame:
    """One row per world, ordered S7 first because the rule is read there."""
    frame = table.copy()
    frame["cell"] = frame["scenario"] + "\n" + frame["seed"].astype(int).astype(str)
    return frame.sort_values(["scenario", "seed"]).reset_index(drop=True)


def _paired(ax, frame: pd.DataFrame, walk_column: str, centred_column: str, theme: dict):
    """Walk and centred as a connected pair per cell, so the move is the mark."""
    colors = theme["categorical"]
    x = np.arange(len(frame))
    walk = frame[walk_column].to_numpy(dtype=float)
    centred = frame[centred_column].to_numpy(dtype=float)
    for position, lo, hi in zip(x, walk, centred, strict=True):
        ax.plot([position, position], [lo, hi], color=theme["text_secondary"], linewidth=1.0)
    ax.scatter(x, walk, color=colors[0], s=46, zorder=3, label=SCALE_ARMS[0][1])
    ax.scatter(x, centred, color=colors[1], s=46, zorder=3, label=SCALE_ARMS[1][1])
    ax.set_xticks(x)
    ax.set_xticklabels(frame["cell"], fontsize=8)
    return walk, centred


def scale_mode_figure(table: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f64 -- does re-centring move the benchmark fit toward a mode?

    Every curvature instrument this project has built on these four worlds failed
    for one reason: there is no stationary point to take curvature at.  The
    canonical correlations came back above 1, the Godambe expectation disagreed
    2,700-fold between twin seeds, and the factorial's identity could not be
    inverted.  **Each number here is defined at a non-stationary point**, which is
    why this is the instrument that can answer the question those could not.

    Left: the joint gradient the fit stopped at, with the pre-committed bands --
    inside :data:`SCALE_NO_EFFECT` of the walk is not a movement, and
    :data:`SCALE_BROKEN` is where the rule calls the ridge the obstruction.
    Middle: non-positive directions in the drift block and observer-years pinned
    on the acuity clip.  Right: the drift block's own gradient, before and after
    the settle pass that is the only thing between the fit and the Hessian.
    """
    with figure_style(mode) as theme:
        frame = _scale_cells(table)
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.8))
        colors = theme["categorical"]

        ax = axes[0]
        walk, _centred = _paired(ax, frame, "walk_mode_grad_max", "centred_mode_grad_max", theme)
        # **Per cell, never a ribbon across cells.**  The bands are each world's
        # own thresholds; joining them would draw a line between four unrelated
        # worlds and invite reading a trend along an axis that has no order.
        for position, reference in enumerate(walk):
            ax.add_patch(
                plt.Rectangle(
                    (position - 0.3, reference / SCALE_NO_EFFECT),
                    0.6,
                    reference * SCALE_NO_EFFECT - reference / SCALE_NO_EFFECT,
                    color=theme["text_secondary"],
                    alpha=0.12,
                    linewidth=0,
                    zorder=0,
                )
            )
            ax.plot(
                [position - 0.3, position + 0.3],
                [reference / SCALE_BROKEN] * 2,
                color=theme["text_secondary"],
                linestyle="--",
                linewidth=1.0,
            )
        ax.plot(
            [],
            [],
            color=theme["text_secondary"],
            alpha=0.3,
            linewidth=6,
            label=f"within {SCALE_NO_EFFECT:g}x of the walk: no effect",
        )
        ax.plot(
            [],
            [],
            color=theme["text_secondary"],
            linestyle="--",
            linewidth=1.0,
            label=f"{SCALE_BROKEN:g}x below it: the ridge was the obstruction",
        )
        ax.set_yscale("log")
        ax.set_ylabel(r"joint $\max|\nabla|$ at the fit")
        ax.set_title("how far from a mode the fit stopped")
        ax.legend(frameon=False, fontsize=7.5, loc="best")

        ax = axes[1]
        # **Clipped slots are written, not drawn.**  They run 0-15 against
        # non-positive directions in the hundreds, so a fourth bar would be an
        # invisible stub at the axis and a legend entry pointing at nothing -- the
        # exact defect f61's third panel had to be rebuilt for.
        width = 0.36
        x = np.arange(len(frame))
        for offset, (column, label, color) in enumerate(
            (
                ("walk_n_nonpositive", SCALE_ARMS[0][1], colors[0]),
                ("centred_n_nonpositive", SCALE_ARMS[1][1], colors[1]),
            )
        ):
            ax.bar(
                x + (offset - 0.5) * width,
                frame[column].to_numpy(dtype=float),
                width=width,
                color=color,
                label=label,
            )
        # Written into the tick label rather than annotated into the axes, so it
        # cannot collide with the legend whichever cell happens to be tallest.
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                f"{cell}\nclip {int(a)}\u2192{int(b)}"
                for cell, a, b in zip(
                    frame["cell"],
                    frame["walk_n_clipped_slots"],
                    frame["centred_n_clipped_slots"],
                    strict=True,
                )
            ],
            fontsize=8,
        )
        ax.set_ylabel("non-positive directions in the drift block")
        ax.set_title("curvature the Hessian cannot use, and slots on the clip")
        ax.legend(frameon=False, fontsize=7.5)

        ax = axes[2]
        _paired(ax, frame, "walk_drift_grad_max", "centred_drift_grad_max", theme)
        for column, marker, label in (
            ("walk_drift_settle_grad_after", "x", "walk, after settle"),
            ("centred_drift_settle_grad_after", "+", "re-centred, after settle"),
        ):
            if column in frame:
                ax.scatter(
                    np.arange(len(frame)),
                    frame[column].to_numpy(dtype=float),
                    marker=marker,
                    color=theme["text_primary"],
                    s=42,
                    label=label,
                )
        ax.set_yscale("log")
        ax.set_ylabel(r"drift-block $\max|\nabla|$")
        ax.set_title("the block the settle pass is supposed to fix")
        ax.legend(frameon=False, fontsize=7.5)

        caption(
            fig,
            "f64 - every statistic here is defined at a non-stationary point, which "
            "is why it can answer what the curvature instruments could not.",
            mode,
        )
        return fig


def scale_excess_figure(table: pd.DataFrame, mode: str = "light") -> plt.Figure:
    r"""f65 -- the excess-fit statistic, with its numerator and denominator apart.

    **The ratio is drawn last and never alone.**  ``d_eff`` is *not* invariant
    under re-centring -- on the 30-observer worlds it fell 4.30% while
    :math:`\Delta` moved +0.06%, which is the whole reason that arm failed half
    its own criterion -- so a ratio that moves says nothing until you know which
    of the two moved.  Left and middle are those two, separately.

    Right: the ratio against the rule fixed before any of this was measured, where
    :math:`\leq 10\times` blames the optimizer and :math:`> 100\times` blames the
    model.  On S9 the rule does not apply and the markers are open: a large ratio
    on a world that really drifts is partly correct recovery.
    """
    with figure_style(mode) as theme:
        frame = _scale_cells(table)
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.8))
        null = (frame["scenario"] == "S7").to_numpy()

        ax = axes[0]
        _paired(ax, frame, "walk_delta_profiled", "delta_profiled", theme)
        ax.set_yscale("log")
        ax.set_ylabel(r"$\Delta$, nats over the re-maximized null")
        ax.set_title("the numerator: what the drift block gained")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1]
        _paired(ax, frame, "walk_d_eff", "d_eff", theme)
        ax.set_ylabel(r"$d_{\mathrm{eff}}$")
        ax.set_title("the denominator, which re-centring also moves")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[2]
        walk, centred = _paired(ax, frame, "walk_ratio_profiled", "ratio_profiled", theme)
        # S9 is redrawn open: the noise-absorption rule prices a gain against a
        # drift-free truth and S9 has real drift, so the bands below do not apply
        # to it and it must not look as though they do.
        position = np.arange(len(frame))
        ax.scatter(
            position[~null],
            walk[~null],
            facecolors=theme["surface"],
            edgecolors=theme["categorical"][0],
            s=46,
            zorder=4,
        )
        ax.scatter(
            position[~null],
            centred[~null],
            facecolors=theme["surface"],
            edgecolors=theme["categorical"][1],
            s=46,
            zorder=4,
            label="S9: rule does not apply",
        )
        for level, label in ((10.0, "10x: optimizer"), (100.0, "100x: misspecification")):
            ax.axhline(level, color=theme["text_secondary"], linestyle=":", linewidth=1.0)
            ax.annotate(
                label,
                (0.01, level),
                xycoords=("axes fraction", "data"),
                fontsize=7.5,
                color=theme["text_secondary"],
                va="bottom",
            )
        ax.set_yscale("log")
        ax.set_ylabel(r"$\Delta \,/\, (d_{\mathrm{eff}}/2)$")
        ax.set_title("the ratio, and the rule it is read against")
        ax.legend(frameon=False, fontsize=7.5)

        caption(
            fig,
            "f65 - the ratio moves when either part moves, so the parts are drawn "
            "first; d_eff is not invariant under a change of parameterization.",
            mode,
        )
        return fig


def scale_recovery_figure(
    walk_observers: pd.DataFrame,
    centred_observers: pd.DataFrame,
    walk_recovery: pd.DataFrame,
    centred_recovery: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    """f66 -- what each arm did with the freedom, against a truth that is known.

    Left: **S7 invents all of this.**  Its ``drift_scale`` is 0, every observer's
    acuity is fixed for life, and the sealed per-station range is exactly 0.0000 --
    so the whole distribution is error and lower is simply better, with no
    expectation to argue about.

    Right: **S9 is the anti-trap half.**  An arm that flattened the ridge by making
    the drift block unable to express drift would win the left panel outright and
    be worthless, which is the trap ``drift_excess_fit``'s own docstring names.
    The attenuation slope and the partial Spearman are the veto: the centred arm
    has to still track the drift the generator really gave each observer.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        colors = theme["categorical"]

        ax = axes[0]
        for index, (arm, label) in enumerate(SCALE_ARMS):
            table = walk_observers if arm == "walk" else centred_observers
            block = table[table["scenario"] == "S7"]
            if block.empty:
                continue
            values = np.sort(block["drift_range"].to_numpy(dtype=float))
            ax.plot(
                values,
                np.arange(1, len(values) + 1) / len(values),
                color=colors[index],
                linewidth=1.8,
                label=f"{label} (median {np.median(values):.3f})",
            )
        ax.axvline(
            0.0,
            color=theme["text_secondary"],
            linestyle="--",
            linewidth=1.2,
        )
        ax.annotate(
            "the truth: exactly 0",
            (0.0, 0.5),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8,
            color=theme["text_secondary"],
        )
        ax.set_xlabel("per-observer range of recovered log acuity")
        ax.set_ylabel("share of observers at or below")
        ax.set_title("S7: a world with no drift, and what each arm invented")
        ax.legend(frameon=False, fontsize=8, loc="lower right")

        ax = axes[1]
        for index, (arm, label) in enumerate(SCALE_ARMS):
            observers = walk_observers if arm == "walk" else centred_observers
            recovery = walk_recovery if arm == "walk" else centred_recovery
            block = observers[observers["scenario"] == "S9"]
            row = recovery[recovery["scenario"] == "S9"]
            if block.empty or row.empty:
                continue
            true = block["true_drift_range"].to_numpy(dtype=float)
            got = block["drift_range"].to_numpy(dtype=float)
            ax.scatter(true, got, color=colors[index], s=9, alpha=0.35)
            slope = float(row["attenuation"].iloc[0])
            intercept = float(row["intercept"].iloc[0])
            grid = np.linspace(0.0, float(np.nanmax(true)), 50)
            ax.plot(
                grid,
                intercept + slope * grid,
                color=colors[index],
                linewidth=1.8,
                label=(
                    f"{label}: slope {slope:.3f}, "
                    f"partial rho {float(row['partial_spearman'].iloc[0]):.3f}"
                ),
            )
        limit = ax.get_xlim()[1]
        ax.plot([0, limit], [0, limit], color=theme["text_secondary"], linestyle=":", linewidth=1.0)
        ax.annotate(
            "unbiased",
            (limit, limit),
            xytext=(-46, -12),
            textcoords="offset points",
            fontsize=7.5,
            color=theme["text_secondary"],
        )
        ax.set_xlabel("drift the generator gave the observer")
        ax.set_ylabel("drift the fit recovered")
        ax.set_title("S9: and whether it still finds drift that is there")
        ax.legend(frameon=False, fontsize=8, loc="upper left")

        caption(
            fig,
            "f66 - S7's truth is flat, so the left panel is pure error; S9 is the "
            "veto that stops a flat arm being mistaken for a fixed one.",
            mode,
        )
        return fig


# ---------------------------------------------------------------------------
# f67-f69: the marginal scale, profiled on a grid rather than fitted
# ---------------------------------------------------------------------------
# The fitted per-observer arm is not drawn here.  Every one of its cells stopped
# with ``grad_max`` between 10,446 and 330,626 against a mode bar of 1.0, so by
# this harness's own rule those cells are *not measured* and a figure built on
# them would be a picture of an optimizer failure.  What is drawn instead is the
# objective itself, evaluated on a 1-D grid in a shared scale.

#: The two worlds, in the order every panel below draws them.
MARGINAL_WORLDS = ("no-drift", "drifting")

#: The scale the drifting world was generated at, and the declared scale the
#: model carries -- the same number, which is why a peak landing here means
#: *recovery* on one world and *invention* on the other.
MARGINAL_TRUTH_LOG_SIGMA = -2.0


def _profile_peaks(table: pd.DataFrame) -> pd.DataFrame:
    """Peak per cell, from positive-definite points only.

    A point where ``H`` has a non-positive eigenvalue has no Gaussian integral
    to approximate, so its value is not a likelihood and must not win an
    ``argmax``.  Dropping those rows here keeps every panel on the same rule.
    """
    usable = table[table["n_nonpositive"] == 0]
    keys = ["base_arm", "world", "seed"]
    return usable.loc[usable.groupby(keys)["marginal_loglik"].idxmax()]


def marginal_profile_figure(table: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f67 -- the marginal likelihood in a shared drift scale, by world.

    Each curve is shifted to its own maximum, because the absolute values differ
    by tens of thousands of nats between cells and the question is only where
    each one peaks.
    """
    with figure_style(mode) as theme:
        base_arms = [a for a in ("walk", "pinned") if a in set(table["base_arm"])]
        fig, axes = plt.subplots(
            1, max(len(base_arms), 1), figsize=(5.4 * max(len(base_arms), 1), 4.0), squeeze=False
        )
        colors = {
            "no-drift": theme["categorical"][0],
            "drifting": theme["categorical"][1],
        }
        for ax, base_arm in zip(axes[0], base_arms, strict=True):
            block = table[(table["base_arm"] == base_arm) & (table["n_nonpositive"] == 0)]
            for world in MARGINAL_WORLDS:
                for seed, cell in block[block["world"] == world].groupby("seed"):
                    cell = cell.sort_values("log_sigma")
                    y = cell["marginal_loglik"] - cell["marginal_loglik"].max()
                    ax.plot(
                        cell["log_sigma"],
                        y,
                        color=colors[world],
                        lw=1.4,
                        alpha=0.85,
                        label=f"{world}" if seed == block["seed"].min() else None,
                    )
                    best = cell.loc[cell["marginal_loglik"].idxmax()]
                    ax.plot(
                        best["log_sigma"],
                        0.0,
                        "o",
                        color=colors[world],
                        ms=6,
                        mec=theme["surface"],
                        mew=0.8,
                    )
            ax.set_ylim(-120, 12)
            ax.axvline(MARGINAL_TRUTH_LOG_SIGMA, color=theme["text_secondary"], ls="--", lw=1.0)
            # Axes coordinates, not data: placing this in data units before
            # ``set_ylim`` put it far outside the frame, and ``bbox_inches="tight"``
            # then grew the canvas to chase it.
            ax.annotate(
                "drifting world's truth\n= declared scale",
                xy=(MARGINAL_TRUTH_LOG_SIGMA, 0.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
                color=theme["text_secondary"],
                va="bottom",
                ha="left",
            )
            ax.set_xlabel(r"shared drift scale, $\log \sigma$")
            ax.set_title(f"levels from the {base_arm} arm", fontsize=9.5)
            ax.legend(frameon=False, fontsize=8, loc="lower left")
        axes[0][0].set_ylabel("marginal log-likelihood\n(nats below each cell's own peak)")
        fig.tight_layout()
        caption(
            fig,
            "f67 - every curve peaks at the same scale whichever world it came from.",
            mode,
        )
        return fig


def marginal_gate_figure(table: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f68 -- T2 read off the peaks: the separation the gate needed, and got."""
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
        peaks = _profile_peaks(table)
        colors = {
            "no-drift": theme["categorical"][0],
            "drifting": theme["categorical"][1],
        }

        ax = axes[0]
        base_arms = [a for a in ("walk", "pinned") if a in set(peaks["base_arm"])]
        for position, base_arm in enumerate(base_arms):
            for offset, world in zip((-0.14, 0.14), MARGINAL_WORLDS, strict=True):
                cell = peaks[(peaks["base_arm"] == base_arm) & (peaks["world"] == world)]
                if cell.empty:
                    continue
                jitter = np.linspace(-0.045, 0.045, len(cell))
                ax.plot(
                    position + offset + jitter,
                    cell["log_sigma"],
                    "o",
                    color=colors[world],
                    ms=7,
                    mec=theme["surface"],
                    mew=0.8,
                    label=world if position == 0 else None,
                )
        ax.axhline(MARGINAL_TRUTH_LOG_SIGMA, color=theme["text_secondary"], ls="--", lw=1.0)
        ax.set_xticks(range(len(base_arms)))
        ax.set_xticklabels([f"levels from\n{a}" for a in base_arms])
        ax.set_xlim(-0.5, len(base_arms) - 0.5)
        ax.set_ylabel(r"peak $\log \hat\sigma$")
        ax.set_title("where each cell's peak lands", fontsize=9.5)
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1]
        ratios, labels = [], []
        for base_arm in base_arms:
            block = peaks[peaks["base_arm"] == base_arm]
            med = block.groupby("world")["log_sigma"].median()
            if {"drifting", "no-drift"} <= set(med.index):
                ratios.append(float(np.exp(med["drifting"] - med["no-drift"])))
                labels.append(base_arm)
        gate = 3.0
        bars = ax.bar(labels, ratios, color=[theme["categorical"][1]] * len(ratios), width=0.5)
        for bar, value in zip(bars, ratios, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f" {value:.2f}x",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.axhline(gate, color=STATUS["critical"], ls="--", lw=1.2)
        ax.text(
            ax.get_xlim()[1],
            gate,
            f" T2 gate {gate:g}x",
            color=STATUS["critical"],
            fontsize=8,
            va="center",
        )
        ax.axhline(1.0, color=theme["grid"], lw=1.0)
        ax.set_ylim(0, gate * 1.35)
        ax.set_ylabel(r"$\hat\sigma$ ratio, drifting / drift-free")
        ax.set_title("T2, the monotonicity gate", fontsize=9.5)
        fig.tight_layout()
        caption(
            fig,
            "f68 - the gate needed a 3x separation between the two worlds; it measures 1.00x.",
            mode,
        )
        return fig


def marginal_caveats_figure(table: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f69 -- what the main result survives, and what it does not claim.

    Left: the prior is centred on exactly the scale every peak lands at, so the
    first objection to answer is that the peak is the prior showing through.  It
    is not -- the prior is subtracted, and at 30 observers it is the weaker term
    by an order of magnitude.  (On the 4-5 observer toy worlds the ordering
    reverses, which is why a first pass there looked like truth recovery.)

    Right: the inner solve's achieved gradient, which degrades sharply at small
    ``sigma``.  A failed inner solve understates ``g(zeta_hat)``, pushing the
    low-scale end down and *deepening* the curves in f67 -- so those depths are
    not curvature and no claim is made from them.  The peak locations sit where
    the inner solve is converged, which is what the gates read.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))

        ax = axes[0]
        cell = table[
            (table["base_arm"] == table["base_arm"].iloc[0])
            & (table["world"] == "no-drift")
            & (table["seed"] == table["seed"].min())
            & (table["n_nonpositive"] == 0)
        ].sort_values("log_sigma")
        if not cell.empty:
            prior = cell["prior_outside"] - cell["prior_outside"].max()
            like = cell["marginal_loglik"] - cell["marginal_loglik"].max()
            ax.plot(
                cell["log_sigma"],
                prior,
                color=STATUS["critical"],
                lw=1.8,
                label=f"the prior alone ({int(cell['n_free_stations'].iloc[0])} free stations)",
            )
            ax.plot(
                cell["log_sigma"],
                like,
                color=theme["categorical"][0],
                lw=1.8,
                label="the likelihood, prior removed",
            )
        ax.axvline(MARGINAL_TRUTH_LOG_SIGMA, color=theme["text_secondary"], ls="--", lw=1.0)
        ax.set_xlabel(r"$\log \sigma$")
        ax.set_ylabel("nats below own maximum")
        # **The obvious objection, answered in a panel.**  The prior is centred on
        # exactly the scale every peak lands at, so the first thing to rule out is
        # that the peak is the prior showing through.  It is not: the prior is
        # already subtracted from the blue curve, and at this size it is an order
        # of magnitude the weaker of the two anyway.
        ax.set_title("the peak is not the prior showing through", fontsize=9.5)
        ax.legend(frameon=False, fontsize=8, loc="lower left")

        ax = axes[1]
        colors = {
            "no-drift": theme["categorical"][0],
            "drifting": theme["categorical"][1],
        }
        for world in MARGINAL_WORLDS:
            block = table[table["world"] == world]
            grouped = block.groupby("log_sigma")["inner_grad_max"].max()
            ax.plot(
                grouped.index,
                grouped.to_numpy(),
                "o-",
                color=colors[world],
                lw=1.4,
                ms=4,
                label=world,
            )
        ax.axhline(1.0, color=theme["grid"], lw=1.0)
        ax.set_yscale("log")
        ax.set_xlabel(r"$\log \sigma$")
        ax.set_ylabel(r"worst inner $\|\nabla_\zeta\|_\infty$ over cells")
        ax.set_title("the inner solve degrades at small scale", fontsize=9.5)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        caption(
            fig,
            "f69 - the peak survives the obvious objection; the curve depths do not.",
            mode,
        )
        return fig


def sensitivity_ordering_figure(table: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f70 -- how far the series moves along each axis, measured on one footing.

    Both panels share a y-axis, so the two axes can be compared by eye without
    arithmetic.  The figure was first drawn when the drift panel was a flat line
    (0.96%) beside a fingerprint panel that doubled the series; the arms behind
    that reading turned out to straddle a ridge removal, and once refitted at one
    code state the drift panel is **not** flat.  Nothing here asserts which axis
    wins: both panel titles and the caption are read off the data, so the figure
    says whatever the arms say.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), sharey=True)
        base = table[table["arm"] == "repaired-settled"].iloc[0]

        fingerprint = table[table["arm"].str.startswith("w-")][["fingerprint_weight", "gn_mean"]]
        fingerprint = pd.concat(
            [fingerprint, pd.DataFrame([{"fingerprint_weight": 1.0, "gn_mean": base["gn_mean"]}])]
        ).sort_values("fingerprint_weight")

        drift = table[table["arm"].str.startswith("mu-")][["drift_mu", "gn_mean"]]
        drift = pd.concat(
            [drift, pd.DataFrame([{"drift_mu": -2.0, "gn_mean": base["gn_mean"]}])]
        ).sort_values("drift_mu")

        panels = (
            (axes[0], drift, "drift_mu", r"declared drift scale  $\mu_\sigma$", 0),
            (axes[1], fingerprint, "fingerprint_weight", "fingerprint weight  $w$", 1),
        )
        spreads: dict[str, float] = {}
        for ax, frame, xcol, xlabel, color_index in panels:
            values = frame["gn_mean"].to_numpy()
            spread = (values.max() - values.min()) / values.min() * 100.0
            spreads[xcol] = spread
            ax.plot(
                frame[xcol],
                values,
                "o-",
                color=theme["categorical"][color_index],
                ms=8,
                lw=2.0,
                mec=theme["surface"],
                mew=0.9,
            )
            # The shared baseline, which is the same fit in both panels and is
            # what makes the two axes comparable at all.
            ax.plot(
                [-2.0 if xcol == "drift_mu" else 1.0],
                [base["gn_mean"]],
                "o",
                ms=13,
                mfc="none",
                mec=theme["text_secondary"],
                mew=1.4,
            )
            ax.set_xlabel(xlabel)
            ax.set_title(
                f"spread {spread:.0f}%" if spread > 5 else f"spread {spread:.1f}%", fontsize=10
            )
            ax.grid(True, alpha=0.3)

        axes[0].set_ylabel("mean GN over the record")
        axes[0].annotate(
            "shared baseline\n(the same fit)",
            xy=(-2.0, base["gn_mean"]),
            xytext=(0.5, 0.18),
            textcoords="axes fraction",
            fontsize=8,
            color=theme["text_secondary"],
            arrowprops={"arrowstyle": "->", "color": theme["text_secondary"], "lw": 0.9},
        )
        fig.tight_layout()
        # Read off the panels rather than written down: these two numbers and
        # their ratio are the whole claim, and a caption that restates them by
        # hand is a copy that can go stale against the arms it describes.
        drift_spread = spreads["drift_mu"]
        weight_spread = spreads["fingerprint_weight"]
        ratio = weight_spread / drift_spread if drift_spread > 0 else float("inf")
        caption(
            fig,
            "f70 - same flags, same parameterization, one shared baseline, one code state. "
            f"The declared drift scale, which no route can identify, moves the series "
            f"{drift_spread:.3g}%; the fingerprint weight, chosen at planning time, moves it "
            f"{weight_spread:.3g}% - a factor of {ratio:.2g}, so the two axes are the same "
            "order of magnitude.",
            mode,
        )
        return fig


# --- f71: what the covariance fix does to coverage, and what it costs ------


def covdrift_coverage_figure(
    coverage: pd.DataFrame, cost: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f71 -- the covariance fix, measured as a change across 51 worlds.

    **This figure exists to stop a one-sided reading.**  Two diagnosed worlds
    showed the omitted drift block explains NetCal's 90% tail miss, and it does
    -- the left panel's curves cross the diagonal where they used to sit under
    it.  But a reader who stops there concludes the intervals were repaired, and
    the right panel is why that is wrong: the same change nearly doubles the
    interval and makes CRPS worse, so the fix trades a tail under-coverage for a
    central over-coverage and pays for it.  Both panels are the same re-score, so
    neither can be quoted without the other.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        pooled = coverage[coverage["scenario"] == "pooled"]

        # --- left: empirical against nominal, before and after ---
        ax = axes[0]
        ax.fill_between(
            [0.4, 1.0],
            [0.3, 0.9],
            [0.5, 1.0],
            color=STATUS["good"],
            alpha=0.10,
            lw=0,
            label="within 0.10 of nominal",
        )
        ax.plot([0.4, 1.0], [0.4, 1.0], color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
        colors = {"NetCal": theme["categorical"][0], "NetCal-M": theme["categorical"][2]}
        for method, block in pooled.groupby("method"):
            block = block.sort_values("nominal")
            ax.plot(
                block["nominal"],
                block["empirical_before"],
                "o--",
                ms=5,
                lw=1.3,
                mfc="none",
                color=colors[method],
                label=f"{method}, level block only",
            )
            ax.plot(
                block["nominal"],
                block["empirical_after"],
                "o-",
                ms=6,
                lw=1.8,
                color=colors[method],
                label=f"{method}, drift block in",
            )
        ax.set_xlabel("nominal coverage")
        ax.set_ylabel("empirical coverage, pooled over S2-S4")
        ax.set_xlim(0.44, 1.0)
        ax.set_ylim(0.44, 1.0)
        ax.legend(fontsize=7.2, frameon=False, loc="lower right")
        ax.set_title("under the diagonal, to over it", fontsize=10)
        ax.grid(True, alpha=0.3)

        # --- right: the price, each metric against CEA17's own value ---
        #
        # Width, CRPS and PIT KS live on three different scales, so a shared axis
        # needs a common unit.  CEA17 is the right one: it is the arm NetCal is
        # actually competing with, so x = 1 reads as "as good as the method to
        # beat" rather than as an arbitrary normalization.
        ax = axes[1]
        labels = {
            "interval_width_90": "90% interval width",
            "crps_yearly": "CRPS, yearly",
            "pit_ks": "PIT KS distance",
        }
        reference = cost[cost["method"] == "CEA17"].set_index("metric")["before"]
        null_prior = cost[cost["method"] == "null-prior"].set_index("metric")["before"]
        metrics = list(labels)
        offsets = {"NetCal": 0.16, "NetCal-M": -0.16}
        for method in ("NetCal", "NetCal-M"):
            block = cost[cost["method"] == method].set_index("metric")
            for row, metric in enumerate(metrics):
                y = row + offsets[method]
                x0 = block.loc[metric, "before"] / reference[metric]
                x1 = block.loc[metric, "after"] / reference[metric]
                worse = x1 > x0
                ax.annotate(
                    "",
                    xy=(x1, y),
                    xytext=(x0, y),
                    arrowprops={
                        "arrowstyle": "-|>,head_width=0.22,head_length=0.45",
                        "color": STATUS["critical"] if worse else STATUS["good"],
                        "lw": 1.6,
                    },
                )
                ax.plot([x0], [y], "o", ms=5, mfc="none", color=colors[method])
                ax.annotate(
                    f"{block.loc[metric, 'before']:.2f} -> {block.loc[metric, 'after']:.2f}",
                    xy=(max(x0, x1), y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.4,
                    color=colors[method],
                )
        for row, metric in enumerate(metrics):
            ax.plot(
                [null_prior[metric] / reference[metric]] * 2,
                [row - 0.34, row + 0.34],
                color=STATUS["warning"],
                lw=2.0,
            )
        ax.axvline(1.0, color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
        ax.text(
            1.0,
            1.005,
            "CEA17",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=theme["text_secondary"],
        )
        # The null is marked on every row, not just the width one, because the
        # point it makes is general: this is what a method that covers by saying
        # nothing scores, and NetCal's new width is 77% of the way there.
        ax.annotate(
            "prior-only null",
            xy=(null_prior["interval_width_90"] / reference["interval_width_90"], -0.46),
            ha="center",
            va="center",
            fontsize=8,
            color=STATUS["warning"],
        )
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels([labels[m] for m in metrics], fontsize=9)
        ax.set_xlim(0, 4.6)
        ax.set_xlabel("value, in units of CEA17's own (1.0 = as good as the arm to beat)")
        ax.set_title("every predictive axis moves the wrong way", fontsize=10, pad=18)
        ax.grid(True, axis="x", alpha=0.3)

        fig.tight_layout()
        caption(
            fig,
            "f71 - 51 worlds, 102 re-scored cells, nothing re-fitted but the NetCal arms. "
            "Adding the drift block moves 90% coverage 0.801 -> 0.909 and 95% 0.831 -> 0.926, "
            "and moves 50% 0.610 -> 0.808: the same number of levels miss the 0.10 bar as "
            "before, in the other direction, at 1.8x the width and 1.45x the CRPS.",
            mode,
        )
        return fig


def overlap_drift_figure(
    points: pd.DataFrame, fits: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f72 -- observer drift measured from pairs, against the value declared for it.

    Left: the variogram, which is the whole argument in one panel.  Noise sets
    the intercept and drift sets the slope, so a flat curve would mean no drift
    however noisy the record is, and nothing about the fitted model enters
    either number.  The three activity controls are drawn together because the
    control is the step that could manufacture a slope, and their agreement is
    the evidence that it did not.  Points past the shaded fitted range are drawn
    rather than cropped: the saturation beyond ~13 years is a finding, not a
    blemish -- a pure random walk's variogram is linear forever.

    Right: the recovered scale against the declared one, on the axis the model
    uses.  The declared value's provenance is a psychometrics simulation on
    essay raters; this is the same quantity measured on the Sun.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
        headline = fits[fits["headline"]].set_index("covariate")
        labels = {
            "none": "no control",
            "network": "network median count",
            "areas": "reference-survey areas",
        }

        ax = axes[0]
        if "fitted_range" in points.columns:
            fitted = points[points["fitted_range"].astype(bool)]
        else:
            fitted = points
        edge = float(fitted["lag"].max()) if len(fitted) else float(points["lag"].max())
        ax.axvspan(0.5, edge + 0.5, color=theme["grid"], alpha=0.45, lw=0, zorder=0)
        for index, (name, label) in enumerate(labels.items()):
            block = points[points["covariate"] == name].sort_values("lag")
            if block.empty:
                continue
            colour = theme["categorical"][index]
            inside = block[block["lag"] <= edge]
            ax.plot(block["lag"], block["variogram"], "o", ms=4.2, color=colour, alpha=0.9)
            ax.plot(inside["lag"], inside["fit"], "-", lw=2.0, color=colour, label=label)
        white = float(headline["expected_white"].iloc[0])
        ax.axhline(white, ls=":", lw=1.3, color=theme["text_secondary"])
        # Bottom right, under the line: the curve rises left to right, so that
        # corner is the one empty region, and the legend moves to the top left
        # to leave it free.
        ax.annotate(
            f"Poisson noise floor {white:.3f}",
            xy=(float(points["lag"].max()), white),
            xytext=(-2, -11),
            textcoords="offset points",
            ha="right",
            fontsize=7.5,
            color=theme["text_secondary"],
        )
        ax.annotate(
            f"fitted to lag {edge:.0f}",
            xy=(edge, ax.get_ylim()[1]),
            xytext=(-4, -11),
            textcoords="offset points",
            ha="right",
            fontsize=7.5,
            color=theme["text_secondary"],
        )
        ax.set_xlabel(r"lag between years  $\tau$")
        ax.set_ylabel(r"$V(\tau)$  of the pair log ratio")
        ax.set_title("noise is the intercept, drift is the slope", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.85)

        ax = axes[1]
        declared = -2.0
        order = [n for n in labels if n in headline.index]
        positions = np.arange(len(order))[::-1]
        for index, name in enumerate(order):
            row = headline.loc[name]
            lo, hi = float(row["sigma_lo"]), float(row["sigma_hi"])
            colour = theme["categorical"][index]
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot(
                    [np.log(lo), np.log(hi)],
                    [positions[index]] * 2,
                    "-",
                    lw=4.0,
                    color=colour,
                    alpha=0.45,
                    solid_capstyle="round",
                )
            ax.plot(row["mu_sigma"], positions[index], "o", ms=9, color=colour, zorder=3)
            ax.annotate(
                f"{row['mu_sigma']:+.2f}",
                xy=(row["mu_sigma"], positions[index]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=colour,
            )
        # The two reference lines are 0.53 apart on this axis and both labels are
        # two lines wide, so they are staggered top and bottom rather than set
        # side by side, where they overprinted each other.
        for value, text, colour, style, anchor, valign in (
            (
                declared,
                r"declared  $\mu_\sigma=-2$" + "\n(Uto 2023, essay raters)",
                STATUS["critical"],
                "--",
                -0.88,
                "bottom",
            ),
            (
                float(np.log(0.08)),
                "benchmark worlds'\nown truth (0.08)",
                theme["text_secondary"],
                ":",
                len(order) - 0.45,
                "top",
            ),
        ):
            ax.axvline(value, ls=style, lw=1.6, color=colour)
            ax.annotate(
                text,
                xy=(value, anchor),
                xytext=(-6, 0),
                textcoords="offset points",
                ha="right",
                va=valign,
                fontsize=7.5,
                color=colour,
            )
        ax.set_yticks(positions)
        ax.set_yticklabels([labels[n] for n in order], fontsize=9)
        ax.set_ylim(-0.95, len(order) - 0.35)
        ax.set_xlim(-3.95, -1.80)
        ax.set_xlabel(r"$\mu_\sigma = \log \sigma$  per $\sqrt{\mathrm{year}}$")
        ax.set_title("measured against declared", fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)

        best = headline.loc[order[-1]]
        factor = float(np.exp(declared - float(best["mu_sigma"])))
        fig.tight_layout()
        caption(
            fig,
            f"f72 - observer drift measured on the real record from {int(best['n_edges']):,} "
            "pairs and no model fit: the variogram's slope gives "
            f"{float(best['sigma_rms']):.4f} per sqrt(year), mu_sigma = "
            f"{float(best['mu_sigma']):+.2f}, agreeing to 0.01 across two independent activity "
            f"controls. The declared -2 is {factor:.1f}x larger than the pairs support.",
            mode,
        )
        return fig


def drift_scale_range_figure(
    arms: pd.DataFrame, repro: pd.DataFrame, measured: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f73 -- the declared scale's effect inside the defensible range, against noise.

    Left: the four arms, with the refit band drawn behind them.  The band is the
    point of the panel.  Each arm was fitted twice with nothing changed but the
    core count, and the larger of the two gaps is as wide as the whole spread
    across arms -- so the curve through the points is not a curve, and the right
    reading of the panel is a ceiling rather than a shape.  The ``mu=-2`` arm is
    the control: its two fits differ by 0.013%, which is why the other three
    arms' movement is read as run-to-run and not as a model difference.

    Right: where the measured scale sits relative to the arms that were fitted.
    Nothing was fitted at the measured value; the panel exists to say so, and to
    show that the defensible range was chosen before the measurement rather than
    around it.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
        table = arms.set_index("arm").sort_values("drift_mu")
        gaps = repro.set_index("arm")["abs_delta_pct"]
        null_arm = "repaired-settled"
        refit = float(gaps.drop(index=null_arm).max())
        spread = float(
            (table["gn_mean"].max() - table["gn_mean"].min()) / table["gn_mean"].min() * 100.0
        )

        ax = axes[0]
        centre = float(table.loc[null_arm, "gn_mean"])
        half = centre * refit / 100.0
        ax.axhspan(
            centre - half,
            centre + half,
            color=theme["categorical"][2],
            alpha=0.16,
            lw=1.2,
            ec=theme["categorical"][2],
            label=f"refit moves one arm up to {refit:.1f}%",
        )
        # Room for the band's own edges: it is as tall as the data, so with the
        # default limits it would sit flush against the frame and read as a
        # background wash rather than as the interval the arms are judged against.
        ax.set_ylim(centre - 1.5 * half, centre + 1.5 * half)
        ax.plot(
            table["drift_mu"],
            table["gn_mean"],
            "o-",
            ms=8,
            lw=2.0,
            color=theme["categorical"][0],
            label=f"fitted arms, spread {spread:.1f}%",
        )
        for _arm, row in table.iterrows():
            ax.annotate(
                f"{float(row['gn_mean']):.2f}",
                xy=(float(row["drift_mu"]), float(row["gn_mean"])),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=theme["text_secondary"],
            )
        ax.set_xlabel(r"declared drift scale  $\mu_\sigma$")
        ax.set_ylabel("mean reference-equivalent group count")
        ax.set_title("inside the defensible range, the spread is a ceiling", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

        ax = axes[1]
        head = measured[measured["headline"]].set_index("covariate")
        mu_hat = float(head.loc["areas", "mu_sigma"])
        for _arm, row in table.iterrows():
            ax.plot([float(row["drift_mu"])] * 2, [0.0, 1.0], "-", lw=2.4, color=theme["grid"])
            ax.plot(float(row["drift_mu"]), 1.0, "o", ms=7, color=theme["categorical"][0])
        ax.axvline(mu_hat, ls="-", lw=2.0, color=theme["categorical"][2])
        ax.axvline(-2.0, ls="--", lw=1.6, color=STATUS["critical"])
        ax.annotate(
            f"measured from pairs\n$\\mu_\\sigma={mu_hat:.2f}$",
            xy=(mu_hat, 0.42),
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            color=theme["categorical"][2],
        )
        ax.annotate(
            "declared $-2$",
            xy=(-2.0, 0.42),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8,
            color=STATUS["critical"],
        )
        ax.annotate(
            "arms fitted",
            xy=(float(table["drift_mu"].max()), 1.0),
            xytext=(9, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8,
            color=theme["text_secondary"],
        )
        ax.set_xlim(-3.75, -1.15)
        ax.set_ylim(-0.1, 1.45)
        ax.set_yticks([])
        ax.set_xlabel(r"$\mu_\sigma$")
        ax.set_title("the measurement lands outside the arms", fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)

        # The caption is a ``supxlabel`` added after the layout pass, so the
        # bottom strip has to be reserved or it lands on the axes' own labels.
        fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
        caption(
            fig,
            f"f73 - the four defensible-range arms span {spread:.2f}% while refitting one arm "
            f"with nothing changed but the core count moves it {refit:.2f}%, and the mu=-2 "
            f"control reproduces to {float(gaps.loc[null_arm]):.3f}%. The spread is therefore an "
            f"upper bound on the declared scale's effect, not a measurement of it. The pairs put "
            f"the scale at {mu_hat:.2f}, below every arm fitted.",
            mode,
        )
        return fig


def drift_cohort_figure(
    synthetic: pd.DataFrame, record: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f74 -- is the measured drift real, or an artifact of edge composition?

    Left is the control and it has to be read first.  A variogram pools over
    edges, and on the real record the pair count falls inside the fitted range,
    so long lags are reached by a different set of edges than short ones.  The
    planted world here has **no drift at all** -- stationary noise whose level
    rises with an edge's lifetime -- and the pooled estimator reads a drift scale
    off it anyway, while both composition-free estimators do not.  Without that
    panel the right-hand one is an agreement between instruments nobody showed
    could disagree.

    Right is the answer.  On the record the three estimators land on top of each
    other, because at the headline cut-off every kept edge already reaches every
    lag and the confound has no room to act.  At the looser cut-off, where it
    does have room, the cohort filter removes edges and the drift reads
    *higher*, not lower -- composition was biasing the measurement down.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
        labels = {"all": "pooled", "fixed": "fixed cohort", "peredge": "per-edge"}
        colours = {name: theme["categorical"][i] for i, name in enumerate(labels)}

        ax = axes[0]
        worlds = ["composition-artifact", "true-drift"]
        width = 0.26
        for index, (cohort, label) in enumerate(labels.items()):
            block = synthetic[synthetic["cohort"] == cohort].set_index("world")
            heights = [float(block.loc[w, "sigma_rms"]) for w in worlds]
            ax.bar(
                np.arange(len(worlds)) + (index - 1) * width,
                heights,
                width=width,
                color=colours[cohort],
                label=label,
            )
        for position, world in enumerate(worlds):
            truth = float(synthetic[synthetic["world"] == world]["true_sigma"].iloc[0])
            ax.hlines(
                truth,
                position - 1.6 * width,
                position + 1.6 * width,
                color=STATUS["critical"],
                ls="--",
                lw=1.8,
                zorder=5,
                label="planted truth" if position == 0 else None,
            )
        ax.set_xticks(np.arange(len(worlds)))
        ax.set_xticklabels(["no drift,\ncomposition confound", "drift,\n$\\sigma$ = 0.05"])
        ax.set_ylabel(r"recovered $\sigma$ per $\sqrt{\mathrm{year}}$")
        ax.set_title("the control: can the test detect a fake?", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, axis="y", alpha=0.3)

        ax = axes[1]
        head = record[record["min_years"] == record["min_years"].max()]
        covariates = ["none", "network", "areas"]
        names = {"none": "no control", "network": "network count", "areas": "survey areas"}
        positions = np.arange(len(covariates))[::-1]
        for index, (cohort, label) in enumerate(labels.items()):
            block = head[head["cohort"] == cohort].set_index("covariate")
            offset = (index - 1) * 0.22
            for row, name in enumerate(covariates):
                if name not in block.index:
                    continue
                mu = float(block.loc[name, "mu_sigma"])
                lo, hi = float(block.loc[name, "mu_lo"]), float(block.loc[name, "mu_hi"])
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot(
                        [lo, hi],
                        [positions[row] + offset] * 2,
                        "-",
                        lw=3.0,
                        color=colours[cohort],
                        alpha=0.5,
                        solid_capstyle="round",
                    )
                ax.plot(
                    mu,
                    positions[row] + offset,
                    "o",
                    ms=7,
                    color=colours[cohort],
                    label=label if row == 0 else None,
                )
        ax.set_yticks(positions)
        ax.set_yticklabels([names[n] for n in covariates], fontsize=9)
        ax.set_ylim(-0.6, len(covariates) - 0.4)
        ax.set_xlabel(r"$\mu_\sigma = \log \sigma$  per $\sqrt{\mathrm{year}}$")
        ax.set_title("the record: all three estimators agree", fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)
        # No legend here on purpose: the colours are the left panel's and a
        # second key would sit on the survey-areas intervals, which are the row
        # the reader is being asked to look at.

        pooled = float(
            synthetic[(synthetic.world == "composition-artifact") & (synthetic.cohort == "all")][
                "sigma_rms"
            ].iloc[0]
        )
        free = float(
            synthetic[(synthetic.world == "composition-artifact") & (synthetic.cohort != "all")][
                "sigma_rms"
            ].max()
        )
        spread = float(head.groupby("covariate")["mu_sigma"].agg(lambda s: s.max() - s.min()).max())
        fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
        caption(
            fig,
            f"f74 - the drift measured in report 15 is not an artifact of which edges reach which "
            f"lag. Left, the control: on a planted world with no drift at all the pooled estimator "
            f"reports sigma = {pooled:.4f} while both composition-free estimators report at most "
            f"{free:.4f}, so the test can detect a fake. Right, the record: the three agree to "
            f"{spread:.3f} in mu_sigma, because at this cut-off every kept edge already reaches "
            f"every lag.",
            mode,
        )
        return fig


def drift_scale_v2_figure(arms: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f75 -- what the declared scale costs the drift block, and what shape costs.

    Left: ``d_eff``, how many of the drift block's parameters the record
    constrains beyond the prior, against the declared scale.  The earlier reading
    of this curve had arms at -3 and -5 and nothing between, and the 3,376 -> 778
    drop across that gap looked like a cliff with the declared -3.4 sitting in
    it.  Filling the gap removes the cliff: the decline is smooth and -3.4 keeps
    a little over half the block.  The G1 bar is drawn because a gate is only
    meaningful if the reader can see how close it came.

    Right: the same declared scale under two drift *shapes*.  The walk gives one
    answer and a per-observer linear trend gives less than half of it -- but the
    two blocks are not the same size (5,439 innovations against ~506 trends), so
    this is a sensitivity to shape *and* flexibility together, not a clean
    shape-only contrast.  It is drawn so that gap is visible rather than quoted.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
        walk = arms[(arms["drift_model"] == "walk") & (arms["fingerprint_weight"] == 1.0)]
        walk = walk.sort_values("drift_mu")
        declared = -3.4

        ax = axes[0]
        ax.plot(
            walk["drift_mu"],
            walk["spectrum_d_eff"],
            "o-",
            lw=2.0,
            ms=7,
            color=theme["categorical"][0],
            label="measured",
        )
        at_three = float(walk[walk["drift_mu"] == -3.0]["spectrum_d_eff"].iloc[0])
        at_declared = float(walk[walk["drift_mu"] == declared]["spectrum_d_eff"].iloc[0])
        ax.axhline(
            0.8 * at_three,
            ls="--",
            lw=1.5,
            color=STATUS["good"] if at_declared >= 0.8 * at_three else STATUS["critical"],
            label=f"G1 bar: 0.8 x d_eff(-3) = {0.8 * at_three:.0f}",
        )
        ax.axvline(declared, ls=":", lw=1.5, color=theme["text_secondary"])
        ax.annotate(
            f"declared $\\mu_\\sigma=-3.4$\n$d_{{\\rm eff}}$ = {at_declared:.0f}",
            xy=(declared, at_declared),
            xytext=(8, -28),
            textcoords="offset points",
            ha="left",
            fontsize=8,
            color=theme["text_secondary"],
        )
        total = int(walk["n_slots"].iloc[0])
        ax.set_xlabel(r"declared drift scale  $\mu_\sigma$")
        ax.set_ylabel(f"$d_{{\\rm eff}}$  of {total:,} drift slots")
        ax.set_title("the cliff was an unmeasured gap", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

        ax = axes[1]
        # ``fingerprint_weight == 1.0`` as well: the three ablation arms also sit
        # at the declared scale under the walk, so selecting on mu alone returns
        # four walk rows and one linear row rather than the pair.
        pair = arms[(arms["drift_mu"] == declared) & (arms["fingerprint_weight"] == 1.0)].set_index(
            "drift_model"
        )
        order = [m for m in ("walk", "linear") if m in pair.index]
        names = {"walk": "random walk\n(symmetric)", "linear": "linear trend\n(directional)"}
        positions = np.arange(len(order))
        mean_axis = ax
        bars = mean_axis.bar(
            positions - 0.2,
            [float(pair.loc[m, "gn_mean"]) for m in order],
            width=0.38,
            color=theme["categorical"][0],
            label="mean GN",
        )
        mean_axis.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        mean_axis.set_ylabel("mean reference-equivalent group count")
        mean_axis.set_ylim(0, max(float(pair.loc[m, "gn_mean"]) for m in order) * 1.35)

        twin = mean_axis.twinx()
        other = twin.bar(
            positions + 0.2,
            [float(pair.loc[m, "spectrum_d_eff"]) for m in order],
            width=0.38,
            color=theme["categorical"][2],
            label="$d_{\\rm eff}$",
        )
        twin.bar_label(other, fmt="%.0f", fontsize=8, padding=2)
        twin.set_ylabel(r"$d_{\rm eff}$ of the drift block")
        twin.set_ylim(0, max(float(pair.loc[m, "spectrum_d_eff"]) for m in order) * 1.35)
        twin.grid(False)

        mean_axis.set_xticks(positions)
        mean_axis.set_xticklabels([names[m] for m in order], fontsize=9)
        mean_axis.set_title(r"drift shape, at the same declared $\mu_\sigma$", fontsize=10)
        handles = [bars, other]
        mean_axis.legend(handles, [h.get_label() for h in handles], fontsize=8, loc="upper center")
        mean_axis.grid(True, axis="y", alpha=0.3)

        shape_gap = (
            abs(float(pair.loc["walk", "gn_mean"]) - float(pair.loc["linear", "gn_mean"]))
            / min(float(pair.loc[m, "gn_mean"]) for m in order)
            * 100.0
            if len(order) == 2
            else float("nan")
        )
        fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
        caption(
            fig,
            f"f75 - left, filling the -3 to -5 gap removes the cliff: d_eff declines smoothly and "
            f"-3.4 keeps {at_declared:.0f} of {total:,} slots, clearing the "
            f"pre-committed G1 bar of {0.8 * at_three:.0f} by "
            f"{100 * (at_declared / (0.8 * at_three) - 1):.0f}%. Right, the drift *shape* moves "
            f"the series mean {shape_gap:.0f}% at that one scale - more than the scale does - "
            f"but the two blocks differ in size as well as shape, so this bounds the question "
            f"rather than settling it.",
            mode,
        )
        return fig


def netcalh_coverage_figure(
    coverage: pd.DataFrame, cost: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f76 -- the Godambe sandwich against the plain inverse Hessian, co-fitted.

    **One line of code separates the two arms.** Both covariances are computed on
    every fit; ``NetCal`` expands from the sandwich and ``NetCal-H`` from
    ``pinv(curvature)``.  So the left panel is not a comparison of two methods,
    it is a comparison of two ways of reading one fit, and the gap between the
    curves is the whole value of the correction.

    The right panel is there to stop the obvious misreading.  The naive arm is
    **better** on CRPS, because CRPS rewards sharpness and a 38x narrower
    interval is very sharp.  A reader who stops at the left panel learns that
    H^-1 under-covers; a reader who stops at the right one could conclude it
    wins.  Both are the same 102 cells, so neither can be quoted alone.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        pooled = coverage[coverage["scenario"] == "pooled"].sort_values("nominal")

        # --- left: the calibration curve, both covariances ---
        ax = axes[0]
        ax.fill_between(
            [0.45, 1.0],
            [0.35, 0.9],
            [0.55, 1.0],
            color=STATUS["good"],
            alpha=0.10,
            lw=0,
            label="within 0.10 of nominal",
        )
        ax.plot([0.45, 1.0], [0.45, 1.0], color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
        ax.plot(
            pooled["nominal"],
            pooled["empirical_sandwich"],
            "o-",
            ms=6,
            lw=1.8,
            color=theme["categorical"][0],
            label="NetCal, Godambe sandwich $V$",
        )
        ax.plot(
            pooled["nominal"],
            pooled["empirical_naive"],
            "o:",
            ms=6,
            lw=1.8,
            color=STATUS["critical"],
            label=r"NetCal-H, naive $H^{-1}$",
        )
        for row in pooled.itertuples():
            ax.annotate(
                "",
                xy=(row.nominal, row.empirical_naive),
                xytext=(row.nominal, row.empirical_sandwich),
                arrowprops={
                    "arrowstyle": "-",
                    "color": theme["text_secondary"],
                    "lw": 0.8,
                    "alpha": 0.6,
                },
            )
        worst = pooled.loc[pooled["nominal"].idxmax()]
        ax.annotate(
            f"{worst.deficit:.2f} of coverage,\nthe whole correction",
            xy=(worst.nominal, 0.5 * (worst.empirical_sandwich + worst.empirical_naive)),
            xytext=(-10, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            color=theme["text_secondary"],
        )
        ax.set_xlabel("nominal coverage")
        ax.set_ylabel("empirical coverage, pooled over S2-S4")
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=7.6, frameon=False, loc="upper left")
        ax.set_title("the naive covariance covers almost nothing", fontsize=10)
        ax.grid(True, alpha=0.3)

        # --- right: the price, as a ratio, on a log axis ---
        #
        # A log axis because the width ratio is 38x and the CRPS ratio is 1.4x;
        # on a linear axis the second is invisible, and it is the one that makes
        # the figure honest.
        ax = axes[1]
        labels = {
            "interval_width_90": "90% interval width",
            "crps_yearly": "CRPS, yearly",
            "pit_ks": "PIT KS distance",
        }
        metrics = list(labels)
        indexed = cost.set_index("metric")
        for row, metric in enumerate(metrics):
            ratio = indexed.loc[metric, "ratio_sandwich_over_naive"]
            # Colour follows each metric's own direction, not the ratio's.  Width
            # is neither good nor bad -- it is the price -- so it is drawn
            # neutral; for CRPS and PIT KS lower is better, so a ratio above one
            # means the sandwich is the worse of the two.
            if metric == "interval_width_90":
                colour = theme["text_secondary"]
            else:
                colour = STATUS["critical"] if ratio > 1.0 else STATUS["good"]
            ax.barh(row, ratio, height=0.5, color=colour, alpha=0.75)
            ax.annotate(
                f"{indexed.loc[metric, 'sandwich']:.3f} vs {indexed.loc[metric, 'naive']:.3f}"
                f"  ({ratio:.2f}x)",
                xy=(ratio, row),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.8,
                color=theme["text_primary"],
            )
        ax.axvline(1.0, color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
        ax.text(
            1.0,
            1.005,
            "the two agree",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=theme["text_secondary"],
        )
        ax.set_xscale("log")
        ax.set_xlim(0.3, 160.0)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels([labels[m] for m in metrics], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("sandwich value / naive value (log scale)")
        ax.set_title("sharper, and worse calibrated, in the same numbers", fontsize=10, pad=18)
        ax.grid(True, axis="x", alpha=0.3)

        fig.tight_layout()
        caption(
            fig,
            "f76 - 51 worlds, 102 cells, both arms fitted together at one code state, one "
            "device and one core count. The naive inverse Hessian covers 0.098 at the 90% "
            "level against the sandwich's 0.761, on an interval 38x narrower - and scores "
            "better on CRPS while doing it, because CRPS rewards sharpness.",
            mode,
        )
        return fig


def drift_elasticity_figure(
    field: pd.DataFrame, observers: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f77 -- the factor between a count measurement and a threshold parameter.

    **The left panel is why a scalar conversion is not a conversion.**  If
    ``|d log k / d log T|`` were flat, one number would do and report 15's
    arithmetic would have been a rescaling.  It is not flat: it rises by a
    factor of forty across the thresholds the record's own observers occupy, so
    a coarse observer's count moves several times as much per unit of drift as a
    keen one's.

    The right panel is the consequence.  Each observer's count-space drift is
    divided by *its own* slope, and the ordering of the two columns is not even
    preserved -- which is the thing a pooled division silently asserts.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

        # --- left: the elasticity against threshold, at three activity levels ---
        ax = axes[0]
        nodes = np.sort(field["activity"].unique())
        levels = np.quantile(nodes, [0.1, 0.5, 0.9])
        for colour, level in zip(theme["categorical"][:3], levels, strict=True):
            nearest = float(nodes[int(np.argmin(np.abs(nodes - level)))])
            block = field[field["activity"] == nearest].sort_values("threshold_msh")
            ax.plot(
                block["threshold_msh"],
                np.abs(block["elasticity"]),
                lw=1.8,
                color=colour,
                label=f"activity {nearest:.2f} mHem",
            )
        ax.set_xscale("log")
        ax.set_xlim(3.0, 400.0)
        ax.set_ylim(0.0, 1.5)
        ax.set_xlabel("observer acuity threshold $T$ (MSH)")
        ax.set_ylabel(r"$|\,\partial \log k / \partial \log T\,|$")

        # The record's own observers, as a rug, so the reader sees which part of
        # the curve is actually used and which is scenery.
        thresholds = observers["recovered_threshold_msh"].to_numpy(dtype=float)
        ax.plot(
            thresholds,
            np.full(len(thresholds), 0.03),
            "|",
            ms=9,
            color=theme["text_secondary"],
            alpha=0.6,
        )
        quartiles = np.quantile(thresholds, [0.25, 0.5, 0.75])
        ax.axvspan(quartiles[0], quartiles[2], color=STATUS["good"], alpha=0.10, lw=0)
        ax.annotate(
            "the record's own observers\n(bars below; shaded IQR)",
            xy=(quartiles[1], 1.02),
            xycoords=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=theme["text_secondary"],
        )
        ax.axhline(0.22, color=STATUS["warning"], ls=(0, (3, 3)), lw=1.2)
        ax.annotate(
            "0.22, the value the code commented\nand nothing computed",
            xy=(3.6, 0.245),
            ha="left",
            va="bottom",
            fontsize=8,
            color=STATUS["warning"],
        )
        ax.legend(fontsize=7.6, frameon=False, loc="upper left")
        ax.set_title("the factor is not one number", fontsize=10, pad=18)
        ax.grid(True, alpha=0.3)

        # --- right: each observer's two drifts ---
        ax = axes[1]
        scatter = ax.scatter(
            observers["sigma_count"],
            observers["sigma_threshold"],
            c=observers["s_abs"],
            s=18 + 2.2 * observers["n_edges"],
            cmap="viridis",
            edgecolor=theme["text_secondary"],
            linewidth=0.3,
            zorder=3,
        )
        # Colour mapped by hand rather than through ``fig.colorbar``: a colorbar
        # installs its own layout engine and ``tight_layout`` then refuses to
        # run, which every other figure in this module relies on.
        low, high = float(observers["s_abs"].min()), float(observers["s_abs"].max())
        ax.annotate(
            f"colour: $|s_o|$ from {low:.2f} to {high:.2f}",
            xy=(0.97, 0.05),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=8,
            color=theme["text_secondary"],
        )
        del scatter
        median_s = float(observers["s_abs"].median())
        span = np.linspace(0.0, observers["sigma_count"].max() * 1.05, 20)
        ax.plot(
            span,
            span / median_s,
            color=STATUS["warning"],
            ls=(0, (4, 3)),
            lw=1.4,
            zorder=2,
            label=f"one pooled divide, $|s|$ = {median_s:.3f}",
        )
        ax.set_xlabel(r"drift measured, in log count ($\sigma_{\rm count}$)")
        ax.set_ylabel(r"drift converted, in log threshold ($\sigma_T$)")
        ax.legend(fontsize=7.6, frameon=False, loc="upper left")
        ax.set_title("and the points do not sit on one line", fontsize=10)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        caption(
            fig,
            "f77 - the detection table's own slope, differentiated from the interpolant the "
            "likelihood calls. Left: it runs 0.03 at 5 MSH to 1.2 at 350, across a population "
            "whose interquartile range is 38-74 MSH. Right: 90 observers, each divided by its "
            "own slope; the dashed line is what a single pooled division would have given.",
            mode,
        )
        return fig


def drift_forward_match_figure(
    curves: pd.DataFrame, scan: pd.DataFrame, summary: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """f78 -- the forward route, and the shape it cannot match.

    **Two things at once, and the second is the more interesting.**  The scan on
    the right locates the declared scale without inverting anything: plant a
    walk, push it through the detection table at the record's own thresholds,
    add the record's own counting noise, and see which scale reproduces the
    observed variogram.  It lands near -2.5, nowhere near the -3.4 on the books.

    The left panel is why that number is a range and not a point.  The best-fit
    simulated walk **curves the wrong way**: its variogram is super-linear
    (curvature share +0.11) while the record's is sub-linear (-0.23).  A model
    that cannot reproduce the shape of the curve it is matched to has not
    earned a two-digit answer, and saying so is the point of drawing both.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        best = float(summary.loc[summary["route"] == "forward", "mu"].iloc[0])
        available = np.sort(curves["mu"].unique())
        nearest = float(available[np.argmin(np.abs(available - best))])

        # --- left: the observed curve and three simulated ones ---
        ax = axes[0]
        observed = curves[curves["mu"] == nearest].sort_values("lag")
        ax.plot(
            observed["lag"],
            observed["observed"],
            "o-",
            ms=5,
            lw=2.0,
            color=theme["categorical"][0],
            label="the record",
            zorder=4,
        )
        neighbours = [nearest - 0.5, nearest, nearest + 0.5]
        styles = [(0, (1, 2)), "-", (0, (4, 3))]
        for mu, style in zip(neighbours, styles, strict=True):
            index = int(np.argmin(np.abs(available - mu)))
            block = curves[curves["mu"] == available[index]].sort_values("lag")
            ax.plot(
                block["lag"],
                block["simulated"],
                ls=style,
                lw=1.5,
                color=STATUS["critical"] if abs(mu - nearest) < 1e-9 else theme["text_secondary"],
                alpha=1.0 if abs(mu - nearest) < 1e-9 else 0.75,
                label=rf"simulated walk, $\mu$ = {available[index]:.1f}",
            )
        ax.set_xlabel("year lag")
        ax.set_ylabel(r"$V(\tau)$, pair log-ratio")
        ax.legend(fontsize=7.4, frameon=False, loc="upper left")
        ax.set_title("matched on level, wrong on shape", fontsize=10)
        ax.grid(True, alpha=0.3)
        forward_row = summary[summary["route"] == "forward"]
        simulated_curvature = float(forward_row["curvature_simulated"].iloc[0])
        observed_curvature = float(forward_row["curvature_observed"].iloc[0])
        ax.annotate(
            f"curvature share:\nrecord {observed_curvature:+.2f}, walk {simulated_curvature:+.2f}",
            xy=(0.97, 0.05),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=8,
            color=theme["text_secondary"],
        )

        # --- right: the scan, with every value anyone has declared ---
        ax = axes[1]
        ax.plot(scan["mu"], scan["sse"], "o-", ms=4, lw=1.6, color=theme["categorical"][0])
        ax.set_yscale("log")
        ax.set_xlabel(r"declared $\mu_\sigma$, in log threshold")
        ax.set_ylabel("weighted SSE against the observed variogram")
        inverse = float(summary.loc[summary["summary"] == "rms", "mu"].iloc[0])
        # -2.0 and the inverse route's answer are the same number to two
        # decimals, so they are drawn as one mark: splitting them would suggest
        # two findings where there is one.
        marks = [
            (-3.4, "briefly declared,\nwithdrawn", STATUS["critical"], 0.97, "right"),
            (best, "forward match,\nand now declared", STATUS["good"], 0.97, "left"),
            (
                inverse,
                f"inverse route ({inverse:.2f})\nand the old declared $-2.0$",
                theme["categorical"][2],
                0.80,
                "left",
            ),
        ]
        for mu, label, colour, height, side in marks:
            ax.axvline(mu, color=colour, ls=(0, (3, 3)), lw=1.4)
            ax.annotate(
                label,
                xy=(mu, height),
                xycoords=ax.get_xaxis_transform(),
                ha=side,
                va="top",
                fontsize=7.6,
                color=colour,
                xytext=(-4 if side == "right" else 4, 0),
                textcoords="offset points",
            )
        # The plateau is the finding: left of about -3.3 every scale produces the
        # same curve, because none of them produces any drift.
        plateau = scan[scan["mu"] <= -3.4]
        ax.annotate(
            "",
            xy=(float(plateau["mu"].min()), float(plateau["sse"].median())),
            xytext=(-3.3, float(plateau["sse"].median())),
            arrowprops={"arrowstyle": "<->", "color": theme["text_secondary"], "lw": 1.0},
        )
        ax.annotate(
            "a plateau: every scale here\nproduces no drift at all",
            xy=(-3.9, float(plateau["sse"].median())),
            xytext=(0, -8),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.6,
            color=theme["text_secondary"],
        )
        ax.set_title("at $-3.4$ the model barely drifts", fontsize=10)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        caption(
            fig,
            "f78 - a walk planted in log threshold, pushed through the detection table at the "
            "record's own thresholds, with counting noise at the record's own year totals. The "
            "record's variogram rises 2.82x over 13 years; at -3.4 the model rises "
            "1.22x, against 1.07x for no drift at all. The scan floors at -2.5, now the "
            "declared value, at 45x lower SSE. The matched walk curves the wrong way, which is "
            "why the shape question stays open.",
            mode,
        )
        return fig


def drift_ladder_figure(rungs: pd.DataFrame, calibration: pd.DataFrame, mode: str = "light"):
    """f79 -- the drift ladder, and the gate it fails.

    Left: the conversion factor each rung implies on its own, after the arm's
    own floor is removed.  One scalar conversion would be one flat line; the
    rungs disagree by about a factor of two within a single arm.

    Right: G-C1 itself.  Each rung's recovered scale minus its planted scale,
    in ``mu``, against the +/-0.20 bar committed before any rung was read.  One
    of eight arms stays inside it.
    """
    # ``all`` is excluded here exactly as it is in the ladder table: that cohort
    # mixes composition changes into the slope and is reported nowhere else.
    free = calibration[calibration["cohort"] != "all"]
    rungs = rungs[rungs["cohort"] != "all"]
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        # S7 is absent from the right panel by construction: its planted scale
        # is zero, so there is no ``mu_true`` to miss.  G-C2 is the gate on it.
        order = ["S11", "S12", "S13", "S9"]

        # --- left: the conversion factor each rung implies, on its own ---
        #
        # Plotting raw ``sigma_c`` against planted ``sigma_T`` would invite a
        # straight line through the origin, and the fit has a floor, so that
        # line is the wrong reference.  The factor itself is the honest
        # quantity: ``sqrt(sigma_c^2 - floor^2) / sigma_T`` is a constant if
        # and only if one scalar conversion exists, which is ADR-014 rule 3.
        ax = axes[0]
        arms = sorted(rungs.groupby(["seed", "covariate", "cohort"]).groups)
        implied = (
            np.sqrt(np.clip(rungs["sigma_count"] ** 2 - rungs["floor"] ** 2, 0.0, None))
            / rungs["true_sigma_rms"]
        )
        rungs = rungs.assign(implied=implied)
        for index, key in enumerate(arms):
            seed, covariate, cohort = key
            block = rungs[
                (rungs["seed"] == seed)
                & (rungs["covariate"] == covariate)
                & (rungs["cohort"] == cohort)
            ].sort_values("true_sigma_rms")
            ax.plot(
                block["true_sigma_rms"],
                block["implied"],
                "o-",
                ms=4,
                lw=1.2,
                alpha=0.8,
                color=theme["categorical"][index % len(theme["categorical"])],
                label=f"seed ...{seed % 100}, {covariate}/{cohort}",
            )
        analytic = float(calibration["s_analytic"].median())
        ax.axhline(
            analytic,
            ls=(0, (4, 3)),
            lw=1.8,
            color=STATUS["good"],
            zorder=1,
            label=rf"generator's own $|s|$ = {analytic:.3f}",
        )
        ax.set_xlabel(r"planted $\sigma_T$, log threshold (rms over observers)")
        ax.set_ylabel(r"implied $|s| = \sqrt{\sigma_c^2 - \mathrm{floor}^2}\,/\,\sigma_T$")
        ax.set_title("one factor would be one flat line", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(top=float(rungs["implied"].max()) * 1.55)
        ax.legend(fontsize=6.8, frameon=False, loc="upper left", ncol=2)

        # --- right: G-C1, the error per rung against the committed bar ---
        ax = axes[1]
        ax.axhspan(-0.20, 0.20, color=STATUS["good"], alpha=0.14, zorder=0)
        ax.axhline(0.0, color=theme["text_secondary"], lw=1.0, zorder=1)
        positions = {name: index for index, name in enumerate(order)}
        for index, key in enumerate(arms):
            seed, covariate, cohort = key
            block = rungs[
                (rungs["seed"] == seed)
                & (rungs["covariate"] == covariate)
                & (rungs["cohort"] == cohort)
            ]
            jitter = (index - len(arms) / 2) * 0.055
            ax.plot(
                [positions[name] + jitter for name in block["scenario"]],
                block["error"],
                "o",
                ms=5,
                alpha=0.85,
                color=theme["categorical"][index % len(theme["categorical"])],
            )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(
            [
                f"{name}\n{value}"
                for name, value in zip(order, ["0.25x", "0.5x", "1x", "1.75x"], strict=True)
            ]
        )
        ax.set_ylabel(r"recovered $-$ planted, in $\mu$")
        ax.set_title("G-C1: 1 of 8 arms inside the bar", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        passing = int(free["passes"].sum())
        ax.annotate(
            f"committed bar $\\pm${0.20:.2f}\n{passing} of {len(free)} arms pass",
            xy=(0.03, 0.05),
            xycoords="axes fraction",
            ha="left",
            va="bottom",
            fontsize=8,
            color=theme["text_secondary"],
        )

        fig.tight_layout()
        caption(
            fig,
            "The ladder plants four non-zero drift scales on one world. Each rung implies a "
            "different conversion factor, and the estimator recovers the top rung to within 0.04 "
            "in mu while missing the middle ones by 0.1-0.5. G-C1 fails.",
            mode,
        )
        return fig


def forward_ladder_figure(
    rungs: pd.DataFrame,
    curves: pd.DataFrame,
    noise_floor: pd.DataFrame,
    record: pd.DataFrame,
    mode: str = "light",
):
    """f81 -- the forward matcher's noise model, and what repairing it bought.

    Left: the model itself, on the planted null S7, where the observed curve is
    all floor and no drift.  Independent Poisson sits at about two and a half
    times it; the counting floor measured on the days sits below it; the two
    together, counting plus the white year-level term, land on it.

    Middle: G-F1 under each of the three, recovered against planted.  Poisson
    reads nothing anywhere.  The repair moves eight rungs off the grid's edge
    and three of them inside the bar.

    Right: why the other five are still out, and it is not the noise.  The
    observed variogram's own slope against the planted scale: one realization
    rises with it as it must, and the other barely moves -- a composition
    artifact in the pooled curve, which is the cohort problem the inverse route
    already controls for and this route does not.
    """
    readings = ["poisson", "measured", "measured+white"]
    labels = {
        "poisson": "independent Poisson",
        "measured": "measured on the days",
        "measured+white": "measured + year-level",
    }
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.8))
        colour = {
            "poisson": STATUS["critical"],
            "measured": theme["categorical"][0],
            "measured+white": STATUS["good"],
        }

        # --- left: the noise model on the null ---
        ax = axes[0]
        null = curves[curves["scenario"] == "S7"]
        observed = null.groupby("lag")["observed"].mean()
        ax.plot(
            observed.index,
            observed.to_numpy(),
            "o-",
            ms=4,
            lw=2.0,
            color=theme["text_primary"],
            label="S7 observed (no drift planted)",
            zorder=5,
        )
        for name in readings:
            own = null[null["reading"] == name].groupby("lag")["simulated_zero"].mean()
            if own.empty:
                continue
            ax.plot(
                own.index,
                own.to_numpy(),
                "s--",
                ms=3,
                lw=1.5,
                color=colour[name],
                label=f"simulated at $\\sigma=0$, {labels[name]}",
            )
        ax.set_xlabel(r"lag $\tau$, years")
        ax.set_ylabel(r"$V(\tau)$, count space")
        ax.set_title("the floor, on a world that is all floor", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, frameon=False, loc="center left")

        # --- middle: G-F1 under each model ---
        ax = axes[1]
        span = [-4.65, -1.4]
        ax.plot(span, span, ls=(0, (4, 3)), lw=1.4, color=theme["text_secondary"], zorder=1)
        ax.fill_between(
            span,
            [v - 0.20 for v in span],
            [v + 0.20 for v in span],
            color=STATUS["good"],
            alpha=0.13,
            zorder=0,
            label="G-F1's committed bar, $\\pm$0.20",
        )
        for name in readings:
            own = rungs[(rungs["reading"] == name) & rungs["above_floor"]]
            if own.empty:
                continue
            inside = int(own["passes_gf1"].sum())
            ax.plot(
                own["mu_true"],
                own["mu_hat"],
                "o",
                ms=6,
                alpha=0.85,
                color=colour[name],
                label=f"{labels[name]} -- {inside} of {len(own)}",
            )
        ax.set_xlabel(r"planted $\mu_{\mathrm{true}}$")
        ax.set_ylabel(r"recovered $\hat{\mu}$")
        ax.set_xlim(*span)
        ax.set_ylim(*span)
        ax.set_title("G-F1, under each noise model", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, frameon=False, loc="upper left")

        # --- right: the residual is in the observed curve, not the simulator ---
        ax = axes[2]
        # Derived from the committed curves rather than carried as a column, so
        # the panel and the table it sits beside cannot disagree.
        final = curves[curves["reading"] == "measured+white"]
        slopes = []
        for (scenario, seed), block in final.groupby(["scenario", "seed"], sort=False):
            block = block.sort_values("lag")
            slopes.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "slope": float(
                        np.polyfit(block["lag"], block["observed"], 1, w=np.sqrt(block["n_pairs"]))[
                            0
                        ]
                    ),
                }
            )
        planted = rungs[rungs["reading"] == "measured+white"][
            ["scenario", "seed", "true_sigma_rms"]
        ]
        slope_table = pd.DataFrame(slopes).merge(planted, on=["scenario", "seed"])
        for index, (seed, block) in enumerate(slope_table.groupby("seed", sort=True)):
            block = block.sort_values("true_sigma_rms")
            ax.plot(
                block["true_sigma_rms"],
                block["slope"],
                "o-",
                ms=5,
                lw=1.5,
                color=theme["categorical"][index % len(theme["categorical"])],
                label=f"seed ...{int(seed) % 100}",
            )
        ax.axhline(0.0, color=theme["text_secondary"], lw=1.0, zorder=1)
        ax.set_xlabel(r"planted $\sigma_T$ (rms over observers)")
        ax.set_ylabel(r"slope of the observed $V(\tau)$")
        ax.set_title("one realization carries the signal; one does not", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=False, loc="upper left")

        fig.tight_layout()
        best = record.set_index("reading")["mu"]
        caption(
            fig,
            f"Repairing the noise model moves G-F1 from 0 of 8 to 3 of 8 and restores the null. "
            f"On the real record it leaves the declared value where it was: "
            f"{best['poisson']:+.1f} under Poisson, {best['measured+white']:+.1f} repaired.",
            mode,
        )
        return fig


def covpair_figure(
    coverage: pd.DataFrame,
    cost: pd.DataFrame,
    paired: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    """f89 -- the covariance contrast with both arms fitted in one job.

    **The third panel is the one to read first.**  It puts every contrast on the
    scale of its own standard error across the 30 paired worlds, and it carries two
    series: this job's clean contrast and the cross-job before/after that 01 S4
    published.  Two things show at once -- the point-error rows sit inside the
    resolving band for both, because no covariance block can move a point estimate
    and the fit's own run-to-run spread is all that is there; and the interval rows
    sit far outside it for both, agreeing on the size of the change.  The repair
    confirms the published reading rather than overturning it.

    Neither arm reaches a mode, so the left panel is a *change*, never a level.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.9))
        pooled = coverage[coverage["scenario"] == "pooled"].sort_values("nominal")
        levels_color, drift_color = theme["categorical"][0], theme["categorical"][2]

        # --- left: empirical against nominal, one job, two covariances ---
        ax = axes[0]
        ax.fill_between(
            [0.4, 1.0],
            [0.3, 0.9],
            [0.5, 1.0],
            color=STATUS["good"],
            alpha=0.10,
            lw=0,
            label="within 0.10 of nominal",
        )
        ax.plot([0.4, 1.0], [0.4, 1.0], color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
        ax.plot(
            pooled["nominal"],
            pooled["empirical_levels"],
            "o--",
            ms=5,
            lw=1.3,
            mfc="none",
            color=levels_color,
            label="level block only",
        )
        ax.plot(
            pooled["nominal"],
            pooled["empirical_drift"],
            "o-",
            ms=6,
            lw=1.8,
            color=drift_color,
            label="drift block in",
        )
        ax.set_xlabel("nominal coverage")
        ax.set_ylabel("empirical coverage, pooled over S2-S4")
        ax.set_xlim(0.44, 1.0)
        ax.set_ylim(0.44, 1.0)
        ax.legend(fontsize=7.4, frameon=False, loc="lower right")
        ax.set_title("the contrast, one job", fontsize=10)
        ax.grid(True, alpha=0.3)

        # --- middle: the price, in the units of the arm NetCal competes with ---
        ax = axes[1]
        labels = {
            "interval_width_90": "90% interval width",
            "crps_yearly": "CRPS, yearly",
            "pit_ks": "PIT KS distance",
        }
        reference = cost[cost["method"] == "CEA17"].set_index("metric")["levels"]
        null_prior = cost[cost["method"] == "null-prior"].set_index("metric")["levels"]
        block = cost[cost["method"] == "NetCal (one job)"].set_index("metric")
        for row, metric in enumerate(labels):
            x0 = block.loc[metric, "levels"] / reference[metric]
            x1 = block.loc[metric, "drift"] / reference[metric]
            ax.annotate(
                "",
                xy=(x1, row),
                xytext=(x0, row),
                arrowprops={
                    "arrowstyle": "-|>,head_width=0.22,head_length=0.45",
                    "color": STATUS["critical"] if x1 > x0 else STATUS["good"],
                    "lw": 1.8,
                },
            )
            ax.plot([x0], [row], "o", ms=5, mfc="none", color=levels_color)
            ax.annotate(
                f"{block.loc[metric, 'levels']:.2f} -> {block.loc[metric, 'drift']:.2f}",
                xy=(max(x0, x1), row),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.6,
                color=drift_color,
            )
            ax.plot(
                [null_prior[metric] / reference[metric]] * 2,
                [row - 0.3, row + 0.3],
                color=STATUS["warning"],
                lw=2.0,
            )
        ax.axvline(1.0, color=theme["text_secondary"], ls=(0, (4, 3)), lw=1.0)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(list(labels.values()), fontsize=8.4)
        ax.set_xlabel("in units of CEA17's own value (amber: the prior-only null)")
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.invert_yaxis()
        ax.set_title("what the block costs", fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)

        # --- right: what the 30 worlds resolve, and what they do not ---
        #
        # A pooled gap means nothing without its spread.  t = mean / s.e. over the
        # paired worlds puts the control rows and the measured rows on one axis, so
        # "this did not move" and "this moved by 3.3 groups" are read the same way.
        ax = axes[2]
        pretty = {
            "crmse_yearly": "point error (control)",
            "bias_yearly": "bias (control)",
            "coverage_50": "coverage 50%",
            "coverage_68": "coverage 68%",
            "coverage_90": "coverage 90%",
            "coverage_95": "coverage 95%",
            "interval_width_90": "90% width",
            "crps_yearly": "CRPS",
        }
        contrasts = list(dict.fromkeys(paired["contrast"]))
        styles = {
            contrasts[0]: {"color": drift_color, "marker": "o", "ms": 7, "fill": True},
            contrasts[-1]: {
                "color": theme["text_secondary"],
                "marker": "D",
                "ms": 5,
                "fill": False,
            },
        }
        ax.axvspan(
            -2.0, 2.0, color=STATUS["warning"], alpha=0.13, lw=0, label="not resolved, |t| < 2"
        )
        ax.axvline(0.0, color=theme["text_secondary"], lw=1.0)
        order = list(pretty)
        for label in contrasts:
            block = paired[paired["contrast"] == label].set_index("metric")
            style = styles[label]
            rows = [row for row, metric in enumerate(order) if metric in block.index]
            ax.plot(
                [float(block.loc[order[row], "t"]) for row in rows],
                rows,
                linestyle="none",
                mfc=style["color"] if style["fill"] else "none",
                mec=style["color"],
                color=style["color"],
                marker=style["marker"],
                ms=style["ms"],
                label=label,
            )
        ax.set_yticks(range(len(pretty)))
        ax.set_yticklabels(list(pretty.values()), fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlabel("paired difference / its standard error, 30 worlds")
        ax.legend(fontsize=7.0, frameon=False, loc="upper right")
        ax.set_title("what 30 worlds resolve", fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)

        fig.tight_layout()
        caption(
            fig,
            "Both arms fitted in one job, one code state, one card and core count per shard. "
            "Neither reaches a mode, so the left panel is a change and not a level.",
            mode,
        )
        return fig


def drift_correlation_length_figure(
    profile: pd.DataFrame,
    fits: pd.DataFrame,
    points: pd.DataFrame,
    mode: str = "light",
) -> plt.Figure:
    """f99 -- the record's own reading of the drift correlation length (G-OU-4).

    Left: the overlap variogram with the saturating fit drawn over it.  A walk's
    variogram is a straight line forever, so the question the panel answers is
    whether the curve bends -- and under both activity controls it does.

    Right: the weighted-RSS profile over ``ell``, normalised so its minimum is
    one, with the pre-committed floor at 10 years marked.  **Read the shape, not
    the minimum.** The profile climbs steeply to the left of 20 years and is
    nearly flat to the right of it, which is the whole content of the gate: the
    record bounds ``ell`` from below and not from above.  Anything downstream
    that treats ``ell_hat`` as a measured value is reading this panel wrong.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
        labels = {
            "none": "no control",
            "network": "network median count",
            "areas": "reference-survey areas",
        }
        table = fits.set_index("covariate")

        ax = axes[0]
        edge = float(table["max_lag"].iloc[0])
        ax.axvspan(0.5, edge + 0.5, color=theme["grid"], alpha=0.45, lw=0, zorder=0)
        lag = np.linspace(0.5, edge, 200)
        for index, (name, label) in enumerate(labels.items()):
            block = points[points["covariate"] == name].sort_values("lag")
            if block.empty or name not in table.index:
                continue
            colour = theme["categorical"][index]
            row = table.loc[name]
            ax.plot(block["lag"], block["variogram"], "o", ms=4.2, color=colour, alpha=0.9)
            curve = row["intercept"] + row["sill"] * -np.expm1(-lag / row["ell_hat"])
            ax.plot(
                lag, curve, "-", lw=2.0, color=colour, label=f"{label} (ell {row['ell_hat']:.0f})"
            )
        ax.set_xlabel("lag between the two years compared (yr)")
        ax.set_ylabel("variogram of the log count ratio")
        ax.set_title("the pair curve saturates", loc="left")
        ax.legend(loc="upper left", frameon=False, fontsize=8)

        ax = axes[1]
        for index, (name, label) in enumerate(labels.items()):
            block = profile[profile["covariate"] == name].sort_values("ell")
            if block.empty:
                continue
            colour = theme["categorical"][index]
            ax.plot(block["ell"], block["rss"], "-o", ms=3.4, lw=1.8, color=colour, label=label)
            if name in table.index:
                row = table.loc[name]
                if np.isfinite(row.get("ell_lo", np.nan)):
                    ax.axvspan(
                        row["ell_lo"], row["ell_hi"], color=colour, alpha=0.10, lw=0, zorder=0
                    )
        ax.axvline(10.0, ls="--", lw=1.4, color=STATUS["critical"])
        ax.text(
            10.4,
            ax.get_ylim()[1] * 0.92,
            "G-OU-4 floor\n(95% CI must exclude)",
            fontsize=7.5,
            color=STATUS["critical"],
            va="top",
        )
        ax.set_xscale("log")
        ax.set_xlabel("correlation length ell (yr)")
        ax.set_ylabel("weighted RSS / its minimum")
        ax.set_title("bounded below, not above", loc="left")
        ax.legend(loc="upper right", frameon=False, fontsize=8)

        caption(
            fig,
            "No fit, no model and no mode enters either panel -- both are read off the "
            "observer-pair curve alone. The profile's flat right-hand side is why ell is a "
            "declared constant with a measured floor, never a measured value.",
            mode,
        )
        return fig


def ou_conditioning_figure(arms: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """f100 -- did the OU prior buy any conditioning? (G-OU-1, and what it cost.)

    Left: ``mode_grad_max`` against ``spectrum_d_eff`` for every co-fitted arm,
    with the G-OU-1 bar drawn.  The bar is the best walk arm divided by 1.924,
    the measured spread of this instrument across a non-drift axis.  Every OU
    arm sits above it.

    Right: the series mean against ``ell``, with the walk pair and the OU refit
    pair drawn as the floors they are.  The sweep moves the series far more than
    a refit does, which is what makes ``ell`` consequential -- and the
    amplitude-matched arm sits on top of its unmatched twin, which is what makes
    the movement *shape* rather than amount.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
        walk = arms[arms["drift_model"] == "walk"]
        ou = arms[arms["drift_model"] == "ou"]
        bar = float(walk["mode_grad_max"].min()) / 1.924

        ax = axes[0]
        ax.axhspan(0, bar, color=STATUS["good"], alpha=0.10, lw=0, zorder=0)
        ax.axhline(bar, ls="--", lw=1.4, color=STATUS["good"])
        ax.axvline(2700.0, ls=":", lw=1.3, color=theme["text_secondary"])
        ax.scatter(
            walk["spectrum_d_eff"],
            walk["mode_grad_max"],
            s=70,
            marker="s",
            color=theme["categorical"][0],
            label="walk (incumbent)",
            zorder=3,
        )
        ax.scatter(
            ou["spectrum_d_eff"],
            ou["mode_grad_max"],
            s=70,
            marker="o",
            color=theme["categorical"][1],
            label="OU",
            zorder=3,
        )
        for _, row in arms.iterrows():
            ax.annotate(
                row["arm"].replace("ou-", ""),
                (row["spectrum_d_eff"], row["mode_grad_max"]),
                textcoords="offset points",
                xytext=(6, 3),
                fontsize=7,
                color=theme["text_secondary"],
            )
        ax.set_yscale("log")
        # The band is the pass region and it is empty, so the label belongs
        # inside the axes rather than beside the bar -- at these limits "just
        # below the line" is off the bottom of the panel.
        ax.text(
            0.02,
            0.055,
            f"G-OU-1 pass band: grad <= {bar:,.0f}  -- empty",
            transform=ax.transAxes,
            fontsize=7.5,
            color=STATUS["good"],
        )
        ax.text(
            2715,
            ax.get_ylim()[1],
            "d_eff floor 2,700",
            rotation=90,
            fontsize=7,
            color=theme["text_secondary"],
            va="top",
        )
        ax.set_xlabel("spectrum d_eff (drift degrees of freedom the data constrains)")
        ax.set_ylabel("mode_grad_max")
        ax.set_title("G-OU-1: every OU arm fails", loc="left")
        ax.legend(loc="upper left", frameon=False, fontsize=8)

        ax = axes[1]
        sweep = ou[ou["drift_ell"] <= 100].sort_values("drift_ell")
        ax.plot(
            sweep[sweep["arm"] != "ou-20-matched"]["drift_ell"],
            sweep[sweep["arm"] != "ou-20-matched"]["gn_mean"],
            "-o",
            lw=2.0,
            ms=6,
            color=theme["categorical"][1],
            label="OU sweep (mu = -2.5)",
        )
        matched = ou[ou["arm"] == "ou-20-matched"]
        ax.scatter(
            matched["drift_ell"],
            matched["gn_mean"],
            s=90,
            marker="D",
            facecolor="none",
            edgecolor=theme["categorical"][2],
            lw=1.8,
            zorder=4,
            label="amplitude-matched (mu = -1.92)",
        )
        lo, hi = float(walk["gn_mean"].min()), float(walk["gn_mean"].max())
        ax.axhspan(lo, hi, color=theme["categorical"][0], alpha=0.18, lw=0, zorder=0)
        ax.axhline(lo, lw=1.0, color=theme["categorical"][0])
        ax.axhline(hi, lw=1.0, color=theme["categorical"][0])
        ax.text(
            0.98,
            0.95,
            "walk refit pair -- this batch's floor",
            transform=ax.transAxes,
            fontsize=7.5,
            color=theme["categorical"][0],
            va="top",
            ha="right",
        )
        ax.set_xlabel("declared correlation length ell (yr)")
        ax.set_ylabel("series mean group count")
        ax.set_title("G-OU-3: ell moves the series 45%", loc="left")
        ax.legend(loc="lower right", frameon=False, fontsize=8)

        caption(
            fig,
            "Ten arms, one batch, one code state, one device and core count per shard. "
            "No arm reaches a mode, so the left panel compares endpoints and not modes -- "
            "which is the finding, not a caveat on it.",
            mode,
        )
        return fig
