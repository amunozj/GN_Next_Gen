"""How a synthetic observer is made, as frames that animate.

The world (``worldbuild``) says what the Sun did.  This says what a person with
a small telescope wrote down about it, which is where every rule the benchmark
exists to test actually lives.

Two animated sequences and four standalone panels:

* :func:`career_frame` -- f93a-f93e, three careers side by side: the real
  calendar, the drawn acuity, the drift, the breaks, the record.
* :func:`detection_frame` -- f94a-f94e, one day of each career, from the groups
  on the disk to the number the observer wrote.
* :func:`reporting_figure` -- f95, the three ways a count is changed after it
  is made: grouping convention, spotless omission, blanket statements.
* :func:`population_figure` -- f96, the laws the whole population is drawn from,
  each against the draws it produced.
* :func:`archetype_figure` -- f97, the ten named case studies on one pair of axes.
* :func:`surgery_figure` -- f98, what a scenario does to the population, and the
  acuity clip that bounds what any method can recover.

Every builder takes plain tables; the caller does the reading.  Three observers
to a row, each a third of the width, as the PI asked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gn_next_gen.models import network as nw
from gn_next_gen.viz.style import (
    caption,
    figure_style,
    frame_figure,
    frame_grid,
    palette,
    sequential_colors,
)

#: f93's five frames.
CAREER_STAGES = (
    ("f93a", "real_calendars", "The calendar is not modelled: it is a real observer's own days"),
    ("f93b", "base_acuity", "1. Each observer draws a career-median acuity"),
    ("f93c", "career_drift", "2. Acuity drifts, as a random walk on the observer's own days"),
    ("f93d", "breaks", "3. Careers also break: a new telescope, a new convention"),
    ("f93e", "the_record", "4. What the observer actually wrote down"),
)

#: f94's five frames.
DETECTION_STAGES = (
    ("f94a", "the_days_groups", "One day: the groups that were on the disk"),
    ("f94b", "the_threshold", "1. The observer's acuity on that day"),
    ("f94c", "the_logistic", "2. A soft threshold, not a hard one"),
    ("f94d", "seeing_blur", "3. Seeing blurs the area before the eye judges it"),
    ("f94e", "the_count", "4. The count that reaches the record"),
)

#: The clip the *fitting* model applies to acuity, in MSH.  The generator has no
#: such bound, which is the whole point of f98's third panel.
#:
#: **Read from the model, not restated.**  These were two literals until
#: 2026-12-13, when the ceiling moved 500 -> 200 and the figure would have gone on
#: drawing the old one.  A caption that disagrees with the code is worse than no
#: caption, and this figure's whole claim is about where the clip falls.
CLIP_LO_MSH = float(nw.THRESHOLD_LO_MSH)
CLIP_HI_MSH = float(nw.THRESHOLD_HI_MSH)

#: Representability measured on the production worlds: the share of station-days
#: whose true acuity sits outside the clip above.  From
#: ``benchmark.scenarios.REPRESENTABILITY_TOLERANCE``'s own docstring, worst seed
#: of each scenario.
MEASURED_OUTSIDE = {
    "S2": 0.0096,
    "S3": 0.0086,
    "S4": 0.0047,
    "S8 (retired)": 0.074,
}


@dataclass
class ObserverCareer:
    """One synthetic observer, reduced to what a column of f93/f94 draws.

    ``theta`` is the world's own sealed trajectory, so the drift and the breaks
    on the panel are the ones the world was observed with, not a redraw.
    ``theta_drift_only`` removes the break steps arithmetically -- the breaks
    are known exactly, so stage 2 can show the walk alone without inventing it.
    """

    station: int
    era: str
    role: str
    days: np.ndarray
    theta: np.ndarray
    theta_drift_only: np.ndarray
    base_threshold_msh: float
    softness: float
    seeing_sigma: float
    drift_sigma: float
    mnar_omega: float
    p_split: float
    p_merge: float
    breaks: pd.DataFrame
    reported: pd.DataFrame
    n_calendar_days: int
    n_reported_days: int


@dataclass
class DetectionDay:
    """One day of one career, for f94."""

    station: int
    era: str
    date_label: str
    areas: np.ndarray
    theta: float
    softness: float
    seeing_sigma: float
    reported: int
    n_above: int


@dataclass
class PopulationRules:
    """f96's inputs: the drawn population, and the laws it was drawn from."""

    parameters: pd.DataFrame
    n_breaks_per_century: pd.Series
    constants: dict = field(default_factory=dict)


def _year(ordinals) -> np.ndarray:
    import datetime as dt

    values = np.atleast_1d(np.asarray(ordinals, dtype=np.int64))
    out = np.array([dt.date.fromordinal(int(v)).year for v in values], dtype=float)
    starts = np.array([dt.date(int(y), 1, 1).toordinal() for y in out])
    leap = (out % 4 == 0) & ((out % 100 != 0) | (out % 400 == 0))
    return out + (values - starts) / np.where(leap, 366, 365)


def tidy_log_axis(ax, axis: str = "y") -> None:
    """Readable ticks on a log axis that spans less than a decade.

    Matplotlib labels the minor ticks when the range is short, which on a
    three-across frame turns into a wall of ``4 x 10^1``.  Major ticks at 1, 2
    and 5 per decade with plain numbers say the same thing in a third of the
    ink.
    """
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    target = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    decades = np.log10(max(hi, 1e-12) / max(lo, 1e-12))
    # Three ticks a decade reads well over one decade and turns into a wall
    # over four, so the density follows the range.
    subs = (1.0, 2.0, 5.0) if decades <= 2.5 else (1.0,)
    target.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=12))
    target.set_major_formatter(ScalarFormatter())
    target.set_minor_formatter(NullFormatter())


def _column_header(ax, career, mode: str) -> None:
    theme = palette(mode)
    ax.set_title(
        f"station {career.station} -- {career.era}",
        loc="left",
        fontsize=9.5,
        pad=15,
    )
    ax.annotate(
        career.role,
        xy=(0.0, 1.015),
        xycoords="axes fraction",
        fontsize=7.8,
        color=theme["text_secondary"],
    )


def career_frame(careers, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f93: three careers, built up a rule at a time.

    Two rows in every frame -- acuity above, the written record below -- and
    each column keeps its own fixed year range across the whole sequence, so a
    reader flipping the frames sees only the new rule arrive.
    """
    theme = palette(mode)
    with figure_style(mode):
        fig, axes = frame_figure(mode, rects=CAREER_RECT)
        tops, bottoms = axes[:3], axes[3:]

        for index, (top, bottom, career) in enumerate(zip(tops, bottoms, careers, strict=True)):
            years = _year(career.days)
            span = (float(years.min()), float(years.max()))
            lo = min(career.theta.min(), career.base_threshold_msh) * 0.55
            hi = max(career.theta.max(), career.base_threshold_msh) * 2.6

            top.set_xlim(*span)
            top.set_ylim(lo, hi)
            top.set_yscale("log")
            tidy_log_axis(top)
            top.set_xticklabels([])
            if index == 0:
                top.set_ylabel("acuity threshold (MSH)")
            _column_header(top, career, mode)

            reported_top = max(float(career.reported["groups"].max()) * 1.45, 2.0)
            bottom.set_xlim(*span)
            # The calendar lives in a gutter below zero, so it never sits on a
            # reported count.
            bottom.set_ylim(-reported_top * 0.075, reported_top)
            bottom.set_yticks([v for v in bottom.get_yticks() if v >= 0])
            bottom.set_xlabel("year")
            if index == 0:
                bottom.set_ylabel("groups reported")

            # --- stage 0: the real calendar -------------------------------
            observed = np.full(len(years), -reported_top * 0.038)
            bottom.plot(
                years,
                observed,
                linestyle="none",
                marker="|",
                markersize=4.0,
                markeredgewidth=0.5,
                color=theme["text_secondary"],
                alpha=0.55,
            )
            if stage == 0:
                bottom.annotate(
                    f"{career.n_calendar_days:,} observing days, transplanted whole\n"
                    "from a real station -- cadence is not modelled",
                    xy=(0.03, 0.96),
                    xycoords="axes fraction",
                    va="top",
                    fontsize=8,
                    color=theme["text_secondary"],
                )

            # --- stage 1: the drawn acuity --------------------------------
            if stage >= 1:
                top.axhline(
                    career.base_threshold_msh,
                    color=theme["categorical"][2],
                    linestyle=(0, (5, 3)),
                    linewidth=1.5,
                )
                if stage == 1:
                    top.annotate(
                        f"$\\theta_0$ = {career.base_threshold_msh:.1f} MSH",
                        xy=(0.03, 0.88),
                        xycoords="axes fraction",
                        fontsize=8.4,
                        color=theme["categorical"][2],
                    )

            # --- stage 2: the random walk ---------------------------------
            if stage >= 2:
                top.plot(
                    years,
                    career.theta_drift_only,
                    color=theme["categorical"][0],
                    linewidth=1.2,
                    alpha=0.45 if stage >= 3 else 1.0,
                )
                if stage == 2:
                    top.annotate(
                        f"$\\sigma_{{drift}}$ = {career.drift_sigma:.3f} per $\\sqrt{{yr}}$",
                        xy=(0.03, 0.88),
                        xycoords="axes fraction",
                        fontsize=8.4,
                        color=theme["categorical"][0],
                    )

            # --- stage 3: the breaks --------------------------------------
            if stage >= 3:
                top.plot(
                    years,
                    career.theta,
                    color=theme["categorical"][1],
                    linewidth=1.5,
                )
                for row in career.breaks.itertuples():
                    at = float(_year([row.date_ord])[0])
                    top.axvline(
                        at,
                        color=theme["categorical"][1],
                        linewidth=1.0,
                        linestyle=(0, (2, 2)),
                    )
                    top.annotate(
                        f"{row.jump:+.2f}\n{'documented' if row.documented else 'not told'}",
                        xy=(at, 0.09),
                        xycoords=("data", "axes fraction"),
                        ha="center",
                        fontsize=7.2,
                        color=theme["categorical"][1],
                    )
                if stage == 3 and career.breaks.empty:
                    top.annotate(
                        "no break drawn for this career",
                        xy=(0.03, 0.09),
                        xycoords="axes fraction",
                        fontsize=7.6,
                        color=theme["text_secondary"],
                    )

            # --- stage 4: the record --------------------------------------
            if stage >= 4:
                bottom.plot(
                    _year(career.reported["date_ord"].to_numpy()),
                    career.reported["groups"],
                    linestyle="none",
                    marker="o",
                    markersize=1.1,
                    color=theme["categorical"][1],
                    alpha=0.45,
                )
                omitted = career.n_calendar_days - career.n_reported_days
                bottom.annotate(
                    f"{career.n_reported_days:,} days written down;\n"
                    f"{omitted:,} blank days omitted "
                    f"($\\omega$ = {career.mnar_omega:.2f})",
                    xy=(0.03, 0.96),
                    xycoords="axes fraction",
                    va="top",
                    fontsize=7.8,
                    color=theme["text_secondary"],
                )

        _frame_header(fig, CAREER_STAGES[stage][2], mode)
        caption(
            fig,
            "Everything above the record is sealed: a method under test sees the counts, the "
            "calendar, and whichever breaks were documented -- never the acuity behind them.",
            mode,
        )
        return fig


#: f93 needs a little more headroom than the default two-row frame, because each
#: column carries a title *and* a sub-title naming what it is there to show.
CAREER_RECT = frame_grid(2, 3, left=0.062, top=0.780, hspace=0.095)


def _frame_header(fig, text: str, mode: str) -> None:
    fig.text(
        0.052,
        0.955,
        text,
        ha="left",
        va="top",
        fontsize=11.5,
        weight="semibold",
        color=palette(mode)["text_primary"],
    )


def _effective_curve(grid_log: np.ndarray, log_theta: float, softness: float, seeing: float):
    """Detection probability against true area, after seeing blurs the area.

    The generator jitters the area and *then* applies the logistic, so what a
    group of a given true area actually faces is the logistic averaged over that
    jitter.  Gauss-Hermite would be tidier; a fixed dense grid is clearer to
    check and costs nothing at this size.
    """
    from scipy.special import expit

    if seeing <= 0:
        return expit((grid_log - log_theta) / softness)
    offsets = np.linspace(-4.0 * seeing, 4.0 * seeing, 161)
    weights = np.exp(-0.5 * (offsets / seeing) ** 2)
    weights /= weights.sum()
    shifted = grid_log[:, None] + offsets[None, :]
    return (expit((shifted - log_theta) / softness) * weights[None, :]).sum(axis=1)


def detection_frame(days, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f94: one day of each career, group areas to written count.

    All three columns share one area axis, so the three observers' thresholds
    can be compared by eye, and every frame shares it too.
    """
    from scipy.special import expit

    theme = palette(mode)
    grid_log = np.linspace(np.log(1.0), np.log(5000.0), 400)
    with figure_style(mode):
        fig, axes = frame_figure(mode, rects=DETECTION_RECT)

        for index, (ax, day) in enumerate(zip(axes, days, strict=True)):
            ax.set_xlim(1.0, 5000.0)
            ax.set_ylim(-0.13, 1.14)
            ax.set_xscale("log")
            ax.set_xlabel("group area (MSH)")
            if index == 0:
                ax.set_ylabel("probability the group is seen")
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.set_title(f"station {day.station} -- {day.era}", loc="left", fontsize=9.5, pad=15)
            ax.annotate(
                day.date_label,
                xy=(0.0, 1.015),
                xycoords="axes fraction",
                fontsize=7.8,
                color=theme["text_secondary"],
            )

            # --- stage 0: the day's groups --------------------------------
            ax.plot(
                day.areas,
                np.full(len(day.areas), -0.07),
                linestyle="none",
                marker="|",
                markersize=9,
                markeredgewidth=1.3,
                color=theme["text_secondary"],
            )
            if stage == 0:
                ax.annotate(
                    f"{len(day.areas)} groups on the disk",
                    xy=(0.03, 0.92),
                    xycoords="axes fraction",
                    fontsize=8.2,
                    color=theme["text_secondary"],
                )

            # --- stage 1: the observer's acuity ---------------------------
            if stage >= 1:
                ax.axvline(
                    day.theta,
                    color=theme["categorical"][2],
                    linestyle=(0, (5, 3)),
                    linewidth=1.5,
                )
                if stage == 1:
                    ax.annotate(
                        f"$\\theta$ = {day.theta:.1f} MSH\nseen half the time",
                        xy=(day.theta * 1.25, 0.86),
                        fontsize=8.2,
                        color=theme["categorical"][2],
                    )

            # --- stage 2: the logistic ------------------------------------
            if stage >= 2:
                sharp = expit((grid_log - np.log(day.theta)) / day.softness)
                ax.plot(
                    np.exp(grid_log),
                    sharp,
                    color=theme["categorical"][0],
                    linewidth=1.6,
                    alpha=0.45 if stage >= 3 else 1.0,
                )
                if stage == 2:
                    ax.annotate(
                        f"logistic, width $w$ = {day.softness:.2f}\n"
                        "in log area.  A hard cut is $w \\to 0$.",
                        xy=(0.03, 0.92),
                        xycoords="axes fraction",
                        va="top",
                        fontsize=8.2,
                        color=theme["categorical"][0],
                    )

            # --- stage 3: seeing ------------------------------------------
            if stage >= 3:
                blurred = _effective_curve(
                    grid_log, np.log(day.theta), day.softness, day.seeing_sigma
                )
                ax.plot(
                    np.exp(grid_log),
                    blurred,
                    color=theme["categorical"][1],
                    linewidth=2.0,
                )
                if stage == 3:
                    ax.annotate(
                        f"$\\sigma_{{seeing}}$ = {day.seeing_sigma:.2f}: the area is jittered\n"
                        "before it is judged, so the curve flattens.",
                        xy=(0.03, 0.92),
                        xycoords="axes fraction",
                        va="top",
                        fontsize=8.2,
                        color=theme["categorical"][1],
                    )

            # --- stage 4: the count ---------------------------------------
            if stage >= 4:
                probability = _effective_curve(
                    np.log(day.areas), np.log(day.theta), day.softness, day.seeing_sigma
                )
                ax.plot(
                    day.areas,
                    probability,
                    linestyle="none",
                    marker="o",
                    markersize=5.0,
                    color=theme["categorical"][1],
                )
                for area, p in zip(day.areas, probability, strict=True):
                    ax.plot(
                        [area, area],
                        [-0.07, p],
                        color=theme["categorical"][1],
                        linewidth=0.6,
                        alpha=0.4,
                    )
                ax.annotate(
                    f"expected {probability.sum():.1f} of {len(day.areas)}\n"
                    f"the observer wrote {day.reported}\n"
                    f"a reference observer would count {day.n_above}",
                    xy=(0.03, 0.92),
                    xycoords="axes fraction",
                    va="top",
                    fontsize=8.2,
                    color=theme["text_primary"],
                )

        _frame_header(fig, DETECTION_STAGES[stage][2], mode)
        caption(
            fig,
            "Detection is a probability, not a cut -- and the count that lands in the record is "
            "one draw from it, which is why a method cannot invert a single day.",
            mode,
        )
        return fig


#: f94's three columns, with room for a title and a date line above each.
DETECTION_RECT = frame_grid(1, 3, top=0.790)


# --- f95: what happens to a count after it is made --------------------------


def _expected_reported(n: np.ndarray, p_split: float, p_merge: float) -> np.ndarray:
    """Mean reported count given ``n`` detected, in the generator's own order.

    Splitting first (``+Binomial(n, p_split)``), then merging on the *post-split*
    pairs (``-Binomial(n'-1, p_merge)``).  Getting the order wrong here would
    understate the bias at small counts, which is exactly where the Maunder
    Minimum is decided.
    """
    after_split = n * (1.0 + p_split)
    pairs = np.maximum(after_split - 1.0, 0.0)
    return after_split - pairs * p_merge


def reporting_figure(careers, activity: np.ndarray, statements, mode: str = "light"):
    """f95 -- grouping convention, spotless omission, and blanket statements."""
    theme = palette(mode)
    with figure_style(mode):
        fig, (ax_group, ax_mnar, ax_blanket) = frame_figure(mode, rects=REPORTING_RECT)
        colours = [theme["categorical"][i] for i in (0, 1, 2)]

        # --- grouping convention ------------------------------------------
        n = np.arange(0, 13, dtype=float)
        for career, colour in zip(careers, colours, strict=True):
            bias = _expected_reported(n, career.p_split, career.p_merge) - n
            ax_group.plot(
                n,
                bias,
                color=colour,
                marker="o",
                markersize=3.2,
                label=f"{career.station}: split {career.p_split:.3f}, merge {career.p_merge:.3f}",
            )
        ax_group.axhline(0.0, color=theme["text_secondary"], linestyle=(0, (4, 3)), linewidth=1.0)
        ax_group.set_xlabel("groups actually detected")
        ax_group.set_ylabel("mean error in what is written")
        ax_group.set_title("Grouping convention", loc="left", fontsize=9.5)
        ax_group.legend(loc="lower left", fontsize=7.0)
        ax_group.annotate(
            "one region written as two, or two as one.\n"
            "Small, signed, and it grows with the count.",
            xy=(0.04, 0.95),
            xycoords="axes fraction",
            va="top",
            fontsize=7.8,
            color=theme["text_secondary"],
        )

        # --- MNAR -----------------------------------------------------------
        grid = np.linspace(0.0, 1.0, 100)
        for career, colour in zip(careers, colours, strict=True):
            ax_mnar.plot(
                grid,
                career.mnar_omega * np.clip(1.0 - grid, 0.0, 1.0),
                color=colour,
                label=f"{career.station}: $\\omega$ = {career.mnar_omega:.2f}",
            )
        ax_mnar.hist(
            activity,
            bins=40,
            density=True,
            weights=np.full(len(activity), 1.0),
            color=theme["text_secondary"],
            alpha=0.18,
            linewidth=0,
        )
        ax_mnar.set_xlim(0, 1)
        ax_mnar.set_xlabel("activity that day (scaled to the world's peak)")
        ax_mnar.set_ylabel("chance a blank day goes unrecorded")
        ax_mnar.set_title("Spotless-day omission", loc="left", fontsize=9.5)
        ax_mnar.legend(loc="upper right", fontsize=7.0)
        ax_mnar.annotate(
            "Only a blank day can be dropped, and it is\n"
            "likeliest when the Sun is quiet -- which is\n"
            "where the Maunder Minimum is decided.\n"
            "Grey: how often each activity actually occurs.",
            xy=(0.04, 0.62),
            xycoords="axes fraction",
            va="top",
            fontsize=7.8,
            color=theme["text_secondary"],
        )

        # --- blanket statements ----------------------------------------------
        if len(statements):
            by_kind = statements.groupby("kind").agg(years=("year", "size"), days=("n_days", "sum"))
            order = [k for k in ("literal_none", "rhetorical") if k in by_kind.index]
            positions = np.arange(len(order))
            ax_blanket.bar(
                positions,
                [by_kind.loc[k, "days"] for k in order],
                width=0.55,
                color=[theme["categorical"][5], theme["categorical"][3]][: len(order)],
            )
            for pos, kind in zip(positions, order, strict=True):
                ax_blanket.annotate(
                    f"{int(by_kind.loc[kind, 'years'])} observer-years",
                    xy=(pos, by_kind.loc[kind, "days"]),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.6,
                    color=theme["text_primary"],
                )
            ax_blanket.set_xticks(positions)
            ax_blanket.set_xticklabels(
                [
                    "literal:\nevery day really blank"
                    if k == "literal_none"
                    else "rhetorical:\nonly a quiet year"
                    for k in order
                ],
                fontsize=7.6,
            )
        ax_blanket.set_ylabel("observing days behind the statement")
        ax_blanket.set_title("Blanket statements", loc="left", fontsize=9.5)
        ax_blanket.annotate(
            "3% of observers write a sentence instead of\n"
            "a number. Hoyt & Schatten read both kinds as\n"
            "daily zeros; a method that does the same here\n"
            "should pay for it.",
            xy=(0.04, 0.95),
            xycoords="axes fraction",
            va="top",
            fontsize=7.8,
            color=theme["text_secondary"],
        )

        _frame_header(fig, "After the count is made: three ways the record still moves", mode)
        caption(
            fig,
            "None of these three is in the Step 4 model's emission layer in this form, which is "
            "the point: the benchmark is meant to be harder than the model it scores.",
            mode,
        )
        return fig


REPORTING_RECT = frame_grid(1, 3, top=0.820)


# --- f96: the laws the population is drawn from ------------------------------


def population_figure(rules: PopulationRules, mode: str = "light"):
    """f96 -- each drawn parameter against the law it was drawn from."""
    theme = palette(mode)
    drawn = rules.parameters[rules.parameters["kind"] == "population"]
    with figure_style(mode):
        fig, axes = frame_figure(mode, rects=POPULATION_RECT)
        ax_acuity, ax_drift, ax_mnar, ax_career = axes

        # --- acuity ----------------------------------------------------------
        values = np.log(drawn["base_threshold_msh"].to_numpy(dtype=float))
        ax_acuity.hist(
            values, bins=28, density=True, color=theme["categorical"][0], alpha=0.65, linewidth=0
        )
        grid = np.linspace(values.min() - 0.6, values.max() + 0.6, 300)
        mu, sd = np.log(35.0), 0.75
        ax_acuity.plot(
            grid,
            np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
            color=theme["categorical"][1],
            linewidth=1.8,
            label="$\\ln\\theta_0 \\sim N(\\ln 35,\\, 0.75)$",
        )
        ticks = [5, 15, 35, 100, 300]
        ax_acuity.set_xticks(np.log(ticks))
        ax_acuity.set_xticklabels([str(t) for t in ticks])
        ax_acuity.set_xlabel("career-median acuity (MSH)")
        ax_acuity.set_ylabel("density")
        ax_acuity.set_title("Acuity", loc="left", fontsize=9.5)
        ax_acuity.legend(loc="upper right", fontsize=7.0)

        # --- drift -----------------------------------------------------------
        values = drawn["drift_sigma"].to_numpy(dtype=float)
        ax_drift.hist(
            values, bins=28, density=True, color=theme["categorical"][0], alpha=0.65, linewidth=0
        )
        grid = np.linspace(0, values.max() * 1.05, 300)
        mu, sd = 0.08, 0.04
        half = (np.exp(-0.5 * ((grid - mu) / sd) ** 2) + np.exp(-0.5 * ((grid + mu) / sd) ** 2)) / (
            sd * np.sqrt(2 * np.pi)
        )
        ax_drift.plot(
            grid, half, color=theme["categorical"][1], linewidth=1.8, label="$|N(0.08,\\,0.04)|$"
        )
        ax_drift.axvline(
            np.exp(-2.5), color=theme["categorical"][2], linestyle=(0, (4, 3)), linewidth=1.4
        )
        ax_drift.annotate(
            "the fitting model's declared\nscale, $e^{-2.5}$ = 0.082",
            xy=(0.62, 0.62),
            xycoords="axes fraction",
            fontsize=7.4,
            color=theme["categorical"][2],
        )
        ax_drift.set_xlabel("drift scale, per $\\sqrt{\\mathrm{year}}$")
        ax_drift.set_title("Career drift", loc="left", fontsize=9.5)
        ax_drift.legend(loc="upper right", fontsize=7.0)

        # --- MNAR ------------------------------------------------------------
        values = drawn["mnar_omega"].to_numpy(dtype=float)
        ax_mnar.hist(
            values, bins=28, density=True, color=theme["categorical"][0], alpha=0.65, linewidth=0
        )
        grid = np.linspace(0, 0.8, 300)
        mu, sd = 0.25, 0.15
        ax_mnar.plot(
            grid,
            np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
            color=theme["categorical"][1],
            linewidth=1.8,
            label="$N(0.25,\\,0.15)$ on $[0,\\,0.8]$",
        )
        ax_mnar.set_xlabel("omission rate at zero activity, $\\omega$")
        ax_mnar.set_title("Spotless reporting", loc="left", fontsize=9.5)
        ax_mnar.legend(loc="upper right", fontsize=7.0)
        ax_mnar.annotate(
            "the clip at 0 is why\nthe left spike is there",
            xy=(0.03, 0.40),
            xycoords="axes fraction",
            fontsize=7.4,
            color=theme["text_secondary"],
        )

        # --- career effects ---------------------------------------------------
        observed = {
            "breaks\nper century": float(rules.n_breaks_per_century.mean()),
            "copiers": float((drawn["copies_of"] >= 0).mean()),
            "blanket": float(drawn["blanket"].mean()),
            "breaks\ndocumented": (
                float(drawn["n_documented_breaks"].sum() / max(drawn["n_breaks"].sum(), 1))
            ),
        }
        declared = {
            "breaks\nper century": 0.8,
            "copiers": 0.05,
            "blanket": 0.03,
            "breaks\ndocumented": 0.5,
        }
        positions = np.arange(len(observed))
        width = 0.38
        ax_career.bar(
            positions - width / 2,
            list(declared.values()),
            width=width,
            color=theme["categorical"][1],
            label="declared",
        )
        ax_career.bar(
            positions + width / 2,
            list(observed.values()),
            width=width,
            color=theme["categorical"][0],
            label="this world",
        )
        ax_career.set_xticks(positions)
        ax_career.set_xticklabels(list(observed), fontsize=7.4)
        ax_career.set_ylabel("rate")
        ax_career.set_title("Career effects", loc="left", fontsize=9.5)
        ax_career.legend(loc="upper right", fontsize=7.0)

        _frame_header(
            fig, "The population: 456 observers, and the four laws they are drawn from", mode
        )
        caption(
            fig,
            "Orange is the law the generator declares; blue is what one world's draw produced. "
            "A gap is sampling noise, not a bug: there are 456 observers, not infinitely many.",
            mode,
        )
        return fig


POPULATION_RECT = frame_grid(1, 4, top=0.820)


# --- f97: the ten named case studies -----------------------------------------


def archetype_figure(archetypes, mode: str = "light"):
    """f97 -- the ten named observers' acuity, on one pair of axes.

    Ten panels that share their limits, because the point is the contrast
    between them: the flat line of ``clean-modern`` against the wandering one of
    ``slow-drift`` only means something if both are drawn to the same scale.
    """
    theme = palette(mode)
    with figure_style(mode):
        fig, axes = frame_figure(mode, rects=ARCHETYPE_RECT)
        lo = min(float(a["threshold_msh"].min()) for a in archetypes.values() if len(a))
        hi = max(float(a["threshold_msh"].max()) for a in archetypes.values() if len(a))

        for ax, (kind, frame) in zip(axes, archetypes.items(), strict=True):
            # x is the fraction of the career, not years: these ten careers run
            # from under a year to a century, and on a shared year axis the
            # short ones collapse to a dot.  The y axis stays shared, because
            # the contrast between a flat acuity and a wandering one is the
            # whole point of the panel.
            ax.set_xlim(0, 1)
            ax.set_ylim(lo * 0.7, hi * 1.6)
            ax.set_yscale("log")
            tidy_log_axis(ax)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_title(kind, loc="left", fontsize=8.0, pad=3)
            if len(frame):
                years = frame["years"].to_numpy(dtype=float)
                extent = max(float(years[-1]), 1e-9)
                ax.plot(
                    years / extent,
                    frame["threshold_msh"],
                    color=theme["categorical"][0],
                    linewidth=1.3,
                )
                ax.annotate(
                    f"{ARCHETYPE_POINT.get(kind, '')}\n({len(frame):,} days over "
                    f"{float(years[-1]):.0f} y)",
                    xy=(0.03, 0.96),
                    xycoords="axes fraction",
                    va="top",
                    fontsize=6.3,
                    color=theme["text_secondary"],
                    bbox={"facecolor": theme["surface"], "edgecolor": "none", "pad": 1.0},
                )
        for index, ax in enumerate(axes):
            if index < 5:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("fraction of the career", fontsize=8.0)
            if index % 5 == 0:
                ax.set_ylabel("acuity (MSH)", fontsize=8.0)

        _frame_header(fig, "The ten named case studies, each isolating one failure mode", mode)
        caption(
            fig,
            "Fixed by name rather than sampled, so a results panel can show *why* a method fails "
            "rather than only that its average score is worse.",
            mode,
        )
        return fig


#: One line per archetype saying what it is there to break.
ARCHETYPE_POINT = {
    "clean-modern": "what every method should get right",
    "sparse-maunder": "thin early days, blanks unwritten",
    "break-undocumented": "a jump nobody is told about",
    "break-documented": "the same jump, declared",
    "slow-drift": "wanders, with no break to find",
    "poor-instrument": "100 MSH: only the biggest regions",
    "leaf-node": "fewest overlap partners",
    "copier": "copies a neighbour: correlated error",
    "zero-omitter": "omits 80% of its blanks when quiet",
    "blanket-statements": "sentences, not numbers",
}

ARCHETYPE_RECT = frame_grid(2, 5, left=0.058, top=0.820, hspace=0.135, wspace=0.042)


# --- f98: what a scenario does, and the clip that bounds recovery ------------


def surgery_figure(ladder, synchronous, clip_log_theta, outside_shares, mode: str = "light"):
    """f98 -- scenario surgery, and the acuity clip the fitting model imposes.

    Parameters
    ----------
    ladder
        ``{label: frame}`` with ``years, threshold_msh`` -- one station's acuity
        across the five drift-ladder worlds, which share a Sun and a calendar.
    synchronous
        ``{station: frame}`` with ``year, threshold_msh`` for the careers that
        were running when S4's era-wide break lands.
    clip_log_theta
        Every station-day's true log acuity in the headline world.
    outside_shares
        ``{label: share}`` of station-days outside the fitting model's clip.
    """
    theme = palette(mode)
    with figure_style(mode):
        fig, (ax_ladder, ax_sync, ax_clip) = frame_figure(mode, rects=SURGERY_RECT)

        # --- the drift ladder -------------------------------------------------
        ramp = sequential_colors(len(ladder), mode)
        for colour, (label, frame) in zip(ramp, ladder.items(), strict=True):
            ax_ladder.plot(
                frame["years"], frame["threshold_msh"], color=colour, linewidth=1.4, label=label
            )
        ax_ladder.set_yscale("log")
        tidy_log_axis(ax_ladder)
        ax_ladder.set_xlabel("years into the career")
        ax_ladder.set_ylabel("acuity (MSH)")
        ax_ladder.set_title("Scenario knob: the drift ladder", loc="left", fontsize=9.5)
        span = ax_ladder.get_ylim()
        ax_ladder.set_ylim(span[0], span[1] ** 1.22 / span[0] ** 0.22)
        ax_ladder.legend(
            loc="upper left",
            fontsize=7.0,
            ncol=5,
            columnspacing=0.9,
            handlelength=1.2,
            title="drift scale",
            title_fontsize=7.0,
        )
        ax_ladder.annotate(
            "One station, one Sun, one calendar -- only the\n"
            "drift scale moves.  At 0 the breaks go too, so\n"
            "the null really is a null.",
            xy=(0.96, 0.05),
            xycoords="axes fraction",
            ha="right",
            fontsize=7.6,
            color=theme["text_secondary"],
            bbox={"facecolor": theme["surface"], "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        )

        # --- the synchronous break ---------------------------------------------
        for frame in synchronous.values():
            ax_sync.plot(
                frame["year"],
                frame["threshold_msh"],
                color=theme["categorical"][0],
                linewidth=1.2,
                alpha=0.85,
            )
        ax_sync.axvline(1850, color=theme["categorical"][1], linestyle=(0, (4, 3)), linewidth=1.4)
        ax_sync.set_yscale("log")
        tidy_log_axis(ax_sync)
        ax_sync.set_xlabel("year")
        ax_sync.set_ylabel("acuity (MSH)")
        ax_sync.set_title("Scenario knob: an era-wide break", loc="left", fontsize=9.5)
        span = ax_sync.get_ylim()
        ax_sync.set_ylim(span[0], span[1] ** 1.9 / span[0] ** 0.9)
        ax_sync.annotate(
            f"S4 improves every career running in 1850 by the\n"
            f"same $-0.45$ in log acuity -- all {len(synchronous)} of them, on the\n"
            "same day.  No pairwise comparison can see a step\n"
            "both observers took, and it looks like real trend.",
            xy=(0.04, 0.96),
            xycoords="axes fraction",
            va="top",
            fontsize=7.6,
            color=theme["text_secondary"],
            bbox={"facecolor": theme["surface"], "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        )

        # --- the clip ----------------------------------------------------------
        ax_clip.hist(
            clip_log_theta,
            bins=60,
            color=theme["categorical"][0],
            alpha=0.75,
            linewidth=0,
        )
        edges = ((CLIP_LO_MSH, f"{CLIP_LO_MSH:g} MSH"), (CLIP_HI_MSH, f"{CLIP_HI_MSH:g} MSH"))
        for edge, label in edges:
            ax_clip.axvline(
                np.log(edge), color=theme["categorical"][3], linestyle=(0, (4, 3)), linewidth=1.5
            )
            ax_clip.annotate(
                label,
                xy=(np.log(edge), 1.012),
                xycoords=("data", "axes fraction"),
                ha="center",
                fontsize=7.4,
                color=theme["categorical"][3],
            )
        ax_clip.set_yscale("log")
        ax_clip.set_xlabel("true acuity on a station-day, $\\ln$ MSH")
        ax_clip.set_ylabel("station-days")
        ax_clip.set_title("What no method can reach", loc="left", fontsize=9.5)
        lines = "\n".join(f"   {name}: {share:.2%}" for name, share in outside_shares.items())
        ax_clip.annotate(
            "The generator's walk is unbounded; the fitting model\n"
            f"clips acuity to [{CLIP_LO_MSH:g}, {CLIP_HI_MSH:g}] MSH.  "
            "A station-day outside it\n"
            "has no parameter vector that reaches it:\n" + lines,
            xy=(0.03, 0.34),
            xycoords="axes fraction",
            va="top",
            fontsize=7.4,
            color=theme["text_secondary"],
            bbox={"facecolor": theme["surface"], "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        )

        _frame_header(
            fig, "What a scenario changes, and the bound on what any method can recover", mode
        )
        caption(
            fig,
            "The third panel is a floor on every score in Step 2, not a property of any method: "
            "it belongs beside the benchmark's other floors.",
            mode,
        )
        return fig


SURGERY_RECT = frame_grid(1, 3, left=0.058, top=0.815)
