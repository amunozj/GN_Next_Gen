"""How a benchmark world is built, as frames that animate.

Three sequences, each drawn by **one** builder taking a ``stage`` index rather
than by one function per frame.  That is the whole trick: frames that share a
code path cannot disagree about their axes, and the geometry comes from
:func:`gn_next_gen.viz.style.frame_grid`, so every frame of a sequence is the
same number of pixels with its axes in the same place.  Flip through them on
consecutive slides and only the new element moves.

* :func:`macro_frame` -- f90a-f90h, the 1610-2026 record being assembled.
* :func:`micro_frame` -- f91a-f91f, one 60-day window: groups, areas, the
  anchor threshold, and the count that is the estimand.
* :func:`minimum_frame` -- f92a-f92b, a world against its grand-minimum twin.

Every builder takes plain tables.  Reading a world off disk is the caller's job,
and deliberately so: this module must stay importable from anywhere without
dragging the sealed half of the benchmark along with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gn_next_gen.viz.style import (
    FRAME_RECT_STACK2,
    caption,
    figure_style,
    frame_figure,
    frame_grid,
    palette,
    sequential_colors,
)

#: f90 and f92 keep their axes lower than the default frame, so the stage
#: headline and the legend both live above the panel instead of on top of the
#: data.  Every frame of both sequences uses this one rectangle.
MACRO_RECT = frame_grid(1, 1, top=0.800)

#: f90's eight frames, in order: ``(code, slug, headline)``.
MACRO_STAGES = (
    ("f90a", "the_stage", "The stage: 417 years of daily grid, and nothing on it yet"),
    ("f90b", "donor_library", "1. The donor library: eight complete RGO cycles"),
    ("f90c", "verbatim_span", "2. The donor's own span is replayed verbatim"),
    ("f90d", "cycle_tiling", "3. The gaps are tiled with synthetic cycles"),
    ("f90e", "amplitudes", "4. Each tile gets an amplitude from an AR(1)"),
    ("f90f", "donor_shift", "5. A donor is chosen per tile and shifted rigidly"),
    ("f90g", "group_deletion", "6. Whole groups are deleted to hit the amplitude"),
    ("f90h", "the_world", "7. The finished world, and the count that is the estimand"),
)

#: f91's six frames.
MICRO_STAGES = (
    ("f91a", "the_window", "The window: 60 days, and the anchor's completeness floor"),
    ("f91b", "one_group", "1. One group, with its own real daily area profile"),
    ("f91c", "all_groups", "2. Every group the window carries"),
    ("f91d", "lifetimes", "3. Lifetimes are the record's own, and so is their ceiling"),
    ("f91e", "thresholded", "4. The anchor threshold decides which groups count"),
    ("f91f", "the_estimand", "5. The daily count a reference observer would have made"),
)

#: f92's two frames.
MINIMUM_STAGES = (
    ("f92a", "paired_before", "The S2 world, with the grand-minimum window marked"),
    ("f92b", "paired_after", "Its S3p twin: whole groups deleted inside that window"),
)

#: Days a group can stay on the visible disk, from the synodic rotation
#: (27.2753 d x a half turn).  f91d names it as the reason the tracks stop
#: where they do; the generator never applies it as a cut.
TRANSIT_CEILING_DAYS = 13.64


@dataclass
class WorldBuild:
    """The f90 sequence's inputs, already reduced to what a panel draws.

    Attributes
    ----------
    annual
        ``year, count`` -- annual mean of the finished world's reference count.
    verbatim
        The same, restricted to the donor survey's own span.
    library
        ``cycle, first_year, last_year, n_groups`` -- the complete donor cycles.
    cycles
        One row per synthetic cycle, from the generator's own trace:
        ``tag, start_year, end_year, amplitude, wanted, donor_cycle,
        keep_fraction, n_groups_kept``.
    real_span, window
        ``(first, last)`` decimal years of the verbatim span and of the world.
    biggest
        Group count of the largest donor cycle; amplitude 1.0 means this many.
    threshold_msh
        The anchor's completeness floor, which defines the estimand.
    scale
        Counts-per-group: the factor that puts a per-cycle group count on the
        panel's own y-axis.  It is the generator's own normalisation, not a
        fitted one -- see :func:`macro_frame`.
    worst_miss
        The largest relative shortfall of kept groups against the tile's target,
        over the tiles the window did not clip.  f90g reports it, so the frame
        says how well the Bernoulli thinning hits its mark rather than implying
        it is exact.
    """

    annual: pd.DataFrame
    verbatim: pd.DataFrame
    library: pd.DataFrame
    cycles: pd.DataFrame
    real_span: tuple[float, float]
    window: tuple[float, float]
    biggest: int
    threshold_msh: float
    scale: float
    worst_miss: float = 0.0


@dataclass
class MicroWindow:
    """The f91 sequence's inputs: one short window of one world.

    Attributes
    ----------
    tracks
        ``group_id, day, area_msh`` with ``day`` counted from the window's start.
    counts
        ``day, count`` -- the reference count on each day of the window.
    first_group
        The ``group_id`` frame f91b shows on its own.
    threshold_msh, n_days, start_label
        The anchor floor, the window length, and a human-readable start date.
    """

    tracks: pd.DataFrame
    counts: pd.DataFrame
    first_group: str
    threshold_msh: float
    n_days: int
    start_label: str


@dataclass
class MinimumPair:
    """The f92 sequence's inputs: a world and its grand-minimum twin."""

    before: pd.DataFrame
    after: pd.DataFrame
    window_years: tuple[float, float]
    groups_in_window: int
    groups_deleted: int
    factor: float


def _stage_header(fig, text: str, mode: str) -> None:
    """The stage headline, in the band above the panel.

    A figure-level text rather than an axes title, because the legend shares
    that band and an axes title would be centred under it.
    """
    fig.text(
        0.052,
        0.945,
        text,
        ha="left",
        va="top",
        fontsize=11.5,
        weight="semibold",
        color=palette(mode)["text_primary"],
    )


def _stage_legend(fig, entries, active: int, mode: str) -> None:
    """A legend whose entries are all present from frame one.

    Entries not yet earned are drawn faint rather than left out, so the box
    neither grows nor moves as the sequence builds, and the reader can see what
    is still to come.  It sits above the panel, where it cannot cover data.
    """
    theme = palette(mode)
    handles, labels = [], []
    for index, (label, kind, colour) in enumerate(entries):
        alpha = 1.0 if index < active else 0.15
        if kind == "line":
            handles.append(plt.Line2D([], [], color=colour, linewidth=2.2, alpha=alpha))
        elif kind == "dashed":
            handles.append(
                plt.Line2D([], [], color=colour, linewidth=1.1, linestyle=(0, (3, 3)), alpha=alpha)
            )
        else:
            handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=colour, alpha=alpha * 0.9))
        labels.append(label)
    legend = fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.988, 1.005),
        ncol=4,
        fontsize=7.4,
        handlelength=1.5,
        columnspacing=1.1,
        labelspacing=0.3,
        frameon=False,
    )
    for index, text in enumerate(legend.get_texts()):
        text.set_color(theme["text_primary"])
        text.set_alpha(1.0 if index < active else 0.32)


def macro_frame(build: WorldBuild, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f90: the whole record being assembled, on one fixed panel.

    ``stage`` runs 0-7 and is cumulative -- a frame adds and never removes, so
    the sequence reads as a build rather than as eight separate pictures.

    The panel's y-axis is annual mean reference count throughout.  A cycle's
    *group* count is a different quantity, so where one is drawn (stages 4 and
    6) it is put on this axis with ``build.scale``, which is the generator's own
    normalisation: amplitude 1.0 means ``build.biggest`` groups, and that is the
    level the largest donor cycle actually reaches.
    """
    theme = palette(mode)
    ramp = sequential_colors(len(build.library), mode)
    cycle_colour = dict(zip(build.library["cycle"], ramp, strict=True))
    mid_ramp = ramp[len(ramp) // 2]
    entries = [
        ("a donor cycle, 12-19", "line", mid_ramp),
        ("gap with no reference", "patch", theme["text_secondary"]),
        ("synthetic cycle edge", "dashed", theme["text_secondary"]),
        ("amplitude drawn (tile mean)", "patch", theme["categorical"][3]),
        ("donor chosen for the tile", "patch", mid_ramp),
        ("groups kept (tile mean)", "patch", theme["categorical"][2]),
        ("the finished world", "line", theme["categorical"][1]),
    ]

    with figure_style(mode):
        fig, (ax,) = frame_figure(mode, rects=MACRO_RECT)
        peak = float(build.annual["count"].max())
        y_top = max(peak * 1.32, 1.0)
        gutter = y_top * 0.055
        ax.set_xlim(*build.window)
        ax.set_ylim(-gutter, y_top)
        ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
        ax.set_xlabel("year")
        ax.set_ylabel("groups per day (annual mean)")

        lo, hi = build.real_span

        # --- stage 2: the gaps, shaded before anything fills them -------------
        if stage >= 2:
            for gap_lo, gap_hi in ((build.window[0], lo), (hi, build.window[1])):
                ax.axvspan(gap_lo, gap_hi, color=theme["text_secondary"], alpha=0.07, linewidth=0)
            ax.annotate(
                "no reference survey here: 215 years to bridge",
                xy=((build.window[0] + lo) / 2, 0.955),
                xycoords=("data", "axes fraction"),
                ha="center",
                fontsize=8.2,
                color=theme["text_secondary"],
            )

        # --- stage 1: the donor library, in its real place --------------------
        if stage >= 1:
            faded = stage >= 7
            for row in build.library.itertuples():
                band = build.verbatim[
                    (build.verbatim["year"] >= row.first_year)
                    & (build.verbatim["year"] <= row.last_year)
                ]
                if band.empty:
                    continue
                ax.plot(
                    band["year"],
                    band["count"],
                    color=cycle_colour[row.cycle],
                    linewidth=2.2,
                    alpha=0.40 if faded else 0.95,
                )
                ax.annotate(
                    f"{row.cycle}",
                    xy=((row.first_year + row.last_year) / 2, 0.955),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    fontsize=7.6,
                    color=cycle_colour[row.cycle],
                    alpha=0.45 if faded else 1.0,
                )
            if stage <= 2:
                ax.annotate(
                    f"RGO cycles 12-19: {build.library['n_groups'].sum():,} real groups, "
                    f"largest is 19 with {build.biggest:,}",
                    xy=((lo + hi) / 2, 0.855),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    fontsize=8.2,
                    color=theme["text_secondary"],
                )

        # --- stage 3: the tiling ----------------------------------------------
        if stage >= 3:
            for row in build.cycles.itertuples():
                ax.axvline(
                    row.start_year,
                    color=theme["text_secondary"],
                    linewidth=0.7,
                    linestyle=(0, (3, 3)),
                    alpha=0.7,
                )
            if stage == 3:
                ax.annotate(
                    f"{len(build.cycles)} tiles, each max(2500, N(4015, 300)) days long",
                    xy=((build.window[0] + lo) / 2, 0.855),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    fontsize=8.2,
                    color=theme["text_secondary"],
                )

        widths = build.cycles["end_year"] - build.cycles["start_year"]

        # --- stage 4: the drawn amplitudes, on the panel's scale --------------
        if stage >= 4:
            ax.bar(
                build.cycles["start_year"],
                build.cycles["wanted"] * build.scale,
                width=widths,
                align="edge",
                color=theme["categorical"][3],
                alpha=0.28 if stage >= 6 else 0.55,
                edgecolor=theme["categorical"][3],
                linewidth=0.5,
            )
            if stage == 4:
                ax.annotate(
                    "AR(1) in log amplitude, clipped to [0.15, 1.0]. A bar is the tile's "
                    "target on this panel's scale:\n1.0 means cycle 19's own mean level, so a "
                    "bar reads against the line's average, not its peak.",
                    xy=((build.window[0] + lo) / 2, 0.855),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    fontsize=8.2,
                    color=theme["categorical"][3],
                )

        # --- stage 5: which donor filled which tile ---------------------------
        if stage >= 5:
            for row in build.cycles.itertuples():
                ax.add_patch(
                    plt.Rectangle(
                        (row.start_year, -gutter),
                        row.end_year - row.start_year,
                        gutter * 0.92,
                        facecolor=cycle_colour.get(row.donor_cycle, theme["text_secondary"]),
                        edgecolor=theme["surface"],
                        linewidth=0.4,
                    )
                )
            if stage == 5:
                ax.annotate(
                    "each tile takes a whole real cycle, shifted rigidly -- so its groups"
                    " keep their areas and their lifetimes",
                    xy=((build.window[0] + lo) / 2, 0.855),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    fontsize=8.2,
                    color=theme["text_secondary"],
                )

        # --- stage 6: what survived the thinning ------------------------------
        if stage >= 6:
            ax.bar(
                build.cycles["start_year"],
                build.cycles["n_groups_kept"] * build.scale,
                width=widths,
                align="edge",
                color=theme["categorical"][2],
                alpha=0.72,
                edgecolor=theme["surface"],
                linewidth=0.5,
            )
            if stage == 6:
                ax.annotate(
                    f"{int(build.cycles['n_groups_kept'].sum()):,} groups survive, each tile "
                    f"within {build.worst_miss:.1%} of its target.\nA weaker cycle has fewer "
                    "regions, not smaller ones -- areas and lifetimes are never touched.",
                    xy=((build.window[0] + lo) / 2, 0.855),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    fontsize=8.2,
                    color=theme["categorical"][2],
                )

        # --- stage 7: the world itself ----------------------------------------
        if stage >= 7:
            ax.plot(
                build.annual["year"],
                build.annual["count"],
                color=theme["categorical"][1],
                linewidth=1.5,
            )
            ax.annotate(
                f"the estimand: groups above {build.threshold_msh:.1f} MSH, "
                "the anchor's own completeness floor",
                xy=((build.window[0] + lo) / 2, 0.855),
                xycoords=("data", "axes fraction"),
                ha="center",
                fontsize=8.2,
                color=theme["categorical"][1],
            )

        _stage_header(fig, MACRO_STAGES[stage][2], mode)
        _stage_legend(fig, entries, active=stage, mode=mode)
        caption(fig, _macro_caption(build), mode)
        return fig


def _macro_caption(build: WorldBuild) -> str:
    lo, hi = build.real_span
    return (
        "Truth is resequenced, not simulated: real groups keep their real areas and real "
        f"lifetimes, and only their dates move.  Verbatim span {lo:.0f}-{hi:.0f}; estimand "
        f"at {build.threshold_msh:.1f} MSH."
    )


def micro_frame(window: MicroWindow, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f91: a 60-day window, from group areas to the estimand.

    Two rows in every frame, both present and scaled from stage 0 so nothing
    moves: group area above, daily reference count below.  One y-axis per panel
    -- the house style has no twin scales.
    """
    theme = palette(mode)
    with figure_style(mode):
        fig, (top, bottom) = frame_figure(mode, rects=FRAME_RECT_STACK2)
        thr = window.threshold_msh
        areas = window.tracks["area_msh"]
        top.set_xlim(0, window.n_days)
        # Generous headroom on purpose: the stage text lives at the top of this
        # panel in every frame, and it must never sit on a track.
        top.set_ylim(max(float(areas.min()) * 0.35, 0.3), float(areas.max()) * 10.0)
        top.set_yscale("log")
        top.set_ylabel("group area (MSH)")
        top.set_xticklabels([])
        top.set_title(MICRO_STAGES[stage][2], loc="left")

        bottom.set_xlim(0, window.n_days)
        bottom.set_ylim(0, max(float(window.counts["count"].max()) + 1.6, 2.0))
        bottom.set_xlabel(f"day of the window (starts {window.start_label})")
        bottom.set_ylabel("groups counted")

        # The floor is on the stage from frame one: it is what the sequence is
        # heading towards.
        top.axhline(thr, color=theme["text_secondary"], linestyle=(0, (4, 3)), linewidth=1.2)
        top.annotate(
            f"anchor completeness floor, {thr:.1f} MSH",
            xy=(0.995, thr * 1.3),
            xycoords=("axes fraction", "data"),
            ha="right",
            fontsize=7.8,
            color=theme["text_secondary"],
            # Masked, because the floor line runs through the busiest part of
            # the panel and the label has to stay on it to mean anything.
            bbox={"facecolor": theme["surface"], "edgecolor": "none", "pad": 1.5},
        )

        groups = list(dict.fromkeys(window.tracks["group_id"]))
        if stage == 1:
            groups = [window.first_group]

        if stage >= 1:
            for gid in groups:
                track = window.tracks[window.tracks["group_id"] == gid]
                above = bool((track["area_msh"] > thr).any())
                if stage >= 4:
                    colour = theme["categorical"][0] if above else theme["text_secondary"]
                    alpha = 0.95 if above else 0.26
                else:
                    colour = theme["categorical"][0]
                    alpha = 0.80
                top.plot(
                    track["day"],
                    track["area_msh"],
                    color=colour,
                    linewidth=1.4,
                    marker="o",
                    markersize=2.6,
                    alpha=alpha,
                )

        if stage == 1:
            track = window.tracks[window.tracks["group_id"] == window.first_group]
            top.annotate(
                f"one group: {len(track)} days on the disk, its own area profile each day.\n"
                "Nothing here was drawn from a law -- it is a real group, moved in time.",
                xy=(0.02, 0.95),
                xycoords="axes fraction",
                va="top",
                fontsize=8.2,
                color=theme["text_secondary"],
            )

        if stage == 2:
            spans = window.tracks.groupby("group_id")["day"]
            top.annotate(
                f"{len(groups)} groups in 60 days, each with its own lifetime and "
                "its own daily areas",
                xy=(0.02, 0.95),
                xycoords="axes fraction",
                va="top",
                fontsize=8.2,
                color=theme["text_secondary"],
            )
            del spans

        # --- stage 3: lifetimes and the ceiling they stop at ------------------
        if stage >= 3:
            spans = window.tracks.groupby("group_id")["day"]
            lengths = spans.max() - spans.min() + 1
            top.annotate(
                f"spans here: {int(lengths.min())}-{int(lengths.max())} days, "
                f"median {lengths.median():.0f}.  Nothing longer than one transit of the\n"
                f"visible disk ({TRANSIT_CEILING_DAYS:.1f} d) -- and no visibility model "
                "imposed that; it rode in with the real profiles.",
                xy=(0.02, 0.95),
                xycoords="axes fraction",
                va="top",
                fontsize=8.2,
                color=theme["text_secondary"],
            )

        if stage >= 4:
            top.annotate(
                "strictly above the floor counts; the rest are dimmed",
                xy=(0.995, 0.95),
                xycoords="axes fraction",
                ha="right",
                va="top",
                fontsize=8.2,
                color=theme["categorical"][0],
            )

        # --- stage 5: the estimand ---------------------------------------------
        if stage >= 5:
            bottom.step(
                window.counts["day"],
                window.counts["count"],
                where="mid",
                color=theme["categorical"][1],
                linewidth=1.8,
            )
            bottom.fill_between(
                window.counts["day"],
                0,
                window.counts["count"],
                step="mid",
                color=theme["categorical"][1],
                alpha=0.22,
            )
            bottom.annotate(
                "this series is the estimand: what a fixed reference observer would have "
                "counted, and what every baseline is scored against",
                xy=(0.5, 0.95),
                xycoords="axes fraction",
                ha="center",
                va="top",
                fontsize=8.2,
                color=theme["text_secondary"],
            )

        caption(
            fig,
            "Areas and lifetimes are the record's own. The only thing the generator chose here "
            "is which dates these groups sit on.",
            mode,
        )
        return fig


def minimum_frame(pair: MinimumPair, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f92: the paired grand-minimum contrast, on f90's axes."""
    theme = palette(mode)
    with figure_style(mode):
        fig, (ax,) = frame_figure(mode, rects=MACRO_RECT)
        y_top = max(float(pair.before["count"].max()) * 1.32, 1.0)
        ax.set_xlim(float(pair.before["year"].min()), float(pair.before["year"].max()))
        ax.set_ylim(0.0, y_top)
        ax.set_xlabel("year")
        ax.set_ylabel("groups per day (annual mean)")
        _stage_header(fig, MINIMUM_STAGES[stage][2], mode)

        win_lo, win_hi = pair.window_years
        ax.axvspan(win_lo, win_hi, color=theme["text_secondary"], alpha=0.10, linewidth=0)
        ax.annotate(
            f"{win_lo:.0f}-{win_hi:.0f}",
            xy=((win_lo + win_hi) / 2, y_top * 0.95),
            ha="center",
            fontsize=8,
            color=theme["text_secondary"],
        )

        ax.plot(
            pair.before["year"],
            pair.before["count"],
            color=theme["categorical"][0],
            linewidth=1.5,
            label="S2",
            alpha=1.0 if stage == 0 else 0.45,
        )
        if stage >= 1:
            ax.plot(
                pair.after["year"],
                pair.after["count"],
                color=theme["categorical"][1],
                linewidth=1.5,
                label="S3p, the same world with the minimum imposed",
            )
            # In the band above the panel: inside the window the two curves use
            # every bit of vertical space there is.
            fig.text(
                0.052,
                0.862,
                f"{pair.groups_deleted:,} of {pair.groups_in_window:,} groups inside the window "
                f"deleted whole -- each survives with probability 1/{pair.factor:.0f}.  "
                "Outside it the two worlds are the same world.",
                ha="left",
                va="top",
                fontsize=8.4,
                color=theme["categorical"][1],
            )
        ax.legend(loc="upper right", fontsize=8)
        caption(
            fig,
            "A weaker Sun has fewer regions, not smaller ones: amplitude is set by deleting whole "
            "groups, so areas and lifetimes keep the distribution the record gave them.",
            mode,
        )
        return fig


def _decimal_year(ordinals: np.ndarray) -> np.ndarray:
    """Decimal years from proleptic-Gregorian ordinals, good enough for a panel."""
    import datetime as dt

    ordinals = np.asarray(ordinals, dtype=np.int64)
    years = np.array([dt.date.fromordinal(int(o)).year for o in ordinals])
    starts = np.array([dt.date(int(y), 1, 1).toordinal() for y in years])
    leap = (years % 4 == 0) & ((years % 100 != 0) | (years % 400 == 0))
    lengths = np.where(leap, 366, 365)
    return years + (ordinals - starts) / lengths


def annual_mean(counts: pd.Series) -> pd.DataFrame:
    """Annual mean of a daily series indexed by ordinal, as ``year, count``."""
    import datetime as dt

    years = np.array([dt.date.fromordinal(int(o)).year for o in counts.index.to_numpy()])
    frame = pd.DataFrame({"year": years, "count": counts.to_numpy(dtype=float)})
    return frame.groupby("year", as_index=False)["count"].mean()
