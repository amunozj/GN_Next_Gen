"""How ``NetCal`` and ``NetCal-M`` work, as frames that animate.

Nine sequences and four standalone panels, behind
``docs/results/step-3-01-how-netcal-works.md``.  The shape is
:mod:`gn_next_gen.viz.worldbuild`'s, for its reason: **one builder per
sequence, taking a stage index**, so frames that share a code path cannot
disagree about their axes.  Geometry comes from
:func:`gn_next_gen.viz.style.frame_grid`, so every frame of a sequence is the
same number of pixels with its axes in the same place; flip through them on
consecutive slides and only the new element moves.

Every builder takes plain tables -- the CSVs
``scripts/make_step3_method_figures.py`` commits -- and never a ``NetworkFit``.
That keeps the module importable without JAX, and it keeps the figure and the
number the report quotes reading the same file.

* :func:`pipeline_frame`    -- f101a-j, the ten stages, one lit per frame.
* :func:`pairing_frame`     -- f102a-f, two calendars becoming matched pairs.
* :func:`vector_frame`      -- f103a-f, theta drawn literally.
* :func:`career_frame`      -- f104a-e, a slot becoming a rate.
* :func:`kernel_a_frame`    -- f105a-e, the beta-binomial and its cancellation.
* :func:`kernel_b_frame`    -- f106a-e, the marginalization over the latent count.
* :func:`spline_frame`      -- f109a-d, what ties an isolated observer down.
* :func:`fixedpoint_frame`  -- f110a-d, the outer loop and its guard.
* :func:`covariance_frame`  -- f111a-e, H, G, the sandwich and the ensemble.
* :func:`kernel_split_figure`, :func:`occupancy_figure`,
  :func:`variant_figure`, :func:`convergence_figure` -- f107, f108, f112, f113.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gn_next_gen.viz.style import (
    caption,
    figure_style,
    frame_figure,
    frame_grid,
    palette,
    sequential_colors,
)

#: Frames keep their axes lower than the default so the stage headline sits
#: above the panel rather than on the data.  One rectangle for every sequence
#: that draws on a single panel.
WIDE_RECT = frame_grid(1, 1, top=0.800)
# Left margin widened from the house default: these panels carry station
# labels on the y axis, and a frame saves with bbox=None, so overhang is cut.
WIDE_STACK2 = frame_grid(2, 1, top=0.800, left=0.082)
WIDE_THIRDS = frame_grid(1, 3, top=0.800)
#: Two panels need more left margin than one: the y-label of the left panel
#: sits outside the axes, and a frame is saved with ``bbox=None``, so what
#: hangs off the canvas is simply cut rather than crop-corrected.
WIDE_HALVES = frame_grid(1, 2, top=0.800, left=0.082, wspace=0.095)

# --- the stage tables -------------------------------------------------------
#
# ``(code, slug, headline)`` per frame, declared once so the script, the module
# and the report cannot drift apart.

PIPELINE_STAGES = (
    ("f101a", "the_input", "The stage: one long table of who reported what, on which day"),
    ("f101b", "the_graph", "1. The overlap graph: who may be compared with whom"),
    ("f101c", "the_pairs", "2. The pair table: matched observer-days, collapsed"),
    ("f101d", "the_detection", "3. The detection grid: an acuity becomes a rate"),
    ("f101e", "the_activity", "4. The activity map: a reference count becomes a level"),
    ("f101f", "the_slots", "5. Slots: one acuity per observer-year"),
    ("f101g", "the_vector", "6. The parameter vector the optimizer sees"),
    ("f101h", "the_objective", "7. The objective: four terms, one sum"),
    ("f101i", "the_mode", "8. The mode, inside the activity fixed point"),
    ("f101j", "the_series", "9. The covariance, the ensemble, and the series"),
)

PAIRING_STAGES = (
    ("f102a", "two_calendars", "The stage: two observers, two observing calendars"),
    ("f102b", "the_dilation", "1. A day matches within the tolerance, not only exactly"),
    ("f102c", "the_overlap", "2. Matched days are counted; too few, and there is no edge"),
    ("f102d", "the_rows", "3. Each matched day becomes a pair row"),
    ("f102e", "the_collapse", "4. Identical rows collapse to one with a weight"),
    ("f102f", "the_kappa", "5. A lagged pair is overdispersed, by an autocorrelation at that lag"),
)

VECTOR_STAGES = (
    ("f103a", "the_slices", "The stage: one flat vector, five named slices"),
    ("f103b", "the_thresholds", "1. One base acuity per observer"),
    ("f103c", "the_innovations", "2. One innovation per observer-year, in one run per observer"),
    ("f103d", "the_pins", "3. Three blocks are pinned: nothing in the objective can see them"),
    ("f103e", "the_blocks", "4. What the covariance is taken over"),
    ("f103f", "the_scale", "5. The same vector on the real record: 7,510 entries"),
)

CAREER_STAGES = (
    ("f104a", "the_base", "The stage: one observer's career, and one acuity to start from"),
    ("f104b", "the_walk", "1. The drift walk adds one innovation per year"),
    ("f104c", "the_clip", "2. The acuity clip, and why the grid is padded past it"),
    ("f104d", "the_table", "3. The detection table turns an acuity into a rate"),
    ("f104e", "the_rate", "4. log r, the only thing the pairwise kernels see"),
)

KERNEL_A_STAGES = (
    ("f105a", "the_pair", "The stage: one matched day, two counts"),
    ("f105b", "the_total", "1. Condition on the pair's own total"),
    ("f105c", "the_binomial", "2. At zero lag it is a plain binomial in p = r_a/(r_a+r_b)"),
    ("f105d", "the_overdispersion", "3. A lag decorrelates the two Suns, and widens the kernel"),
    ("f105e", "the_cancellation", "4. The latent level cancels: measured, not asserted"),
)

KERNEL_B_STAGES = (
    (
        "f106a",
        "the_low_pair",
        "The stage: a low-count pair, where the conditional reduction breaks",
    ),
    ("f106b", "the_prior", "1. The latent count's prior, at this slot's activity"),
    ("f106c", "the_posterior", "2. Observer a's count updates it"),
    ("f106d", "the_predictive", "3. Observer b is scored against every latent count"),
    ("f106e", "the_sum", "4. The sum over N is the likelihood Kernel B returns"),
)

SPLINE_STAGES = (
    ("f109a", "the_levels", "The stage: each year's activity, profiled from whoever reported"),
    ("f109b", "the_triples", "1. Only consecutive years make a triple"),
    ("f109c", "the_curvature", "2. The penalty is the squared second difference of log L"),
    ("f109d", "the_weight", "3. The weight is a declared sensitivity, not a constant"),
)

FIXEDPOINT_STAGES = (
    ("f110a", "the_circle", "The stage: three objects, each needing the other two"),
    ("f110b", "the_passes", "1. Each pass fits, then refreshes the activity"),
    ("f110c", "the_guard", "2. A pass that does not improve the objective does not set theta"),
    ("f110d", "the_residue", "3. What the loop leaves behind: the gradient at the end"),
)

COVARIANCE_STAGES = (
    ("f111a", "the_bread", "The stage: H, the curvature at the fitted vector"),
    ("f111b", "the_meat", "1. G, the score variance, from a year-block bootstrap"),
    ("f111c", "the_sandwich", "2. H^-1 G H^-1, and what it inflates"),
    ("f111d", "the_draws", "3. The ensemble is drawn from it"),
    ("f111e", "the_split", "4. Two kinds of uncertainty, and only one averages down"),
)

#: Every frame code, so the renderer knows to save it with ``bbox=None``.
FRAME_CODES = frozenset(
    code
    for table in (
        PIPELINE_STAGES,
        PAIRING_STAGES,
        VECTOR_STAGES,
        CAREER_STAGES,
        KERNEL_A_STAGES,
        KERNEL_B_STAGES,
        SPLINE_STAGES,
        FIXEDPOINT_STAGES,
        COVARIANCE_STAGES,
    )
    for code, _slug, _headline in table
)


# --- shared furniture -------------------------------------------------------


def _header(fig, text: str, mode: str) -> None:
    """The stage headline, in the band above the panel.

    A figure-level text and not an axes title, because a sequence with two
    panels would otherwise centre it over one of them.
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


def _note(fig, text: str, mode: str) -> None:
    """A second line under the headline, for the number the frame is making."""
    fig.text(
        0.052,
        0.884,
        text,
        ha="left",
        va="top",
        fontsize=8.4,
        color=palette(mode)["text_secondary"],
    )


def _blank(ax) -> None:
    """An axis used as a drawing surface rather than as a plot."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _box(ax, x, y, w, h, label, sub, theme, *, active: bool, colour=None):
    """One labelled box of a diagram, drawn faint until its stage arrives."""
    colour = colour or theme["categorical"][0]
    alpha = 1.0 if active else 0.16
    ax.add_patch(
        plt.Rectangle(
            (x, y),
            w,
            h,
            facecolor=colour,
            alpha=alpha * 0.17,
            edgecolor=colour,
            linewidth=1.5 if active else 0.9,
            zorder=2,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.62,
        label,
        ha="center",
        va="center",
        fontsize=8.6,
        weight="semibold",
        color=theme["text_primary"],
        alpha=1.0 if active else 0.3,
        zorder=3,
    )
    if sub:
        ax.text(
            x + w / 2,
            y + h * 0.26,
            sub,
            ha="center",
            va="center",
            fontsize=7.0,
            color=theme["text_secondary"],
            alpha=1.0 if active else 0.3,
            zorder=3,
        )


def _arrow(ax, x0, y0, x1, y1, theme, *, active: bool):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=theme["text_secondary"],
            alpha=1.0 if active else 0.18,
            linewidth=1.1,
            shrinkA=1.0,
            shrinkB=1.0,
        ),
        zorder=1,
    )


def _count(value) -> str:
    """An integer, or ``not recorded`` -- several fields postdate the older runs."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "not recorded"
    return f"{int(value):,}"


def _fmt(value) -> str:
    """A count, in the form a reader scans: 7,510 rather than 7510.0."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "--"
    value = float(value)
    if value >= 1e6:
        return f"{value / 1e6:.1f}M"
    return f"{int(round(value)):,}"


# --- f101: the pipeline, end to end -----------------------------------------


def pipeline_frame(table: pd.DataFrame, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f101: the ten stages, with the one just reached lit.

    ``stage`` runs 0-9 and is cumulative.  The boxes never move: a reader
    flipping the sequence sees the machine fill in, not ten different pictures.
    The sizes under each box are read from ``table``, which the script wrote
    from a real fit's metadata, so no number here is maintained by hand.
    """
    theme = palette(mode)
    rows = table.sort_values("order").reset_index(drop=True)
    ramp = sequential_colors(5, mode)

    with figure_style(mode):
        fig, (ax,) = frame_figure(mode, rects=WIDE_RECT)
        _blank(ax)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 3.4)

        # Two rows of five, left to right then down: ten boxes across a 16:6
        # canvas in one row would be 1.4 in wide and unreadable.
        width, height = 1.76, 0.86
        gap_x, gap_y = 0.22, 0.74
        positions = []
        for index in range(len(rows)):
            row, col = divmod(index, 5)
            x = 0.18 + col * (width + gap_x)
            y = 2.10 - row * (height + gap_y)
            positions.append((x, y))

        for index, row in rows.iterrows():
            x, y = positions[index]
            size = row["toy"]
            real = row["real"]
            if pd.notna(size) and pd.notna(real):
                sub = f"{_fmt(size)}  /  {_fmt(real)}"
            elif pd.notna(size):
                sub = _fmt(size)
            else:
                sub = row["object"]
            _box(
                ax,
                x,
                y,
                width,
                height,
                row["stage"],
                sub,
                theme,
                active=index <= stage,
                colour=ramp[min(index // 2, 4)],
            )
            if index % 5 < 4 and index + 1 < len(rows):
                _arrow(
                    ax,
                    x + width,
                    y + height / 2,
                    x + width + gap_x,
                    y + height / 2,
                    theme,
                    active=index < stage,
                )

        # The wrap, drawn as the path a reader's eye takes: out of the right of
        # box 5, down between the rows, and back to the left of box 6.  A single
        # straight arrow down the right edge would say "stage 5 feeds stage 10",
        # which is not the order these run in.
        if len(rows) > 5:
            x5, y5 = positions[4]
            x6, y6 = positions[5]
            mid = y5 - gap_y / 2
            ax.plot(
                [x5 + width + 0.10, x5 + width + 0.10, x6 - 0.10, x6 - 0.10],
                [y5 + height / 2, mid, mid, y6 + height / 2],
                color=theme["text_secondary"],
                linewidth=1.1,
                alpha=1.0 if stage > 4 else 0.18,
                solid_joinstyle="round",
            )
            _arrow(ax, x6 - 0.10, mid + 0.001, x6 - 0.10, y6 + height / 2, theme, active=stage > 4)

        # What the sizes mean, said once, where it cannot be missed.
        ax.text(
            0.18,
            3.30,
            "under each box: toy network (10 observers)  /  real record (508)",
            fontsize=7.6,
            color=theme["text_secondary"],
            va="top",
        )
        current = rows.iloc[min(stage, len(rows) - 1)]
        ax.text(
            9.82,
            3.30,
            f"{current['object']}",
            fontsize=8.6,
            ha="right",
            va="top",
            color=theme["categorical"][1],
            family="monospace",
        )
        ax.text(
            0.18,
            0.30,
            current["what"],
            fontsize=9.0,
            va="bottom",
            color=theme["text_primary"],
        )

        _header(fig, PIPELINE_STAGES[stage][2], mode)
        caption(
            fig,
            "The ten objects a NetCal fit builds, in order. Every size is read from a fit's own "
            "metadata; a box with no size is a table, not a count.",
            mode,
        )
    return fig


# --- f102: calendars to matched pairs ---------------------------------------


def pairing_frame(
    calendars: pd.DataFrame,
    kappa: pd.DataFrame,
    counts: pd.DataFrame,
    stage: int,
    mode: str = "light",
) -> plt.Figure:
    """One frame of f102: two observing calendars becoming rows of a pair table.

    The top panel is the calendar strip and never changes its axes; the bottom
    one is empty until stage 3, when the pair rows it is about to hold exist.
    """
    theme = palette(mode)
    station_a = int(calendars["station_a"].iloc[0])
    station_b = int(calendars["station_b"].iloc[0])
    tolerance = int(kappa["day_tolerance"].iloc[0])
    a = calendars[calendars["station"] == station_a]
    b = calendars[calendars["station"] == station_b]

    with figure_style(mode):
        fig, (top, bottom) = frame_figure(mode, rects=WIDE_STACK2)
        window = 120
        top.set_xlim(-2, window)
        top.set_ylim(-0.9, 1.9)
        top.set_yticks([0, 1])
        top.set_yticklabels([f"station {station_b}", f"station {station_a}"], fontsize=8)
        top.set_xlabel("day of the strip", fontsize=8)

        colour_a, colour_b = theme["categorical"][0], theme["categorical"][1]
        for frame, y, colour in ((a, 1.0, colour_a), (b, 0.0, colour_b)):
            days = frame["day"].to_numpy()
            inside = days < window
            top.scatter(
                days[inside],
                np.full(inside.sum(), y),
                s=16,
                marker="|",
                color=colour,
                linewidths=1.4,
            )

        days_a = set(int(d) for d in a["day"] if d < window)
        days_b = set(int(d) for d in b["day"] if d < window)
        exact = sorted(days_a & days_b)
        matched = sorted(d for d in days_a if any(abs(d - e) <= tolerance for e in days_b))

        if stage >= 1:
            for day in matched:
                near = min(days_b, key=lambda e: abs(e - day))
                top.plot(
                    [day, near],
                    [1.0, 0.0],
                    color=theme["categorical"][2],
                    linewidth=0.8,
                    alpha=0.75 if day not in exact else 0.35,
                )
            top.text(
                0.5,
                -0.78,
                f"within +/-{tolerance} days: {len(matched)} matches in this strip, "
                f"of which {len(exact)} are the same day",
                fontsize=8,
                color=theme["text_secondary"],
            )
        if stage >= 2:
            overlap = int(calendars["overlap_days"].iloc[0])
            minimum = int(counts["min_overlap_days"].iloc[0])
            top.text(
                0.5,
                1.72,
                f"over the whole record this edge carries {overlap:,} matched days, "
                f"against a minimum of {minimum}",
                fontsize=8,
                color=theme["text_primary"],
            )

        _blank(bottom)
        bottom.set_xlim(0, 10)
        bottom.set_ylim(0, 3)
        if stage >= 3:
            header = ["edge", "year", "y_a", "y_b", "lag", "weight"]
            rows = []
            rng = np.random.default_rng(0)
            for index, day in enumerate(matched[:6]):
                near = min(days_b, key=lambda e: abs(e - day))
                y_a = int(a[a["day"] == day]["groups"].iloc[0])
                y_b = int(b[b["day"] == near]["groups"].iloc[0])
                rows.append([0, 1700 + index // 3, y_a, y_b, near - day, 1])
            del rng
            for column, name in enumerate(header):
                bottom.text(
                    0.6 + column * 1.1,
                    2.55,
                    name,
                    fontsize=8,
                    weight="semibold",
                    color=theme["text_secondary"],
                    family="monospace",
                )
            for line, values in enumerate(rows):
                for column, value in enumerate(values):
                    bottom.text(
                        0.6 + column * 1.1,
                        2.15 - line * 0.33,
                        str(value),
                        fontsize=8,
                        color=theme["text_primary"],
                        family="monospace",
                    )
        if stage >= 4:
            total = int(counts.loc[counts["quantity"] == "pair rows after collapse", "toy"].iloc[0])
            behind = int(counts.loc[counts["quantity"] == "observer-days matched", "toy"].iloc[0])
            real_rows = counts.loc[counts["quantity"] == "pair rows after collapse", "real"].iloc[0]
            real_behind = counts.loc[counts["quantity"] == "observer-days matched", "real"].iloc[0]
            # Under the table, on one line: the right-hand side of the panel
            # belongs to the rho inset from stage 5 on.
            bottom.text(
                0.6,
                0.18,
                f"identical rows collapse:  toy {behind:,} days -> {total:,} rows"
                f"   |   real {_fmt(real_behind)} days -> {_fmt(real_rows)} rows",
                fontsize=8.2,
                color=theme["text_primary"],
                family="monospace",
                va="center",
            )
        if stage >= 5:
            # Clear of the row table, which runs to about x = 0.70 of the figure.
            inset = fig.add_axes((0.745, 0.265, 0.225, 0.270))
            inset.set_facecolor(theme["surface"])
            lags = kappa["lag_days"].to_numpy().astype(int)
            rho = kappa["rho"].to_numpy()
            # A bar, not a line: rho is defined at integer lags only, and a line
            # between them invites reading a continuous function that is not there.
            inset.bar(lags, rho, width=0.55, color=theme["categorical"][3])
            for lag_value, value in zip(lags, rho, strict=True):
                if value >= 1.0:
                    inset.annotate(
                        "plain\nbinomial",
                        (lag_value, 1.0),
                        textcoords="offset points",
                        xytext=(0, 3),
                        ha="center",
                        fontsize=5.8,
                        color=theme["text_secondary"],
                    )
            inset.set_xticks(lags)
            inset.set_xlabel("lag (days)", fontsize=7)
            inset.set_ylabel("rho the fit uses", fontsize=7)
            inset.set_ylim(0, 1.38)
            inset.tick_params(labelsize=6.6)
            inset.set_title(
                "what kappa = kappa0 / (1 - rho) is given",
                fontsize=7.2,
                color=theme["text_secondary"],
            )

        _header(fig, PAIRING_STAGES[stage][2], mode)
        caption(
            fig,
            "Two observers' reports become rows of the pair table. A day matches within the "
            "tolerance, the matched days decide whether there is an edge at all, and the lag "
            "each row carries sets the kernel's overdispersion. The inset is the rho the fit "
            "actually assigns, not the record's autocorrelation: the two differ, and the "
            "report's findings section is about why.",
            mode,
        )
    return fig


def _on_fill(mode: str, theme: dict) -> str:
    """A near-white that reads on the zeta slice in either mode.

    Light mode's surface is the near-white; dark mode's is near-black and would
    vanish on the mid-blue the slice is drawn in, so the text colour is the one
    that is light in each theme rather than the same key in both.
    """
    return theme["surface"] if mode == "light" else theme["text_primary"]


def _runs_of(entries: pd.DataFrame) -> list[tuple[int, int, int]]:
    """``(first, width, station)`` per run of consecutive rows with one station.

    The slots are sorted by ``(station, year)`` in ``build_inputs``, so an
    observer's years are contiguous and a run is exactly one career.  Positions
    are relative to the first row given, which is the start of the slice.
    """
    station = entries["station"].to_numpy()
    if len(station) == 0:
        return []
    boundaries = np.flatnonzero(np.diff(station)) + 1
    starts = np.concatenate([[0], boundaries])
    stops = np.concatenate([boundaries, [len(station)]])
    return [(int(a), int(b - a), int(station[a])) for a, b in zip(starts, stops, strict=True)]


# --- f103: the parameter vector ---------------------------------------------


def vector_frame(
    table: pd.DataFrame, entries: pd.DataFrame | None, stage: int, mode: str = "light"
) -> plt.Figure:
    """One frame of f103: theta drawn as what it is -- one flat array of numbers.

    The bar is the vector, to scale, with each slice in its own colour.  Later
    frames hatch what ``_unpack`` pins and outline the two index sets the
    covariance and the drift spectrum are taken over.
    """
    theme = palette(mode)
    rows = table.copy()
    total = int(rows["toy_total"].iloc[0])
    colours = sequential_colors(5, mode)

    with figure_style(mode):
        fig, (ax,) = frame_figure(mode, rects=WIDE_RECT)
        ax.set_xlim(-total * 0.015, total * 1.015)
        ax.set_ylim(0, 1.06)
        ax.set_yticks([])
        ax.set_xlabel("index into the parameter vector")
        for spine in ("top", "left", "right"):
            ax.spines[spine].set_visible(False)

        # Which slice each stage has earned.  The vector is drawn whole from the
        # first frame, faint, so the bar never changes length.
        shown = {
            0: set(),
            1: {"log_threshold"},
            2: {"log_threshold", "zeta"},
            3: {"log_threshold", "zeta", "log_split", "log_drift_sigma", "log_kappa0"},
            4: {"log_threshold", "zeta", "log_split", "log_drift_sigma", "log_kappa0"},
            5: {"log_threshold", "zeta", "log_split", "log_drift_sigma", "log_kappa0"},
        }[stage]

        start = 0
        for index, row in rows.iterrows():
            width = int(row["toy_width"])
            active = row["block"] in shown or stage == 0
            alpha = 0.92 if row["block"] in shown else 0.18
            ax.add_patch(
                plt.Rectangle(
                    (start, 0.52),
                    width,
                    0.26,
                    facecolor=colours[index],
                    alpha=alpha,
                    edgecolor=theme["surface"],
                    linewidth=0.6,
                )
            )
            # Labels alternate height and lean on a leader line.  Three of the
            # five slices are narrow and adjacent, so a centred label on each
            # ran into its neighbours.
            lit = row["block"] in shown or stage == 0
            label_y = 0.86 + 0.07 * (index % 2)
            anchor = "center"
            offset = start + width / 2
            if index == 0:
                anchor, offset = "left", start
            elif index == len(rows) - 1:
                anchor, offset = "right", start + width
            ax.plot(
                [start + width / 2, offset],
                [0.79, label_y - 0.015],
                color=theme["text_secondary"],
                linewidth=0.7,
                alpha=0.45 if lit else 0.12,
            )
            ax.text(
                offset,
                label_y,
                row["block"],
                ha=anchor,
                va="bottom",
                fontsize=8.2,
                family="monospace",
                color=theme["text_primary"],
                alpha=1.0 if lit else 0.35,
            )
            ax.text(
                start + width / 2,
                0.47,
                f"{width}",
                ha="center",
                va="top",
                fontsize=7.6,
                color=theme["text_secondary"],
                alpha=1.0 if lit else 0.35,
            )
            del active
            start += width

        if stage >= 3:
            # The pinned blocks, hatched where they sit.
            anchor_entry = None
            start = 0
            for _index, row in rows.iterrows():
                width = int(row["toy_width"])
                if int(row["toy_free"]) == 0:
                    ax.add_patch(
                        plt.Rectangle(
                            (start, 0.52),
                            width,
                            0.26,
                            facecolor="none",
                            edgecolor=theme["text_primary"],
                            linewidth=0.9,
                            hatch="////",
                            alpha=0.75,
                        )
                    )
                start += width
            if entries is not None:
                # **The anchor's acuity, pinned on its own.**  The loop above
                # hatches whole slices, and this is one entry inside a slice that
                # is otherwise free -- so without it the frame shows 22 pinned
                # entries and the line beneath it counts 23.  It is found as the
                # ``log_threshold`` entry the level block drops, which is where
                # ``level_block_indices`` drops it, rather than by trusting an
                # anchor row recorded somewhere else.
                thresholds = entries[entries["block"] == "log_threshold"]
                pinned_rows = thresholds.loc[~thresholds["in_level_block"].astype(bool), "index"]
                anchor_entry = int(pinned_rows.iloc[0]) if len(pinned_rows) else None
                for index in pinned_rows:
                    ax.add_patch(
                        plt.Rectangle(
                            (int(index), 0.52),
                            1,
                            0.26,
                            facecolor="none",
                            edgecolor=theme["text_primary"],
                            linewidth=0.9,
                            hatch="////",
                            alpha=0.75,
                        )
                    )
            free = int(rows["toy_free_total"].iloc[0])
            # Kept inside one line's width: the row above it is the zeta note and
            # the row below is the real record, and a wrapped line would run into
            # one of them.
            anchor_note = (
                f" -- two slices, plus the anchor's acuity at index {anchor_entry}"
                if anchor_entry is not None
                else ""
            )
            ax.text(
                0,
                0.150,
                f"hatched: pinned inside _unpack, so nothing in the objective moves them"
                f"{anchor_note}.  {total - free} of {total} entries; {free} are searched.",
                fontsize=8.4,
                color=theme["text_primary"],
                va="top",
            )

        if stage >= 2 and entries is not None and "station" in entries.columns:
            # **The zeta slice is one run per observer, not one pool.**  A flat
            # bar invites the opposite reading -- that the innovations are a
            # network-wide sequence every observer shares -- and the code gives
            # that reading a foothold, because ``log_rate_ratio`` takes a single
            # global ``cumsum`` over the whole slice.  It then subtracts each
            # career's run-start value, so the walk restarts at every boundary
            # drawn here.  What *is* shared is the step scale sigma, which lives
            # in ``log_drift_sigma`` and is pinned.
            runs = _runs_of(entries[entries["block"] == "zeta"])
            widths = rows["toy_width"].to_numpy(dtype=int)
            which = int(np.flatnonzero(rows["block"].to_numpy() == "zeta")[0])
            zeta_start = int(widths[:which].sum())
            for position, (first, width, station) in enumerate(runs):
                left = zeta_start + first
                if position % 2:
                    ax.add_patch(
                        plt.Rectangle(
                            (left, 0.52),
                            width,
                            0.26,
                            facecolor=theme["surface"],
                            alpha=0.17,
                            edgecolor="none",
                        )
                    )
                if position:
                    ax.plot(
                        [left, left],
                        [0.52, 0.78],
                        color=theme["surface"],
                        linewidth=1.0,
                        alpha=0.85,
                    )
                # Narrow runs get the divider but no label: a short career is
                # three or four slots wide here, and a label on one would
                # overprint its neighbour.
                if width >= 6:
                    ax.text(
                        left + width / 2,
                        0.65,
                        str(int(station)),
                        ha="center",
                        va="center",
                        fontsize=6.4,
                        family="monospace",
                        color=_on_fill(mode, theme),
                    )
            ax.text(
                0,
                0.415,
                f"zeta, banded by observer: {len(runs)} runs, each its own walk -- the cumulative "
                f"sum restarts at every boundary, so no observer's innovations reach another's "
                f"acuity",
                fontsize=8.0,
                color=theme["text_secondary"],
                va="top",
            )

        if stage >= 4 and entries is not None:
            # The exact indices, one tick each: the drift block is every
            # observer-year *except* each career's first, so drawing it as a
            # contiguous run would put it in the wrong place and say the wrong
            # thing about which parameters the spectrum sees.
            for column, colour, y in (
                ("in_level_block", theme["categorical"][1], 0.330),
                ("in_drift_block", theme["categorical"][3], 0.280),
            ):
                picked = entries.loc[entries[column].astype(bool), "index"].to_numpy()
                if len(picked):
                    ax.vlines(
                        picked + 0.5,
                        y - 0.022,
                        y + 0.022,
                        color=colour,
                        linewidth=0.9,
                    )
            level = int(entries["in_level_block"].astype(bool).sum())
            drift = int(entries["in_drift_block"].astype(bool).sum())
            ax.text(
                0,
                0.225,
                f"level block, {level} entries (the sandwich is taken over it)   |   "
                f"drift block, {drift} (the spectrum is)   |   "
                f"a career's first slot is in neither, nor is any of the anchor's: "
                f"they carry no innovation",
                fontsize=8.0,
                color=theme["text_secondary"],
                va="top",
            )

        if stage >= 5:
            real_total = int(rows["real_total"].iloc[0])
            parts = "  +  ".join(
                f"{row['block']} {int(row['real_width']):,}" for _, row in rows.iterrows()
            )
            ax.text(
                0,
                0.070,
                f"the real record: {parts}   =   {real_total:,} entries",
                fontsize=8.2,
                color=theme["categorical"][1],
                va="top",
                family="monospace",
            )

        _header(fig, VECTOR_STAGES[stage][2], mode)
        bands = (
            "The bands inside zeta are the observer each innovation belongs to: one private run "
            "per observer, never a sequence they share. "
            if stage >= 2
            else ""
        )
        caption(
            fig,
            "The parameter vector, to scale, on the ten-observer toy network -- 11 stations "
            f"with the anchor. {bands}Three of the five slices are pinned and never move; the "
            "covariance is taken over one subset of what is left and the drift spectrum over "
            "another.",
            mode,
        )
    return fig


# --- f104: a slot becomes a rate --------------------------------------------


def career_frame(
    career: pd.DataFrame, detection: pd.DataFrame, stage: int, mode: str = "light"
) -> plt.Figure:
    """One frame of f104: one observer's acuity becoming the rate the kernels see.

    Left panel is the career in acuity; right panel is the detection table the
    acuity is read through.  Both axes are fixed from the first frame.
    """
    theme = palette(mode)
    years = career["year"].to_numpy()
    station = int(career["station"].iloc[0])

    with figure_style(mode):
        fig, (left, right) = frame_figure(mode, rects=WIDE_HALVES)
        lo = min(career["threshold_msh"].min(), career["true_threshold_msh"].iloc[0]) * 0.55
        hi = max(career["threshold_msh"].max(), career["true_threshold_msh"].iloc[0]) * 1.9
        left.set_xlim(years.min() - 0.6, years.max() + 0.6)
        left.set_ylim(lo, hi)
        left.set_yscale("log")
        left.set_xlabel("year")
        left.set_ylabel("acuity threshold T (MSH)")

        base = np.exp(career["base_log_threshold"].to_numpy())
        left.plot(
            years,
            base,
            color=theme["categorical"][0],
            linewidth=2.0,
            linestyle=(0, (4, 3)),
            label="base acuity, one per observer",
        )
        if stage >= 1:
            left.plot(
                years,
                np.exp(career["unclipped_log_threshold"].to_numpy()),
                color=theme["categorical"][1],
                linewidth=2.4,
                marker="o",
                ms=4,
                label="after the drift walk",
            )
            drift = career["drift"].to_numpy()
            _note(
                fig,
                f"the walk moves this observer's acuity "
                f"{np.exp(drift).min():.2f}x to {np.exp(drift).max():.2f}x over "
                f"{len(years)} years, one innovation per year, scaled by sqrt(gap)",
                mode,
            )
        if stage >= 2:
            for bound, name in (
                (float(career["clip_lo_msh"].iloc[0]), "clip"),
                (float(career["clip_hi_msh"].iloc[0]), "clip"),
            ):
                if lo < bound < hi:
                    left.axhline(
                        bound,
                        color=theme["text_secondary"],
                        linewidth=1.0,
                        linestyle=(0, (2, 3)),
                    )
                    left.annotate(
                        f"acuity {name} at {bound:g} MSH",
                        xy=(years.min(), bound),
                        fontsize=7.6,
                        color=theme["text_secondary"],
                        va="bottom",
                    )
            clipped = int((career["unclipped_log_threshold"] != career["log_threshold"]).sum())
            left.text(
                0.03,
                0.04,
                f"clipped slots on this career: {clipped}\n"
                "outside the *grid* the gradient is zero whatever\n"
                "the clip does, so the grid is padded past it",
                transform=left.transAxes,
                fontsize=7.2,
                color=theme["text_secondary"],
            )
        truth = float(career["true_threshold_msh"].iloc[0])
        left.axhline(truth, color=theme["categorical"][2], linewidth=1.4, alpha=0.8)
        left.annotate(
            f"truth: {truth:.1f} MSH",
            xy=(years.max(), truth),
            fontsize=7.6,
            color=theme["categorical"][2],
            ha="right",
            va="bottom",
        )
        left.legend(loc="upper right", fontsize=7.4, frameon=False)
        left.set_title(f"station {station}", fontsize=9, color=theme["text_secondary"])

        # --- the detection table ------------------------------------------
        grid = detection
        thresholds = np.sort(grid["threshold_msh"].unique())
        activities = np.sort(grid["activity"].unique())
        table = (
            grid.pivot_table(index="threshold_msh", columns="activity", values="k")
            .reindex(index=thresholds, columns=activities)
            .to_numpy()
        )
        right.set_xscale("log")
        right.set_xlabel("acuity threshold T (MSH)")
        right.set_ylabel("k = fraction of reference groups seen")
        right.set_xlim(thresholds.min(), thresholds.max())
        right.set_ylim(0, max(1.05, float(np.nanmax(table)) * 1.05))
        ramp = sequential_colors(min(len(activities), 8), mode)
        picks = np.linspace(0, len(activities) - 1, len(ramp)).astype(int)
        if stage >= 3:
            for colour, column in zip(ramp, picks, strict=True):
                right.plot(
                    thresholds,
                    table[:, column],
                    color=colour,
                    linewidth=1.6,
                    label=f"AL {activities[column]:.2g}",
                )
            right.legend(
                loc="upper right",
                fontsize=6.6,
                frameon=False,
                ncol=2,
                title="activity level",
                title_fontsize=6.8,
            )
            right.scatter(
                career["threshold_msh"],
                career["k"],
                s=28,
                zorder=5,
                color=theme["categorical"][1],
                edgecolor=theme["surface"],
                linewidth=0.6,
                label="this career's slots",
            )
            right.text(
                0.03,
                0.05,
                "one curve per activity level: the same acuity is a\n"
                "different rate in a quiet year and a busy one, which\n"
                "is what the published methods do not condition on.",
                transform=right.transAxes,
                fontsize=7.2,
                color=theme["text_secondary"],
            )
        else:
            right.text(
                0.5,
                0.5,
                "the detection table, next",
                transform=right.transAxes,
                ha="center",
                fontsize=9,
                color=theme["text_secondary"],
                alpha=0.5,
            )
        if stage >= 4:
            twin = right.twinx()
            twin.set_ylim(right.get_ylim())
            twin.set_yticks([])
            right.set_title(
                "log r = log k + log(1+s);  s is pinned at 0, so log r = log k",
                fontsize=8.6,
                color=theme["categorical"][1],
            )

        _header(fig, CAREER_STAGES[stage][2], mode)
        caption(
            fig,
            "One observer's acuity over a career, and the measured table that turns it into a "
            "detection rate. Everything the pairwise kernels see about this observer is the "
            "right-hand panel's y-value.",
            mode,
        )
    return fig


# --- f105: Kernel A, the beta-binomial --------------------------------------


def kernel_a_frame(
    shape: pd.DataFrame, cancellation: pd.DataFrame, stage: int, mode: str = "light"
) -> plt.Figure:
    """One frame of f105: the conditional kernel, and the cancellation under it.

    The left panel is the kernel's own pmf, evaluated by calling
    ``pairwise_loglik_conditional`` once per outcome, so the drawn curve is the
    summed one.  The right panel is the claim the kernel rests on, measured.
    """
    theme = palette(mode)
    total = int(shape["n"].iloc[0])

    with figure_style(mode):
        fig, (left, right) = frame_figure(mode, rects=WIDE_HALVES)
        left.set_xlim(-0.6, total + 0.6)
        left.set_ylim(0, float(shape["mass"].max()) * 1.25)
        left.set_xlabel(f"y_a, the first observer's count, given a total of n = {total}")
        left.set_ylabel("probability")

        if stage == 0:
            left.text(
                0.5,
                0.55,
                f"one matched day:\n\ny_a = 7,  y_b = 5\n\nn = y_a + y_b = {total}",
                transform=left.transAxes,
                ha="center",
                fontsize=11,
                family="monospace",
                color=theme["text_primary"],
            )
        if stage >= 1:
            left.axvline(
                total / 2,
                color=theme["text_secondary"],
                linewidth=1.0,
                linestyle=(0, (2, 3)),
            )
            _note(
                fig,
                "conditioning on n removes the latent daily level exactly:   "
                "y_a | n ~ BetaBinom(n, p, kappa(dt)),   p = r_a / (r_a + r_b),   "
                "kappa = kappa0 / (1 - rho)",
                mode,
            )
        if stage >= 2:
            band = shape[(shape["rho"] == 1.0) & (shape["p"] == 0.5)]
            left.plot(
                band["y_a"],
                band["mass"],
                color=theme["categorical"][0],
                linewidth=2.2,
                marker="o",
                ms=4,
                label="rho = 1 (dt = 0): a plain binomial, p = 0.50",
            )
            band = shape[(shape["rho"] == 1.0) & (shape["p"] == 0.35)]
            left.plot(
                band["y_a"],
                band["mass"],
                color=theme["categorical"][2],
                linewidth=2.0,
                marker="s",
                ms=3.6,
                linestyle=(0, (4, 2)),
                label="rho = 1, p = 0.35: the rate ratio moves the centre",
            )
        if stage >= 3:
            spread = sorted((r for r in shape["rho"].unique() if r < 1.0), reverse=True)
            ramp = sequential_colors(max(len(spread), 2), mode)
            for colour, rho in zip(ramp, spread, strict=False):
                band = shape[(shape["rho"] == rho) & (shape["p"] == 0.5)]
                kappa = float(band["kappa"].iloc[0])
                left.plot(
                    band["y_a"],
                    band["mass"],
                    color=colour,
                    linewidth=1.9,
                    marker="^",
                    ms=3.4,
                    label=f"rho = {rho:.2f},  kappa = {kappa:.1f}",
                )
            left.text(
                0.03,
                0.055,
                "as the lag decorrelates the two Suns the kernel widens:\n"
                "a lag is honestly overdispersed rather than silently equated.",
                transform=left.transAxes,
                fontsize=7.4,
                color=theme["text_secondary"],
            )
        if stage >= 2:
            left.legend(loc="upper left", fontsize=6.8, frameon=False)

        # --- the cancellation ----------------------------------------------
        right.set_xlabel("latent daily level the pair was generated at")
        right.set_ylabel("observer a's share of the pair total")
        levels = cancellation["latent_level"].to_numpy()
        right.set_xscale("log")
        right.set_xlim(levels.min() * 0.6, levels.max() * 1.7)
        right.set_ylim(0.0, 1.0)
        if stage >= 4:
            truth = float(cancellation["p_truth"].iloc[0])
            right.axhline(
                truth,
                color=theme["categorical"][2],
                linewidth=1.6,
                label=f"p = r_a/(r_a+r_b) = {truth:.3f}",
            )
            right.errorbar(
                levels,
                cancellation["mean_share"],
                yerr=cancellation["sd_share"] / np.sqrt(cancellation["n_days"]),
                fmt="o",
                ms=7,
                color=theme["categorical"][0],
                capsize=3,
                label="measured share, +/- 1 se",
            )
            for _, row in cancellation.iterrows():
                right.annotate(
                    f"n_bar = {row['mean_total']:.1f}",
                    xy=(row["latent_level"], row["mean_share"]),
                    fontsize=7.2,
                    xytext=(0, 11),
                    textcoords="offset points",
                    ha="center",
                    color=theme["text_secondary"],
                )
            right.legend(loc="lower right", fontsize=7.4, frameon=False)
            right.text(
                0.03,
                0.08,
                "the level moves 18-fold and the share does not move at all.\n"
                "That is why Kernel A is silent about the level, and why the\n"
                "anchor and not this term is what sets the scale (ADR-003).",
                transform=right.transAxes,
                fontsize=7.6,
                color=theme["text_primary"],
            )
        else:
            right.text(
                0.5,
                0.5,
                "the cancellation, next",
                transform=right.transAxes,
                ha="center",
                fontsize=9,
                color=theme["text_secondary"],
                alpha=0.5,
            )

        _header(fig, KERNEL_A_STAGES[stage][2], mode)
        caption(
            fig,
            "Kernel A is a Bradley-Terry likelihood on each matched pair's own total, so overlap "
            "days are literally match results. The right-hand panel measures the cancellation it "
            "rests on rather than asserting it.",
            mode,
        )
    return fig


# --- f106: Kernel B, the marginalization ------------------------------------


def kernel_b_frame(table: pd.DataFrame, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f106: every intermediate of ``P(y_b | y_a) = sum_N ...``.

    Four distributions over the same latent-count axis, added one per frame.
    The axis never changes, so the reader watches the prior narrow into a
    posterior and then be integrated against observer b's likelihood.
    """
    theme = palette(mode)
    n = table["n_latent"].to_numpy()
    y_a, y_b = int(table["y_a"].iloc[0]), int(table["y_b"].iloc[0])
    station_a, station_b = int(table["station_a"].iloc[0]), int(table["station_b"].iloc[0])

    # Only the part of the axis that carries mass; the library runs to 41 and
    # the interesting range on a low-count pair is the first dozen.
    carried = np.flatnonzero(
        (table["prior"].to_numpy() > 1e-4) | (table["posterior"].to_numpy() > 1e-4)
    )
    top = int(min(len(n) - 1, (carried.max() if len(carried) else 12) + 2))

    with figure_style(mode):
        fig, (ax,) = frame_figure(mode, rects=WIDE_RECT)
        ax.set_xlim(-0.6, top + 0.6)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(np.arange(0, top + 1, 1 if top <= 16 else 2))
        ax.set_xlabel("N, the latent number of groups on the day")
        ax.set_ylabel("probability (each curve to its own maximum)")

        def normed(column):
            values = table[column].to_numpy()[: top + 1]
            peak = values.max()
            return values / peak if peak > 0 else values

        if stage == 0:
            ax.text(
                0.5,
                0.6,
                f"a low-count pair:  station {station_a} reported y_a = {y_a},  "
                f"station {station_b} reported y_b = {y_b}\n\n"
                f"r_a = {float(table['r_a'].iloc[0]):.3f},  "
                f"r_b = {float(table['r_b'].iloc[0]):.3f}   "
                f"-- the regime where the conditional reduction is documented to break",
                transform=ax.transAxes,
                ha="center",
                fontsize=9.6,
                family="monospace",
                color=theme["text_primary"],
            )
        if stage >= 1:
            ax.bar(
                n[: top + 1],
                normed("prior"),
                width=0.72,
                color=theme["categorical"][0],
                alpha=0.55,
                label="P(N | activity): the latent prior, from the reference's own counts",
            )
        if stage >= 2:
            ax.plot(
                n[: top + 1],
                normed("posterior"),
                color=theme["categorical"][1],
                linewidth=2.4,
                marker="o",
                ms=4,
                label=f"P(N | y_a = {y_a}): the prior reweighted by observer a",
            )
        if stage >= 3:
            ax.plot(
                n[: top + 1],
                normed("likelihood_b"),
                color=theme["categorical"][2],
                linewidth=2.0,
                linestyle=(0, (4, 2)),
                marker="s",
                ms=3.6,
                label=f"P(y_b = {y_b} | N): what observer b would have reported",
            )
        if stage >= 4:
            ax.plot(
                n[: top + 1],
                normed("contribution"),
                color=theme["categorical"][3],
                linewidth=2.6,
                label="their product: the summand",
            )
            total = float(table["contribution"].sum())
            ax.text(
                0.985,
                0.47,
                f"sum over N  =  {total:.4f}\nlog  =  {np.log(max(total, 1e-300)):.3f} nats",
                transform=ax.transAxes,
                ha="right",
                fontsize=10,
                family="monospace",
                color=theme["categorical"][3],
            )
            ax.text(
                0.985,
                0.33,
                "Kernel A would have had nothing to say here:\n"
                f"with y_a + y_b = {y_a + y_b}, conditioning on the total\n"
                "throws away almost all of the day.",
                transform=ax.transAxes,
                ha="right",
                fontsize=7.8,
                va="top",
                color=theme["text_secondary"],
            )
        if stage >= 1:
            ax.legend(loc="upper right", fontsize=7.4, frameon=False)

        _header(fig, KERNEL_B_STAGES[stage][2], mode)
        caption(
            fig,
            "Kernel B integrates the latent count out instead of conditioning it away, so it uses "
            "the absolute counts and works where zeros dominate. Each curve is scaled to its own "
            "maximum so four quantities of different size share one axis.",
            mode,
        )
    return fig


# --- f107: NetCal against NetCal-M ------------------------------------------


def kernel_split_figure(
    split: pd.DataFrame, sweep: pd.DataFrame, mode: str = "light"
) -> plt.Figure:
    """What choosing a kernel is worth, and when the choice exists at all.

    Three panels, because the question has three parts: whether the two methods
    differ on an observer, whether the switch fired at all, and what each kernel
    costs the optimizer.
    """
    theme = palette(mode)
    with figure_style(mode):
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.3))
        left, middle, right = axes

        # 1. Per observer, NetCal-M minus NetCal.
        order = split.sort_values("threshold_hybrid")
        y = np.arange(len(order))
        left.barh(
            y,
            order["marginal_minus_hybrid"],
            color=theme["categorical"][1],
            alpha=0.85,
            label="NetCal-M minus NetCal",
        )
        left.barh(
            y,
            order["hybrid_minus_conditional"],
            color=theme["categorical"][3],
            alpha=0.65,
            height=0.45,
            label="NetCal minus Kernel A alone",
        )
        left.axvline(0, color=theme["text_secondary"], linewidth=1.0)
        left.set_yticks(y)
        left.set_yticklabels([f"{int(s)}" for s in order["station"]], fontsize=7)
        left.set_xlabel("difference in log calibration factor")
        left.set_ylabel("station")
        left.set_title("the kernel choice, per observer", fontsize=9.5)
        left.legend(fontsize=7, frameon=False, loc="lower right")

        # 2. When the switch fires at all.
        shares = sweep.pivot_table(
            index=["threshold_hi", "seed"], columns="kernel", values="grad_max"
        ).reset_index()
        meta = sweep.groupby(["threshold_hi", "seed"])["low_share"].first().reset_index()
        shares = shares.merge(meta, on=["threshold_hi", "seed"])
        fired = shares["low_share"] > 0
        middle.scatter(
            shares.loc[~fired, "low_share"],
            np.zeros((~fired).sum()),
            s=46,
            color=theme["text_secondary"],
            alpha=0.55,
            label=f"switch never fires ({(~fired).sum()} worlds)",
        )
        middle.scatter(
            shares.loc[fired, "low_share"],
            np.abs(shares.loc[fired, "hybrid"] - shares.loc[fired, "conditional"]),
            s=56,
            color=theme["categorical"][2],
            label=f"switch fires ({fired.sum()} worlds)",
        )
        middle.set_yscale("symlog", linthresh=1.0, linscale=0.45)
        middle.set_ylim(-0.35, 1e4)
        middle.set_xlabel("share of pair rows below the low-count threshold")
        middle.set_ylabel("|NetCal - Kernel A| in achieved gradient")
        middle.set_title("NetCal is Kernel A until a pair is low-count", fontsize=9.5)
        middle.legend(fontsize=7, frameon=False, loc="upper left")
        middle.text(
            0.03,
            0.42,
            f"in all {(~fired).sum()} worlds where no pair falls below the\n"
            "threshold the two fits are identical to the last digit:\n"
            "the switch is the whole difference between them.\n"
            f"In the {int(fired.sum())} where it fires, it moves the fit in\n"
            "both directions.",
            transform=middle.transAxes,
            fontsize=7.4,
            color=theme["text_primary"],
        )

        # 3. What each kernel costs the optimizer, on this one world.
        names = ["Kernel A\n(conditional)", "NetCal\n(hybrid)", "NetCal-M\n(marginal)"]
        values = [
            float(split["grad_conditional"].iloc[0]),
            float(split["grad_hybrid"].iloc[0]),
            float(split["grad_marginal"].iloc[0]),
        ]
        colours = [theme["categorical"][0], theme["categorical"][1], theme["categorical"][2]]
        right.bar(names, values, color=colours, alpha=0.9)
        right.set_yscale("log")
        right.set_ylabel("max |gradient| at the fitted vector")
        right.set_title("one world, one code state, three kernels", fontsize=9.5)
        for index, value in enumerate(values):
            right.annotate(
                f"{value:,.1f}",
                xy=(index, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=theme["text_primary"],
            )
        right.text(
            0.5,
            0.30,
            "none of the three reaches a mode on this world.\n"
            "The kernel moves the achieved gradient by about\n"
            f"{max(values) / min(values):.0f}x; it does not decide convergence.",
            transform=right.transAxes,
            ha="center",
            va="top",
            fontsize=7.4,
            color=theme["text_primary"],
        )
        for ax in axes:
            ax.tick_params(labelsize=7.6)
        caption(
            fig,
            "Left: on the toy world NetCal-M moves an observer's calibration factor by up to 0.21 "
            "in log, and the low-count switch alone moves it by up to 0.10. Middle: the switch is "
            "the whole difference between the two methods -- where no pair is low-count the fits "
            "are bit-identical. Right: the kernel changes how close the optimizer gets, but none "
            "of the three reaches a mode even on ten observers.",
            mode,
        )
    return fig


# --- f108: the occupancy term -----------------------------------------------


def occupancy_figure(occupancy: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """The fingerprint term, and the measurement that bounds what it can be worth."""
    theme = palette(mode)
    with figure_style(mode):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.3))

        bins = sorted(occupancy["pmf_bin"].unique())
        ramp = sequential_colors(max(len(bins), 2), mode)
        for colour, index in zip(ramp, bins, strict=False):
            band = occupancy[occupancy["pmf_bin"] == index]
            activity = float(band["bin_activity"].iloc[0])
            left.plot(
                band["r"],
                band["p_zero"],
                color=colour,
                linewidth=2.2,
                label=f"bin {index}: activity {activity:.3f}",
            )
        left.set_xlabel("r, the observer's detection rate")
        left.set_ylabel("P(report = 0 | r, activity)")
        left.set_title("the Royle-Nichols curve the term scores against", fontsize=9.5)
        left.legend(
            fontsize=7.4,
            frameon=False,
            title="row of the count prior",
            title_fontsize=7.4,
        )
        pinned = (
            float(occupancy["toy_slots_in_top_bin"].iloc[0])
            if "toy_slots_in_top_bin" in occupancy.columns
            else float("nan")
        )
        left.text(
            0.40,
            0.60,
            "the spotless fraction depends on the rate *and* on how\n"
            "active the Sun was. UEA21 and GRP read the same\n"
            f"statistic without conditioning on the second.\n\n"
            f"These are three rows of the prior, not three slots of the fit:\n"
            f"{pinned:.0%} of this world's slots resolve to the top row (f115).",
            transform=left.transAxes,
            fontsize=7.4,
            va="top",
            color=theme["text_primary"],
        )

        if {"dispersion_lo", "dispersion_hi"} <= set(occupancy.columns):
            lo = float(occupancy["dispersion_lo"].iloc[0])
            hi = float(occupancy["dispersion_hi"].iloc[0])
            bins = int(occupancy["dispersion_bins"].iloc[0])
            right.axhspan(lo, hi, color=theme["categorical"][0], alpha=0.22)
            right.axhline(
                1.0,
                color=theme["categorical"][2],
                linewidth=1.8,
                label="Poisson: variance = mean",
            )
            right.set_ylim(min(lo, 0.8) * 0.95, max(hi, 1.2) * 1.05)
            right.set_xlim(0, 1)
            right.set_xticks([])
            right.set_ylabel("variance / mean of the reference's daily counts")
            right.set_title("how much shape information there is to extract", fontsize=9.5)
            right.legend(fontsize=7.4, frameon=False, loc="upper right")
            right.text(
                0.05,
                0.97,
                f"conditioned on activity, the reference's own count\n"
                f"distribution runs {lo:.2f} to {hi:.2f} across {bins} bins.\n\n"
                "Thinning a Poisson gives a Poisson, so the shape of a\n"
                "record's counts carries almost no information about the\n"
                "thinning rate once activity is conditioned on.\n\n"
                "The term is kept at weight 1 (PI, 2026-11-24) and the\n"
                "w-ablation is what measures its actual contribution.",
                transform=right.transAxes,
                fontsize=8,
                color=theme["text_primary"],
                va="top",
            )
        for ax in (left, right):
            ax.tick_params(labelsize=7.6)
        caption(
            fig,
            "The occupancy term written as a likelihood rather than a grid search: the number of "
            "spotless reports against what an observer of that rate would have produced at that "
            "activity. The right-hand panel is the ceiling on what it can contribute.",
            mode,
        )
    return fig


# --- f109: the activity spline penalty --------------------------------------


def spline_frame(
    spline: pd.DataFrame, smoothness: pd.DataFrame | None, stage: int, mode: str = "light"
) -> plt.Figure:
    """One frame of f109: what ties an observer with no usable edge to the record."""
    theme = palette(mode)
    years = spline["year"].to_numpy()

    with figure_style(mode):
        fig, (top, bottom) = frame_figure(mode, rects=WIDE_STACK2)
        top.set_xlim(years.min() - 0.5, years.max() + 0.5)
        log_level = spline["log_level"].to_numpy()
        pad = (np.nanmax(log_level) - np.nanmin(log_level)) * 0.25 + 0.1
        top.set_ylim(np.nanmin(log_level) - pad, np.nanmax(log_level) + pad)
        top.set_ylabel("log L_y")
        top.tick_params(labelbottom=False)

        top.plot(
            years,
            log_level,
            color=theme["categorical"][0],
            linewidth=2.2,
            marker="o",
            ms=4,
        )
        if stage == 0:
            top.text(
                0.03,
                0.08,
                "log L_y = log mean(y_i / r_i) over whoever reported that year.\n"
                "No optimizer, no extra parameter: it is a function of the rates.",
                transform=top.transAxes,
                fontsize=8,
                color=theme["text_primary"],
            )

        second = spline["second_difference"].to_numpy()
        have = np.isfinite(second)
        if stage >= 1:
            for index in np.flatnonzero(have):
                top.axvspan(
                    years[index] - 1,
                    years[index] + 1,
                    color=theme["categorical"][3],
                    alpha=0.10,
                    linewidth=0,
                )
            n_triples = int(spline["n_triples"].iloc[0])
            top.text(
                0.03,
                0.90,
                "log L_y = log mean(y_i / r_i) over whoever reported that year.\n"
                f"{n_triples} triples of *consecutive* years: a second difference taken across a\n"
                "fifty-year gap in the record is not a statement about smoothness.",
                transform=top.transAxes,
                fontsize=8,
                color=theme["text_primary"],
                va="top",
            )

        bottom.set_xlim(top.get_xlim())
        bottom.set_xlabel("year")
        bottom.set_ylabel("2nd difference")
        bottom.axhline(0, color=theme["text_secondary"], linewidth=1.0)
        if stage >= 2:
            bottom.bar(
                years[have],
                second[have],
                color=theme["categorical"][3],
                alpha=0.9,
                width=0.7,
            )
            penalty = float(spline["penalty"].iloc[0])
            weight = float(spline["lambda_penalty"].iloc[0])
            # Headroom first, so the note sits above the bars instead of across them.
            reach = float(np.nanmax(np.abs(second[have]))) if have.any() else 1.0
            bottom.set_ylim(-reach * 1.25, reach * 2.6)
            bottom.text(
                0.03,
                0.96,
                f"penalty = -lambda * sum(second^2) = {penalty:,.2f} nats at lambda = {weight:g}",
                transform=bottom.transAxes,
                fontsize=8.4,
                va="top",
                color=theme["text_primary"],
                family="monospace",
            )
            if stage == 2:
                bottom.text(
                    0.03,
                    0.74,
                    "an isolated observer whose rate is wrong makes its own years step away from\n"
                    "its neighbours', and this is the term that notices.",
                    transform=bottom.transAxes,
                    fontsize=7.8,
                    va="top",
                    color=theme["text_secondary"],
                )
        else:
            bottom.set_ylim(-1, 1)

        if stage >= 3 and smoothness is not None and len(smoothness):
            inset = fig.add_axes((0.655, 0.245, 0.315, 0.30))
            inset.set_facecolor(theme["surface"])
            arms = list(dict.fromkeys(smoothness["arm"]))
            ramp = sequential_colors(max(len(arms), 2), mode)
            for colour, arm in zip(ramp, arms, strict=False):
                band = smoothness[smoothness["arm"] == arm].sort_values("year")
                band = band[(band["year"] >= 1640) & (band["year"] <= 1720)]
                inset.plot(band["year"], band["gn"], color=colour, linewidth=1.5, label=arm)
            inset.set_title(
                "the real record, 1640-1720, under three weights",
                fontsize=7.2,
                color=theme["text_secondary"],
            )
            inset.tick_params(labelsize=6.6)
            inset.legend(fontsize=6.2, frameon=False)
            bottom.text(
                0.03,
                0.74,
                "where the graph is broken this prior is the dominant source of information.\n"
                "It must be stated and tested, not buried.",
                transform=bottom.transAxes,
                fontsize=7.8,
                va="top",
                color=theme["text_primary"],
            )

        _header(fig, SPLINE_STAGES[stage][2], mode)
        caption(
            fig,
            "The smoothness term is what connects observers who never met. It penalizes curvature "
            "in the profiled activity level, across consecutive years only, and its weight is a "
            "declared sensitivity because in a broken graph it is the dominant information.",
            mode,
        )
    return fig


# --- f110: the outer fixed point --------------------------------------------


def fixedpoint_frame(passes: pd.DataFrame, stage: int, mode: str = "light") -> plt.Figure:
    """One frame of f110: the activity fixed point, and what it leaves behind."""
    theme = palette(mode)
    arms = list(dict.fromkeys(passes["arm"]))

    with figure_style(mode):
        fig, (left, right) = frame_figure(mode, rects=WIDE_HALVES)
        _blank(left)
        left.set_xlim(0, 10)
        left.set_ylim(0, 10)

        nodes = (
            ("the detection ratio\nneeds an activity level", 5.0, 8.0, theme["categorical"][0]),
            ("the activity level\ncomes from the series", 8.1, 3.6, theme["categorical"][1]),
            ("the series needs\nthe detection ratio", 1.9, 3.6, theme["categorical"][2]),
        )
        half_w, half_h = 1.72, 0.80
        for label, x, y, colour in nodes:
            _box(
                left,
                x - half_w,
                y - half_h,
                2 * half_w,
                2 * half_h,
                "",
                "",
                theme,
                active=True,
                colour=colour,
            )
            left.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=8.4,
                color=theme["text_primary"],
            )

        # **Curved arcs around the triangle, not chords through it.**  Straight
        # segments between box centres cross in the middle and read as a
        # scribble rather than as a cycle; an arc with a fixed sign goes round.
        centre = (np.mean([n[1] for n in nodes]), np.mean([n[2] for n in nodes]))
        for (_, x0, y0, _), (_, x1, y1, _) in zip(nodes, nodes[1:] + nodes[:1], strict=True):
            # Start and end on each box's edge, along the line to the next box.
            dx, dy = x1 - x0, y1 - y0
            norm = np.hypot(dx, dy)
            scale = min(half_w / max(abs(dx) / norm, 1e-9), half_h / max(abs(dy) / norm, 1e-9))
            sx, sy = x0 + dx / norm * scale * 1.04, y0 + dy / norm * scale * 1.04
            ex, ey = x1 - dx / norm * scale * 1.04, y1 - dy / norm * scale * 1.04
            # Bow away from the centre, so the three arcs form a ring.
            mid = ((sx + ex) / 2, (sy + ey) / 2)
            outward = np.sign((mid[0] - centre[0]) * dy - (mid[1] - centre[1]) * dx) or 1.0
            left.annotate(
                "",
                xy=(ex, ey),
                xytext=(sx, sy),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=theme["text_secondary"],
                    linewidth=1.3,
                    connectionstyle=f"arc3,rad={0.22 * outward:.2f}",
                    shrinkA=0,
                    shrinkB=0,
                ),
            )
        left.text(
            5.0,
            1.15,
            "a fixed point, not a circle: three to five passes settle it,\n"
            "and the loop stops when the activity moves less than 1%.",
            ha="center",
            fontsize=8,
            color=theme["text_secondary"],
        )

        right.set_xlabel("outer pass")
        if stage >= 1:
            ramp = [theme["categorical"][0], theme["categorical"][1]]
            right.set_yscale("log")
            right.set_ylabel("max |change in log activity| over the pass")
            for colour, arm in zip(ramp, arms, strict=False):
                band = passes[(passes["arm"] == arm) & (passes["pass"] != "final")]
                shift = band["max_log_activity_shift"].to_numpy(dtype=float)
                keep = np.isfinite(shift) & (shift > 0)
                right.plot(
                    np.arange(len(shift))[keep],
                    shift[keep],
                    color=colour,
                    linewidth=2.2,
                    marker="o",
                    ms=5,
                    label=arm,
                )
            right.axhline(
                0.01,
                color=theme["text_secondary"],
                linewidth=1.2,
                linestyle=(0, (3, 3)),
            )
            right.annotate(
                "the loop's own stopping rule, 0.01",
                xy=(0.02, 0.011),
                xycoords=("axes fraction", "data"),
                fontsize=7.4,
                color=theme["text_secondary"],
                va="bottom",
            )
            right.legend(fontsize=7.4, frameon=False, loc="upper right")
        else:
            right.set_xticks([])
            right.set_yticks([])
            right.text(
                0.5,
                0.5,
                "the passes, next",
                transform=right.transAxes,
                ha="center",
                fontsize=9,
                color=theme["text_secondary"],
                alpha=0.5,
            )

        if stage >= 2:
            rejected = passes[passes["accepted"] == False]  # noqa: E712
            limited = passes[passes["message"].astype(str).str.contains("ITERATIONS REACHED LIMIT")]
            parts = []
            for arm in arms:
                mine = passes[passes["arm"] == arm]
                parts.append(
                    f"{arm}: {int((mine['accepted'] == False).sum())} rejected, "  # noqa: E712
                    f"{int(mine['message'].astype(str).str.contains('LIMIT').sum())} "
                    "hit the iteration limit"
                )
            del rejected, limited
            right.text(
                0.02,
                0.04,
                "a pass that does not improve the objective does not get to set theta.\n"
                + "\n".join(parts),
                transform=right.transAxes,
                fontsize=7.2,
                color=theme["text_primary"],
            )

        if stage >= 3:
            finals = passes[passes["pass"] == "final"]
            lines = []
            for _, row in finals.iterrows():
                lines.append(f"{row['arm']}:  grad_max = {float(row['grad_max']):,.1f}")
            _note(
                fig,
                "after the last refresh, the gradient the covariance is taken at -- "
                + ";   ".join(lines),
                mode,
            )

        _header(fig, FIXEDPOINT_STAGES[stage][2], mode)
        caption(
            fig,
            "The outer loop alternates a fit with a refresh of the activity estimate. Its last "
            "action is the refresh, not the fit, so the gradient at the end is the number that "
            "says whether the vector the covariance is taken at is a mode.",
            mode,
        )
    return fig


# --- f111: the covariance ---------------------------------------------------


def covariance_frame(
    covariance: pd.DataFrame, uncertainty: pd.DataFrame, stage: int, mode: str = "light"
) -> plt.Figure:
    """One frame of f111: the sandwich, and the interval it ends up producing."""
    theme = palette(mode)
    toy = covariance[covariance["arm"].str.startswith("toy")].iloc[0]
    released = covariance[covariance["arm"].str.contains("released")].iloc[0]

    with figure_style(mode):
        fig, (left, right) = frame_figure(mode, rects=WIDE_HALVES)
        _blank(left)
        left.set_xlim(0, 10)
        left.set_ylim(0, 10)

        pieces = (
            ("H", "the curvature of the\npenalized objective", 0.6, theme["categorical"][0]),
            (
                "G",
                "the score variance, from\na year-block bootstrap",
                3.7,
                theme["categorical"][2],
            ),
            (
                "H^-1 G H^-1",
                "the sandwich: what the\nlikelihood is really worth",
                6.8,
                theme["categorical"][1],
            ),
        )
        for index, (symbol, what, x, colour) in enumerate(pieces):
            active = stage >= index
            _box(left, x, 7.2, 2.7, 2.4, symbol, "", theme, active=active, colour=colour)
            left.text(
                x + 1.35,
                6.85,
                what,
                ha="center",
                va="top",
                fontsize=7.4,
                color=theme["text_secondary"],
                alpha=1.0 if active else 0.3,
            )
            if index < 2:
                _arrow(left, x + 2.7, 8.4, x + 3.1, 8.4, theme, active=stage > index)

        if stage >= 0:
            left.text(
                0.4,
                5.70,
                "a composite likelihood counts the same observer-day in many pairs, so H alone\n"
                "treats dependent terms as independent and is too narrow.  The bootstrap\n"
                "resamples whole calendar years, which keep each day's pairs together.",
                fontsize=7.2,
                color=theme["text_primary"],
                va="top",
            )
        if stage >= 2:
            left.text(
                0.4,
                4.05,
                f"median inflation over the level block\n"
                f"   toy network        {float(toy['median_inflation']):.2f}x\n"
                f"   real record        {float(released['median_inflation']):.2f}x\n"
                f"   real record, weak directions   {_count(released['n_weak_modes'])}",
                fontsize=7.2,
                color=theme["categorical"][1],
                va="top",
                family="monospace",
            )
        if stage >= 3:
            left.text(
                0.4,
                1.95,
                f"the ensemble is drawn from it: "
                f"{_count(toy['n_draws'])} draws on the toy network,\n"
                f"from {_count(toy['n_bootstrap'])} bootstrap resamples "
                f"({_count(released['n_bootstrap'])} on the real record).\n"
                "The priors and the smoothness penalty are held fixed in the bootstrap: "
                "they are\ninformation H has and a resampled score cannot.",
                fontsize=7.2,
                color=theme["text_primary"],
                va="top",
            )

        if stage >= 4 and len(uncertainty):
            band = uncertainty[(uncertainty["year"] >= 1610) & (uncertainty["year"] <= 2010)]
            right.plot(
                band["year"],
                band["sd_factor"],
                color=theme["categorical"][1],
                linewidth=1.5,
                label="from the calibration factors (does not average down)",
            )
            right.plot(
                band["year"],
                band["sd_spread"],
                color=theme["categorical"][2],
                linewidth=1.5,
                label="from observers disagreeing on the day (does)",
            )
            right.set_yscale("log")
            right.set_xlabel("year")
            right.set_ylabel("yearly mean standard deviation")
            right.legend(fontsize=7.2, frameon=False, loc="upper right")
            right.set_title(
                "the released interval, split into its two parts",
                fontsize=9,
                color=theme["text_secondary"],
            )
            right.text(
                0.97,
                0.045,
                "pooling the two as though both averaged down shrinks\n"
                "a yearly interval by up to sqrt(365) ~ 19.",
                transform=right.transAxes,
                fontsize=7.4,
                ha="right",
                va="bottom",
                color=theme["text_primary"],
            )
        else:
            _blank(right)
            right.text(
                0.5,
                0.5,
                "what the ensemble becomes, next",
                transform=right.transAxes,
                ha="center",
                fontsize=9,
                color=theme["text_secondary"],
                alpha=0.5,
            )

        _header(fig, COVARIANCE_STAGES[stage][2], mode)
        caption(
            fig,
            "The Godambe correction and what it produces. The real-record column is the released "
            "run, the only one on disk that carries a sandwich at all; it is an older code state "
            "at mu_sigma = -2.0 and is labelled as one.",
            mode,
        )
    return fig


# --- f112: the arms ---------------------------------------------------------


def variant_figure(variants: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """Every registered variant and drift model, with the flag that selects it."""
    theme = palette(mode)
    kinds = {
        "method": theme["categorical"][0],
        "arm": theme["categorical"][1],
        "drift model": theme["categorical"][2],
        "the null": theme["categorical"][3],
    }
    with figure_style(mode):
        fig, ax = plt.subplots(figsize=(11.6, 4.6))
        _blank(ax)
        ax.set_xlim(0, 10)
        ax.set_ylim(-1.1, len(variants) + 1.0)

        columns = ((0.15, "name"), (1.55, "kind"), (2.95, "what it changes"), (8.15, "flag"))
        for x, label in columns:
            ax.text(
                x,
                len(variants) + 0.55,
                label,
                fontsize=8.4,
                weight="semibold",
                color=theme["text_secondary"],
            )
        ax.plot(
            [0.1, 9.9],
            [len(variants) + 0.35] * 2,
            color=theme["text_secondary"],
            linewidth=0.8,
            alpha=0.5,
        )
        for index, row in variants.iterrows():
            y = len(variants) - 1 - index
            colour = kinds.get(str(row["kind"]), theme["text_secondary"])
            if str(row["in_the_default_fit"]) == "yes":
                ax.add_patch(
                    plt.Rectangle(
                        (0.1, y - 0.22), 9.8, 0.62, facecolor=colour, alpha=0.09, linewidth=0
                    )
                )
            ax.text(
                0.15,
                y,
                str(row["name"]),
                fontsize=9,
                weight="semibold",
                color=colour,
                family="monospace",
            )
            ax.text(1.55, y, str(row["kind"]), fontsize=8, color=theme["text_secondary"])
            ax.text(2.95, y, str(row["what_it_changes"]), fontsize=8, color=theme["text_primary"])
            ax.text(
                8.15,
                y,
                str(row["flag"]),
                fontsize=7.6,
                color=theme["text_secondary"],
                family="monospace",
            )
        ax.text(
            0.15,
            -0.8,
            "shaded: carried by a default run.  An arm is fitted under its own tag, stays out of "
            "headline.csv and never joins the acceptance card.",
            fontsize=7.6,
            color=theme["text_secondary"],
        )
        caption(
            fig,
            "Everything NetCal can be asked to be. Two are methods and are scored; two are arms "
            "that price a choice; five are drift models that differ in what shape an acuity "
            "trajectory may take; one is the null the drift is tested against.",
            mode,
        )
    return fig


# --- f113: where it breaks --------------------------------------------------


def convergence_figure(
    convergence: pd.DataFrame,
    sweep: pd.DataFrame,
    toy_parameters: int,
    mode: str = "light",
) -> plt.Figure:
    """The gradient ladder, and the one thing in it that is exact.

    The achieved gradient scales with the size of the problem, so the toy and
    the real record cannot be read against one shared bar -- which is why
    ``small_scale_arms`` set its own.  What *is* exact is the middle panel:
    ten worlds where NetCal and Kernel A are bit-identical because no pair is
    low-count, and eight where the switch fires and moves the fit both ways.
    """
    theme = palette(mode)
    real = convergence[convergence["scale"].str.startswith("real")]
    toy = convergence[convergence["scale"].str.startswith("toy")]

    with figure_style(mode):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
        left, middle, right = axes

        # 1. Everything on one axis.
        groups = (
            (
                "toy, Kernel A only",
                toy[toy["kernel"] == "conditional"]["grad_max"],
                theme["categorical"][0],
            ),
            (
                "toy, NetCal (no low-count rows)",
                toy[(toy["kernel"] == "hybrid") & (toy["low_share"] == 0)]["grad_max"],
                theme["categorical"][3],
            ),
            (
                "toy, NetCal (low-count rows present)",
                toy[(toy["kernel"] == "hybrid") & (toy["low_share"] > 0)]["grad_max"],
                theme["categorical"][2],
            ),
            ("real record, every arm on disk", real["grad_max"], theme["categorical"][1]),
        )
        for index, (_label, values, colour) in enumerate(groups):
            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values) & (values > 0)]
            if not len(values):
                continue
            jitter = (np.arange(len(values)) % 5 - 2) * 0.045
            left.scatter(
                values,
                np.full(len(values), index) + jitter,
                s=38,
                color=colour,
                alpha=0.85,
            )
            left.annotate(
                f"n = {len(values)}",
                xy=(values.max() * 1.6, index),
                fontsize=7,
                va="center",
                color=theme["text_secondary"],
            )
        left.set_xscale("log")
        left.set_ylim(-0.95, len(groups) - 0.55)
        left.set_yticks(range(len(groups)))
        left.set_yticklabels([label for label, _, _ in groups], fontsize=7.4)
        left.set_xlabel("max |gradient| at the fitted vector")
        left.set_title("the gradient each fit stops at", fontsize=9.5)
        left.text(
            0.02,
            0.02,
            "the gradient scales with the problem, so these rows are not\n"
            "one ladder: the toy carries 191 parameters and the real record\n"
            "7,510. Read each row against itself.",
            transform=left.transAxes,
            fontsize=7.0,
            va="bottom",
            color=theme["text_secondary"],
        )

        # 2. The controlled contrast, world by world.
        wide = sweep.pivot_table(
            index=["threshold_hi", "seed"], columns="kernel", values="grad_max"
        ).reset_index()
        share = sweep.groupby(["threshold_hi", "seed"])["low_share"].first().reset_index()
        wide = wide.merge(share, on=["threshold_hi", "seed"])
        fired = wide["low_share"] > 0
        middle.scatter(
            wide.loc[~fired, "conditional"],
            wide.loc[~fired, "hybrid"],
            s=46,
            color=theme["text_secondary"],
            alpha=0.6,
            label="no low-count pair",
        )
        middle.scatter(
            wide.loc[fired, "conditional"],
            wide.loc[fired, "hybrid"],
            s=62,
            color=theme["categorical"][2],
            label="low-count pairs present",
        )
        values = wide[["conditional", "hybrid"]].to_numpy()
        limits = [float(values.min()) * 0.45, float(values.max()) * 3.0]
        middle.plot(
            limits, limits, color=theme["text_secondary"], linewidth=1.0, linestyle=(0, (3, 3))
        )
        middle.set_xscale("log")
        middle.set_yscale("log")
        middle.set_xlim(*limits)
        middle.set_ylim(*limits)
        middle.set_xlabel("Kernel A alone: gradient reached")
        middle.set_ylabel("NetCal on the same world: gradient reached")
        middle.set_title("same world, same data, one kernel apart", fontsize=9.5)
        off = int((wide.loc[fired, "hybrid"] < wide.loc[fired, "conditional"]).sum())
        middle.legend(fontsize=7, frameon=False, loc="upper left")
        middle.text(
            0.04,
            0.56,
            f"{int((~fired).sum())} worlds on the diagonal, exactly:\n"
            "where the switch never fires the two fits\n"
            "are the same fit.\n\n"
            f"Of the {int(fired.sum())} where it fires, {int(fired.sum()) - off} land\n"
            f"above the line and {off} below.",
            transform=middle.transAxes,
            fontsize=7.4,
            color=theme["text_primary"],
        )

        # 3. The caveat, drawn rather than written.
        real_share = (
            float(real["low_share"].dropna().iloc[0]) if real["low_share"].notna().any() else np.nan
        )
        shares = wide["low_share"].to_numpy()
        ratio = (wide["hybrid"] / wide["conditional"]).to_numpy()
        right.scatter(shares[~fired], ratio[~fired], s=46, color=theme["text_secondary"], alpha=0.6)
        right.scatter(shares[fired], ratio[fired], s=62, color=theme["categorical"][2])
        right.set_yscale("log")
        right.set_xlabel("share of pair rows handed to Kernel B")
        right.set_ylabel("NetCal's gradient / Kernel A's")
        right.axhline(1.0, color=theme["text_secondary"], linewidth=1.0)
        if np.isfinite(real_share):
            right.axvline(
                real_share,
                color=theme["categorical"][1],
                linewidth=1.8,
            )
            right.annotate(
                f"the real record sits here: {real_share:.1%}",
                xy=(real_share, ratio.max()),
                fontsize=7.6,
                rotation=90,
                ha="right",
                va="top",
                color=theme["categorical"][1],
            )
        right.set_title("and what none of it shows", fontsize=9.5)
        real_parameters = real["n_parameters"].dropna()
        real_parameters = int(real_parameters.iloc[0]) if len(real_parameters) else 0
        right.text(
            0.30,
            0.18,
            f"the ratio scatters either side of 1. The real record's\n"
            f"own share is small and it carries {real_parameters:,} parameters\n"
            f"against the toy's {toy_parameters}, so nothing here explains\n"
            "its stall -- only that the switch is not a detail.",
            transform=right.transAxes,
            fontsize=7.4,
            color=theme["text_primary"],
        )
        for ax in axes:
            ax.tick_params(labelsize=7.4)
        caption(
            fig,
            "Middle panel is the exact result: in ten of eighteen toy worlds no pair is low-count "
            "and NetCal is bit-identical to Kernel A, so the switch is the whole difference "
            "between the two methods. Where it fires it moves the fit in both directions. No fit "
            "at any size here reaches a mode -- the toy stops between 1.9 and 2,335, the 33 "
            "real-record arms on disk between 7,619 and 3.3 million.",
            mode,
        )
    return fig


# --- f114: which rho each lag is actually given -----------------------------


def lag_assignment_figure(lag: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """A defect, drawn: the overdispersion each pair lag is handed, against the right one.

    Not a stage of the method.  ``reference_autocorrelation`` fills an array
    indexed by lag with one that starts at lag 1, so every pair is given the
    next lag's correlation and the top lag is given the array's fill value --
    which is the plain-binomial branch.
    """
    theme = palette(mode)
    with figure_style(mode):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.3))

        lags = lag["lag_days"].to_numpy()
        x = np.arange(len(lags))
        width = 0.38
        left.bar(
            x - width / 2,
            lag["rho_correct"],
            width,
            color=theme["categorical"][0],
            label="the record's own autocorrelation at that lag",
        )
        left.bar(
            x + width / 2,
            lag["rho_given"],
            width,
            color=theme["categorical"][2],
            label="what the fit gives the pair",
        )
        for index, row in lag.iterrows():
            if row["is_wrong"]:
                left.annotate(
                    "",
                    xy=(index + width / 2, row["rho_given"]),
                    xytext=(index - width / 2, row["rho_correct"]),
                    arrowprops=dict(arrowstyle="-|>", color=theme["categorical"][3], linewidth=1.3),
                )
        left.set_xticks(x)
        left.set_xticklabels([f"lag {int(v)} d" for v in lags])
        left.set_ylabel("rho used in kappa = kappa0 / (1 - rho)")
        left.set_ylim(0, 1.15)
        left.axhline(1.0, color=theme["text_secondary"], linewidth=1.0, linestyle=(0, (3, 3)))
        left.annotate(
            "rho = 1 takes the plain-binomial branch: no overdispersion at all",
            xy=(len(lags) - 1, 1.02),
            fontsize=7.4,
            ha="right",
            va="bottom",
            color=theme["text_secondary"],
        )
        left.legend(fontsize=7.2, frameon=False, loc="lower left")
        left.set_title("the autocorrelation each lag is handed", fontsize=9.5)

        shares = lag["row_share"].to_numpy()
        wrong = lag["is_wrong"].to_numpy()
        colours = [theme["categorical"][2] if bad else theme["text_secondary"] for bad in wrong]
        right.bar(x, shares * 100, color=colours, width=0.6)
        for index, (share, bad, row) in enumerate(
            zip(shares, wrong, lag.itertuples(), strict=True)
        ):
            right.annotate(
                f"{share * 100:.1f}%\n{int(row.pair_rows):,} rows",
                xy=(index, share * 100),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7.6,
                color=theme["categorical"][2] if bad else theme["text_secondary"],
            )
        right.set_xticks(x)
        right.set_xticklabels([f"lag {int(v)} d" for v in lags])
        right.set_ylabel("share of the real record's pair rows")
        right.set_ylim(0, max(shares) * 118)
        right.set_title("how much of the record it reaches", fontsize=9.5)
        affected = float(lag.loc[lag["is_wrong"], "row_share"].sum())
        simultaneous = float(lag.loc[lag["rho_given"] >= 1.0, "row_share"].sum())
        simultaneous -= float(lag.loc[lag["lag_days"] == 0, "row_share"].sum())
        right.text(
            0.62,
            0.50,
            f"{affected:.1%} of pair rows are given the wrong rho.\n\n"
            f"{simultaneous:.1%} are given rho = 1 and scored as\n"
            "exactly simultaneous -- the +/-2-day assumption\n"
            "this kernel was written to replace.",
            transform=right.transAxes,
            ha="center",
            va="top",
            fontsize=8.4,
            color=theme["text_primary"],
        )
        for ax in (left, right):
            ax.tick_params(labelsize=7.6)
        caption(
            fig,
            "An off-by-one in reference_autocorrelation: autocorrelation returns lags 1..max, and "
            "the array it is copied into is indexed from lag 0. Every pair is given the next lag "
            "up, and the top lag falls back on the fill value of 1.0, which is the plain-binomial "
            "branch. Reported, not fixed: it needs its own plan.",
            mode,
        )
    return fig


# --- the catalogue ----------------------------------------------------------


# --- f115: which row of the count prior each year actually gets --------------


def activity_binning_figure(bins: pd.DataFrame, mode: str = "light") -> plt.Figure:
    """The second defect: an activity-conditional prior that mostly does not condition.

    ``build_inputs`` picks a row of the reference's count pmf by nearest activity
    bin.  The bin centres are quantiles of the reference's *daily* activity and
    stop at 0.354; the fit's own activity comes from the activity map applied to
    yearly mean GN and runs an order of magnitude higher.  Most years therefore
    land on the same top row.
    """
    theme = palette(mode)
    with figure_style(mode):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.3))

        lo = float(bins["bin_lo"].iloc[0])
        hi = float(bins["bin_hi"].iloc[0])
        n_bins = int(bins["n_bins"].iloc[0])

        left.axvspan(
            lo,
            hi,
            color=theme["categorical"][0],
            alpha=0.25,
            label=f"where the {n_bins} prior rows live",
        )
        for row_index, (_, row) in enumerate(bins.iterrows()):
            y = len(bins) - row_index
            left.plot(
                [max(row["activity_lo"], 1e-3), row["activity_hi"]],
                [y, y],
                color=theme["categorical"][1],
                linewidth=5.0,
                solid_capstyle="butt",
                alpha=0.85,
            )
            left.plot(
                [row["activity_median"]],
                [y],
                marker="|",
                ms=14,
                color=theme["text_primary"],
                markeredgewidth=2.0,
            )
            left.text(
                max(row["activity_lo"], 1e-3),
                y + 0.26,
                str(row["scale"]),
                fontsize=7.6,
                color=theme["text_primary"],
            )
        left.axvline(hi, color=theme["categorical"][1], linewidth=1.2, linestyle="--")
        left.set_xscale("log")
        left.set_xlim(8e-4, 20)
        left.set_ylim(0.3, len(bins) + 0.9)
        left.set_yticks([])
        left.set_xlabel("activity level (log scale)")
        left.set_title("the prior's rows, and the activity the fit asks it for", fontsize=9.5)
        left.legend(fontsize=7.4, frameon=False, loc="lower right")
        left.text(
            0.02,
            0.06,
            "bar: full range, tick: median. The dashed line is the top bin centre;\n"
            "everything right of it resolves to that one row.",
            transform=left.transAxes,
            fontsize=7.4,
            color=theme["text_secondary"],
        )

        labels = [str(v) for v in bins["scale"]]
        shares = bins["top_bin_share"].to_numpy(dtype=float) * 100.0
        used = bins["n_bins_used"].to_numpy(dtype=int)
        positions = np.arange(len(labels))
        right.bar(positions, shares, width=0.55, color=theme["categorical"][1])
        for position, share, rows_used in zip(positions, shares, used, strict=True):
            right.annotate(
                f"{share:.0f}%\n{rows_used} of {n_bins} rows used",
                (position, share),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=7.6,
                color=theme["text_primary"],
            )
        right.set_xticks(positions)
        right.set_xticklabels(
            [
                label.replace(" (per year)", "\n(per year)").replace(" (per slot)", "\n(per slot)")
                for label in labels
            ],
            fontsize=7.4,
        )
        right.set_ylim(0, 118)
        right.set_ylabel("share resolving to the top row (%)")
        right.set_title("how often the conditioning does nothing", fontsize=9.5)

        caption(
            fig,
            "The latent-count prior is indexed by nearest activity bin, but the bins are "
            "quantiles of the reference's daily activity and stop at "
            f"{hi:.3f}, while the fit's activity runs an order of magnitude higher. Most of "
            "the record therefore gets one pooled row where the docstring promises an "
            "activity-conditional one. Reported, not fixed: it needs its own plan.",
            mode,
        )
    return fig


def catalogue(tables: dict[str, pd.DataFrame]):
    """``(code, slug, builder)`` for every figure this module draws.

    One list, so the script, the test that checks the script emits its codes,
    and the report's figure block all read the same thing.  ``builder`` takes a
    mode and returns a figure, which is what
    :func:`gn_next_gen.viz.style.save_both_modes` wants.
    """
    entries = []

    def sequence(stages, builder):
        for index, (code, slug, _headline) in enumerate(stages):
            entries.append((code, slug, (lambda mode, i=index, b=builder: b(i, mode))))

    sequence(
        PIPELINE_STAGES,
        lambda stage, mode: pipeline_frame(tables["pipeline"], stage, mode),
    )
    sequence(
        PAIRING_STAGES,
        lambda stage, mode: pairing_frame(
            tables["calendars"], tables["kappa"], tables["graph"], stage, mode
        ),
    )
    sequence(
        VECTOR_STAGES,
        lambda stage, mode: vector_frame(
            tables["vector"], tables.get("vector_entries"), stage, mode
        ),
    )
    sequence(
        CAREER_STAGES,
        lambda stage, mode: career_frame(tables["career"], tables["detection"], stage, mode),
    )
    sequence(
        KERNEL_A_STAGES,
        lambda stage, mode: kernel_a_frame(tables["kernel_a"], tables["cancellation"], stage, mode),
    )
    sequence(
        KERNEL_B_STAGES,
        lambda stage, mode: kernel_b_frame(tables["kernel_b"], stage, mode),
    )
    entries.append(
        (
            "f107",
            "kernel_split",
            lambda mode: kernel_split_figure(tables["kernel_split"], tables["kernel_sweep"], mode),
        )
    )
    entries.append(("f108", "occupancy", lambda mode: occupancy_figure(tables["occupancy"], mode)))
    sequence(
        SPLINE_STAGES,
        lambda stage, mode: spline_frame(tables["spline"], tables.get("smoothness"), stage, mode),
    )
    sequence(
        FIXEDPOINT_STAGES,
        lambda stage, mode: fixedpoint_frame(tables["passes"], stage, mode),
    )
    sequence(
        COVARIANCE_STAGES,
        lambda stage, mode: covariance_frame(
            tables["covariance"], tables["uncertainty"], stage, mode
        ),
    )
    entries.append(("f112", "variants", lambda mode: variant_figure(tables["variants"], mode)))
    entries.append(
        (
            "f113",
            "convergence",
            lambda mode: convergence_figure(
                tables["convergence"],
                tables["kernel_sweep"],
                int(tables["vector"]["toy_total"].iloc[0]),
                mode,
            ),
        )
    )
    if "lag" in tables:
        entries.append(
            ("f114", "lag_assignment", lambda mode: lag_assignment_figure(tables["lag"], mode))
        )
    entries.append(
        ("f115", "activity_binning", lambda mode: activity_binning_figure(tables["bins"], mode))
    )
    return entries


#: Every code this module draws, frames and panels alike, in render order.
ALL_CODES = (
    tuple(
        code
        for table in (
            PIPELINE_STAGES,
            PAIRING_STAGES,
            VECTOR_STAGES,
            CAREER_STAGES,
            KERNEL_A_STAGES,
            KERNEL_B_STAGES,
        )
        for code, _slug, _headline in table
    )
    + ("f107", "f108")
    + tuple(
        code
        for table in (SPLINE_STAGES, FIXEDPOINT_STAGES, COVARIANCE_STAGES)
        for code, _slug, _headline in table
    )
    + ("f112", "f113", "f114")
)
