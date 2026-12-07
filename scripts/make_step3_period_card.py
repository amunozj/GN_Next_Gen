#!/usr/bin/env python
"""f86-f88 -- the acceptance card cut on connectivity, not on the calendar.

f82-f85 pool every criterion over 1610-2026, which averages two regimes the
project treats as different problems: the years the overlap graph carries the
anchor's scale into, and the years it does not.  This script draws the same
eleven transferable criteria separately on each side of each world's own wall.

* ``f88_world_connectivity`` -- the partition itself.  **Read this first**: it is
  what justifies the split, and it is where the one construction artifact is
  visible.
* ``f86_period_matrix``      -- the card as three grids, one per period.
* ``f87_period_ratio_bars``  -- connected against disconnected-early, criterion by
  criterion, on one shared ratio axis.

Two bars move with the period and the rest do not.  Point error and 90% width
take the best score any *eligible* published method reached in that period;
coverage, A14, A15, A16 and A18 keep their absolute bars.  **A weaker bar is not
a stronger method**: every frontier bar is drawn with its setter's name and that
setter's period coverage, because in the disconnected period the field is two
methods deep.

Usage::

    python scripts/make_step3_period_card.py
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gn_next_gen.benchmark.connectivity import (
    ABSENT,
    ARTIFACT_PERIODS,
    CONNECTED,
    DISCONNECTED_EARLY,
    DISCONNECTED_LATE,
    SCORED_PERIODS,
    first_connected_year,
)
from gn_next_gen.benchmark.criteria import (
    CRITERIA_BY_KEY,
    DEFINES_BAR,
    FAIL,
    FRONTIER,
    NO_BAR,
    NO_ESTIMATE,
    NOT_APPLICABLE,
    PASS,
    SCORED_METHODS,
    THIN,
    TRANSFERABLE,
    load_period_tables,
    score_card_by_period,
    tally_by_period,
)
from gn_next_gen.paths import DOCS
from gn_next_gen.viz.style import caption, figure_style, save_both_modes

OUT = DOCS / "results" / "figures" / "step-3"
DATA = DOCS / "results" / "data"

ROW_ORDER: tuple[str, ...] = SCORED_METHODS
KEYS: tuple[str, ...] = tuple(c.key for c in TRANSFERABLE)

#: The real record's wall, from ``outputs/step3/graph/``: the earliest year with
#: any path to an anchor.  Drawn on f88 as the line the worlds are read against.
REAL_RECORD_WALL = 1774

#: Short titles for the three periods.
PERIOD_TITLES = {
    CONNECTED: "connected",
    DISCONNECTED_EARLY: "disconnected, early",
    DISCONNECTED_LATE: "disconnected, late",
}

BLANK_WORDS = {
    NOT_APPLICABLE: "n/a",
    NO_ESTIMATE: "none",
    NO_BAR: "no bar",
    DEFINES_BAR: "=bar",
    THIN: "thin",
}


def state_colors(theme: dict) -> dict[str, str]:
    """One colour per connectivity state, shared by f88 and the f86 headers."""
    return {
        CONNECTED: theme["categorical"][0],
        DISCONNECTED_EARLY: theme["categorical"][7],
        DISCONNECTED_LATE: theme["categorical"][3],
        ABSENT: theme["grid"],
    }


def status_color(status: str, theme: dict, ratio: float = float("nan")) -> tuple[str, float]:
    """f82's rule, with the two new statuses drawn as the non-verdicts they are."""
    if status == PASS:
        color = theme["categorical"][2]
    elif status == FAIL:
        color = theme["categorical"][7]
    elif status == DEFINES_BAR:
        color = theme["categorical"][3]
    elif status == THIN:
        color = theme["categorical"][5]
        return color, 0.45
    else:
        return theme["grid"], 0.30
    if not np.isfinite(ratio) or ratio <= 0:
        return color, 1.0
    distance = min(abs(np.log10(ratio)) / np.log10(3.0), 1.0)
    return color, float(0.35 + 0.60 * distance)


def format_ratio(ratio: float) -> str:
    if not np.isfinite(ratio):
        return "inf"
    if ratio >= 100:
        return f"{ratio:.0f}"
    if ratio >= 10:
        return f"{ratio:.1f}"
    return f"{ratio:.2f}"


# --- f88: the partition the rest of the card rests on -----------------------


def build_connectivity_map(periods: pd.DataFrame, mode: str) -> plt.Figure:
    """Every pooled world's year axis, shaded by connectivity state.

    One row per world, ordered by its wall, so that the two worlds whose link
    broke 67 years later than the rest separate themselves at the bottom rather
    than hiding in the middle.
    """
    walls = first_connected_year(periods).sort_values(["first_connected", "scenario", "seed"])
    with figure_style(mode) as theme:
        colors = state_colors(theme)
        fig, ax = plt.subplots(figsize=(10.6, 6.2))
        for row, world in enumerate(walls.itertuples(index=False)):
            block = periods[
                (periods["scenario"] == world.scenario) & (periods["seed"] == world.seed)
            ].sort_values("year")
            years = block["year"].to_numpy()
            states = block["state"].to_numpy()
            # One rectangle per contiguous run, so a 370-year row is a handful of
            # patches rather than 370 of them.
            edges = np.flatnonzero(states[1:] != states[:-1]) + 1
            for start, stop in zip(np.r_[0, edges], np.r_[edges, len(states)], strict=True):
                ax.add_patch(
                    plt.Rectangle(
                        (years[start], row - 0.42),
                        years[stop - 1] - years[start] + 1,
                        0.84,
                        facecolor=colors[states[start]],
                        edgecolor="none",
                    )
                )

        ax.axvline(
            REAL_RECORD_WALL,
            color=theme["text_primary"],
            linestyle=(0, (4, 3)),
            linewidth=1.1,
            zorder=5,
        )
        ax.annotate(
            f"the real record's wall, {REAL_RECORD_WALL}",
            xy=(REAL_RECORD_WALL, -1.2),
            xytext=(REAL_RECORD_WALL + 6, -1.2),
            fontsize=8,
            color=theme["text_primary"],
            va="center",
        )
        ax.set_xlim(periods["year"].min() - 2, periods["year"].max() + 2)
        ax.set_ylim(len(walls) - 0.5, -2.0)
        ax.set_yticks(range(len(walls)))
        ax.set_yticklabels(
            [f"{w.scenario} {w.seed}" for w in walls.itertuples(index=False)], fontsize=6.5
        )
        ax.tick_params(length=0)
        ax.grid(visible=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("year")
        ax.set_title(
            "Each benchmark world's own wall: where the overlap graph stops reaching the anchor",
            fontsize=10,
            loc="left",
            pad=10,
        )
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[state])
            for state in (CONNECTED, DISCONNECTED_EARLY, DISCONNECTED_LATE, ABSENT)
        ]
        ax.legend(
            handles,
            [
                "connected: a path to the anchor",
                "disconnected, early: observers, no path",
                "disconnected, late: construction artifact",
                "absent: nobody observed",
            ],
            loc="upper left",
            bbox_to_anchor=(0.0, -0.08),
            ncol=2,
            frameon=False,
            fontsize=7.8,
            handlelength=1.2,
        )
        caption(
            fig,
            "28 of the 30 worlds wall at 1774 as the real record does; two break "
            "the link 67 years later. The amber tail is 2011-2026 in every world: "
            "v1.3 ends at 2010 and KMAS is withheld as the reference areas, so the "
            "surviving SWPC station overlaps nobody. On the real record it is "
            "connected.",
            mode,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        return fig


# --- f86: the card, three grids ---------------------------------------------


def build_period_matrix(card: pd.DataFrame, mode: str) -> plt.Figure:
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(1, len(SCORED_PERIODS), figsize=(15.4, 6.6), sharey=True)
        for ax, period in zip(axes, SCORED_PERIODS, strict=True):
            block = card[card["period"] == period]
            for row, method in enumerate(ROW_ORDER):
                for col, key in enumerate(KEYS):
                    cell = block[(block["method"] == method) & (block["key"] == key)]
                    if cell.empty:
                        continue
                    cell = cell.iloc[0]
                    color, alpha = status_color(cell["status"], theme, cell["ratio"])
                    ax.add_patch(
                        plt.Rectangle(
                            (col - 0.5, row - 0.5),
                            1.0,
                            1.0,
                            facecolor=color,
                            alpha=alpha,
                            edgecolor=theme["surface"],
                            linewidth=1.2,
                        )
                    )
                    if cell["status"] in BLANK_WORDS:
                        text = BLANK_WORDS[cell["status"]]
                        weight = "bold" if cell["status"] == DEFINES_BAR else "normal"
                        color_text = (
                            theme["text_primary"]
                            if cell["status"] in (DEFINES_BAR, THIN)
                            else theme["text_secondary"]
                        )
                    else:
                        text = format_ratio(cell["ratio"])
                        weight = "bold" if method.startswith("NetCal") else "normal"
                        color_text = theme["text_primary"]
                        if mode == "light" and alpha >= 0.6:
                            color_text = theme["surface"]
                    ax.text(
                        col,
                        row,
                        text,
                        ha="center",
                        va="center",
                        fontsize=6.6,
                        weight=weight,
                        color=color_text,
                    )

            ax.set_xlim(-0.5, len(KEYS) - 0.5)
            ax.set_ylim(len(ROW_ORDER) - 0.5, -0.5)
            ax.set_xticks(range(len(KEYS)))
            ax.set_xticklabels([CRITERIA_BY_KEY[key].short for key in KEYS], fontsize=6.4)
            ax.xaxis.set_ticks_position("top")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(visible=False)
            title = PERIOD_TITLES[period]
            if period in ARTIFACT_PERIODS:
                title += "  (artifact)"
            ax.set_title(
                f"{title}\n{_frontier_note(block)}",
                fontsize=8.4,
                loc="left",
                pad=30,
                linespacing=1.6,
            )

        axes[0].set_yticks(range(len(ROW_ORDER)))
        axes[0].set_yticklabels(ROW_ORDER, fontsize=8)
        for label in axes[0].get_yticklabels():
            if label.get_text().startswith("NetCal"):
                label.set_fontweight("bold")

        fig.suptitle(
            "The same eleven criteria, scored separately on each side of the wall: "
            "measured ÷ bar, >1 is a miss",
            fontsize=10,
            x=0.008,
            ha="left",
        )
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["categorical"][2], alpha=0.8),
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["categorical"][7], alpha=0.8),
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["categorical"][3], alpha=0.8),
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["grid"], alpha=0.30),
        ]
        fig.legend(
            handles,
            [
                "clears its bar",
                "misses it",
                "=bar: set this period's frontier bar (a tautology)",
                "no ratio: n/a cannot be asked, none asked and unanswered",
            ],
            loc="lower left",
            bbox_to_anchor=(0.008, 0.055),
            ncol=4,
            frameon=False,
            fontsize=7.4,
            handlelength=1.2,
        )
        caption(
            fig,
            "Two bars move with the period and are named above each panel with "
            "the method that set them; the rest are absolute. The five chained "
            "methods return nothing at all past the wall, so the disconnected "
            "field is GRP and UEA21 — which is why a pass there is a statement "
            "about who showed up, not about accuracy.",
            mode,
        )
        fig.tight_layout(rect=(0, 0.11, 1, 0.94))
        return fig


def _frontier_note(block: pd.DataFrame) -> str:
    """The period's frontier bars, each with its setter and that setter's coverage.

    This is where the weaker-bar warning lives on the figure: a bar is only as
    strong as the field that set it, so the setter's share of the period is
    printed beside the number rather than left to the CSV.
    """
    parts = []
    for criterion in TRANSFERABLE:
        if criterion.bar_kind != FRONTIER:
            continue
        row = block[block["key"] == criterion.key]
        if row.empty:
            continue
        bar = float(row["bar"].iloc[0])
        label = criterion.short.replace("\n", " ")
        if not np.isfinite(bar):
            parts.append(f"{label}: no eligible setter")
            continue
        source = str(row["bar_source"].iloc[0])
        share = float(row["bar_source_coverage"].iloc[0])
        parts.append(f"{label} {bar:.3g} — {source}, {share:.0%} of period")
    return "frontier: " + "\nfrontier: ".join(parts) if parts else ""


# --- f87: the regime change, as bars ----------------------------------------

RATIO_CLIP = (0.03, 6.0)
RATIO_LIMITS = (0.025, 14.0)

#: The two periods f87 contrasts.  The late block is an artifact and is left to
#: f86, where it is labelled as one.
CONTRAST: tuple[str, ...] = (CONNECTED, DISCONNECTED_EARLY)


def _panel_title(card: pd.DataFrame, criterion: object) -> str:
    """The criterion, and for a frontier bar the two bars it is read against.

    ``panel_label`` names the pooled card's setter -- "bar: HoSc98's own score"
    -- which is exactly the attribution this card replaces, so it is not reused.
    """
    if criterion.bar_kind != FRONTIER:
        base = criterion.panel_label.replace("\n", " ")
        return f"{base}  (bar {criterion.bar:.3g}{criterion.unit})"
    # `panel_label` names the pooled setter, so the frontier panels use the plain
    # label and state their two bars underneath.
    base = criterion.label.replace("\n", " ")
    short = {CONNECTED: "conn.", DISCONNECTED_EARLY: "early"}
    bars = []
    for period in CONTRAST:
        row = card[(card["period"] == period) & (card["key"] == criterion.key)]
        if row.empty:
            continue
        bar = float(row["bar"].iloc[0])
        source = str(row["bar_source"].iloc[0]) or "none"
        bars.append(f"{short[period]} {bar:.3g} ({source})")
    return f"{base}\nbars: " + " · ".join(bars)


def build_period_ratio_bars(card: pd.DataFrame, mode: str) -> plt.Figure:
    """Each criterion as measured-divided-by-bar, connected beside disconnected.

    The pair is the point: a bar that grows crossing the wall is a method that
    degrades where the network breaks, whatever its pooled number said.
    """
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(4, 3, figsize=(11.3, 12.5))
        flat = axes.ravel()
        offsets = {CONNECTED: -0.21, DISCONNECTED_EARLY: 0.21}
        hatches = {CONNECTED: None, DISCONNECTED_EARLY: "//"}

        for ax, key in zip(flat, KEYS, strict=False):
            criterion = CRITERIA_BY_KEY[key]
            for period in CONTRAST:
                block = card[(card["period"] == period) & (card["key"] == key)]
                lookup = block.set_index("method")
                for row, method in enumerate(ROW_ORDER):
                    if method not in lookup.index:
                        continue
                    cell = lookup.loc[method]
                    ratio = float(cell["ratio"])
                    y = row + offsets[period]
                    if not np.isfinite(ratio):
                        ax.text(
                            RATIO_CLIP[0],
                            y,
                            BLANK_WORDS.get(str(cell["status"]), ""),
                            fontsize=5.8,
                            va="center",
                            ha="left",
                            color=theme["text_secondary"],
                        )
                        continue
                    color, alpha = status_color(str(cell["status"]), theme, ratio)
                    drawn = float(np.clip(ratio, *RATIO_CLIP))
                    ax.barh(
                        y,
                        drawn - RATIO_LIMITS[0],
                        left=RATIO_LIMITS[0],
                        height=0.38,
                        color=color,
                        alpha=alpha,
                        hatch=hatches[period],
                        edgecolor=theme["surface"],
                        linewidth=0.4,
                    )
                    ax.annotate(
                        format_ratio(ratio),
                        xy=(1.0, y),
                        xycoords=("axes fraction", "data"),
                        xytext=(-2, 0),
                        textcoords="offset points",
                        fontsize=5.6,
                        va="center",
                        ha="right",
                        color=theme["text_secondary"],
                    )

            ax.axvline(1.0, color=theme["text_primary"], linestyle=(0, (4, 3)), linewidth=1.0)
            ax.set_xscale("log")
            ax.set_xlim(*RATIO_LIMITS)
            ax.set_ylim(len(ROW_ORDER) - 0.5, -0.5)
            ax.set_yticks(range(len(ROW_ORDER)))
            ax.set_yticklabels(ROW_ORDER, fontsize=6.4)
            for label in ax.get_yticklabels():
                if label.get_text().startswith("NetCal"):
                    label.set_fontweight("bold")
            ax.tick_params(axis="x", labelsize=6.4)
            ax.set_title(_panel_title(card, criterion), fontsize=7.2, loc="left")
            ax.grid(visible=True, axis="x", alpha=0.4)

        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["grid"], hatch=hatches[period])
            for period in CONTRAST
        ]
        spare = flat[len(KEYS)]
        spare.set_axis_off()
        spare.legend(
            handles,
            ["connected years", "disconnected years, early"],
            loc="upper left",
            frameon=False,
            fontsize=8.0,
            handlelength=1.6,
        )
        for ax in flat[len(KEYS) + 1 :]:
            ax.set_visible(False)
        fig.suptitle(
            "Every criterion, connected against disconnected: bars past the dashed "
            "line miss, and the axis is logarithmic",
            fontsize=10,
            x=0.008,
            ha="left",
        )
        caption(
            fig,
            "Two bars per method, the hatched one from the disconnected years. "
            "Ratios are clipped at 6x so one 26x miss does not flatten the rest; "
            "the printed number is the true one. The disconnected bars are read "
            "against a frontier bar set by GRP and UEA21 alone.",
            mode,
        )
        fig.tight_layout(rect=(0, 0.02, 1, 0.965))
        return fig


def main() -> int:
    tables = load_period_tables()
    card = score_card_by_period(SCORED_METHODS, tables=tables)

    DATA.mkdir(parents=True, exist_ok=True)
    out_csv = DATA / "step3_period_criteria.csv"
    flat = card.assign(
        label=card["label"].str.replace("\n", " ", regex=False),
        panel_label=card["panel_label"].str.replace("\n", " ", regex=False),
    )
    flat.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(card)} rows)")

    walls = first_connected_year(tables.periods)
    print("\nthe partition, per world:")
    print(
        walls.groupby(["first_connected", "last_connected"])
        .agg(
            worlds=("seed", "size"),
            connected=("n_connected", "mean"),
            early=("n_disconnected_early", "mean"),
            late=("n_disconnected_late", "mean"),
            absent=("n_absent", "mean"),
        )
        .to_string()
    )

    print("\nposed cells, passes and misses per period:")
    print(tally_by_period(card).to_string())

    for period in SCORED_PERIODS:
        block = card[card["period"] == period]
        bars = block.drop_duplicates("key")
        frontier = bars[bars["bar_kind"] == FRONTIER]
        print(f"\n{period}: frontier bars")
        print(frontier[["key", "bar", "bar_source", "bar_source_coverage"]].to_string(index=False))

    written = save_both_modes(
        lambda mode: build_connectivity_map(tables.periods, mode), OUT, "f88_world_connectivity"
    )
    written += save_both_modes(
        lambda mode: build_period_matrix(card, mode), OUT, "f86_period_matrix"
    )
    written += save_both_modes(
        lambda mode: build_period_ratio_bars(card, mode), OUT, "f87_period_ratio_bars"
    )
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
