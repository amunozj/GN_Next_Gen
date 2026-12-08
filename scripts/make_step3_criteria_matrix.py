#!/usr/bin/env python
"""f82-f84 -- Step 3's acceptance card, turned on every method in the benchmark.

f51 scores ``NetCal`` against the thirteen bars Step 3 declared.  All thirteen
methods were fitted on the identical 51 worlds and scored by the same scorer, so
the same card can be read for every one of them, with no refit: this script does
that and draws it three ways.

* ``f82_criteria_matrix``  -- the whole card as one grid, for 02 section 9.
* ``f83_criteria_spec``    -- the spec's seven numeric criteria, panel by panel.
* ``f84_criteria_plan``    -- the plan's four (A14, A15, A16, A18).
* ``f85_criteria_ratio_bars`` -- all eleven as bars on one shared ratio axis.

The two runtime criteria are absent from all three: only ``NetCal``'s ``meta.json``
records ``stage_seconds``, so no other method can be timed from committed output.

**The bars were written for Step 3 and the published methods never agreed to them**,
and two of them are a published method's own score.  This is a description of where
each method sits on Step 3's card, not a verdict on any method but Step 3's.

Usage::

    python scripts/make_step3_criteria_matrix.py
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gn_next_gen.benchmark.criteria import (
    CRITERIA,
    CRITERIA_BY_KEY,
    DEFINES_BAR,
    FAIL,
    NO_ESTIMATE,
    NOT_APPLICABLE,
    PASS,
    PLAN_KEYS,
    SCORED_METHODS,
    SPEC_KEYS,
    TRANSFERABLE,
    score_criteria,
    tally,
)
from gn_next_gen.paths import DOCS
from gn_next_gen.viz.style import caption, figure_style, save_both_modes

OUT = DOCS / "results" / "figures" / "step-3"
DATA = DOCS / "results" / "data"

#: Shown top to bottom, Step 3's two arms set apart from the published seven and
#: the four floors.
ROW_ORDER: tuple[str, ...] = SCORED_METHODS

#: The word that goes in a cell carrying no ratio.
BLANK_WORDS = {
    NOT_APPLICABLE: "n/a",
    NO_ESTIMATE: "none",
    DEFINES_BAR: "=bar",
}


def status_color(status: str, theme: dict, ratio: float = float("nan")) -> tuple[str, float]:
    """Colour and alpha for a cell.  Alpha carries how far from the bar it sits."""
    if status == PASS:
        color = theme["categorical"][2]
    elif status == FAIL:
        color = theme["categorical"][7]
    elif status == DEFINES_BAR:
        color = theme["categorical"][3]
    else:
        return theme["grid"], 0.30
    if not np.isfinite(ratio) or ratio <= 0:
        return color, 1.0
    # A cell twice (or half) the bar is fully saturated; a near-miss is pale.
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


def format_measured(measured: float, unit: str) -> str:
    if not np.isfinite(measured):
        return ""
    return f"{measured:.3g}{unit}"


# --- f82: the whole card ----------------------------------------------------


def build_matrix(card: pd.DataFrame, mode: str) -> plt.Figure:
    keys = [c.key for c in TRANSFERABLE]
    with figure_style(mode) as theme:
        fig, ax = plt.subplots(figsize=(11.0, 6.4))
        for row, method in enumerate(ROW_ORDER):
            for col, key in enumerate(keys):
                cell = card[(card["method"] == method) & (card["key"] == key)]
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
                        linewidth=1.4,
                    )
                )
                if cell["status"] in BLANK_WORDS and cell["status"] != DEFINES_BAR:
                    text, weight = BLANK_WORDS[cell["status"]], "normal"
                    color_text = theme["text_secondary"]
                elif cell["status"] == DEFINES_BAR:
                    text, weight = BLANK_WORDS[DEFINES_BAR], "bold"
                    color_text = theme["text_primary"]
                else:
                    text = format_ratio(cell["ratio"])
                    weight = "bold" if method.startswith("NetCal") else "normal"
                    # On light, a saturated cell needs the pale surface colour to
                    # stay legible; on dark the primary text colour already is pale.
                    color_text = theme["text_primary"]
                    if mode == "light" and alpha >= 0.6:
                        color_text = theme["surface"]
                ax.text(
                    col,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    weight=weight,
                    color=color_text,
                )

        ax.set_xlim(-0.5, len(keys) - 0.5)
        ax.set_ylim(len(ROW_ORDER) - 0.5, -0.5)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([CRITERIA_BY_KEY[k].short for k in keys], fontsize=8)
        ax.set_yticks(range(len(ROW_ORDER)))
        ax.set_yticklabels(ROW_ORDER, fontsize=8.5)
        for label in ax.get_yticklabels():
            if label.get_text().startswith("NetCal"):
                label.set_fontweight("bold")
        ax.xaxis.set_ticks_position("top")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(visible=False)
        ax.set_title(
            "Step 3's acceptance card, read for every method: measured ÷ bar, >1 is a miss",
            fontsize=10,
            loc="left",
            pad=38,
        )

        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["categorical"][2], alpha=0.8),
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["categorical"][7], alpha=0.8),
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["categorical"][3], alpha=0.8),
            plt.Rectangle((0, 0), 1, 1, facecolor=theme["grid"], alpha=0.30),
        ]
        ax.legend(
            handles,
            [
                "clears its bar",
                "misses it",
                "defines this bar (a tautology, not a pass)",
                "no ratio: n/a = cannot be asked, none = asked, no answer",
            ],
            loc="upper left",
            bbox_to_anchor=(0.0, -0.04),
            ncol=2,
            frameon=False,
            fontsize=7.6,
            handlelength=1.2,
        )
        caption(
            fig,
            "Deeper colour is further from the bar. No method clears the whole card, "
            "and the blanks are informative: the five chained methods return no "
            "Maunder estimate because they never reach the window.",
            mode,
        )
        return fig


# --- f85: the whole card as bars on one shared ratio axis -------------------

#: Clipped like f51, so a 26x miss does not flatten everything else. The ceiling
#: is well inside the axis limit so that no bar reaches the value gutter.
RATIO_CLIP = (0.025, 6.0)
RATIO_LIMITS = (0.02, 16.0)


def build_ratio_panels(card: pd.DataFrame, mode: str) -> plt.Figure:
    """Every criterion as bars of measured-divided-by-bar, on one axis.

    f83 and f84 draw each criterion in its own units, which is what you want to
    read a criterion.  This draws all eleven on the *same* ratio axis, which is
    what you want to compare them: a bar twice the length of another is twice as
    far from its own bar, whatever the two criteria measure.
    """
    keys = [c.key for c in TRANSFERABLE]
    ncols, nrows = 4, 3
    rows = list(ROW_ORDER)[::-1]
    positions = np.arange(len(rows))

    with figure_style(mode) as theme:
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(13.2, 9.6), squeeze=False, sharex=True, sharey=True
        )
        flat = axes.ravel()

        for index, key in enumerate(keys):
            ax = flat[index]
            criterion = CRITERIA_BY_KEY[key]
            for y, method in enumerate(rows):
                cell = card[(card["method"] == method) & (card["key"] == key)]
                if cell.empty:
                    continue
                cell = cell.iloc[0]
                if not np.isfinite(cell["ratio"]):
                    ax.annotate(
                        BLANK_WORDS.get(cell["status"], ""),
                        xy=(RATIO_LIMITS[0] * 1.6, y),
                        ha="left",
                        va="center",
                        fontsize=6.6,
                        color=theme["text_secondary"],
                    )
                    continue
                color, alpha = status_color(cell["status"], theme, cell["ratio"])
                drawn = float(np.clip(cell["ratio"], *RATIO_CLIP))
                ax.barh(y, drawn, height=0.66, color=color, alpha=alpha)
                ax.annotate(
                    format_ratio(cell["ratio"])
                    + (" = bar" if cell["status"] == DEFINES_BAR else ""),
                    xy=(1.0, y),
                    xycoords=("axes fraction", "data"),
                    xytext=(-3, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=6.6,
                    color=theme["text_secondary"],
                )

            ax.axvline(1.0, color=theme["text_primary"], linewidth=1.2, linestyle=(0, (4, 3)))
            ax.set_xscale("log")
            ax.set_xlim(*RATIO_LIMITS)
            ax.set_ylim(-0.7, len(rows) - 0.2)
            ax.set_yticks(positions)
            ax.set_yticklabels(rows, fontsize=7.6)
            for label in ax.get_yticklabels():
                if label.get_text().startswith("NetCal"):
                    label.set_fontweight("bold")
            ax.set_title(criterion.short.replace("\n", " "), fontsize=8.8, loc="left")
            ax.grid(axis="y", visible=False)
            if index == 0:
                ax.annotate(
                    "the bar",
                    xy=(1.0, len(rows) - 0.35),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=theme["text_primary"],
                )

        for ax in flat[len(keys) :]:
            ax.set_visible(False)
        for ax in flat[: len(keys)]:
            if not ax.get_subplotspec().is_last_row() and (
                flat[: len(keys)].tolist().index(ax) + ncols < len(keys)
            ):
                continue
            ax.set_xlabel("measured \u00f7 bar", fontsize=8)

        fig.suptitle(
            "The whole card as bars: every criterion on one ratio axis, >1 is a miss",
            fontsize=10,
            x=0.012,
            ha="left",
        )
        caption(
            fig,
            "Longer is worse, and lengths compare across panels because the axis is "
            "shared. Ratios are clipped at 6x, with the true value beside each bar; "
            "a greyed row carries no ratio.",
            mode,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 0.96))
        return fig


# --- f83 / f84: criterion by criterion --------------------------------------


def build_panels(card: pd.DataFrame, keys: tuple[str, ...], title: str, mode: str) -> plt.Figure:
    ncols = 4
    nrows = int(np.ceil(len(keys) / ncols))
    with figure_style(mode) as theme:
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(12.6, 3.3 * nrows + 0.6), squeeze=False, sharey=True
        )
        flat = axes.ravel()
        rows = list(ROW_ORDER)[::-1]
        positions = np.arange(len(rows))

        for index, key in enumerate(keys):
            ax = flat[index]
            criterion = CRITERIA_BY_KEY[key]
            values, colors, alphas, labels = [], [], [], []
            for method in rows:
                cell = card[(card["method"] == method) & (card["key"] == key)]
                cell = cell.iloc[0] if not cell.empty else None
                if cell is None or not np.isfinite(cell["measured"]):
                    values.append(np.nan)
                    colors.append(theme["grid"])
                    alphas.append(0.3)
                    labels.append(BLANK_WORDS.get(cell["status"], "") if cell is not None else "")
                    continue
                color, alpha = status_color(cell["status"], theme, cell["ratio"])
                values.append(float(cell["measured"]))
                colors.append(color)
                alphas.append(alpha)
                labels.append(
                    format_measured(cell["measured"], criterion.unit)
                    + (" = bar" if cell["status"] == DEFINES_BAR else "")
                )

            drawn = np.array([0.0 if not np.isfinite(v) else v for v in values])
            log = key == "a15_maunder"
            if log:
                drawn = np.where(drawn > 0, drawn, np.nan)
            bars = ax.barh(positions, drawn, height=0.68, color=colors)
            for patch, alpha in zip(bars, alphas, strict=True):
                patch.set_alpha(alpha)
            if log:
                ax.set_xscale("log")

            ax.axvline(
                criterion.bar,
                color=theme["text_primary"],
                linewidth=1.2,
                linestyle=(0, (4, 3)),
            )
            finite = [v for v in values if np.isfinite(v)]
            top = max(finite + [criterion.bar]) if finite else criterion.bar
            if log:
                ax.set_xlim(0.2, top * 6.0)
            else:
                ax.set_xlim(0, top * 1.62)
            ax.annotate(
                f"bar {criterion.bar:g}{criterion.unit}",
                xy=(criterion.bar, len(rows) - 0.3),
                ha="center",
                va="bottom",
                fontsize=7,
                color=theme["text_primary"],
            )
            # Values go in a right-hand gutter rather than at each bar's end: at a
            # bar of 0.1 the short bars all end on the bar line, and a label there
            # reads as if it belonged to the line.
            for y, text in enumerate(labels):
                if not text:
                    continue
                ax.annotate(
                    text,
                    xy=(1.0, y),
                    xycoords=("axes fraction", "data"),
                    xytext=(-3, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=6.8,
                    color=theme["text_secondary"],
                )
            ax.set_title(criterion.panel_label, fontsize=8.5, loc="left")
            ax.set_yticks(positions)
            ax.set_yticklabels(rows, fontsize=8)
            for label in ax.get_yticklabels():
                if label.get_text().startswith("NetCal"):
                    label.set_fontweight("bold")
            ax.grid(axis="y", visible=False)
            ax.set_ylim(-0.7, len(rows) - 0.1)

        for ax in flat[len(keys) :]:
            ax.set_visible(False)

        fig.suptitle(title, fontsize=10, x=0.012, ha="left")
        caption(
            fig,
            "Each method's own measured value against the dashed bar. A bar "
            "drawn in amber and labelled “= bar” is the method whose own "
            "score defines that threshold; a greyed row returned no number.",
            mode,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 0.96))
        return fig


def main() -> int:
    card = score_criteria(SCORED_METHODS, criteria=CRITERIA)
    DATA.mkdir(parents=True, exist_ok=True)
    out_csv = DATA / "step3_all_method_criteria.csv"
    # The two label columns carry a line break for the figures; a committed CSV is
    # read by people, so flatten them.
    flat = card.assign(
        label=card["label"].str.replace("\n", " ", regex=False),
        panel_label=card["panel_label"].str.replace("\n", " ", regex=False),
    )
    flat.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(card)} rows)")

    counted = tally(card)
    print("\nposed cells, passes and misses per method:")
    print(counted.to_string())

    print("\nthe card, as measured / bar:")
    grid = card[card["key"].isin([c.key for c in TRANSFERABLE])].pivot_table(
        index="method", columns="key", values="ratio", dropna=False
    )
    print(grid.reindex(ROW_ORDER).round(3).to_string())

    written = save_both_modes(lambda mode: build_matrix(card, mode), OUT, "f82_criteria_matrix")
    written += save_both_modes(
        lambda mode: build_panels(
            card, SPEC_KEYS, "The spec's numeric criteria, every method against the bar", mode
        ),
        OUT,
        "f83_criteria_spec",
    )
    written += save_both_modes(
        lambda mode: build_panels(
            card, PLAN_KEYS, "The plan's criteria A14-A18, every method against the bar", mode
        ),
        OUT,
        "f84_criteria_plan",
    )
    written += save_both_modes(
        lambda mode: build_ratio_panels(card, mode), OUT, "f85_criteria_ratio_bars"
    )
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
