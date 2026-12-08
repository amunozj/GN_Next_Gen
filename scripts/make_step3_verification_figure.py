#!/usr/bin/env python
"""f51 -- the Step 3 acceptance scorecard, as a figure rather than a table.

A verification report's central claim is "which criteria were met", and a table of
thirteen rows hides the shape of the answer: Step 3's misses are not scattered, they
are concentrated in the two quantitative bars derived from the published methods and
in the three arms that were never run.  Drawn as measured-against-bar on a shared
ratio axis, that pattern is visible in one glance.

Every number comes from a committed CSV or from a file under ``outputs/``:

* ``outputs/step2/scores/headline.csv`` -- pooled point error, coverage, width
* ``outputs/step2/scores/floors.csv``   -- the win fraction against ``naive-median``
* ``outputs/step2/scores/scores.csv``   -- the paired A18 comparison, A15, A21
* ``outputs/step2/scores/case_study_observers.csv`` -- A16
* ``outputs/step2/baselines/*/*/*_series.parquet`` and the worlds' observations -- A14
* ``outputs/step3/graph/diagnostics.parquet``, ``outputs/step3/runs/*/`` -- the rest

Usage::

    python scripts/make_step3_verification_figure.py
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gn_next_gen.benchmark.criteria import CRITERIA, score_criteria
from gn_next_gen.paths import DOCS, OUTPUTS
from gn_next_gen.viz.style import caption, figure_style, save_both_modes

STEP3 = OUTPUTS / "step3"
OUT = DOCS / "results" / "figures" / "step-3"


def collect() -> pd.DataFrame:
    """One row per quantitative criterion: measured, bar, and which way is better.

    The criteria, their bars and the measured-against-bar rule live in
    :mod:`gn_next_gen.benchmark.criteria`, so that this figure and the all-method
    scorecard (f82-f84) cannot disagree about what a bar is.  This function keeps
    f51's own frame shape and adds the one check that is not a numbered row: that
    no observer is missing from the diagnostics table.
    """
    diagnostics = pd.read_parquet(STEP3 / "graph" / "diagnostics.parquet")
    missing_rows = int(diagnostics["station"].isna().sum() + diagnostics["anchored"].isna().sum())
    assert missing_rows == 0, "the diagnostics table has a station with no row"

    card = score_criteria(["NetCal"], criteria=CRITERIA)
    frame = card[["label", "measured", "bar", "lower_better", "unit", "ratio"]].copy()
    # f51 reads every cell as a number: NetCal is the method the card was written
    # for, so none of the three no-ratio statuses can occur here.
    unscored = card[card["ratio"].isna()]
    assert unscored.empty, f"NetCal has no ratio for {list(unscored['key'])}"
    frame["ratio"] = np.where(
        np.isnan(frame["ratio"]), np.where(frame["measured"] > 0, np.inf, 1.0), frame["ratio"]
    )
    frame["passed"] = frame["ratio"] <= 1.0
    return frame.reset_index(drop=True)


def build(frame: pd.DataFrame, mode: str) -> plt.Figure:
    with figure_style(mode) as theme:
        fig, ax = plt.subplots(figsize=(10.4, 6.4))
        ordered = frame.sort_values("ratio")
        colors = [
            theme["categorical"][2] if ok else theme["categorical"][7] for ok in ordered["passed"]
        ]
        drawn = np.clip(ordered["ratio"].to_numpy(), 0.02, 12.0)
        positions = np.arange(len(ordered))
        ax.barh(positions, drawn, color=colors, alpha=0.88, height=0.68)
        ax.axvline(1.0, color=theme["text_primary"], linewidth=1.2, linestyle=(0, (4, 3)))
        ax.annotate(
            "the bar",
            xy=(1.0, len(ordered) - 0.35),
            ha="center",
            va="bottom",
            fontsize=8,
            color=theme["text_primary"],
        )
        ax.set_yticks(positions)
        ax.set_yticklabels(ordered["label"], fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(0.015, 16)
        ax.set_xlabel("measured ÷ bar  (>1 is a miss, whichever way the criterion runs)")
        ax.set_title(
            "Step 3 acceptance criteria that produced a number, against their own bars",
            fontsize=10,
            loc="left",
        )
        for y, (_, row) in zip(positions, ordered.iterrows(), strict=True):
            value = row["measured"]
            text = f"{value:.3g}{row['unit']} vs {row['bar']:.3g}{row['unit']}"
            end = min(max(row["ratio"], 0.02), 12.0)
            # A passing bar's label is placed inside it, so it can never run across
            # the "the bar" line and read as if the criterion were missed.
            inside = bool(row["passed"])
            ax.annotate(
                text,
                xy=(end / 1.07 if inside else end * 1.12, y),
                ha="right" if inside else "left",
                va="center",
                fontsize=7.5,
                color=theme["surface"] if inside else theme["text_secondary"],
            )
        ax.grid(axis="y", visible=False)
        caption(
            fig,
            "Green clears its bar, red misses it. The two bars derived from the published "
            "methods -- point error and 90% width -- are the widest misses; the four "
            "coverage levels straddle their tolerance.",
            mode,
        )
        return fig


def main() -> int:
    frame = collect()
    print(frame[["label", "measured", "bar", "ratio", "passed"]].to_string(index=False))
    written = save_both_modes(lambda mode: build(frame, mode), OUT, "f51_step3_criteria")
    for path in written:
        print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
