#!/usr/bin/env python
"""f120-f122 -- the figures behind ``docs/results/step-3-24-the-two-corrections.md``.

* **f120** the 2x2 on the real record: what each defect was worth to the fitted
  level, the thresholds and the clip (``step3_corr_arms.csv``);
* **f121** synthetic recovery under each arm, with its null and the noise-free
  bar (``step3_corr_recovery.csv``, ``step3_corr_noisefree.csv``);
* **f122** the acceptance card across 51 benchmark worlds, corrected against
  defective, paired per world (``step3_corr_card.csv``).

Rendering only.  The CSVs come from ``run_correction_rescore.py``,
``run_step3_correction_recovery.py`` and ``make_correction_table.py``.  Cap it on
a shared machine::

    taskset -c 0-7 python scripts/make_step3_correction_figures.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.style import caption, figure_style, palette, save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"

ARMS = ("A0-neither", "A1-lag", "A2-binning", "A3-both")
LABELS = {
    "A0-neither": "A0\nneither fixed",
    "A1-lag": "A1\nlag only",
    "A2-binning": "A2\nbinning only",
    "A3-both": "A3\nboth fixed",
}


def _arm_colours(theme: dict) -> dict:
    """Defective arms in one hue, corrected in another; the lag axis is the marker."""
    return {
        "A0-neither": theme["categorical"][3],
        "A1-lag": theme["categorical"][3],
        "A2-binning": theme["categorical"][2],
        "A3-both": theme["categorical"][2],
    }


def f120_the_record(mode: str = "light") -> plt.Figure:
    """Which defect moved the fit, and by how much."""
    theme = palette(mode)
    frame = pd.read_csv(DATA / "step3_corr_arms.csv").set_index("arm")
    colours = _arm_colours(theme)
    panels = (
        ("gn_mean", "fitted GN, series mean", None),
        ("threshold_median_msh", "median observer threshold, MSH", None),
        ("n_clipped_slots", "slots pinned on the acuity clip", None),
    )

    with figure_style(mode):
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
        positions = np.arange(len(ARMS))
        for ax, (column, label, _unused) in zip(axes, panels, strict=True):
            values = [float(frame.loc[a, column]) for a in ARMS]
            ax.bar(positions, values, color=[colours[a] for a in ARMS])
            for index, value in enumerate(values):
                ax.annotate(
                    f"{value:,.3g}",
                    xy=(index, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=theme["text_primary"],
                )
            ax.set_xticks(positions)
            ax.set_xticklabels([LABELS[a] for a in ARMS], fontsize=7)
            ax.set_ylabel(label)
            ax.set_ylim(0, max(values) * 1.18)
        interaction = float(frame.loc["interaction", "gn_mean"])
        main = float(frame.loc["A0-neither", "gn_mean"]) - float(frame.loc["A2-binning", "gn_mean"])
        axes[0].set_title(
            f"the binning defect was worth {main:.2f} groups;\n"
            f"the interaction is {interaction:+.2f}",
            fontsize=9,
        )
        axes[1].set_title("and it doubled the thresholds", fontsize=9)
        axes[2].set_title("which pushed slots onto the clip", fontsize=9)
        caption(
            fig,
            "The 2x2 on the real record, one code state, the arms differing only by "
            "flag. Orange: the count prior on the wrong activity scale. Green: "
            "corrected. The lag fix (A1 against A0, A3 against A2) moves none of these.",
            mode,
        )
    return fig


def f121_recovery(mode: str = "light") -> plt.Figure:
    """Does the corrected likelihood recover a planted world better?"""
    theme = palette(mode)
    noisy = pd.read_csv(DATA / "step3_corr_recovery.csv").set_index("arm")
    clean = pd.read_csv(DATA / "step3_corr_noisefree.csv").set_index("arm")
    colours = _arm_colours(theme)
    positions = np.arange(len(ARMS))

    with figure_style(mode):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.2))

        values = [float(noisy.loc[a, "rmse_over_spread"]) for a in ARMS]
        left.bar(positions, values, color=[colours[a] for a in ARMS])
        for index, value in enumerate(values):
            left.annotate(
                f"{value:.3f}",
                xy=(index, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=theme["text_primary"],
            )
        left.set_xticks(positions)
        left.set_xticklabels([LABELS[a] for a in ARMS], fontsize=7)
        left.set_ylabel("recovery error / true spread of log rate")
        left.set_title("on a matched world, corrected recovers better", fontsize=9)
        left.set_ylim(0, max(values) * 1.2)

        values = [float(clean.loc[a, "abs_bias"]) for a in ARMS]
        right.bar(positions, values, color=[colours[a] for a in ARMS])
        right.axhline(
            0.01,
            color=theme["text_primary"],
            linestyle="--",
            linewidth=1.2,
        )
        right.annotate(
            "the 1% bar",
            xy=(0.98, 0.01),
            xycoords=right.get_yaxis_transform(),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            fontsize=7,
            color=theme["text_primary"],
        )
        for index, (arm, value) in enumerate(zip(ARMS, values, strict=True)):
            right.annotate(
                f"{value:.4f}" + ("  PASS" if bool(clean.loc[arm, "passes_one_percent"]) else ""),
                xy=(index, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=theme["text_primary"],
            )
        right.set_xticks(positions)
        right.set_xticklabels([LABELS[a] for a in ARMS], fontsize=7)
        right.set_ylabel("|bias| in log rate, noise-free simulator")
        right.set_title("and only A3 clears 1% with the noise removed", fontsize=9)
        right.set_ylim(0, max(max(values), 0.012) * 1.25)

        caption(
            fig,
            "Left: a ten-observer matched world, fitted under each arm. Right: the "
            "same simulator with counting noise removed, where the planted acuity "
            "is recoverable exactly and any bias is the likelihood's own.",
            mode,
        )
    return fig


def f122_card(mode: str = "light") -> plt.Figure:
    """Does any benchmark criterion move?"""
    theme = palette(mode)
    frame = pd.read_csv(DATA / "step3_corr_card.csv")
    pretty = {
        "crmse_yearly": "point error (cRMSE)",
        "bias_yearly": "bias",
        "interval_width_90": "90% interval width",
        "crps_yearly": "CRPS",
        "acuity_rmse": "acuity RMSE",
        "coverage_50_error": "coverage error 50%",
        "coverage_68_error": "coverage error 68%",
        "coverage_90_error": "coverage error 90%",
        "coverage_95_error": "coverage error 95%",
    }
    order = list(pretty)

    with figure_style(mode):
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True)
        for ax, method in zip(axes, ("NetCal", "NetCal-M"), strict=True):
            rows = frame[frame["method"] == method].set_index("metric")
            positions = np.arange(len(order))
            values = [100.0 * float(rows.loc[m, "pooled_rel_delta"]) for m in order]
            ax.barh(
                positions,
                values,
                color=[
                    theme["categorical"][2] if v < 0 else theme["categorical"][3] for v in values
                ],
            )
            for index, metric in enumerate(order):
                ax.annotate(
                    f"{int(rows.loc[metric, 'n_worlds_better'])}/"
                    f"{int(rows.loc[metric, 'n_worlds_worse'])}",
                    xy=(values[index], index),
                    xytext=(5 if values[index] >= 0 else -5, 0),
                    textcoords="offset points",
                    ha="left" if values[index] >= 0 else "right",
                    va="center",
                    fontsize=6.5,
                    color=theme["text_secondary"],
                )
            ax.axvline(0.0, color=theme["text_primary"], linewidth=1.1)
            ax.set_yticks(positions)
            ax.set_yticklabels([pretty[m] for m in order], fontsize=7)
            ax.set_xlabel("change from the corrected fix, %  (left is better)")
            ax.set_xlim(-30, 30)
            ax.set_title(method, fontsize=9)
        caption(
            fig,
            "51 benchmark worlds, both arms refitted in one batch. Labels are the "
            "paired split, worlds-better / worlds-worse, out of 30 pooled: 15/15 is "
            "no change. One of eighteen sign tests clears p = 0.05, which is what "
            "eighteen tests give by chance.",
            mode,
        )
    return fig


CATALOGUE = (
    ("f120", "the_record_2x2", f120_the_record),
    ("f121", "corrected_recovery", f121_recovery),
    ("f122", "corrected_card", f122_card),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="render one code, e.g. f121")
    args = parser.parse_args(argv)

    FIGURES.mkdir(parents=True, exist_ok=True)
    written = []
    for code, slug, builder in CATALOGUE:
        if args.only and code != args.only:
            continue
        written += save_both_modes(builder, FIGURES, f"{code}_{slug}")
        print(f"  {code}_{slug}")
    print(f"wrote {len(written)} files to {FIGURES.relative_to(DOCS.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
