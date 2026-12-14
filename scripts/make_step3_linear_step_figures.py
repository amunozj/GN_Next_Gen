#!/usr/bin/env python
"""f116-f119 -- the figures behind ``docs/results/step-3-25-the-linear-step.md``.

Four panels, each drawn from a committed CSV and nothing else, so every number
in the report traces to a file by eye:

* **f116** the career span of log threshold by threshold decile, walk against
  linear step -- the PI's objection, read in the space the objection is written
  in (``step3_adr016_drift_by_decile.csv``);
* **f117** the G-25-5 ladder, planted scale against recovered, with the three
  outcomes a scan can have (``step3_forward_ladder_linear.csv``);
* **f118** the drift-vs-threshold slope on the record against what the same
  estimator returns on worlds whose true slope is zero
  (``step3_threshold_drift_slope.csv``);
* **f119** the trace of the penalized curvature per arm, and the zero two arms
  crossed (``step3_curvature_trace.csv``).

Rendering only; the CSVs come from ``compare_adr016_arms.py``,
``validate_drift_on_known_worlds.py``, ``diagnose_threshold_drift_slope.py`` and
``diagnose_curvature_trace.py``.  On a shared machine, cap it::

    taskset -c 0-7 python scripts/make_step3_linear_step_figures.py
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

#: The two arms the report compares; the sigma sweep is drawn but not contrasted.
WALK = "A-walk-500"
LINEAR = "A-linear-500"
#: What the prior implies for a career-end move, in log threshold: the objection.
OBJECTION = 0.68
#: The pre-committed G-25-5 bar, in log10 MSH per sqrt-year.
LADDER_BAR = 0.20


def f116_drift_by_decile(mode: str = "light") -> plt.Figure:
    """Does the linear step shrink the career move, and where?"""
    theme = palette(mode)
    frame = pd.read_csv(DATA / "step3_adr016_drift_by_decile.csv")
    arms = pd.read_csv(DATA / "step3_adr016_arms.csv").set_index("arm")

    with figure_style(mode):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.3))

        for name, colour, marker in (
            (WALK, theme["categorical"][0], "o"),
            (LINEAR, theme["categorical"][1], "s"),
        ):
            rows = frame[frame["arm"] == name].sort_values("threshold_msh")
            if rows.empty:
                continue
            left.plot(
                rows["threshold_msh"],
                rows["log_threshold_range"],
                marker=marker,
                color=colour,
                label=f"{name} ({arms.loc[name, 'drift_model']})",
            )
        left.axhline(
            OBJECTION,
            color=theme["categorical"][3],
            linestyle="--",
            linewidth=1.2,
        )
        left.annotate(
            f"the objection: {OBJECTION:.2f} in log threshold (about x2 over a career)",
            xy=(0.98, OBJECTION),
            xycoords=left.get_yaxis_transform(),
            xytext=(0, -11),
            textcoords="offset points",
            ha="right",
            fontsize=7,
            color=theme["categorical"][3],
        )
        left.set_ylim(-0.02, OBJECTION * 1.18)
        left.set_xscale("log")
        left.set_xlabel("observer threshold, MSH (decile median)")
        left.set_ylabel("career span of log threshold (median)")
        left.set_title("by decile, the fitted move is far below the objection")
        left.legend(fontsize=7, loc="upper right")

        order = [a for a in arms.index if a in (WALK, "A-walk-200", LINEAR, "A-linear-200")]
        positions = np.arange(len(order))
        right.barh(
            positions,
            arms.loc[order, "threshold_span_median"],
            color=[
                theme["categorical"][0]
                if arms.loc[a, "drift_model"] == "walk"
                else theme["categorical"][1]
                for a in order
            ],
            label="median",
        )
        right.scatter(
            arms.loc[order, "threshold_span_p95"],
            positions,
            color=theme["text_primary"],
            s=28,
            zorder=3,
            label="p95",
        )
        right.axvline(OBJECTION, color=theme["categorical"][3], linestyle="--", linewidth=1.2)
        right.set_yticks(positions)
        right.set_yticklabels(order, fontsize=7)
        right.set_xlabel("career span of log threshold")
        right.set_title("the median falls 3x; the p95 still reaches the objection")
        right.legend(fontsize=7, loc="center left")

        caption(
            fig,
            "Career span of log threshold on the record. Left: by threshold decile, "
            f"{WALK} against {LINEAR}. Right: median (bars) and p95 (dots) per arm. "
            "The dashed line is the career-end move the declared prior implies.",
            mode,
        )
    return fig


def f117_ladder(mode: str = "light") -> plt.Figure:
    """What G-25-5 recovered, and what it could not resolve."""
    theme = palette(mode)
    frame = pd.read_csv(DATA / "step3_forward_ladder_linear.csv")
    frame = frame[(frame["noise"] == "measured") & (frame["white"] == "intercept")]
    rungs = frame[frame["scenario"] != "S7"].copy()
    colours = {
        "pass": theme["categorical"][2],
        "fail": theme["categorical"][3],
        "unresolved": theme["categorical"][4],
    }

    with figure_style(mode):
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        span = [rungs["mu_true"].min() - 0.6, rungs["mu_true"].max() + 0.6]
        ax.plot(span, span, color=theme["grid"], linewidth=1.0, zorder=1)
        ax.fill_between(
            span,
            [v - LADDER_BAR for v in span],
            [v + LADDER_BAR for v in span],
            color=theme["grid"],
            alpha=0.35,
            zorder=0,
            label=f"the pre-committed bar, +-{LADDER_BAR:.2f}",
        )
        for outcome, rows in rungs.groupby("outcome"):
            ax.errorbar(
                rows["mu_true"],
                rows["mu_hat"],
                yerr=[
                    rows["mu_hat"] - rows["mu_lo"],
                    rows["mu_hi"] - rows["mu_hat"],
                ],
                fmt="o",
                color=colours.get(outcome, theme["text_primary"]),
                ecolor=colours.get(outcome, theme["text_primary"]),
                elinewidth=1.4,
                capsize=3,
                markersize=7,
                zorder=3,
                label=f"{outcome} ({len(rows)})",
            )
        for _, row in rungs.iterrows():
            ax.annotate(
                row["scenario"],
                xy=(row["mu_true"], row["mu_hat"]),
                xytext=(6, -3),
                textcoords="offset points",
                fontsize=6.5,
                color=theme["text_secondary"],
            )
        ax.set_xlabel(r"planted scale, $\log_{10}$ MSH per $\sqrt{\rm year}$")
        ax.set_ylabel(r"recovered scale, $\log_{10}$ MSH per $\sqrt{\rm year}$")
        ax.set_title("G-25-5: 3 of the 6 resolved rungs land inside the bar")
        ax.legend(fontsize=7, loc="upper left")
        caption(
            fig,
            "Four planted linear-step worlds (L1-L4) at two seeds, scanned through the "
            "forward route. A rung is unresolved when its interval reaches the "
            "zero-drift floor, so it reports no measurement rather than a wrong one.",
            mode,
        )
    return fig


def f118_slope_against_null(mode: str = "light") -> plt.Figure:
    """Is a positive drift-vs-threshold slope evidence of anything?"""
    theme = palette(mode)
    frame = pd.read_csv(DATA / "step3_threshold_drift_slope.csv")
    nulls = frame[frame["kind"] == "planted null"]
    record = frame[frame["kind"] == "record"]
    lo = float(nulls["slope_log_threshold"].min())
    hi = float(nulls["slope_log_threshold"].max())

    with figure_style(mode):
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        ax.axhspan(
            lo,
            hi,
            color=theme["categorical"][4],
            alpha=0.25,
            label=f"what a TRUE slope of zero gives: [{lo:+.2f}, {hi:+.2f}]",
        )
        ax.axhline(0.0, color=theme["grid"], linewidth=1.0)
        ax.axhline(
            -1.0,
            color=theme["categorical"][1],
            linestyle=":",
            linewidth=1.2,
            label="what the linear step assumes above its floor",
        )
        labels = list(nulls["world"]) + list(record["world"])
        values = list(nulls["slope_log_threshold"]) + list(record["slope_log_threshold"])
        errors = list(nulls["slope_se"]) + list(record["slope_se"])
        kinds = ["null"] * len(nulls) + ["record"] * len(record)
        positions = np.arange(len(labels))
        for index, (value, error, kind) in enumerate(zip(values, errors, kinds, strict=True)):
            ax.errorbar(
                index,
                value,
                yerr=error,
                fmt="o" if kind == "null" else "s",
                color=theme["text_secondary"] if kind == "null" else theme["categorical"][0],
                markersize=7,
                capsize=3,
            )
        ax.axvline(len(nulls) - 0.5, color=theme["grid"], linewidth=1.0, linestyle="--")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(r"$d\,\log(\mathrm{career\ span}) / d\,\log T$")
        ax.set_title(
            f"the arms read {min(record['slope_log_threshold']):+.2f} to "
            f"{max(record['slope_log_threshold']):+.2f}; a TRUE zero already gives "
            f"{lo:+.2f} to {hi:+.2f}",
            fontsize=10,
        )
        ax.set_ylim(-1.25, max(1.05, hi + 0.7))
        ax.legend(fontsize=7, loc="lower left")
        caption(
            fig,
            "Left of the dashed line: four planted worlds whose true slope is zero "
            "(S7 plants no drift at all; S9 plants drift drawn independently of "
            "threshold). Right: the four 2x2 arms on the record.",
            mode,
        )
    return fig


def f119_curvature_trace(mode: str = "light") -> plt.Figure:
    """The sign the released share could not express."""
    theme = palette(mode)
    frame = pd.read_csv(DATA / "step3_curvature_trace.csv").sort_values("trace_curvature")

    with figure_style(mode):
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        positions = np.arange(len(frame))
        colours = [
            theme["categorical"][2] if value > 0 else theme["categorical"][3]
            for value in frame["trace_curvature"]
        ]
        ax.barh(positions, frame["trace_curvature"], color=colours)
        ax.errorbar(
            frame["trace_curvature"],
            positions,
            xerr=frame["trace_curvature_se"],
            fmt="none",
            ecolor=theme["text_primary"],
            elinewidth=1.3,
            capsize=3,
        )
        ax.axvline(0.0, color=theme["text_primary"], linewidth=1.2)
        for index, (_, row) in enumerate(frame.iterrows()):
            sentinel = float(row["share_in_meta"]) > 1e100
            ax.annotate(
                f"{row['trace_sigmas_from_zero']:+.1f} sigma"
                + ("   share read 1e+303" if sentinel else ""),
                xy=(0, index),
                xytext=(8 if row["trace_curvature"] < 0 else -8, 0),
                textcoords="offset points",
                ha="left" if row["trace_curvature"] < 0 else "right",
                va="center",
                fontsize=6.5,
                color=theme["text_secondary"],
            )
        ax.set_yticks(positions)
        ax.set_yticklabels(frame["arm"], fontsize=7)
        ax.set_xlabel("trace of the penalized curvature at the fitted point")
        ax.set_title("two arms sit where the trace is negative, so the point is not a mode")
        caption(
            fig,
            "Hutchinson estimates at each arm's saved theta, with standard errors. "
            "A non-positive trace means the negative directions outweigh every "
            "positive one; the released share reported 1e+303 there, which was a "
            "clamp firing and not a measurement.",
            mode,
        )
    return fig


CATALOGUE = (
    ("f116", "drift_by_decile", f116_drift_by_decile),
    ("f117", "g25_5_ladder", f117_ladder),
    ("f118", "slope_against_null", f118_slope_against_null),
    ("f119", "curvature_trace", f119_curvature_trace),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="render one code, e.g. f117")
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
