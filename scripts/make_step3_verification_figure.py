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

import datetime
import glob
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gn_next_gen.benchmark.scoring import POOLED_SCENARIOS
from gn_next_gen.paths import DOCS, OUTPUTS
from gn_next_gen.viz.style import caption, figure_style, save_both_modes

SCORES = OUTPUTS / "step2" / "scores"
BASELINES = OUTPUTS / "step2" / "baselines"
WORLDS = OUTPUTS / "benchmark"
STEP3 = OUTPUTS / "step3"
OUT = DOCS / "results" / "figures" / "step-3"


def _pooled(headline: pd.DataFrame, method: str, metric: str) -> float:
    row = headline[
        (headline["pool"] == "pooled")
        & (headline["method"] == method)
        & (headline["metric"] == metric)
    ]
    return float(row["value"].iloc[0])


def _earliest_years() -> pd.DataFrame:
    """Earliest year with a finite estimate, and the share of observed years covered."""
    rows = []
    for world in sorted(glob.glob(str(WORLDS / "S[234]" / "seed-*"))):
        path = pathlib.Path(world)
        scenario, seed = path.parts[-2], path.name.split("-")[1]
        observed = pd.read_parquet(path / "open" / "observations.parquet", columns=["date_ord"])
        observed_years = {
            datetime.date.fromordinal(int(o)).year for o in observed["date_ord"].unique()
        }
        for method in ("NetCal", "NetCal-M"):
            series = BASELINES / scenario / f"seed-{seed}" / f"{method}_series.parquet"
            if not series.is_file():
                continue
            frame = pd.read_parquet(series)
            good = frame[np.isfinite(frame["gn"])]
            if good.empty:
                continue
            years = {datetime.date.fromordinal(int(o)).year for o in good["date_ord"].unique()}
            rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "earliest": min(years),
                    "share": len(observed_years & years) / len(observed_years),
                }
            )
    return pd.DataFrame(rows)


def collect() -> pd.DataFrame:
    """One row per quantitative criterion: measured, bar, and which way is better."""
    headline = pd.read_csv(SCORES / "headline.csv")
    floors = pd.read_csv(SCORES / "floors.csv")
    scores = pd.read_csv(SCORES / "scores.csv")
    scores = scores[scores["perturbation"].astype("string").fillna("") == ""]
    pooled = scores[scores["scenario"].isin(POOLED_SCENARIOS)]
    cases = pd.read_csv(SCORES / "case_study_observers.csv")
    reach = _earliest_years()
    netcal_reach = reach[reach["method"] == "NetCal"]

    wide = pooled.pivot_table(index=["scenario", "seed"], columns="method", values="crmse_yearly")
    paired = wide[["NetCal", "Pathfinding"]].dropna()
    a18 = int((paired["NetCal"] < paired["Pathfinding"]).sum())

    win = floors[
        (floors["pool"] == "pooled")
        & (floors["floor"] == "naive-median")
        & (floors["metric"] == "crmse_yearly")
        & (floors["method"] == "NetCal")
    ]

    grand = scores[scores["scenario"] == "S3"]
    grand = grand[grand["method"] == "NetCal"]
    maunder = float((grand["maunder_estimate"] / grand["maunder_truth"]).median())

    usable = cases[
        (cases["method"] == "NetCal")
        & np.isfinite(cases["recovered_threshold_msh"])
        & np.isfinite(cases["era_mean_truth"])
    ]
    rho = float(
        usable[["era_mean_truth", "recovered_threshold_msh"]].corr(method="spearman").iloc[0, 1]
    )

    diagnostics = pd.read_parquet(STEP3 / "graph" / "diagnostics.parquet")
    missing_rows = int(diagnostics["station"].isna().sum() + diagnostics["anchored"].isna().sum())

    import json

    r1_meta = json.loads((STEP3 / "runs" / "R1" / "meta.json").read_text())
    r1_stages = r1_meta["stage_seconds"]

    def coverage_miss(level: int) -> float:
        return abs(_pooled(headline, "NetCal", f"coverage_{level}") - level / 100)

    rows = [
        # label, measured, bar, lower_is_better, unit
        ("point error\ncRMSE yearly", _pooled(headline, "NetCal", "crmse_yearly"), 0.335, True, ""),
        (
            "beats the raw-median\nfloor (of 30 worlds)",
            float(win["n_wins"].iloc[0]),
            25.0,
            False,
            "",
        ),
        (
            "90% interval width\n(groups)",
            _pooled(headline, "NetCal", "interval_width_90"),
            2.49,
            True,
            "",
        ),
        *(
            (f"coverage error\nat {level}% nominal", coverage_miss(level), 0.10, True, "")
            for level in (50, 68, 90, 95)
        ),
        (
            "A14 reach: share of\nobserved years estimated",
            float(netcal_reach["share"].mean()),
            0.95,
            False,
            "",
        ),
        ("A15 Maunder level\n(x true, S3)", maunder, 3.0, True, "x"),
        ("A16 activity confound\n|Spearman rho|", abs(rho), 0.25, True, ""),
        ("A18 concurrent beats\nchained (of 30 worlds)", float(a18), 20.0, False, ""),
        ("runtime: R1 mode stage\non 1610-2026", float(r1_stages["mode"]), 600.0, True, "s"),
        ("runtime: R1 B=200\nbootstrap", float(r1_stages["correction"]), 3600.0, True, "s"),
    ]
    assert missing_rows == 0, "the diagnostics table has a station with no row"
    frame = pd.DataFrame(rows, columns=["label", "measured", "bar", "lower_better", "unit"])
    # Ratio on a single axis: >1 always means "worse than the bar".
    ratio = np.where(
        frame["lower_better"],
        frame["measured"] / np.where(frame["bar"] == 0, np.nan, frame["bar"]),
        np.where(frame["measured"] == 0, np.inf, frame["bar"] / frame["measured"]),
    )
    frame["ratio"] = np.where(np.isnan(ratio), np.where(frame["measured"] > 0, np.inf, 1.0), ratio)
    frame["passed"] = frame["ratio"] <= 1.0
    return frame


def build(frame: pd.DataFrame, mode: str) -> plt.Figure:
    with figure_style(mode) as theme:
        fig, ax = plt.subplots(figsize=(9.4, 6.2))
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
