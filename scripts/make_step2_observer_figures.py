#!/usr/bin/env python
"""f93a-f93e, f94a-f94e and f95-f98 -- how a synthetic observer is made.

Figures for ``docs/results/step-2-02-observer-construction.md``.  The two animated
sequences share one canvas and one set of axes per column, so their frames can
be flipped on consecutive slides:

* ``f93a_real_calendars`` .. ``f93e_the_record`` -- three careers built up a
  rule at a time: real calendar, drawn acuity, drift, breaks, record.
* ``f94a_the_days_groups`` .. ``f94e_the_count`` -- one day of each career,
  from the groups on the disk to the number written down.

and four standalone panels on the same 16:6 canvas:

* ``f95_reporting_layer``   -- grouping convention, MNAR omission, blanket statements.
* ``f96_population_rules``  -- each drawn parameter against the law it came from.
* ``f97_archetype_gallery`` -- the ten named case studies on shared axes.
* ``f98_scenario_surgery``  -- the drift ladder, the era-wide break, the acuity clip.

Everything is read from worlds already on disk; nothing is generated or fitted.

Usage
-----
    python scripts/make_step2_observer_figures.py [--scenario S2] [--seed 20262122]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gn_next_gen.benchmark.observers import CASE_STUDY_KINDS
from gn_next_gen.benchmark.store import (
    BENCHMARK_ROOT,
    read_observations,
    read_sealed_breaks,
    read_sealed_parameters,
    read_sealed_thresholds,
    read_sealed_truth,
    read_statements,
)
from gn_next_gen.paths import DOCS
from gn_next_gen.viz import observerbuild as ob
from gn_next_gen.viz.style import save_both_modes

OUT = DOCS / "results" / "figures" / "step-2"
DATA = DOCS / "results" / "data"

#: The three careers f93 and f94 animate.  Chosen rather than sampled, exactly
#: as ``benchmark.case_studies`` chooses its ten: one observer per era so the
#: calendar frame shows the real range of coverage, and between them every rule
#: in the generator fires at least once.  The report names all three, so a
#: reader can check any claim here against the world on disk.
ANIMATED = (
    (73, "early, 1682-1718", "a Maunder-era career: sparse days, strong drift, no break"),
    (328, "middle, 1871-1900", "drifts hard, hides four blank days in ten, breaks undocumented"),
    (755, "modern, 1947-2004", "the longest record here, and its break is declared"),
)

#: f98's drift ladder.  These five worlds share a seed offset, so they are the
#: same Sun observed on the same calendars -- only ``drift_scale`` moves.
LADDER = (("S7", 0.0), ("S11", 0.25), ("S12", 0.5), ("S13", 1.0), ("S9", 1.75))
LADDER_SEED = 20268122
SYNC_SCENARIO, SYNC_SEED = "S4", 20264122
#: Days either side of 1850 that f98's middle panel shows.
SYNC_HALF_WINDOW = 12 * 365
#: Observing days a ladder career must have for its walk to be worth drawing.
LADDER_MIN_DAYS = 5_000


def _years_into(days: np.ndarray) -> np.ndarray:
    return (np.asarray(days, dtype=float) - float(days[0])) / 365.25


def build_careers(parameters, thresholds, breaks, observations) -> list[ob.ObserverCareer]:
    """The three animated careers, with the break steps separated from the walk."""
    careers = []
    for station, era, role in ANIMATED:
        row = parameters[parameters["station"] == station].iloc[0]
        track = thresholds[thresholds["station"] == station].sort_values("date_ord")
        days = track["date_ord"].to_numpy(dtype=np.int64)
        theta = track["threshold_msh"].to_numpy(dtype=float)
        mine = breaks[breaks["station"] == station].sort_values("date_ord")

        # The breaks are known exactly, so the walk alone is arithmetic rather
        # than a redraw: undo each step from the day it lands.
        log_theta = np.log(theta)
        for b in mine.itertuples():
            log_theta[days >= int(b.date_ord)] -= float(b.jump)

        reported = observations[observations["station"] == station].sort_values("date_ord")
        careers.append(
            ob.ObserverCareer(
                station=int(station),
                era=era,
                role=role,
                days=days,
                theta=theta,
                theta_drift_only=np.exp(log_theta),
                base_threshold_msh=float(row["base_threshold_msh"]),
                softness=float(row["softness"]),
                seeing_sigma=float(row["seeing_sigma"]),
                drift_sigma=float(row["drift_sigma"]),
                mnar_omega=float(row["mnar_omega"]),
                p_split=float(row["p_split"]),
                p_merge=float(row["p_merge"]),
                breaks=mine.reset_index(drop=True),
                reported=reported.reset_index(drop=True),
                n_calendar_days=len(days),
                n_reported_days=len(reported),
            )
        )
    return careers


def build_detection_days(careers, truth, observations) -> list[ob.DetectionDay]:
    """One day per career: the most legible day each actually observed."""
    per_day = truth.group_days.groupby("date_ord").size()
    days = []
    for career in careers:
        counts = per_day.reindex(career.days).fillna(0)
        legible = counts[(counts >= 5) & (counts <= 12)]
        chosen = int((legible if len(legible) else counts).idxmax())
        theta = float(career.theta[np.searchsorted(career.days, chosen)])
        areas = truth.group_days.loc[truth.group_days["date_ord"] == chosen, "area_msh"].to_numpy(
            dtype=float
        )
        wrote = observations[
            (observations["station"] == career.station) & (observations["date_ord"] == chosen)
        ]["groups"]
        days.append(
            ob.DetectionDay(
                station=career.station,
                era=career.era,
                date_label=dt.date.fromordinal(chosen).isoformat(),
                areas=np.sort(areas),
                theta=theta,
                softness=career.softness,
                seeing_sigma=career.seeing_sigma,
                reported=int(wrote.iloc[0]) if len(wrote) else -1,
                n_above=int((areas > truth.reference_threshold_msh).sum()),
            )
        )
    return days


def build_archetypes(parameters, thresholds) -> dict:
    """Each named case study's acuity trajectory, keyed by its name."""
    out = {}
    for kind in CASE_STUDY_KINDS:
        match = parameters[parameters["kind"] == kind]
        if match.empty:
            out[kind] = pd.DataFrame(columns=["years", "threshold_msh"])
            continue
        station = int(match.iloc[0]["station"])
        track = thresholds[thresholds["station"] == station].sort_values("date_ord")
        out[kind] = pd.DataFrame(
            {
                "years": _years_into(track["date_ord"].to_numpy()),
                "threshold_msh": track["threshold_msh"].to_numpy(dtype=float),
            }
        )
    return out


def build_ladder(root: Path, parameters_by_scenario: dict) -> tuple[dict, int]:
    """One station's acuity across the five drift-ladder worlds.

    The station is chosen at the ladder's 1x rung among *population* observers
    with a long career, taking the largest drawn drift scale -- so the panel
    shows a career the knob can actually move.  Choosing by career length alone
    picked ``break-undocumented``, a case study whose drift is zero by
    construction and whose one break ``_scale_drift`` does not touch, so all
    five rungs came out identical.
    """
    at_one = parameters_by_scenario["S13"]
    days = read_sealed_thresholds("S13", LADDER_SEED, root=root).groupby("station").size()
    eligible = at_one[
        (at_one["kind"] == "population")
        & (at_one["station"].map(days).fillna(0) >= LADDER_MIN_DAYS)
    ]
    station = int(eligible.nlargest(1, "drift_sigma")["station"].iloc[0])

    ladder = {}
    for scenario, scale in LADDER:
        table = read_sealed_thresholds(scenario, LADDER_SEED, root=root)
        track = table[table["station"] == station].sort_values("date_ord")
        ladder[f"{scale:g}x"] = pd.DataFrame(
            {
                "years": _years_into(track["date_ord"].to_numpy()),
                "threshold_msh": track["threshold_msh"].to_numpy(dtype=float),
            }
        )
    return ladder, station


def build_synchronous(root: Path) -> dict:
    """Every S4 career that was running when the era-wide break lands.

    Drawn within one world on purpose.  An earlier version put S4 beside S2,
    which is a different seed and therefore a different population -- the
    comparison showed two unrelated sets of observers and the step was
    invisible.
    """
    table = read_sealed_thresholds(SYNC_SCENARIO, SYNC_SEED, root=root)
    at = dt.date(1850, 1, 1).toordinal()
    span = table.groupby("station")["date_ord"].agg(["min", "max"])
    spanning = span[(span["min"] < at) & (span["max"] > at)].index

    window = table[
        table["station"].isin(spanning)
        & (table["date_ord"] >= at - SYNC_HALF_WINDOW)
        & (table["date_ord"] <= at + SYNC_HALF_WINDOW)
    ]
    out = {}
    for station, frame in window.groupby("station"):
        frame = frame.sort_values("date_ord")
        years = np.array(
            [dt.date.fromordinal(int(v)).year for v in frame["date_ord"].to_numpy()], dtype=float
        )
        starts = np.array([dt.date(int(y), 1, 1).toordinal() for y in years])
        leap = (years % 4 == 0) & ((years % 100 != 0) | (years % 400 == 0))
        out[int(station)] = pd.DataFrame(
            {
                "year": years + (frame["date_ord"].to_numpy() - starts) / np.where(leap, 366, 365),
                "threshold_msh": frame["threshold_msh"].to_numpy(dtype=float),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--scenario", default="S2")
    parser.add_argument("--seed", type=int, default=20262122)
    args = parser.parse_args()

    root = args.data_root
    parameters = read_sealed_parameters(args.scenario, args.seed, root=root)
    thresholds = read_sealed_thresholds(args.scenario, args.seed, root=root)
    breaks = read_sealed_breaks(args.scenario, args.seed, root=root)
    observations = read_observations(args.scenario, args.seed, root=root)
    statements = read_statements(args.scenario, args.seed, root=root)
    truth = read_sealed_truth(args.scenario, args.seed, root=root)
    print(
        f"{args.scenario} seed {args.seed}: {len(parameters)} observers, "
        f"{len(thresholds):,} station-days, {len(breaks)} breaks"
    )

    careers = build_careers(parameters, thresholds, breaks, observations)
    detection = build_detection_days(careers, truth, observations)
    archetypes = build_archetypes(parameters, thresholds)

    # f96's population laws, and the break rate the world actually realised.
    span_years = thresholds.groupby("station")["date_ord"].agg(
        lambda s: max((s.max() - s.min()) / 365.25, 1.0)
    )
    drawn = parameters[parameters["kind"] == "population"].set_index("station")
    rate = (drawn["n_breaks"] / span_years.reindex(drawn.index) * 100.0).dropna()
    rules = ob.PopulationRules(parameters=parameters, n_breaks_per_century=rate)

    # f95's activity axis: the same quantity the generator conditions omission on.
    activity = truth.activity_level()
    activity_scaled = (activity / max(float(activity.max()), 1e-12)).to_numpy()

    # f98's three panels.
    ladder, ladder_station = build_ladder(
        root, {"S13": read_sealed_parameters("S13", LADDER_SEED, root=root)}
    )
    sync = build_synchronous(root)
    print(f"ladder station {ladder_station}; {len(sync)} S4 careers span 1850")

    clip_theta = thresholds["threshold_msh"].to_numpy(dtype=float)
    clip_log_theta = np.log(clip_theta)
    # This world's own share first, then the recorded worst-seed table: a
    # measured number beats a quoted one, and the two should agree.
    measured_here = float(((clip_theta < ob.CLIP_LO_MSH) | (clip_theta > ob.CLIP_HI_MSH)).mean())
    outside_shares = {
        f"this world, {args.scenario}/{args.seed}": measured_here,
        **{f"worst seed, {name}": share for name, share in ob.MEASURED_OUTSIDE.items()},
    }
    print(f"outside the clip in this world: {measured_here:.3%}")

    # --- the committed table ------------------------------------------------
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for career in careers:
        rows.append(
            {
                "role": "animated",
                "kind": career.era,
                "station": career.station,
                "base_threshold_msh": career.base_threshold_msh,
                "softness": career.softness,
                "seeing_sigma": career.seeing_sigma,
                "drift_sigma": career.drift_sigma,
                "mnar_omega": career.mnar_omega,
                "p_split": career.p_split,
                "p_merge": career.p_merge,
                "n_breaks": len(career.breaks),
                "n_documented": int(career.breaks["documented"].sum()),
                "calendar_days": career.n_calendar_days,
                "reported_days": career.n_reported_days,
            }
        )
    named = parameters[parameters["kind"].isin(CASE_STUDY_KINDS)]
    for row in named.itertuples():
        rows.append(
            {
                "role": "case study",
                "kind": row.kind,
                "station": int(row.station),
                "base_threshold_msh": row.base_threshold_msh,
                "softness": row.softness,
                "seeing_sigma": row.seeing_sigma,
                "drift_sigma": row.drift_sigma,
                "mnar_omega": row.mnar_omega,
                "p_split": row.p_split,
                "p_merge": row.p_merge,
                "n_breaks": int(row.n_breaks),
                "n_documented": int(row.n_documented_breaks),
                "calendar_days": int((thresholds["station"] == row.station).sum()),
                "reported_days": int((observations["station"] == row.station).sum()),
            }
        )
    out_csv = DATA / "step2_observer_build.csv"
    pd.DataFrame(rows).round(4).to_csv(out_csv, index=False, lineterminator="\n")
    print(f"wrote {out_csv} ({len(rows)} observers)")

    written = []
    for stage, (code, slug, _) in enumerate(ob.CAREER_STAGES):
        written += save_both_modes(
            lambda mode, s=stage: ob.career_frame(careers, s, mode),
            args.out_dir,
            f"{code}_{slug}",
            bbox=None,
        )
    for stage, (code, slug, _) in enumerate(ob.DETECTION_STAGES):
        written += save_both_modes(
            lambda mode, s=stage: ob.detection_frame(detection, s, mode),
            args.out_dir,
            f"{code}_{slug}",
            bbox=None,
        )
    written += save_both_modes(
        lambda mode: ob.reporting_figure(careers, activity_scaled, statements, mode),
        args.out_dir,
        "f95_reporting_layer",
        bbox=None,
    )
    written += save_both_modes(
        lambda mode: ob.population_figure(rules, mode),
        args.out_dir,
        "f96_population_rules",
        bbox=None,
    )
    written += save_both_modes(
        lambda mode: ob.archetype_figure(archetypes, mode),
        args.out_dir,
        "f97_archetype_gallery",
        bbox=None,
    )
    written += save_both_modes(
        lambda mode: ob.surgery_figure(ladder, sync, clip_log_theta, outside_shares, mode),
        args.out_dir,
        "f98_scenario_surgery",
        bbox=None,
    )

    for path in written:
        print(f"wrote {path.name} ({path.stat().st_size / 1e3:.0f} kB)")
    oversized = [p for p in written if p.stat().st_size > 400_000]
    if oversized:
        print("\nOVER 400 kB (the committed-figure limit):")
        for path in oversized:
            print(f"  {path.name}: {path.stat().st_size / 1000:.0f} kB")
        return 1
    print(f"\n{len(written)} files, largest {max(p.stat().st_size for p in written) / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
