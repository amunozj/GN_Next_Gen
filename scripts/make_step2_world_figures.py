#!/usr/bin/env python
"""f90a-f90h, f91a-f91f and f92a-f92b -- how a benchmark world is built.

Three animation sequences for ``docs/results/step-2-01-world-construction.md``.
Every frame of a sequence is the same canvas with its axes in the same place, so
the frames can be dropped on consecutive slides and flipped:

* ``f90a_the_stage`` .. ``f90h_the_world`` -- the 1610-2026 record assembled in
  eight steps, drawn from the generator's own trace rather than a
  re-implementation of it.
* ``f91a_the_window`` .. ``f91f_the_estimand`` -- one 60-day window: groups,
  real areas, real lifetimes, the anchor threshold, and the estimand.
* ``f92a_paired_before``, ``f92b_paired_after`` -- a world against its
  grand-minimum twin.

The macro sequence re-runs the replay generator with ``trace=`` so it can plot
the amplitudes and donor choices the generator drew.  That is a generator call,
not a fit: a couple of minutes, no GPU.

Usage
-----
    python scripts/make_step2_world_figures.py [--scenario S2] [--seed 20262122]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gn_next_gen.benchmark.generators.replay import replay_truth
from gn_next_gen.benchmark.store import BENCHMARK_ROOT, read_sealed_truth
from gn_next_gen.paths import DOCS
from gn_next_gen.viz import worldbuild as wb
from gn_next_gen.viz.style import save_both_modes

OUT = DOCS / "results" / "figures" / "step-2"
DATA = DOCS / "results" / "data"

#: The 60-day window f91 zooms into: inside the verbatim span, so every group it
#: shows is a real RGO group, and quiet enough that 43 tracks stay legible.
MICRO_START = dt.date(1905, 3, 1)
MICRO_DAYS = 60

#: The paired arm f92 contrasts against.  S3p differs from its S2 twin of the
#: same seed only inside the grand-minimum window, which is the point of it.
PAIR_SCENARIO = "S3p"


def _decimal_year(ordinal) -> float:
    return float(wb._decimal_year(np.array([int(ordinal)]))[0])


def build_macro(scenario_first: int, scenario_last: int, seed: int, truth) -> wb.WorldBuild:
    """Re-run the generator with a trace, and reduce it to what f90 draws."""
    trace: dict = {}
    replay_truth(
        scenario_first,
        scenario_last,
        survey=truth.meta.get("donor_survey", "rgo"),
        anchoring=truth.anchoring,
        seed=seed,
        trace=trace,
    )

    annual = wb.annual_mean(truth.reference_counts())
    lo_ord, hi_ord = trace["real_span_ord"]
    lo, hi = _decimal_year(lo_ord), _decimal_year(hi_ord)
    verbatim = annual[(annual["year"] >= lo) & (annual["year"] <= hi)]

    library = pd.DataFrame(trace["donor_library"])
    library["first_year"] = [_decimal_year(v) for v in library["first_ord"]]
    library["last_year"] = [_decimal_year(v) for v in library["last_ord"]]

    cycles = pd.DataFrame(trace["cycles"])
    cycles["start_year"] = [_decimal_year(v) for v in cycles["start_ord"]]
    cycles["end_year"] = [_decimal_year(v) for v in cycles["end_ord"]]

    # Amplitude 1.0 means ``biggest`` groups, and ``biggest`` is the largest
    # donor cycle.  So the factor that puts a group count on the panel's
    # counts-per-day axis is that cycle's own observed level divided by its own
    # group count -- the generator's normalisation, read off the record.
    largest = library.sort_values("n_groups").iloc[-1]
    band = annual[(annual["year"] >= largest.first_year) & (annual["year"] <= largest.last_year)]
    scale = float(band["count"].mean()) / float(trace["biggest"])

    # How close the Bernoulli thinning lands, over tiles the window did not clip.
    # The last tile always overruns the gap, so it is excluded rather than
    # reported as a 99% miss.
    whole = cycles[cycles["end_ord"] <= scenario_last]
    miss = (whole["wanted"] - whole["n_groups_kept"]).abs() / whole["wanted"]

    return wb.WorldBuild(
        annual=annual,
        verbatim=verbatim,
        library=library.sort_values("cycle", ignore_index=True),
        cycles=cycles,
        real_span=(lo, hi),
        window=(_decimal_year(scenario_first), _decimal_year(scenario_last)),
        biggest=int(trace["biggest"]),
        threshold_msh=float(truth.reference_threshold_msh),
        scale=scale,
        worst_miss=float(miss.max()) if len(miss) else 0.0,
    )


def build_micro(truth) -> wb.MicroWindow:
    """The 60-day window, as tracks and a daily count."""
    start = MICRO_START.toordinal()
    end = start + MICRO_DAYS - 1
    rows = truth.group_days
    rows = rows[(rows["date_ord"] >= start) & (rows["date_ord"] <= end)].copy()
    rows["day"] = rows["date_ord"] - start

    counts = truth.reference_counts().loc[start:end]
    count_frame = pd.DataFrame(
        {"day": counts.index.to_numpy() - start, "count": counts.to_numpy(dtype=float)}
    )

    # The group f91b shows alone: the longest track that starts and ends inside
    # the window, so the reader sees a whole life rather than a clipped one.
    spans = rows.groupby("group_id")["day"].agg(["min", "max", "count"])
    inside = spans[(spans["min"] > 0) & (spans["max"] < MICRO_DAYS - 1)]
    first_group = str((inside if not inside.empty else spans)["count"].idxmax())

    return wb.MicroWindow(
        tracks=rows[["group_id", "day", "area_msh"]].reset_index(drop=True),
        counts=count_frame,
        first_group=first_group,
        threshold_msh=float(truth.reference_threshold_msh),
        n_days=MICRO_DAYS,
        start_label=MICRO_START.isoformat(),
    )


def build_pair(truth, twin) -> wb.MinimumPair:
    meta = twin.meta
    window = meta.get("grand_minimum") or [600460, 626390]
    return wb.MinimumPair(
        before=wb.annual_mean(truth.reference_counts()),
        after=wb.annual_mean(twin.reference_counts()),
        window_years=(_decimal_year(window[0]), _decimal_year(window[1])),
        groups_in_window=int(meta.get("groups_in_window", 0)),
        groups_deleted=int(meta.get("groups_deleted", 0)),
        factor=float(meta.get("grand_minimum_factor", 30.0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--data-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--scenario", default="S2")
    parser.add_argument("--seed", type=int, default=20262122)
    args = parser.parse_args()

    truth = read_sealed_truth(args.scenario, args.seed, root=args.data_root)
    first_ord, last_ord = int(truth.days[0]), int(truth.days[-1])
    print(
        f"{args.scenario} seed {args.seed}: {truth.n_groups:,} groups, "
        f"{len(truth.days):,} days, threshold {truth.reference_threshold_msh:.3f} MSH"
    )

    build = build_macro(first_ord, last_ord, args.seed, truth)
    micro = build_micro(truth)
    twin = read_sealed_truth(PAIR_SCENARIO, args.seed, root=args.data_root)
    pair = build_pair(truth, twin)

    # --- the committed table, so every number in the report traces to a CSV ---
    DATA.mkdir(parents=True, exist_ok=True)
    table = build.cycles[
        [
            "tag",
            "start_ord",
            "end_ord",
            "amplitude",
            "wanted",
            "donor_cycle",
            "donor_n_groups",
            "n_eligible",
            "keep_fraction",
            "n_groups_kept",
        ]
    ].copy()
    table.insert(1, "start_year", build.cycles["start_year"].round(2))
    table.insert(2, "end_year", build.cycles["end_year"].round(2))
    out_csv = DATA / "step2_world_build.csv"
    table.round(4).to_csv(out_csv, index=False, lineterminator="\n")
    print(f"wrote {out_csv} ({len(table)} synthetic cycles)")

    written = []
    for stage, (code, slug, _) in enumerate(wb.MACRO_STAGES):
        written += save_both_modes(
            lambda mode, s=stage: wb.macro_frame(build, s, mode),
            args.out_dir,
            f"{code}_{slug}",
            bbox=None,
        )
    for stage, (code, slug, _) in enumerate(wb.MICRO_STAGES):
        written += save_both_modes(
            lambda mode, s=stage: wb.micro_frame(micro, s, mode),
            args.out_dir,
            f"{code}_{slug}",
            bbox=None,
        )
    for stage, (code, slug, _) in enumerate(wb.MINIMUM_STAGES):
        written += save_both_modes(
            lambda mode, s=stage: wb.minimum_frame(pair, s, mode),
            args.out_dir,
            f"{code}_{slug}",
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
