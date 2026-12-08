"""Render f70, f71 and f76, the figures the consolidated Step 3 report adds.

Both read committed CSVs and nothing else, so neither can show a number that no
table carries::

    docs/results/data/step3_sensitivity_ordering.csv  f70, written by
                                                      summarize_step3_runs.py
    docs/results/data/step3_covdrift_coverage.csv     f71, written by
    docs/results/data/step3_covdrift_cost.csv         make_covdrift_coverage_table.py
    docs/results/data/step3_netcalh_coverage.csv      f76, written by
    docs/results/data/step3_netcalh_cost.csv          make_netcalh_coverage_table.py
    docs/results/data/step3_covpair_{coverage,cost,   f89, written by
                      paired}.csv                     make_covpair_table.py

**f70's arms do not reach a mode, and they are not the released configuration**
-- the figure's own caption says so, and so must any prose that cites it.  They
*are* consistent with each other: all six were refitted together on 2026-12-03 at
one code state and one device, after the earlier pair of families turned out to
straddle the ridge removal (A1).  The CSV carries ``code_source_sha256`` and
``device_backend`` per row so that stays checkable.

**f76 is a contrast at one point, not a level either.**  Both its arms were
fitted together -- 102 cells, one code state, one device, one core count -- so it
compares two covariances and not two code states; and the same convergence
disclaimer applies, because neither arm reaches a mode.

**f89 is f71's contrast, fitted properly.**  f71's two columns straddle a code
state and a device: its *before* is the released cells of 2026-11-25 on CPU, before
``aa83c6b``, and its *after* a GPU refit of 2026-12-02.  ``covariance_drift`` is read
after ``theta`` is final, so it cannot move a point estimate -- and the point estimate
moved on 51 of 51 worlds.  f89 refits both arms in one job and carries that history in
its third panel.  f71 stays as published; the reading that supersedes it is f89's.

**f71 is a change, not a level.**  Step 3's verification holds that coverage
cannot be judged until the mode is a mode, and it still is not; what the re-score
establishes is what *including the drift block in the sandwich* does, measured
over the same 51 worlds against the same sealed truth.

Usage::

    python scripts/summarize_step3_runs.py --roots ... --out <sensitivity csv>
    python scripts/make_covdrift_coverage_table.py
    python scripts/make_netcalh_coverage_table.py
    python scripts/make_step3_results_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import (  # noqa: E402
    covdrift_coverage_figure,
    covpair_figure,
    netcalh_coverage_figure,
    sensitivity_ordering_figure,
)
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordering", default=str(DATA / "step3_sensitivity_ordering.csv"))
    parser.add_argument("--coverage", default=str(DATA / "step3_covdrift_coverage.csv"))
    parser.add_argument("--cost", default=str(DATA / "step3_covdrift_cost.csv"))
    parser.add_argument("--netcalh-coverage", default=str(DATA / "step3_netcalh_coverage.csv"))
    parser.add_argument("--netcalh-cost", default=str(DATA / "step3_netcalh_cost.csv"))
    parser.add_argument("--covpair-coverage", default=str(DATA / "step3_covpair_coverage.csv"))
    parser.add_argument("--covpair-cost", default=str(DATA / "step3_covpair_cost.csv"))
    parser.add_argument("--covpair-paired", default=str(DATA / "step3_covpair_paired.csv"))
    parser.add_argument("--out", default=str(FIGURES))
    parser.add_argument(
        "--only",
        nargs="+",
        default=["f70", "f71", "f76", "f89"],
        choices=["f70", "f71", "f76", "f89"],
    )
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    if "f70" in args.only:
        path = Path(args.ordering)
        if not path.is_file():
            print(f"missing {path}; run scripts/summarize_step3_runs.py first")
            return 1
        ordering = pd.read_csv(path)
        written += save_both_modes(
            lambda mode: sensitivity_ordering_figure(ordering, mode),
            out,
            "f70_sensitivity_ordering",
        )

    if "f71" in args.only:
        coverage_path, cost_path = Path(args.coverage), Path(args.cost)
        missing = [p for p in (coverage_path, cost_path) if not p.is_file()]
        if missing:
            print(f"missing {missing}; run scripts/make_covdrift_coverage_table.py first")
            return 1
        coverage = pd.read_csv(coverage_path)
        cost = pd.read_csv(cost_path)
        written += save_both_modes(
            lambda mode: covdrift_coverage_figure(coverage, cost, mode),
            out,
            "f71_covdrift_coverage",
        )

    if "f76" in args.only:
        coverage_path = Path(args.netcalh_coverage)
        cost_path = Path(args.netcalh_cost)
        missing = [p for p in (coverage_path, cost_path) if not p.is_file()]
        if missing:
            print(f"missing {missing}; run scripts/make_netcalh_coverage_table.py first")
            return 1
        coverage = pd.read_csv(coverage_path)
        cost = pd.read_csv(cost_path)
        written += save_both_modes(
            lambda mode: netcalh_coverage_figure(coverage, cost, mode),
            out,
            "f76_netcalh_coverage",
        )

    if "f89" in args.only:
        paths = [
            Path(args.covpair_coverage),
            Path(args.covpair_cost),
            Path(args.covpair_paired),
        ]
        missing = [p for p in paths if not p.is_file()]
        if missing:
            print(f"missing {missing}; run scripts/make_covpair_table.py first")
            return 1
        coverage, cost, differences = (pd.read_csv(p) for p in paths)
        written += save_both_modes(
            lambda mode: covpair_figure(coverage, cost, differences, mode),
            out,
            "f89_covariance_pair",
        )

    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size // 1024} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
