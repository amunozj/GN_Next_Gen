"""Rebuild the per-run summary table from the run directories themselves.

``docs/results/data/step3_runs.csv`` is cited throughout the Step 3 results doc
-- the drift-prior sensitivity, the fingerprint ablation, both anchorings all
read their ``gn_mean`` from it -- and until now it **had no writer in the
repository**.  It was assembled by hand in one session, so no later re-measure
could regenerate it and no number in it traced to code.  This script closes that
gap, and is the reason a re-measure is now a command rather than a transcription.

It reads only what a run already writes: ``series.parquet`` for the mean,
``meta.json`` for everything else.  Nothing is fitted here.

Usage::

    python scripts/summarize_step3_runs.py                       # the released tree
    python scripts/summarize_step3_runs.py --roots outputs/step3/runs \\
        outputs/step3/sensitivity_ordering outputs/step3/drift_spectrum \\
        --out docs/results/data/step3_sensitivity_ordering.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

RUNS = OUTPUTS / "step3" / "runs"
SUMMARY = DOCS / "results" / "data" / "step3_runs.csv"

#: Columns lifted straight from ``meta.json`` when present.  Several did not
#: exist when the released runs were fitted -- ``mode_grad_max``, ``passes``,
#: ``n_clipped_slots`` and the drift spectrum were all added afterwards -- so a
#: missing value here means *this run predates the field*, not that the fit was
#: healthy.  They are reported as NA rather than filled, because a blank a reader
#: can see is safer than a zero they cannot.
META_COLUMNS = (
    "anchoring",
    "released",
    "label",
    "year_lo",
    "year_hi",
    "n_stations",
    "n_slots",
    "median_inflation",
    "n_weak_modes",
    "fingerprint_weight",
    "lambda_penalty",
    "drift_log_sigma_mean",
    "seconds",
    "activity_years_measured",
    "mode_grad_max",
    "n_clipped_slots",
    "n_at_bound",
    "bounded",
    "settle",
    "drift_model",
    "layout_size",
    "anchor_row",
)

#: Names the results doc already uses, kept so the regenerated file is a drop-in
#: replacement for the hand-made one rather than a second dialect of it.
RENAMES = {
    # The released table used display names that do not match the keys a run
    # actually writes; kept so the regenerated file is a drop-in replacement.
    "year_lo": "first_year",
    "year_hi": "last_year",
    "n_stations": "n_observers",
    "n_weak_modes": "n_weak",
    "drift_log_sigma_mean": "drift_mu",
    "activity_years_measured": "activity_measured",
}


def _run_directories(root: Path) -> list[Path]:
    """Every directory under ``root`` that looks like a finished run.

    Searched recursively, because the out-of-band trees nest one level deeper
    (``drift_spectrum/<arm>/<run name>/``) than the released tree does.
    """
    return sorted(
        p.parent for p in Path(root).rglob("meta.json") if (p.parent / "series.parquet").is_file()
    )


def summarize_run(directory: Path, root: Path) -> dict:
    meta = json.loads((directory / "meta.json").read_text())
    series = pd.read_parquet(directory / "series.parquet")

    row: dict[str, object] = {
        "run": meta.get("run", directory.name),
        # The arm a run belongs to, which for the out-of-band trees is the
        # directory between the root and the run and is the thing that makes two
        # rows with the same ``run`` name distinguishable.
        "arm": (str(directory.parent.relative_to(root)) if directory.parent != Path(root) else ""),
        "gn_mean": float(series["gn"].mean()),
        # Not in ``meta.json``: the released table took it from the series.
        "n_days": int(len(series)),
        "has_theta": (directory / "theta.npy").is_file(),
    }
    for key in META_COLUMNS:
        row[RENAMES.get(key, key)] = meta.get(key)

    passes = meta.get("passes")
    if isinstance(passes, list) and passes:
        row["n_passes"] = len(passes)
        row["n_passes_failed"] = sum(1 for entry in passes if not entry.get("success", True))
        row["last_exit"] = str(passes[-1].get("message", ""))[:60]

    spectrum = meta.get("drift_spectrum")
    if isinstance(spectrum, dict):
        for key in ("d_eff", "n_nonpositive", "n_prior_dominated", "gradient_max"):
            row[f"spectrum_{key}"] = spectrum.get(key)

    sd = series.get("gn_sd_factor")
    if sd is not None:
        row["sd_factor_med"] = float(sd.median())
    spread = series.get("gn_sd_spread")
    if spread is not None:
        row["sd_spread_med"] = float(spread.median())
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", default=[str(RUNS)])
    parser.add_argument("--out", default=str(SUMMARY))
    args = parser.parse_args(argv)

    rows = []
    for root in args.roots:
        directories = _run_directories(Path(root))
        print(f"{root}: {len(directories)} finished runs")
        rows.extend(summarize_run(d, Path(root)) for d in directories)

    if not rows:
        print("no finished runs found")
        return 1

    table = pd.DataFrame(rows).sort_values(["arm", "run"]).reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(table)} runs, {len(table.columns)} columns)\n")

    show = [
        c
        for c in ("arm", "run", "gn_mean", "fingerprint_weight", "drift_mu", "mode_grad_max")
        if c in table
    ]
    print(table[show].to_string(index=False, max_colwidth=46))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
