#!/usr/bin/env python
"""How far the same four drift-scale arms move between two independent runs.

**Why this table exists.** Report 14 reads a spread across the defensible range
``mu_sigma`` in [-3, -1.5] and has to say whether that spread is a measurement
or a bound.  Answering it needs a second number nothing else in Step 3 carries:
how far one arm moves when *nothing* about the model changes and the fit is
simply run again.  Four arms happened to be fitted twice -- once at 16 cores
per shard, once at 12 -- so the pair answers it.

**The first run is a literal here, and that is deliberate.** Its tree was
overwritten by ``--force`` when the arms were refitted at one code state, so
there is nothing left on disk to read.  The values below are transcribed from
that run's own console table, and the point of writing them into a file is that
a transcription nobody can see is worse than one anybody can check against the
report.  The second run is read from
``docs/results/data/step3_drift_scale_range.csv``, which a script writes.

**On the digests.** The first run's three new arms recorded three *different*
``source_sha256``, because an analysis module was written under
``src/gn_next_gen`` while they ran (see ``lineage._FIT_PATH_EXCLUDED``).  That
is exactly why ``repaired-settled`` is in the table: it is the null arm.  It was
fitted at ``20c592e950`` and again at ``b2f9bb11e6`` and moved **0.013%**, which
says the digest change could not move a number and that the other three arms'
movement is run-to-run variation rather than a model difference.

Usage::

    python scripts/make_step3_drift_reproducibility.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.paths import REPO_ROOT as REPO

DATA = DOCS / "results" / "data"

#: The first run: ``--gpus 1 2`` at the default 16 cores per shard, finished
#: 2026-12-04T20:08:34Z.  ``repaired-settled`` came from the ordering refit at
#: the same settings; the other three from ``drift_scale_range``'s first pass.
FIRST_RUN: tuple[tuple[str, float, float, str], ...] = (
    ("mu-3", -3.0, 7.385711, "c705a954f9"),
    ("mu-2.5", -2.5, 8.069222, "c705a954f9"),
    ("repaired-settled", -2.0, 7.679974, "20c592e950"),
    ("mu-1.5", -1.5, 7.277422, "dbf4c8f860"),
)
FIRST_CORES = 16
SECOND_CORES = 12


#: The second pair, and a cleaner one: ``step3_drift_scale_range.csv`` against
#: ``step3_drift_scale_v2.csv``.
#:
#: **Why these two are comparable even though their digests differ.** The digest
#: moved ``b2f9bb11e6 -> b901fb3b41`` when ``DRIFT_LOG_SIGMA_MEAN`` changed from
#: -2.0 to -3.4.  That constant is the *default*, and every arm below sets its
#: own ``mu_sigma`` explicitly, so the model each of them fits is identical
#: across the two runs and only the unused default differs.  Both ran at 12
#: cores per shard on the same two cards.  So the gap between them is run-to-run
#: variation measured on six arms rather than three, which is the number the
#: "is the declared scale's effect a measurement or a bound?" question turns on.
SECOND_PAIR = (
    ("docs/results/data/step3_drift_scale_range.csv", "b2f9bb11e6"),
    ("docs/results/data/step3_drift_scale_v2.csv", "b901fb3b41"),
)


def build_second_pair() -> pd.DataFrame:
    """Every ``mu_sigma`` fitted in both runs, matched on the value not the name."""
    first = pd.read_csv(REPO / SECOND_PAIR[0][0])
    second = pd.read_csv(REPO / SECOND_PAIR[1][0])
    rows = []
    for frame in (first, second):
        frame["key"] = frame["drift_mu"].astype(float).round(3)
    shared = sorted(set(first["key"]) & set(second["key"]))
    for mu in shared:
        a = first[first["key"] == mu].iloc[0]
        b = second[second["key"] == mu].iloc[0]
        # The walk/linear arms share a mu; only walk-against-walk is a refit.
        if str(a.get("drift_model", "walk")) != str(b.get("drift_model", "walk")):
            continue
        first_mean, second_mean = float(a["gn_mean"]), float(b["gn_mean"])
        rows.append(
            {
                "comparison": "range_v1_vs_v2",
                "arm": str(b["arm"]),
                "mu_sigma": mu,
                "run1_gn_mean": first_mean,
                "run1_digest": SECOND_PAIR[0][1],
                "run1_cores_per_shard": SECOND_CORES,
                "run2_gn_mean": second_mean,
                "run2_digest": SECOND_PAIR[1][1],
                "run2_cores_per_shard": SECOND_CORES,
                "delta_pct": (second_mean - first_mean) / first_mean * 100.0,
            }
        )
    frame = pd.DataFrame(rows)
    frame["abs_delta_pct"] = frame["delta_pct"].abs()
    return frame


def build() -> pd.DataFrame:
    """One row per arm: the two means, the two digests and the gap between them.

    **Matched on ``drift_mu`` and not on the arm's name.**  ``repaired-settled``
    was the -2 arm only while -2 was the declared default; since 2026-12-04 it
    is -3.4 and the -2 point is the separate ``mu-2`` arm, so a re-run writes a
    differently named row for the same value.  Matching on the value survives
    that, and a run that is missing one of the four fails loudly here rather
    than silently comparing the wrong pair.
    """
    second = pd.read_csv(DATA / "step3_drift_scale_range.csv")
    by_mu = second.set_index(second["drift_mu"].astype(float).round(3))
    rows = []
    for arm, mu, first_mean, first_digest in FIRST_RUN:
        if round(mu, 3) not in by_mu.index:
            raise SystemExit(
                f"no arm at drift_mu={mu} in step3_drift_scale_range.csv; "
                f"found {sorted(by_mu.index)}"
            )
        row = by_mu.loc[round(mu, 3)]
        second_mean = float(row["gn_mean"])
        rows.append(
            {
                # The name run 1 used, kept so the report's table reads the way
                # that run's console did.
                "arm": arm,
                "arm_run2": str(row["arm"]),
                "comparison": "first_refit",
                "mu_sigma": mu,
                "run1_gn_mean": first_mean,
                "run1_digest": first_digest,
                "run1_cores_per_shard": FIRST_CORES,
                "run2_gn_mean": second_mean,
                "run2_digest": str(row["code_source_sha256"])[:10],
                "run2_cores_per_shard": SECOND_CORES,
                "delta_pct": (second_mean - first_mean) / first_mean * 100.0,
            }
        )
    frame = pd.DataFrame(rows)
    frame["abs_delta_pct"] = frame["delta_pct"].abs()
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DATA / "step3_drift_reproducibility.csv"))
    args = parser.parse_args(argv)

    first = build()
    second = build_second_pair()
    frame = pd.concat([first, second], ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    print(first.to_string(index=False))
    moved = first[first["arm"] != "repaired-settled"]["abs_delta_pct"]
    print(f"\nfirst refit:  max {moved.max():.2f}%, median {moved.median():.2f}%")
    null = first.loc[first["arm"] == "repaired-settled", "abs_delta_pct"].iloc[0]
    print(f"null arm (same flags, digest change only): {null:.4f}%")

    print("\n" + second.to_string(index=False))
    print(
        f"\nsecond refit: max {second['abs_delta_pct'].max():.2f}%, "
        f"median {second['abs_delta_pct'].median():.2f}% over {len(second)} arms"
    )
    both = frame["abs_delta_pct"]
    print(f"\nrun-to-run over both pairs: max {both.max():.2f}%, median {both.median():.2f}%")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
