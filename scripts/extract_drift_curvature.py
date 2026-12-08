"""Where the drift block's non-positive curvature lives, from a checkpointed Hessian.

The ridge removal cut ``n_nonpositive`` from 636 to 143 but did not close it, and
the plan made closing it a precondition: a curvature read at a non-stationary
point is not an information matrix.  Rather than spend another 171-minute refit
guessing, this reads the Hessian the refit already checkpointed and asks what the
remaining directions are attached to.

**The matrix is the one ``prior_whitened_spectrum`` builds, exactly.**  The
checkpoint holds the Hessian of the penalized objective, which is a log posterior
and therefore concave at a mode; the spectrum takes ``-0.5 (H + H')`` and whitens
by a prior diagonal that is identically one in non-centred coordinates.  A first
version of this script added an identity on top -- double-counting the prior and
flipping the sign -- and reported 4,959 bad directions instead of 143.  The
``d_eff`` printed below is the check that the convention is right: it has to
reproduce the number in ``meta.json`` to the digit.

What it finds, and what the two CSVs carry:

* ``step3_drift_eigenvalues.csv`` -- the non-positive tail in full, plus the
  positive spectrum at percentiles.  One direction holds three orders of
  magnitude more negative curvature than the next.
* ``step3_drift_curvature.csv`` -- every slot of every career that owns a
  non-positive diagonal entry, with its observing days.  The careers show a
  plateau-then-step shape, which is the mechanism: because
  ``drift_t = sum_{y<=t} sigma_y zeta_y``, the curvature obeys
  ``H[y,y'] = C_suffix(max(y, y'))``, so every zeta earlier than a locally
  non-convex year inherits that year's curvature and a single bad observer-year
  becomes several non-positive directions.

Usage::

    python scripts/extract_drift_curvature.py <run-directory>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"


def load_whitened(checkpoint: Path) -> np.ndarray:
    """The prior-whitened curvature of the drift block, as the spectrum defines it."""
    side = json.loads(checkpoint.with_suffix(".dat.json").read_text())
    n = int(side["n"])
    if int(side.get("rows_done", 0)) != n:
        raise SystemExit(f"checkpoint is partial: {side['rows_done']} of {n} rows")
    hessian = np.array(np.memmap(checkpoint, dtype=np.float64, mode="r", shape=(n, n)))
    return -0.5 * (hessian + hessian.T)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a run cell holding drift_shares/slots parquet")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint or args.run.parent / "ckpt" / "hessian.dat"
    whitened = load_whitened(checkpoint)
    n = len(whitened)

    shares = pd.read_parquet(args.run / "drift_shares.parquet").reset_index(drop=True)
    if len(shares) != n:
        raise SystemExit(f"drift_shares has {len(shares)} rows for a {n}-wide Hessian")
    slots = pd.read_parquet(args.run / "slots.parquet")
    shares = shares.merge(slots[["station", "year", "n_days"]], on=["station", "year"], how="left")

    mu, vectors = np.linalg.eigh(whitened)
    share = np.clip(np.where(mu > 0, 1.0 - 1.0 / np.where(mu > 0, mu, 1.0), 0.0), 0.0, 1.0)
    print(f"n = {n}   d_eff = {share.sum():.4f}   (must match meta.json)")
    print(f"mu: min {mu.min():.6g}  max {mu.max():.6g}   non-positive {(mu <= 0).sum()}")

    bad = mu <= 0.0
    # Participation ratio: 1 means the direction is a single parameter, n means it
    # is spread over the whole block.  It is how "is this localized?" gets an
    # answer that is not an eyeball judgement of a heatmap.
    weights = vectors[:, bad] ** 2
    participation = 1.0 / (weights**2).sum(axis=0)
    tail = pd.DataFrame(
        {
            "rank": np.arange(int(bad.sum())),
            "eigenvalue": mu[bad],
            "participation_ratio": participation,
        }
    ).sort_values("eigenvalue")
    quantiles = np.linspace(0, 1, 21)
    positive = pd.DataFrame(
        {
            "rank": -1,
            "eigenvalue": np.quantile(mu[~bad], quantiles),
            "participation_ratio": np.nan,
            "quantile_of_positive_spectrum": quantiles,
        }
    )
    eigen_path = args.out / "step3_drift_eigenvalues.csv"
    pd.concat([tail, positive], ignore_index=True).to_csv(eigen_path, index=False)

    diagonal = np.diag(whitened)
    tagged = shares.assign(diagonal=diagonal, bad_mass=weights.sum(axis=1))
    affected = sorted(tagged.loc[tagged["diagonal"] <= 0.0, "station"].unique())
    careers = tagged[tagged["station"].isin(affected)].sort_values(["station", "year"])
    # ``local_curvature`` is the year's own contribution, recovered as the drop in
    # the inherited suffix: diag[y] - diag[y+1] within a career.  It is the column
    # that shows one year carrying what four parameters report.
    careers = careers.assign(
        local_curvature=careers.groupby("station")["diagonal"].diff(-1).to_numpy()
    )
    curvature_path = args.out / "step3_drift_curvature.csv"
    careers.to_csv(curvature_path, index=False)

    print(
        f"\nnon-positive diagonal slots: {int((diagonal <= 0).sum())}"
        f" across {len(affected)} stations"
    )
    print(f"most negative eigenvalues: {np.sort(mu[bad])[:4]}")
    print(
        f"participation ratio: median {np.median(participation):.1f}, max {participation.max():.1f}"
    )
    print(f"\nwrote {eigen_path} ({len(tail) + len(positive)} rows)")
    print(f"wrote {curvature_path} ({len(careers)} rows, {len(affected)} careers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
