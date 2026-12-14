"""Turn one Step 3 run into something Step 4 can actually start from.

Step 4's spec says "Initialize from Step 3".  Until this script and the
``theta.npy`` write that feeds it, that instruction **resolved to nothing**: a
released run wrote seven parquet/json files and no parameter vector, and the
vector could not be reconstructed from them -- ``slots.parquet`` carries
``log_r`` per observer-year, which is a *product* of ``log_threshold``,
``log_split``, ``log_kappa0`` and the ``zeta`` innovations and separates back
into none of them.

Two files come out, and the second matters as much as the first:

``parameters.parquet``
    The vector decoded into named blocks, one row per observer, so a reader
    never has to know that ``log_threshold`` is ``theta[0:n_stations]``.

``drift.parquet``
    The ``zeta`` block keyed by (station, year), which is the one block that is
    per observer-*year* and so cannot ride in the table above.  With it the
    export round-trips: ``reassemble`` returns the fitted vector exactly.

``blocks.csv``
    **What to trust.**  One row per parameter block with its size, how much of
    it is actually free, and a verdict -- *use*, *use with caveat*, *do not
    inherit*.  Handing Step 4 a vector without this table would pass on a drift
    block that does not reach a mode, invents drift on drift-free worlds, and
    has an unidentifiable scale, with nothing on it to say so.

The verdicts are **not inferred from the run**.  They encode findings this
project measured and wrote down, and each row carries the evidence and the
document it came from, so a reader can disagree with one without re-deriving it.

Usage::

    python scripts/export_step4_handoff.py --run outputs/step3/runs/R1
    python scripts/export_step4_handoff.py --run <dir> --out outputs/step4_handoff
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import OUTPUTS  # noqa: E402

DEFAULT_OUT = OUTPUTS / "step4_handoff"

#: One row per block of ``ParameterLayout.slices()``.  ``verdict`` is the whole
#: point of the file; ``evidence`` is why, and ``source`` is where to argue with
#: it.  Blocks are keyed by the layout's own names so this cannot drift out of
#: step with ``slices()`` silently -- the exporter asserts the key sets match.
BLOCK_NOTES: dict[str, dict[str, str]] = {
    "log_threshold": {
        "verdict": "use with caveat",
        "evidence": (
            "Per-observer career-level log acuity, the best-determined block. But the "
            "threshold is constrained about four times less well than the rate "
            "(d log k / d log T = -0.24), so treat any acuity-recovery panel as a "
            "picture of a weakly identified parameter."
        ),
        "source": "step-3-03-global-network-calibration.md sec.5, sec.12",
    },
    "log_split": {
        "verdict": "do not inherit",
        "evidence": (
            "Pinned at 0 and carries no information: the emission library is built "
            "with split_values=[0.0], so no term in the objective separates the split "
            "from the threshold. It was one of the three likelihood ridges removed."
        ),
        "source": "step-3-07-ridge-removal.md",
    },
    "log_drift_sigma": {
        "verdict": "do not inherit",
        "evidence": (
            "Dead weight under the walk: the drift scale is declared, not fitted, and "
            "_unpack pins every entry. Three routes to fitting it have closed -- joint "
            "MAP is exactly invariant under (sigma, zeta) -> (c sigma, zeta/c), and both "
            "the per-observer and shared marginal likelihoods peak at the declared scale "
            "on a world with no drift (T2 = 1.00x against a gate the grid cannot express). "
            "Step 4 must treat the scale as declared and report drift as prior sensitivity "
            "-- and must budget for it. Pinning made the declaration load-bearing: sweeping "
            "mu_sigma from -5 to 0 moves the series mean 68% (7.38 / 7.68 / 4.57), against "
            "106% for the fingerprint weight, so the two are the same order of magnitude. "
            "The 112x ordering that said otherwise was withdrawn 2026-12-03; it compared "
            "arms fitted either side of the ridge removal."
        ),
        "source": "step-3-13-the-marginal-scale.md, step-3-02-results.md sec.3",
    },
    "zeta": {
        "verdict": "do not inherit",
        "evidence": (
            "One drift innovation per observer-year. The block does not reach a mode at "
            "benchmark scale, and on a 30-observer world whose observers have a fixed "
            "acuity for life it still invents a median 0.161 of drift range against a "
            "truth of 0.000, with d_eff identical (97.8) on drifting and drift-free "
            "worlds. On the ~355-observer benchmark the invented median is 0.137. It does "
            "track real drift (partial rho = 0.32, attenuation slope 0.347), recovering a "
            "median range of 0.172 against a true 0.363. No share of the recovered "
            "trajectory is quoted as real against invented: the two are measured in "
            "different units and do not decompose. Step 4 should reparameterize before "
            "inheriting this."
        ),
        "source": "step-3-09-drift-recovery.md, step-3-05-verification.md finding 1",
    },
    "log_kappa0": {
        "verdict": "use",
        "evidence": "Single scalar, well determined, no known pathology.",
        "source": "step-3-03-global-network-calibration.md sec.5",
    },
}


def _free_entries(name: str, theta: np.ndarray, span: slice, anchor_row: int) -> int:
    """How many entries of a block the objective can actually move.

    Counted rather than asserted: a pinned block is one whose entries are all
    identical, which is what ``_unpack`` leaves behind, and the anchor row is
    pinned in every block that is per-observer.
    """
    block = theta[span]
    if name == "log_split":
        return int(np.count_nonzero(block != block[0])) if block.size else 0
    if name in ("log_threshold", "log_drift_sigma"):
        mask = np.arange(block.size) != anchor_row
        return int(np.count_nonzero(mask))
    return int(block.size)


def export(run: Path, out: Path) -> dict:
    from gn_next_gen.models import network as nw

    meta = json.loads((run / "meta.json").read_text())
    theta_path = run / "theta.npy"
    if not theta_path.is_file():
        raise SystemExit(
            f"{run} has no theta.npy.\n"
            "Released runs fitted before 2026-12-02 never wrote one -- re-run with the "
            "current scripts/run_network_calibration.py, which does."
        )
    theta = np.load(theta_path)

    n_stations = int(meta["n_stations"])
    n_slots = int(meta["n_slots"])
    # **Not defaulted.**  ``anchor_row`` decides which observer the whole series is
    # anchored to (ADR-003), and guessing 0 would mislabel it silently.  Runs
    # fitted before 2026-12-02 do not carry it -- but they do not carry a theta
    # either, so the check above has already stopped them.
    if "anchor_row" not in meta:
        raise SystemExit(
            f"{run}/meta.json has no anchor_row, so the vector's blocks cannot be "
            "labelled. Re-run with the current scripts/run_network_calibration.py."
        )
    anchor_row = int(meta["anchor_row"])
    layout = nw.ParameterLayout(
        n_stations=n_stations,
        n_slots=n_slots,
        anchor_row=anchor_row,
        reference_threshold_msh=float(meta["threshold_msh"]),
        drift_model=str(meta.get("drift_model", "walk")),
        # **From the run's own metadata, with the pre-2026-12-13 value as the
        # fallback.**  The clip became a run parameter that day and the default
        # moved 500 -> 200; a run fitted before then recorded neither, and
        # reconstructing it at today's default would hand the handoff a tighter
        # box than the fit was done in -- silently turning unclipped slots into
        # clipped ones.
        threshold_lo_msh=float(meta.get("threshold_lo_msh", 1.0)),
        threshold_hi_msh=float(meta.get("threshold_hi_msh", 500.0)),
    )
    if theta.shape[0] != layout.size:
        raise SystemExit(
            f"theta has width {theta.shape[0]} but the layout from meta.json wants "
            f"{layout.size} (3*{n_stations} + {n_slots} + 1). These do not belong together."
        )

    slices = layout.slices()
    assert set(slices) == set(BLOCK_NOTES), (
        f"layout blocks {sorted(slices)} do not match the documented blocks "
        f"{sorted(BLOCK_NOTES)}; the notes above are out of date"
    )

    out.mkdir(parents=True, exist_ok=True)

    # The decoded per-observer view.  ``zeta`` is per observer-year, not per
    # observer, so it stays in slots.parquet and is not re-exported here.
    #
    # **Why this recovers the row order exactly rather than guessing it.**  The
    # blocks are indexed by ``inputs.stations``, which is built as
    # ``np.sort(frame["station"].unique())`` (network.py:305), and every station
    # owns at least one observer-year, so the sorted unique of slot_station is
    # that same array -- which is how network.py:1558 recovers it too.
    stations = np.unique(pd.read_parquet(run / "slots.parquet")["station"].to_numpy())
    if stations.size != n_stations:
        raise SystemExit(
            f"slots.parquet names {stations.size} observers but meta.json says "
            f"{n_stations}; the per-observer rows cannot be labelled."
        )
    parameters = pd.DataFrame(
        {
            "station": stations,
            "log_threshold": theta[slices["log_threshold"]],
            "threshold_msh": np.exp(theta[slices["log_threshold"]]),
            "log_split": theta[slices["log_split"]],
            "log_drift_sigma": theta[slices["log_drift_sigma"]],
            "is_anchor": np.arange(n_stations) == anchor_row,
        }
    )
    parameters.to_parquet(out / "parameters.parquet", index=False)

    # **The drift block, so the export round-trips.**  ``zeta`` is one innovation
    # per observer-year, not per observer, so it cannot ride in
    # ``parameters.parquet``; without it the three files above are a *view* of the
    # vector and not the vector, and re-assembling theta from the export would be
    # impossible.  It is keyed by the same (station, year) slots.parquet uses, in
    # the same order, because that is the order the block itself is in.
    slots = pd.read_parquet(run / "slots.parquet")
    if len(slots) != n_slots:
        raise SystemExit(
            f"slots.parquet has {len(slots)} rows but meta.json says {n_slots} slots; "
            "the drift block cannot be keyed."
        )
    pd.DataFrame(
        {
            "station": slots["station"].to_numpy(),
            "year": slots["year"].to_numpy(),
            "zeta": theta[slices["zeta"]],
        }
    ).to_parquet(out / "drift.parquet", index=False)

    rows = []
    for name, span in slices.items():
        note = BLOCK_NOTES[name]
        rows.append(
            {
                "block": name,
                "start": span.start,
                "stop": span.stop,
                "size": span.stop - span.start,
                "free_entries": _free_entries(name, theta, span, anchor_row),
                "verdict": note["verdict"],
                "evidence": note["evidence"],
                "source": note["source"],
            }
        )
    blocks = pd.DataFrame(rows)
    blocks.to_csv(out / "blocks.csv", index=False)

    manifest = {
        "run": meta.get("run"),
        "run_directory": str(run),
        "anchoring": meta.get("anchoring"),
        "released": meta.get("released"),
        "n_stations": n_stations,
        "n_slots": n_slots,
        "anchor_row": anchor_row,
        "layout_size": layout.size,
        "drift_model": layout.drift_model,
        "log_kappa0": float(theta[slices["log_kappa0"]][0]),
        # **The caveat that governs every number here.**  No Step 3 fit at
        # benchmark scale has reached a mode; mode_grad_max is absent on runs
        # fitted before the field existed, which is itself worth seeing.
        "mode_grad_max": meta.get("mode_grad_max"),
        "n_clipped_slots": meta.get("n_clipped_slots"),
        "n_at_bound": meta.get("n_at_bound"),
        "reached_a_mode": False,
        "caveat": (
            "No Step 3 fit at benchmark scale has reached a mode. Every value here comes "
            "from a stopped optimization, not a stationary point. See blocks.csv for the "
            "per-block verdicts and docs/results/step-3-02-results.md for the argument."
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return manifest


def reassemble(out: Path) -> np.ndarray:
    """Rebuild the fitted vector from the export alone.

    This is the round-trip the plan's verification asks for: if the export is a
    faithful handoff rather than a summary of one, this returns the ``theta.npy``
    it was built from, bit for bit.
    """
    parameters = pd.read_parquet(Path(out) / "parameters.parquet")
    drift = pd.read_parquet(Path(out) / "drift.parquet")
    manifest = json.loads((Path(out) / "manifest.json").read_text())
    return np.concatenate(
        [
            parameters["log_threshold"].to_numpy(),
            parameters["log_split"].to_numpy(),
            parameters["log_drift_sigma"].to_numpy(),
            drift["zeta"].to_numpy(),
            np.array([manifest["log_kappa0"]]),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    manifest = export(Path(args.run), Path(args.out))
    print(f"wrote {args.out}/parameters.parquet, drift.parquet, blocks.csv, manifest.json\n")
    blocks = pd.read_csv(Path(args.out) / "blocks.csv")
    print(blocks[["block", "size", "free_entries", "verdict"]].to_string(index=False))
    print(
        f"\nreached a mode: {manifest['reached_a_mode']}  "
        f"mode_grad_max: {manifest['mode_grad_max']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
