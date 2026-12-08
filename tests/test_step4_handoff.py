"""The Step 4 handoff export must be a handoff, not a summary of one.

The claim under test is narrow and load-bearing: ``export`` writes enough to
rebuild the fitted vector exactly.  A file set that merely *describes* the fit
would pass a shape check and fail Step 4, which is told to initialize from it.

The two refusal tests matter as much.  Every released Step 3 run predates
``theta.npy`` and ``anchor_row``; the export must stop on those rather than
invent an anchor at row 0, because the anchor decides what the whole series is
measured against (ADR-003).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_step4_handoff import export, reassemble  # noqa: E402

N_STATIONS = 4
N_SLOTS = 9
ANCHOR_ROW = 2


def _fake_run(directory: Path, *, theta: np.ndarray | None = None, **meta_overrides) -> Path:
    """A run directory with only what the export reads: meta, slots, theta."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    size = 3 * N_STATIONS + N_SLOTS + 1
    if theta is None:
        theta = rng.normal(size=size)
        theta[N_STATIONS : 2 * N_STATIONS] = 0.0  # log_split is pinned
    np.save(directory / "theta.npy", theta)

    # Stations out of order on purpose: the export must sort them the way
    # ``inputs.stations`` does, not take them in first-appearance order.
    station = np.array([7, 7, 7, 3, 3, 11, 11, 5, 5])
    pd.DataFrame(
        {
            "station": station,
            "year": np.arange(1800, 1800 + N_SLOTS),
            "n_days": np.ones(N_SLOTS),
            "log_r": np.zeros(N_SLOTS),
            "threshold_msh": np.full(N_SLOTS, 35.0),
        }
    ).to_parquet(directory / "slots.parquet", index=False)

    meta = {
        "run": "T1",
        "n_stations": N_STATIONS,
        "n_slots": N_SLOTS,
        "anchor_row": ANCHOR_ROW,
        "threshold_msh": 35.0,
        "anchoring": "test",
        "released": False,
        "mode_grad_max": 1234.5,
    }
    meta.update(meta_overrides)
    (directory / "meta.json").write_text(json.dumps(meta))
    return directory


def test_export_round_trips_to_the_fitted_vector(tmp_path):
    """The whole point: the export is the vector, not a picture of it."""
    run = _fake_run(tmp_path / "run")
    out = tmp_path / "handoff"
    export(run, out)

    theta = np.load(run / "theta.npy")
    np.testing.assert_array_equal(reassemble(out), theta)


def test_blocks_table_covers_every_block_with_a_verdict(tmp_path):
    run = _fake_run(tmp_path / "run")
    out = tmp_path / "handoff"
    export(run, out)
    blocks = pd.read_csv(out / "blocks.csv")

    assert list(blocks["block"]) == [
        "log_threshold",
        "log_split",
        "log_drift_sigma",
        "zeta",
        "log_kappa0",
    ]
    assert blocks["size"].sum() == 3 * N_STATIONS + N_SLOTS + 1
    # The blocks are contiguous and exhaust the vector -- no parameter is
    # exported twice and none is left without a verdict.
    assert list(blocks["start"]) == [0] + list(blocks["stop"])[:-1]
    assert set(blocks["verdict"]) <= {"use", "use with caveat", "do not inherit"}
    assert blocks["evidence"].str.len().min() > 0

    # log_split is pinned, so nothing in it is free; the anchor is pinned in the
    # two per-observer blocks that have one.
    free = dict(zip(blocks["block"], blocks["free_entries"], strict=True))
    assert free["log_split"] == 0
    assert free["log_threshold"] == N_STATIONS - 1
    assert free["log_drift_sigma"] == N_STATIONS - 1


def test_anchor_is_labelled_from_meta_not_assumed(tmp_path):
    run = _fake_run(tmp_path / "run")
    out = tmp_path / "handoff"
    export(run, out)
    parameters = pd.read_parquet(out / "parameters.parquet")

    assert list(parameters["station"]) == [3, 5, 7, 11]  # sorted, not as written
    assert parameters["is_anchor"].sum() == 1
    assert bool(parameters.loc[ANCHOR_ROW, "is_anchor"])


def test_manifest_never_claims_a_mode(tmp_path):
    """No Step 3 fit has reached a mode; the handoff must say so unprompted."""
    run = _fake_run(tmp_path / "run")
    manifest = export(run, tmp_path / "handoff")
    assert manifest["reached_a_mode"] is False
    assert manifest["mode_grad_max"] == 1234.5
    assert "has reached a mode" in manifest["caveat"]


def test_refuses_a_run_with_no_theta(tmp_path):
    run = _fake_run(tmp_path / "run")
    (run / "theta.npy").unlink()
    with pytest.raises(SystemExit, match="theta.npy"):
        export(run, tmp_path / "handoff")


def test_refuses_to_guess_the_anchor(tmp_path):
    run = _fake_run(tmp_path / "run")
    meta = json.loads((run / "meta.json").read_text())
    del meta["anchor_row"]
    (run / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="anchor_row"):
        export(run, tmp_path / "handoff")


def test_refuses_a_theta_that_does_not_match_the_layout(tmp_path):
    """A vector and a layout from different runs must not quietly combine."""
    run = _fake_run(tmp_path / "run", theta=np.zeros(3 * N_STATIONS + N_SLOTS + 2))
    with pytest.raises(SystemExit, match="do not belong together"):
        export(run, tmp_path / "handoff")
