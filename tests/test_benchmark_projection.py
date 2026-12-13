"""The truth-to-theta projection: is it the truth, and does it say when it is not?

A projection that is wrong is worse than no projection, because the thing it
produces is a perfectly ordinary parameter vector and the likelihood will happily
report a number at it.  So these tests are built around checks the projection
cannot pass by accident:

* **the round trip**, pushing the vector back through ``log_rate_ratio`` -- the
  model's own function, not a re-derivation here -- and requiring the target back
  to floating-point;
* **S7's flat truth**, where ``drift_scale = 0`` means every observer's acuity is
  fixed for life, so a correct inversion must return ``zeta`` *exactly* zero
  without being told the world is a null one;
* **S8's unrepresentable truth**, where the drift leaves the model's acuity clip
  and the projection has to say so rather than return a clipped vector as if it
  were the answer.

The S7/S8 tests need generated worlds and are skipped when they are absent, so
the suite stays runnable on a fresh clone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gn_next_gen.benchmark import projection as proj
from gn_next_gen.benchmark.store import BENCHMARK_ROOT, is_complete
from gn_next_gen.models import network as nw

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _have(scenario: str, seed: int) -> bool:
    try:
        return is_complete(scenario, seed, root=BENCHMARK_ROOT)
    except Exception:
        return False


SEEDS = {"S7": 20268122, "S8": 20268122, "S9": 20268122}


def _fit_world(scenario: str, seed: int):
    """A short fit of a benchmark world, for its slot grid and ``static`` only.

    The projection deliberately cannot be built from the truth alone: it has to
    land on the grid the objective will be evaluated on.  Nothing here reads the
    fit's *parameters*, so one outer pass at a small iteration cap is plenty.
    """
    import json
    from pathlib import Path

    from gn_next_gen.baselines.netcal import fit_netcal
    from gn_next_gen.benchmark.scenarios import REFERENCE_STATION
    from gn_next_gen.benchmark.store import read_observations, read_reference_areas
    from gn_next_gen.benchmark.truth import anchor_threshold

    observations = read_observations(scenario, seed)
    areas = read_reference_areas(scenario, seed)
    config = json.loads(
        (Path(BENCHMARK_ROOT) / scenario / f"seed-{seed}" / "config.json").read_text()
    )
    return fit_netcal(
        observations,
        reference=REFERENCE_STATION,
        reference_areas=areas,
        reference_threshold_msh=float(anchor_threshold(config["anchoring"])),
        seed=seed,
        n_outer=1,
        maxiter=5,
        correct=False,
    )


@pytest.fixture(scope="module")
def s7_fit():
    if not _have("S7", SEEDS["S7"]):
        pytest.skip("S7 is not generated; run scripts/generate_benchmark.py --scenarios S7")
    return _fit_world("S7", SEEDS["S7"])


@pytest.mark.slow
def test_the_projection_of_a_flat_world_has_exactly_no_drift(s7_fit):
    """S7's truth is flat, so a correct inversion returns the zero vector.

    This is the check the projection cannot fake.  Nothing in ``theta_from_truth``
    knows that S7 is the null arm; it reads a per-day threshold table and inverts
    a cumulative sum.  If the arithmetic is right, a table with no variation has
    to come back with no drift.

    **Not bit-zero, and the reason is worth stating rather than absorbing into a
    loose tolerance.**  The slot target is a *mean* of a few hundred identical log
    thresholds, and summing n copies of x and dividing by n is not required to
    return x to the last bit.  Differencing two such means and dividing by
    ``DRIFT_SIGMA`` lifts that last bit to ~1e-15.  The bound below is twelve
    orders of magnitude under the drift this world would have had at
    ``drift_scale=1`` (~0.1 per year), so it keeps all of the test's power.
    """
    fit = s7_fit
    result = proj.theta_from_truth("S7", SEEDS["S7"], fit.inputs, fit.layout, fit.static)
    zeta = result.theta[fit.layout.slices()["zeta"]]
    assert np.abs(zeta).max() < 1e-12, "a flat truth must project to no drift"
    assert result.meta["n_clipped"] == 0
    assert result.meta["within_year_sd_max"] == 0.0, "a flat truth has no within-year spread"
    assert result.readable


@pytest.mark.slow
def test_the_projection_round_trips_through_the_model(s7_fit):
    """Pushed back through ``log_rate_ratio``, the vector reproduces the target."""
    fit = s7_fit
    result = proj.theta_from_truth("S7", SEEDS["S7"], fit.inputs, fit.layout, fit.static)
    assert result.meta["round_trip_max_abs"] < 1e-9
    usable = result.slots[result.slots["placed"] & ~result.slots["clipped"]]
    # The anchor is pinned to the reference threshold by ``_unpack`` and cannot be
    # projected, so it is the one station allowed to disagree.
    anchor = int(fit.inputs.stations[fit.layout.anchor_row])
    free = usable[usable["station"] != anchor]
    assert np.abs(free["reached"] - free["target"]).max() < 1e-9


@pytest.mark.slow
def test_a_world_whose_truth_leaves_the_clip_is_reported_unreadable():
    """S8 drifts outside the model's acuity clip, and the projection must say so.

    The gate spent a round asking whether ``d_eff`` rises when the drift
    quadruples, on a world where part of the truth cannot be represented at all.
    A projection that quietly returned the clipped vector would let that happen
    again with a truth-referenced number attached.
    """
    if not _have("S8", SEEDS["S8"]):
        pytest.skip("S8 is not generated")
    fit = _fit_world("S8", SEEDS["S8"])
    result = proj.theta_from_truth("S8", SEEDS["S8"], fit.inputs, fit.layout, fit.static)
    assert result.meta["n_clipped"] > 0
    assert not result.readable


@pytest.mark.slow
def test_a_drifting_world_projects_to_real_drift_and_says_where_it_cannot():
    """S9's mirror of the flat-world test: every S7 zero becomes non-zero.

    S7's test has power because a flat truth *must* invert to no drift.  That
    check passes just as well for a projection that always returns zero, so it
    needs its opposite: on a world the generator really drifted, the same code
    has to produce non-zero innovations, a non-zero within-year spread, and -- the
    part that matters for honesty rather than correctness -- an **unreadable**
    verdict, because 0.88% of S9's station-days lie outside the model's acuity
    clip and a projection that quietly returned the clipped vector would hand a
    truth-referenced number to a truth it cannot represent.

    The round trip stays exact on the slots that *are* representable, which is
    what makes the unreadable flag a statement about the world rather than about
    the arithmetic.
    """
    if not _have("S9", SEEDS["S9"]):
        pytest.skip("S9 is not generated; run scripts/generate_benchmark.py --scenarios S9")
    fit = _fit_world("S9", SEEDS["S9"])
    result = proj.theta_from_truth("S9", SEEDS["S9"], fit.inputs, fit.layout, fit.static)
    zeta = result.theta[fit.layout.slices()["zeta"]]

    assert np.abs(zeta).max() > 1e-3, "a drifting truth must project to real drift"
    assert result.meta["within_year_sd_max"] > 0.0, "a daily walk has within-year spread"
    assert result.meta["n_clipped"] > 0, "part of S9's truth is outside the clip"
    assert not result.readable, "a world with clipped truth must not read as representable"
    # Exact where it can be: the clip is declared, not absorbed.
    assert result.meta["round_trip_max_abs"] < 1e-9


def test_the_inversion_is_exact_on_a_hand_built_career():
    """The arithmetic alone, with no world on disk: a known path recovered.

    ``drift`` is a cumulative sum pinned at the run start, so inverting it is
    differencing.  This pins the convention -- which slot carries which
    innovation, and that the first one carries none -- independently of any
    generated data, so the suite still guards the inversion on a fresh clone.
    """
    gap_sqrt = np.array([1.0, 1.0, np.sqrt(3.0), 1.0])
    sigma = nw.DRIFT_SIGMA * gap_sqrt
    target = np.array([np.log(20.0), np.log(26.0), np.log(18.0), np.log(19.5)])

    level = target[0]
    drift = target - level
    innovation = np.diff(drift, prepend=drift[0])
    zeta = innovation / sigma
    zeta[0] = 0.0

    rebuilt = level + np.cumsum(np.where(np.arange(4) == 0, 0.0, sigma * zeta))
    assert np.abs(rebuilt - target).max() < 1e-12
    assert zeta[0] == 0.0, "the run start carries no innovation"


# --------------------------------------------------------------------------
# The generation-time guard
# --------------------------------------------------------------------------


def test_representability_is_measured_against_the_model_the_fit_uses():
    """The clip the check reads is ``log_rate_ratio``'s, not a copy of it."""
    from gn_next_gen.benchmark.scenarios import representability

    frame = pd.DataFrame(
        {
            "station": [1, 1, 2, 2],
            "date_ord": [0, 1, 0, 1],
            "threshold_msh": [
                nw.THRESHOLD_LO_MSH / 2,  # below
                nw.THRESHOLD_LO_MSH * 2,
                nw.THRESHOLD_HI_MSH * 2,  # above
                nw.THRESHOLD_HI_MSH / 2,
            ],
        }
    )
    reach = representability(frame)
    assert reach["n_station_days_outside"] == 2
    assert reach["n_stations_outside"] == 2
    assert reach["share_station_days_outside"] == 0.5
    assert reach["clip_log_span"] == pytest.approx(
        float(np.log(nw.THRESHOLD_HI_MSH / nw.THRESHOLD_LO_MSH))
    )


@pytest.mark.slow
def test_the_guard_refuses_the_world_it_was_written_for():
    """S8 at 4x drift must fail the check; S9 at 1.75x must pass it.

    A guard that cannot fail on the known-bad case has not been shown to guard
    anything, and S8 is that case: its truth leaves the model's acuity clip on
    5-7% of station-days, and the first monotonicity test -- which found ``d_eff``
    *falling* as the drift rose -- was run on it.
    """
    from dataclasses import replace

    from gn_next_gen.benchmark.scenarios import SCENARIOS, build_realization, representability

    seed = 20268123
    # S8 as it is declared: exempt, so it still builds and stays regenerable.
    assert SCENARIOS["S8"].max_unrepresentable_share == 1.0

    # S8 under the ordinary tolerance: refused, and the message says why.
    strict = replace(SCENARIOS["S8"], max_unrepresentable_share=0.01)
    with pytest.raises(ValueError, match="outside the model's acuity clip"):
        build_realization(strict, seed)

    # S9, at the tolerance it ships with, builds -- and is measurably inside it.
    _truth, network, _config = build_realization(SCENARIOS["S9"], seed)
    reach = representability(network.thresholds)
    assert reach["share_station_days_outside"] <= SCENARIOS["S9"].max_unrepresentable_share


@pytest.mark.slow
def test_the_centred_projection_anchors_each_career_on_its_mean():
    """The same truth, inverted into the centred walk's coordinates.

    ``theta_from_truth`` had the walk's anchoring written into it -- ``level =
    own[0]``, ``drift = own - own[0]`` -- which is the right inversion for a model
    that pins every trajectory at its career start and the wrong one for a model
    that pins it at the career mean.  Under the centred walk the vector would
    still have been a perfectly ordinary parameter vector and the likelihood would
    still have reported a number at it; only the round trip catches it.

    Three things are asserted, and the first is the one with teeth:

    * the round trip holds under **both** layouts, through ``log_rate_ratio``
      itself rather than a re-derivation here;
    * the innovations agree to ~5e-15 between the two, because ``np.diff`` is
      translation invariant **in exact arithmetic** -- subtracting a different
      constant before differencing does perturb the last bit, so this is a tight
      tolerance and not an equality, and the bound is thirteen orders of magnitude
      under the drift it would have to hide;
    * the centred level is each career's mean target, and on a world that drifts
      it is materially different from the walk's first-slot level, which is what
      gives the test power.  On S7, whose truth is flat, the two anchors coincide
      and this check would pass for free.
    """
    scenario, seed = "S9", SEEDS["S9"]
    if not _have(scenario, seed):
        pytest.skip(f"{scenario} is not generated; run scripts/generate_benchmark.py")
    fit = _fit_world(scenario, seed)
    centred = nw.layout_for(fit.inputs, drift_model="centred")

    walk_result = proj.theta_from_truth(scenario, seed, fit.inputs, fit.layout, fit.static)
    centred_result = proj.theta_from_truth(scenario, seed, fit.inputs, centred, fit.static)

    assert centred_result.meta["round_trip_max_abs"] < 1e-9
    assert walk_result.meta["round_trip_max_abs"] < 1e-9

    slices = centred.slices()
    walk_zeta = np.asarray(walk_result.theta[slices["zeta"]], dtype=float)
    centred_zeta = np.asarray(centred_result.theta[slices["zeta"]], dtype=float)
    assert np.abs(walk_zeta - centred_zeta).max() < 1e-12, (
        "the anchor is the whole difference; the innovations must not move with it"
    )

    # Per-career means of the targets the projection was asked to reproduce, on
    # the fit's own grid.  The anchor is excluded: ``_unpack`` pins its level to
    # the reference threshold, so no projection can write one there.
    slots = centred_result.slots
    placed = slots[slots["placed"]]
    means = placed.groupby("station")["target"].mean()
    firsts = placed.groupby("station")["target"].first()
    anchor = int(fit.inputs.stations[centred.anchor_row])

    centred_level = pd.Series(
        np.asarray(centred_result.theta[slices["log_threshold"]], dtype=float),
        index=np.asarray(fit.inputs.stations),
    )
    walk_level = pd.Series(
        np.asarray(walk_result.theta[slices["log_threshold"]], dtype=float),
        index=np.asarray(fit.inputs.stations),
    )
    shared = means.index.drop(anchor, errors="ignore")
    assert np.abs(centred_level.loc[shared] - means.loc[shared]).max() < 1e-12
    assert np.abs(walk_level.loc[shared] - firsts.loc[shared]).max() < 1e-12
    assert np.abs(centred_level.loc[shared] - walk_level.loc[shared]).max() > 1e-3, (
        "on a drifting world the two anchors must disagree, or this test has no power"
    )


@pytest.mark.slow
def test_the_ou_projection_round_trips_and_damps_the_walks_innovations():
    """The same truth inverted into the OU layout, on a world that drifts.

    The walk's inversion is ``zeta = diff(drift) / (sigma sqrt(gap))``; OU's is
    ``zeta = (d_k - phi d_{k-1}) / s_k``, with a decay the walk does not have and
    a different innovation scale.  Writing the walk's inversion into an OU layout
    would still produce a perfectly ordinary parameter vector and the likelihood
    would still report a number at it -- only the round trip catches it, which is
    the lesson the centred arm already taught in this file.

    S9 and not S7, deliberately: S7's truth is flat, so every inversion returns
    zeros and the test would pass for free.

    The second assertion is what says the two layouts are really different
    models.  Recovering the same trajectory through a decaying process needs
    *larger* standardized innovations than through a walk -- OU forgets, so more
    has to be injected to hold the same displacement -- and on a world planted as
    a walk that shows up as an RMS ``zeta`` above the walk's.
    """
    scenario, seed = "S9", SEEDS["S9"]
    if not _have(scenario, seed):
        pytest.skip(f"{scenario} is not generated; run scripts/generate_benchmark.py")
    fit = _fit_world(scenario, seed)
    ou = nw.layout_for(fit.inputs, drift_model="ou")
    # ``fit.static`` already carries the declared length, so it is reused rather
    # than rebuilt: ``make_static`` reconstructs the emission library and needs
    # the survey context the fitted object already holds.
    assert float(fit.static["drift_ell"]) == nw.DRIFT_ELL_YEARS

    walk_result = proj.theta_from_truth(scenario, seed, fit.inputs, fit.layout, fit.static)
    ou_result = proj.theta_from_truth(scenario, seed, fit.inputs, ou, fit.static)

    assert ou_result.meta["round_trip_max_abs"] < 1e-9
    assert walk_result.meta["round_trip_max_abs"] < 1e-9

    slices = ou.slices()
    walk_zeta = np.asarray(walk_result.theta[slices["zeta"]])
    ou_zeta = np.asarray(ou_result.theta[slices["zeta"]])
    assert np.sqrt(np.mean(ou_zeta**2)) > np.sqrt(np.mean(walk_zeta**2))
