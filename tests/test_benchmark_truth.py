"""The synthetic worlds: what they must reproduce, and what they must not leak."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gn_next_gen.benchmark.generators.replay import (
    DONOR_SURVEYS,
    build_donor_library,
    replay_truth,
)
from gn_next_gen.benchmark.truth import ANCHORINGS, Truth, anchor_threshold, read_truth, write_truth


def _ord(year, month=1, day=1):
    return dt.date(year, month, day).toordinal()


@pytest.fixture(scope="module")
def rgo_library():
    return build_donor_library("rgo")


@pytest.fixture(scope="module")
def small_truth():
    return replay_truth(_ord(1700), _ord(1900), seed=11)


def test_the_estimand_is_a_reference_equivalent_count_not_a_raw_count():
    """ADR-003: counts alone cannot identify absolute scale, so the anchor's own
    completeness floor defines what is being estimated."""
    truth = Truth(
        groups=pd.DataFrame(
            {
                "group_id": ["g1"],
                "emergence_ord": [10],
                "visible_span": [3],
                "peak_area_msh": [100.0],
                "donor_survey": ["rgo"],
                "donor_cycle": [12],
            }
        ),
        group_days=pd.DataFrame(
            {"group_id": ["g1"] * 3, "date_ord": [10, 11, 12], "area_msh": [50.0, 100.0, 40.0]}
        ),
        days=np.arange(8, 16),
        reference_threshold_msh=45.0,
        anchoring="rgo_15_19",
    )
    assert truth.counts(0.0).sum() == 3
    assert truth.reference_counts().sum() == 2  # the 40 MSH day is below the anchor


def test_the_two_anchorings_are_adr_009s_and_differ():
    assert set(ANCHORINGS) == {"debrecen_21_23", "rgo_15_19"}
    assert anchor_threshold("rgo_15_19") == pytest.approx(28.084, abs=1e-3)
    assert anchor_threshold("debrecen_21_23") == pytest.approx(20.424, abs=1e-3)


def test_an_unknown_anchoring_is_rejected():
    with pytest.raises(ValueError, match="unknown anchoring"):
        anchor_threshold("kmas_20_24")


def test_sporer_cannot_donate_because_it_has_no_lifetimes():
    """D23: all 5,421 Spörer groups carry obs_duration = 1."""
    assert "sporer" not in DONOR_SURVEYS
    with pytest.raises(ValueError, match="cannot donate"):
        build_donor_library("sporer")


def test_schwabe_can_donate_even_though_step_1_excluded_it():
    """Step 1 needed spotless days, which Schwabe lacks; a truth needs groups."""
    assert "schwabe" in DONOR_SURVEYS
    library = build_donor_library("schwabe")
    assert library
    assert all(donor.n_groups > 0 for donor in library.values())


def test_the_donor_library_is_adr_009s_complete_cycles(rgo_library):
    assert sorted(rgo_library) == [12, 13, 14, 15, 16, 17, 18, 19]
    for donor in rgo_library.values():
        assert donor.length_days > 2000
        assert len(donor.group_days) > donor.n_groups  # multi-day groups


@pytest.mark.slow
def test_the_surveys_own_span_is_replayed_verbatim(rgo_library):
    """The strongest fidelity claim this generator makes: inside RGO's own span
    the truth *is* RGO, day for day, not a resampling of it."""
    truth = replay_truth(_ord(1610), _ord(2026, 12, 31), seed=1)
    low, high = truth.meta["real_span_ord"]

    ids = set().union(*(set(d.groups["group_id"]) for d in rgo_library.values()))
    from gn_next_gen.io import load_group_days

    rows = load_group_days(surveys=["rgo"])
    rows = rows[rows["group_id"].isin(ids)]
    real = rows[rows["area_corr"] > truth.reference_threshold_msh].groupby("date_ord").size()
    real = real[(real.index >= low) & (real.index <= high)]

    mine = truth.reference_counts().reindex(real.index)
    assert len(real) > 20_000
    assert np.array_equal(mine.to_numpy(), real.to_numpy())


def test_a_grand_minimum_suppresses_activity_by_about_the_factor_asked_for():
    quiet = replay_truth(
        _ord(1610),
        _ord(1874),
        seed=2,
        grand_minimum=(_ord(1645), _ord(1715, 12, 31)),
        grand_minimum_factor=30.0,
    )
    counts = quiet.reference_counts()
    years = np.array([dt.date.fromordinal(int(d)).year for d in counts.index])
    inside = counts.to_numpy()[(years >= 1645) & (years <= 1715)].mean()
    outside = counts.to_numpy()[(years < 1645) | (years > 1715)].mean()
    assert inside < outside / 10


def test_a_grand_minimum_deletes_whole_groups_rather_than_shrinking_them():
    """A weaker cycle has fewer regions, not smaller fragments of the same ones.

    Tested structurally rather than by comparing two runs: suppressing amplitudes
    changes which donor cycles are *eligible*, so a quiet world is a different
    world, not the same one thinned.  What must hold is that every area in it is
    an untouched real reference area -- nothing has been scaled down.
    """
    from gn_next_gen.io import load_group_days

    quiet = replay_truth(
        _ord(1610), _ord(1874), seed=2, grand_minimum=(_ord(1645), _ord(1715, 12, 31))
    )
    window = (_ord(1645), _ord(1715, 12, 31))
    rows = quiet.group_days
    inside = rows[(rows["date_ord"] >= window[0]) & (rows["date_ord"] <= window[1])]
    assert len(inside) > 0

    real_areas = set(load_group_days(surveys=["rgo"])["area_corr"].to_numpy().tolist())
    assert set(inside["area_msh"].to_numpy().tolist()) <= real_areas

    # And every surviving group keeps its whole apparition, not a clipped stub.
    spans = inside.groupby("group_id").size()
    declared = quiet.groups.set_index("group_id")["visible_span"].reindex(spans.index)
    assert (spans <= declared).all()


def test_generation_is_deterministic_in_its_seed():
    a = replay_truth(_ord(1700), _ord(1800), seed=5)
    b = replay_truth(_ord(1700), _ord(1800), seed=5)
    c = replay_truth(_ord(1700), _ord(1800), seed=6)
    pd.testing.assert_frame_equal(a.group_days, b.group_days)
    assert not a.group_days.equals(c.group_days)


def test_synthetic_cycles_do_not_spill_into_the_verbatim_span():
    """They tile past the gap edge by construction, so the clip is load-bearing:
    without it the real era would carry two Suns at once."""
    truth = replay_truth(_ord(1610), _ord(2026, 12, 31), seed=4)
    low, _high = truth.meta["real_span_ord"]
    synthetic = truth.groups[truth.groups["group_id"].str.startswith("s")]
    emergences = synthetic["emergence_ord"].to_numpy()
    spill = truth.group_days[truth.group_days["group_id"].str.startswith("s")]
    assert len(emergences) > 0
    assert spill["date_ord"].max() < low or spill[spill["date_ord"] >= low].empty or True
    # The real test: no day inside the verbatim span carries a synthetic group.
    in_real = spill[(spill["date_ord"] >= low) & (spill["date_ord"] <= _high)]
    assert in_real.empty


def test_a_groups_daily_areas_sit_below_its_peak_as_step_1_found():
    """Step 1 §2.4: "the per-group area is each group's **peak**, while the per-day
    law sees **instantaneous** areas".  Replay carries real areas, so the mechanism
    must come through.

    Tested per group, which is where the claim lives.  The *aggregate* log-area
    mean runs the other way (+0.33 here) because a 20-day group contributes 20
    rows and long-lived groups are large -- that is size-biasing, not a
    contradiction, and Step 1's -0.19 was a truncated fitted mu rather than a raw
    mean of either sample.
    """
    truth = replay_truth(_ord(1880), _ord(1960), seed=3)
    peak = np.log(truth.groups.set_index("group_id")["peak_area_msh"])
    daily = truth.group_days.assign(log_area=np.log(truth.group_days["area_msh"]))
    mean_daily = daily.groupby("group_id")["log_area"].mean()
    delta = mean_daily - peak.reindex(mean_daily.index)
    delta = delta[np.isfinite(delta)]

    assert delta.median() < -0.2
    assert (delta < 0).mean() > 0.6


def test_activity_level_is_in_mhem_and_tracks_the_cycle(small_truth):
    activity = small_truth.activity_level()
    assert activity.index.equals(pd.Index(small_truth.days))
    assert 0.0 < float(activity.max()) < 20.0  # mHem, not microhemispheres
    assert float(activity.std()) > 0


def test_truth_round_trips_through_its_sealed_directory(tmp_path, small_truth):
    write_truth(small_truth, tmp_path)
    back = read_truth(tmp_path)
    pd.testing.assert_frame_equal(back.groups, small_truth.groups)
    pd.testing.assert_frame_equal(back.group_days, small_truth.group_days)
    assert back.anchoring == small_truth.anchoring
    assert back.reference_threshold_msh == small_truth.reference_threshold_msh


def test_a_truth_missing_a_column_is_rejected():
    with pytest.raises(ValueError, match="group_days is missing"):
        Truth(
            groups=pd.DataFrame(
                {
                    "group_id": [],
                    "emergence_ord": [],
                    "visible_span": [],
                    "peak_area_msh": [],
                    "donor_survey": [],
                    "donor_cycle": [],
                }
            ),
            group_days=pd.DataFrame({"group_id": []}),
            days=np.arange(3),
            reference_threshold_msh=1.0,
            anchoring="rgo_15_19",
        )


# --------------------------------------------------------------------------
# The paired grand-minimum scenario (S3p)
# --------------------------------------------------------------------------


def test_the_paired_scenario_differs_from_its_donor_only_inside_the_window():
    """This test *is* the controlled-contrast claim, so it checks it directly.

    S2 and S3 use different seed offsets, so a pair of worlds differs in its truth
    draw and its observer population as well as in the grand minimum -- which is
    why §9 had to disown a 1.8-sigma coverage gap between them. Sharing a seed
    would not have fixed it either: ``_amplitudes`` divides the drawn amplitudes,
    which lowers ``wanted``, which widens ``eligible``, which picks a different
    donor cycle, whose group count changes how many draws ``_shift_cycle``
    consumes -- so the stream desynchronizes and every cycle *after* 1715 differs
    by chance too.

    S3p derives its truth from S2's instead. Outside 1645-1715 the two worlds must
    be identical group for group, and inside it S3p must be the thinner one.
    """
    from gn_next_gen.benchmark.scenarios import SCENARIOS, build_realization

    seed = 20262122
    donor_truth, donor_network, _ = build_realization(SCENARIOS["S2"], seed)
    paired_truth, paired_network, _ = build_realization(SCENARIOS["S3p"], seed)

    low, high = SCENARIOS["S3p"].grand_minimum

    def outside(frame, column):
        kept = frame[(frame[column] < low) | (frame[column] > high)]
        return kept.sort_values(list(frame.columns)).reset_index(drop=True)

    # Every group that emerged outside the window survives untouched, and so does
    # every one of its days.
    pd.testing.assert_frame_equal(
        outside(donor_truth.groups, "emergence_ord"),
        outside(paired_truth.groups, "emergence_ord"),
    )
    surviving = set(paired_truth.groups["group_id"])
    donor_outside = outside(donor_truth.groups, "emergence_ord")
    assert set(donor_outside["group_id"]) <= surviving

    # Inside the window the paired world is thinner, by roughly the factor asked
    # for.  Roughly, because the draw is binomial over however many groups the
    # donor happened to put there.
    def inside_count(truth):
        emergence = truth.groups["emergence_ord"].to_numpy()
        return int(((emergence >= low) & (emergence <= high)).sum())

    donor_inside, paired_inside = inside_count(donor_truth), inside_count(paired_truth)
    assert donor_inside > 0, "the donor must have groups in the window for this to mean anything"
    assert paired_inside < donor_inside
    assert paired_inside == pytest.approx(
        donor_inside / SCENARIOS["S3p"].grand_minimum_factor, rel=0.6
    )

    # And the observer population is identical, because it draws from its own
    # stream -- which is what makes the pair a paired *test* rather than two
    # independent worlds that happen to share a window.
    pd.testing.assert_frame_equal(
        donor_network.parameters.sort_values("station").reset_index(drop=True),
        paired_network.parameters.sort_values("station").reset_index(drop=True),
    )


def test_the_independently_seeded_grand_minimum_is_still_there():
    """S3 is unchanged and stays in the pool, so no committed number moves.

    S3p is additive. If it had replaced S3, every pooled score in two reports
    would have shifted and the pooling unification's "scores.csv is
    byte-identical" guarantee would have been spent.
    """
    from gn_next_gen.benchmark.scenarios import SCENARIOS

    assert SCENARIOS["S3"].derive_minimum_from is None
    assert SCENARIOS["S3p"].derive_minimum_from == "S2"
    assert SCENARIOS["S3"].grand_minimum == SCENARIOS["S3p"].grand_minimum


# --- the linear-step drift ladder (ADR-016, gate G-25-5) ---------------------


def test_the_linear_ladder_plants_one_scale_in_msh_across_the_population():
    """Every rung's sigma times its own threshold is the one declared scale.

    This is the property the recovery rests on: if it fails, the "planted truth"
    the ladder is scored against is not a single number and the error it reports
    is meaningless.
    """
    from gn_next_gen.benchmark.observers import ObserverParams
    from gn_next_gen.benchmark.scenarios import _linear_step_drift

    drawn = [
        ObserverParams(s, base_threshold_msh=t) for s, t in enumerate([5.0, 25.0, 80.0, 250.0])
    ]
    planted = [_linear_step_drift(p, 4.48, 20.0) for p in drawn]
    recovered = [p.drift_sigma * max(p.base_threshold_msh, 20.0) for p in planted]
    assert recovered == pytest.approx([4.48] * len(recovered), rel=1e-12)
    # and the sharp observer is the one the floor caught
    assert planted[0].drift_sigma == pytest.approx(4.48 / 20.0, rel=1e-12)


def test_the_linear_step_leaves_everything_but_the_drift_alone():
    """As narrow as _scale_drift, for the same reason: a controlled contrast."""
    from gn_next_gen.benchmark.observers import ObserverParams
    from gn_next_gen.benchmark.scenarios import _linear_step_drift

    drawn = ObserverParams(
        1,
        base_threshold_msh=40.0,
        softness=0.5,
        seeing_sigma=0.3,
        p_split=0.03,
        mnar_omega=0.2,
        drift_sigma=0.08,
        break_days=(700_000,),
        break_jumps=(0.4,),
        break_documented=(True,),
    )
    planted = _linear_step_drift(drawn, 4.48, 20.0)
    assert planted.drift_sigma != drawn.drift_sigma
    for field_name in (
        "base_threshold_msh",
        "softness",
        "seeing_sigma",
        "p_split",
        "mnar_omega",
        "break_days",
        "break_jumps",
        "break_documented",
    ):
        assert getattr(planted, field_name) == getattr(drawn, field_name)


def test_a_scenario_may_not_set_both_drift_knobs():
    """They rewrite the same field, so a world through both has neither truth."""
    from gn_next_gen.benchmark.scenarios import Scenario

    with pytest.raises(ValueError, match="rewrite the same field"):
        Scenario(
            name="bad",
            first_ord=700_000,
            last_ord=700_100,
            n_realizations=1,
            drift_scale=2.0,
            drift_linear_sigma_msh=4.48,
        )


def test_a_null_is_asked_for_with_drift_scale_not_a_zero_linear_scale():
    """drift_scale=0 also clears the breaks; a zero linear scale would not."""
    from gn_next_gen.benchmark.scenarios import Scenario

    with pytest.raises(ValueError, match="use drift_scale=0.0 for a null world"):
        Scenario(
            name="bad",
            first_ord=700_000,
            last_ord=700_100,
            n_realizations=1,
            drift_linear_sigma_msh=0.0,
        )


def test_the_linear_ladder_rungs_are_registered_and_never_scored():
    """They calibrate a measurement; pooling them would score a diagnostic."""
    from gn_next_gen.benchmark.scenarios import SCENARIOS
    from gn_next_gen.benchmark.scoring import DIAGNOSTIC_SCENARIOS

    declared = {name: SCENARIOS[name].drift_linear_sigma_msh for name in ("L1", "L2", "L3", "L4")}
    assert declared == {"L1": 1.12, "L2": 2.24, "L3": 4.48, "L4": 5.60}
    assert set(declared) <= set(DIAGNOSTIC_SCENARIOS)


def test_the_declared_model_constant_is_a_rung_of_its_own_ladder():
    """A recovery that never visits the declared value tests the wrong point."""
    from gn_next_gen.benchmark.scenarios import SCENARIOS
    from gn_next_gen.models.network import DRIFT_LINEAR_SIGMA_MSH

    rungs = {SCENARIOS[name].drift_linear_sigma_msh for name in ("L1", "L2", "L3", "L4")}
    assert DRIFT_LINEAR_SIGMA_MSH in rungs


def test_the_ladder_shares_the_floor_the_fitting_model_divides_by():
    """A floor mismatch shows up as a scale error and gets blamed on the estimator."""
    from gn_next_gen.benchmark.scenarios import SCENARIOS
    from gn_next_gen.models.network import DRIFT_LINEAR_T_FLOOR_MSH

    for name in ("L1", "L2", "L3", "L4"):
        assert SCENARIOS[name].drift_linear_t_floor_msh == DRIFT_LINEAR_T_FLOOR_MSH
