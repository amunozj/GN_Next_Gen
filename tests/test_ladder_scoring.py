"""G-F1's three outcomes: a resolved reading that is close, one that is wrong,
and a scan that measured nothing at all.

The gate used to ask one question of every rung whose planted truth was above
its world's resolvable floor -- is ``mu_hat`` within the bar? -- which scored a
scan that correctly reported "I cannot see this" as a large estimator error.
These tests pin the separation, and pin the guard that stops it becoming a
loophole.
"""

from __future__ import annotations

import importlib.util
import sys

import pandas as pd
import pytest

from gn_next_gen.paths import REPO_ROOT


def _validator():
    key = "_script_validate_drift_on_known_worlds"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(
        key, REPO_ROOT / "scripts" / "validate_drift_on_known_worlds.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


def _rungs(rows: list[dict]) -> pd.DataFrame:
    """A ladder frame with only the columns the scoring reads."""
    frame = pd.DataFrame(rows)
    frame["abs_error"] = frame["error"].abs()
    return frame


def test_a_scan_reading_below_its_own_floor_is_unresolved_not_wrong():
    """The whole point: no measurement is a different outcome from a bad one."""
    nw = _validator()
    scored = nw.score_ladder(
        _rungs(
            [
                # read nothing: mu_hat sits under the floor, and is far from truth
                {"mu_hat": -1.5, "mu_floor": -0.8, "error": -1.613, "above_floor": True},
                # read something, and got it right
                {"mu_hat": 1.5, "mu_floor": -1.1, "error": 0.000, "above_floor": True},
                # read something, and got it wrong
                {"mu_hat": 2.0, "mu_floor": -0.6, "error": 0.277, "above_floor": True},
            ]
        )
    )
    assert list(scored["outcome"]) == ["unresolved", "pass", "fail"]
    assert list(scored["resolved"]) == [False, True, True]


def test_the_unresolved_rung_is_kept_out_of_the_pass_rate():
    """It is reported, not silently dropped and not counted as a failure."""
    nw = _validator()
    verdict = nw.ladder_verdict(
        nw.score_ladder(
            _rungs(
                [
                    {"mu_hat": -1.5, "mu_floor": -0.8, "error": -1.613, "above_floor": True},
                    {"mu_hat": 1.5, "mu_floor": -1.1, "error": 0.000, "above_floor": True},
                ]
            )
        )
    )
    assert verdict["n_rungs"] == 2
    assert verdict["n_resolved"] == 1
    assert verdict["n_unresolved"] == 1
    assert verdict["n_pass"] == 1
    assert verdict["worst_resolved_error"] == pytest.approx(0.0, abs=1e-9)


def test_a_ladder_that_resolved_almost_nothing_does_not_pass():
    """The loophole the resolved-share bar closes.

    One rung resolved and correct is 1 of 1 on the pass rate alone, which would
    read as a clean sweep of a ladder that measured nothing seven times.
    """
    nw = _validator()
    rows = [{"mu_hat": -3.0, "mu_floor": -2.0, "error": -2.0, "above_floor": True}] * 7
    rows.append({"mu_hat": 1.5, "mu_floor": -1.1, "error": 0.0, "above_floor": True})
    verdict = nw.ladder_verdict(nw.score_ladder(_rungs(rows)))
    assert verdict["n_pass"] == verdict["n_resolved"] == 1
    assert verdict["all_resolved_pass"] is True
    assert verdict["enough_resolved"] is False
    assert verdict["passes"] is False


def test_a_ladder_passes_only_when_both_halves_hold():
    nw = _validator()
    rows = [
        {"mu_hat": 1.5, "mu_floor": -1.1, "error": 0.0, "above_floor": True},
        {"mu_hat": 0.8, "mu_floor": -0.7, "error": -0.01, "above_floor": True},
        {"mu_hat": 1.3, "mu_floor": -0.6, "error": 0.1, "above_floor": True},
        {"mu_hat": -3.0, "mu_floor": -2.0, "error": -2.0, "above_floor": True},
    ]
    verdict = nw.ladder_verdict(nw.score_ladder(_rungs(rows)))
    assert verdict["resolved_share"] == pytest.approx(0.75)
    assert verdict["passes"] is True


def test_the_scoring_uses_the_point_estimate_and_not_the_interval():
    """Deliberately the stricter of the two tests.

    ``mu_lo > mu_floor`` is arguably the better statistic and is not used: it is
    laxer, and a gate loosened after seeing a result it then passes is not a
    gate. This pins the choice so it cannot drift back.
    """
    nw = _validator()
    frame = _rungs(
        # mu_hat clears the floor, but the interval reaches well below it
        [{"mu_hat": -1.0, "mu_floor": -1.2, "error": 0.1, "above_floor": True}]
    )
    frame["mu_lo"] = -1.6
    assert bool(nw.score_ladder(frame)["resolved"].iloc[0]) is True


def test_a_rung_below_its_floor_is_not_scored_at_all():
    """above_floor is the prior question: should this have been resolvable?"""
    nw = _validator()
    scored = nw.score_ladder(
        _rungs([{"mu_hat": -3.0, "mu_floor": -2.0, "error": -2.0, "above_floor": False}])
    )
    assert scored["outcome"].iloc[0] == "not-scored"
    assert nw.ladder_verdict(scored)["n_rungs"] == 0


def test_the_published_log_ladder_rescores_without_its_numbers_moving():
    """The rule has to hold on every ladder on disk, not just the new one.

    ``passes_gf1`` keeps meaning what it meant when report 18 published it; the
    new columns sit beside it.
    """
    nw = _validator()
    published = pd.read_csv(REPO_ROOT / "docs" / "results" / "data" / "step3_forward_ladder.csv")
    arm = published[published["reading"] == "measured+white"]
    verdict = nw.ladder_verdict(nw.score_ladder(arm))
    assert (verdict["n_resolved"], verdict["n_rungs"]) == (6, 8)
    assert verdict["n_pass"] == 3
    assert verdict["passes"] is False
    # unchanged, and still the number report 18 carries
    assert int(arm[arm["above_floor"]]["passes_gf1"].sum()) == 3
