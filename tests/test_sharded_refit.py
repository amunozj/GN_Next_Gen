"""The shared sharded-refit runner: which cells, which tag, which flags.

These are cheap structural tests. They do not run a fit; what they pin is the
part that three re-measures now share and that a fourth will inherit -- above
all that a tagged refit cannot reach the released cells, which is the guarantee
every one of those comparisons rests on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from gn_next_gen.benchmark import sharded_refit as sr


@pytest.fixture
def job(tmp_path):
    return sr.ShardedRefit(tag="breaks", methods=("NetCal", "NetCal-M"), root=tmp_path)


def test_released_cells_are_invisible_to_a_tagged_refit(job, monkeypatch, tmp_path):
    """``worlds()`` lists released cells only, and never a tagged one.

    A tagged cell showing up here would make the refit re-refit its own output,
    and on a second pass would quietly double the grid.
    """
    baselines = tmp_path / "baselines"
    for name in ("seed-0001", "seed-0002", "seed-0001__netcalh", "seed-0003__breaks"):
        (baselines / "S1" / name).mkdir(parents=True)
    monkeypatch.setattr(sr, "BASELINES", baselines)

    assert job.worlds() == [("S1", 1), ("S1", 2)]


def test_the_command_carries_the_tag_and_the_extra_flags(job):
    """The tag is what keeps a re-measure off the released grid, so it is pinned."""
    command = job.command("S2", [7, 9], "0-7")

    assert command[:3] == ["taskset", "-c", "0-7"]
    assert command[3] == sys.executable
    assert "--tag" in command and command[command.index("--tag") + 1] == "breaks"
    assert command[command.index("--methods") + 1 : command.index("--methods") + 3] == [
        "NetCal",
        "NetCal-M",
    ]
    assert command[command.index("--seeds") + 1 : command.index("--seeds") + 3] == ["7", "9"]
    assert command[-2:] == ["--jobs", "1"]
    assert "--covariance-drift" not in command


def test_extra_args_reach_the_runner(tmp_path):
    """The covariance-drift arm's one difference, passed through verbatim."""
    job = sr.ShardedRefit(
        tag="covdrift",
        methods=("NetCal",),
        root=tmp_path,
        extra_args=("--covariance-drift",),
    )
    assert "--covariance-drift" in job.command("S1", [1], "0-7")


def test_shards_are_round_robin_so_one_card_does_not_get_a_whole_scenario(job):
    """Scenario sizes are unequal; contiguous blocks would unbalance the cards."""
    assignment = [job.shard_of(i, 3) for i in range(9)]
    assert assignment == [0, 1, 2, 0, 1, 2, 0, 1, 2]


def test_each_shard_gets_its_own_cores(job):
    """Overlapping core ranges would oversubscribe this shared machine."""
    ranges = {
        shard: job.command("S1", [1], f"{shard * 8}-{shard * 8 + 7}")[2] for shard in range(3)
    }
    assert ranges == {0: "0-7", 1: "8-15", 2: "16-23"}


def test_the_four_runners_agree_on_what_they_are(tmp_path):
    """Each wrapper names a distinct tag, so two can never land on one directory."""
    import importlib.util

    tags, roots = {}, set()
    for name in ("run_netcal_h", "run_covdrift_rescore", "run_breaks_refit", "run_cov_pair"):
        path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tags[name] = module.TAG
        roots.add(module.refit(tmp_path).tag)
        assert module.__doc__, f"{name} lost its docstring"

    assert tags == {
        "run_netcal_h": "netcalh",
        "run_covdrift_rescore": "covdrift",
        "run_breaks_refit": "breaks",
        "run_cov_pair": "covpair",
    }
    assert len(roots) == 4


def test_the_covariance_pair_refits_both_arms_over_the_pooled_scenarios_only():
    """The contrast is pooled S2-S4, and both arms must share one job.

    The flag is deliberately absent: ``run_baselines.py --covariance-drift`` applies
    to every method in a run, which would give both arms the wide sandwich and leave
    nothing to compare.  ``NetCal-D`` carries it instead.
    """
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_cov_pair.py"
    spec = importlib.util.spec_from_file_location("run_cov_pair", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.METHODS == ("NetCal", "NetCal-D")
    assert module.SCENARIOS == ("S2", "S3", "S4")
    assert module.EXTRA_ARGS == ()
    job = module.refit(Path("/tmp"))
    assert job.scenarios == ("S2", "S3", "S4")
    assert "--covariance-drift" not in job.command("S2", [1], "0-7")
