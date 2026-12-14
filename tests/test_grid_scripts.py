"""The long-run scripts: the properties an unattended overnight run depends on.

These are cheap static checks, not end-to-end runs. They exist because the
failure they guard against is expensive and silent: a grid that starts, fails
every cell for a reason unrelated to the science, and reports each one as an
ordinary cell failure.
"""

from __future__ import annotations

import ast
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from gn_next_gen.paths import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"
ORCHESTRATOR = SCRIPTS / "run_step2_grid.sh"


def _load(name: str):
    """Import a script by path, without running its main()."""
    import importlib.util

    key = f"_script_{name}"
    spec = importlib.util.spec_from_file_location(key, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: pickle resolves a function by module name, so an
    # unregistered module makes every function in it look unpicklable and the
    # test would fail on its own fixture rather than on the code.
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("script", "worker"),
    [("run_baselines", "run_cell"), ("generate_benchmark", "build_one")],
)
def test_the_parallel_worker_is_picklable(script, worker):
    """``ProcessPoolExecutor`` pickles the callable it is handed.

    A nested function cannot be pickled, so submitting a closure makes every
    task fail with "Can't get local object" -- which is what ``--jobs 8`` did
    on a 189-cell trial run, reporting each one as a cell failure rather than
    as the one structural fault it was.
    """
    module = _load(script)
    function = getattr(module, worker)
    assert function.__qualname__ == worker, (
        f"{worker} is nested inside {function.__qualname__}; a worker must be module-level"
    )
    pickle.loads(pickle.dumps(function))


@pytest.mark.parametrize("script", ["run_baselines", "generate_benchmark"])
def test_nothing_local_is_submitted_to_a_process_pool(script):
    """The same fault, caught at the call site rather than at the symbol."""
    tree = ast.parse((SCRIPTS / f"{script}.py").read_text())
    local_functions = {
        node.name
        for parent in ast.walk(tree)
        if isinstance(parent, ast.FunctionDef)
        for node in parent.body
        if isinstance(node, ast.FunctionDef)
    }
    submitted = [
        node.args[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "submit"
        and node.args
        and isinstance(node.args[0], ast.Name)
    ]
    offenders = sorted(set(submitted) & local_functions)
    assert offenders == [], f"{script} submits locally-defined {offenders} to a pool"


def test_every_long_script_writes_its_own_lineage_file():
    """Several share one log directory, and ADR-002 wants lineage per run."""
    names = set()
    for script in ("generate_benchmark", "run_baselines", "score_benchmark"):
        text = (SCRIPTS / f"{script}.py").read_text()
        assert "write_lineage(" in text, script
        assert "filename=" in text, f"{script} does not name its lineage file"
        names.add(script)
    assert len(names) == 3


def test_the_orchestrator_is_executable_and_parses():
    assert ORCHESTRATOR.is_file()
    assert ORCHESTRATOR.stat().st_mode & 0o111, "run_step2_grid.sh is not executable"
    result = subprocess.run(
        ["bash", "-n", str(ORCHESTRATOR)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_the_orchestrator_respects_the_one_hard_barrier():
    """Generation must complete before anything that reads a world starts.

    The runners glob for *complete* realizations, so one started early would
    quietly process a subset and look finished.
    """
    text = ORCHESTRATOR.read_text()
    generate_at = text.index("stage generate")
    for later in ("stage baselines", "stage structural", "stage sampling", "stage figures"):
        assert text.index(later) > generate_at, f"{later} is ordered before generation"
    # And the generation stage aborts the run rather than letting them proceed.
    assert "ABORTING" in text[generate_at : generate_at + 1200]


def test_the_orchestrator_reports_help_without_running_anything():
    result = subprocess.run(
        [sys.executable and "bash", str(ORCHESTRATOR), "--help"],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0
    assert "--detach" in result.stdout
    assert "--status" in result.stdout
    assert "START" not in result.stdout, "--help started a stage"


def test_status_is_safe_before_anything_has_run(tmp_path):
    """--status must never be the thing that launches the grid."""
    text = ORCHESTRATOR.read_text()
    status_case = text.index("--status) status; exit 0 ;;")
    first_stage = text.index("stage a157")
    assert status_case < first_stage
    assert Path(ORCHESTRATOR).read_text().count("exit 0 ;;") >= 1


def _dry_run(*args: str) -> str:
    result = subprocess.run(
        ["bash", str(ORCHESTRATOR), "--dry-run", *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_a_dry_run_lists_every_stage_and_respects_the_real_barriers():
    """Every stage appears, and the orderings the script actually promises hold.

    This asserted a strict source order of all seven and was **flaky**: three of
    the stages are launched as a concurrent group, so their lines interleave
    nondeterministically.  It passed on an idle machine and failed twice in three
    runs at a load average of 147, which is exactly the sort of failure that gets
    dismissed as noise.

    What the script does promise is the barrier structure, and that is what is
    pinned here: nothing that reads a world may start before `generate`, scoring
    comes after the fits it scores, and figures come last.
    """
    out = _dry_run()
    stages = ["a157", "generate", "baselines", "structural", "sampling", "score", "figures"]
    at = {}
    for name in stages:
        token = f"would run  {name}"
        assert token in out, f"{name} missing from the dry run:\n{out}"
        at[name] = out.index(token)

    # The one hard dependency: generation is a barrier for everything that reads a
    # world.  A runner started early globs for *complete* realizations and would
    # quietly process a subset while looking finished.
    for reader in ("baselines", "structural", "sampling"):
        assert at["generate"] < at[reader], f"{reader} must come after generate:\n{out}"
    assert at["baselines"] < at["score"], out
    assert at["score"] < at["figures"], out
    assert at["figures"] == max(at.values()), out


def test_repeated_name_flags_are_emitted_once_for_argparse():
    """``nargs="*"`` keeps only the LAST occurrence of a repeated flag.

    Passing ``--scenarios S1 --scenarios S2 --scenarios S5`` therefore runs one
    scenario, silently. The orchestrator must emit ``--scenarios S1 S2 S5``.
    """
    out = _dry_run("--scenarios", "S1", "S2", "S5", "--methods", "HoSc98", "CEA17")
    generate = next(line for line in out.splitlines() if "would run  generate" in line)
    assert "--scenarios S1 S2 S5" in generate
    assert generate.count("--scenarios") == 1

    baselines = next(line for line in out.splitlines() if "would run  baselines" in line)
    assert "--methods HoSc98 CEA17" in baselines
    assert baselines.count("--methods") == 1


def test_the_jobs_flag_reaches_every_runner():
    out = _dry_run("--jobs", "12")
    for name in ("generate", "baselines", "structural"):
        line = next(line for line in out.splitlines() if f"would run  {name}" in line)
        assert "--jobs 12" in line, line


def test_a_dry_run_writes_nothing():
    before = (
        sorted((REPO_ROOT / "outputs" / "step2" / "logs").glob("*"))
        if (REPO_ROOT / "outputs" / "step2" / "logs").is_dir()
        else []
    )
    _dry_run()
    after = (
        sorted((REPO_ROOT / "outputs" / "step2" / "logs").glob("*"))
        if (REPO_ROOT / "outputs" / "step2" / "logs").is_dir()
        else []
    )
    assert before == after


def test_progress_records_the_orchestrators_run_id(tmp_path, monkeypatch):
    """--status tells this run's files from an earlier run's by run_id.

    An mtime gap cannot do it: an early stage legitimately finishes long before
    a late one, and treating that as staleness flagged a healthy 459-cell grid
    as leftovers.
    """
    from gn_next_gen.benchmark.progress import Progress

    monkeypatch.setenv("GN_RUN_ID", "20261122T173352-42")
    first = Progress(tmp_path / "a_progress.json", total=2, label="a")
    second = Progress(tmp_path / "b_progress.json", total=2, label="b")
    import json as _json

    assert _json.loads(first.path.read_text())["run_id"] == "20261122T173352-42"
    assert _json.loads(second.path.read_text())["run_id"] == "20261122T173352-42"


def test_progress_falls_back_to_its_pid_when_run_standalone(tmp_path, monkeypatch):
    import json as _json
    import os

    from gn_next_gen.benchmark.progress import Progress

    monkeypatch.delenv("GN_RUN_ID", raising=False)
    progress = Progress(tmp_path / "c_progress.json", total=1, label="c")
    assert _json.loads(progress.path.read_text())["run_id"] == str(os.getpid())


def test_the_orchestrator_exports_a_run_id_before_any_stage():
    text = ORCHESTRATOR.read_text()
    assert "export GN_RUN_ID=" in text
    assert text.index("export GN_RUN_ID=") < text.index("stage a157")


# --- staleness: a resumed run must not reuse work the current code would not write


def test_a_world_from_an_older_generator_is_not_complete(tmp_path):
    """The guard that makes the re-run safe to launch without --force.

    `is_complete` used to ask only whether the files were there, so changing the
    generator left every stage skipping worlds it would no longer produce, and the
    scores came out of a mixture of two generators with nothing to say which.
    """
    import json

    from gn_next_gen.benchmark.store import (
        GENERATOR_VERSION,
        OPEN_FILES,
        SEALED_FILES,
        is_complete,
        realization_dir,
    )

    base = realization_dir("S1", 7, root=tmp_path)
    (base / "open").mkdir(parents=True)
    (base / "sealed").mkdir(parents=True)
    for name in OPEN_FILES:
        (base / "open" / name).write_bytes(b"")
    for name in SEALED_FILES:
        (base / "sealed" / name).write_bytes(b"")

    (base / "config.json").write_text(json.dumps({"generator_version": GENERATOR_VERSION - 1}))
    assert not is_complete("S1", 7, root=tmp_path)

    (base / "config.json").write_text(json.dumps({"generator_version": GENERATOR_VERSION}))
    assert is_complete("S1", 7, root=tmp_path)

    (base / "config.json").write_text("{not json")
    assert not is_complete("S1", 7, root=tmp_path)


def test_a_fit_without_the_uncertainty_columns_is_rerun(tmp_path):
    """Same argument one layer up: the files exist, the information does not."""
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "run_baselines", Path(__file__).resolve().parents[1] / "scripts" / "run_baselines.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    cell = module.cell_dir("S1", 7, root=tmp_path)
    cell.mkdir(parents=True)
    old = pd.DataFrame({"date_ord": [1], "gn": [1.0], "gn_sd": [0.5]})
    old.to_parquet(cell / "HoSc98_series.parquet", index=False)
    assert not module.cell_done("S1", 7, "HoSc98", root=tmp_path)

    current = old.assign(gn_sd_factor=0.4, gn_sd_spread=0.3)
    current.to_parquet(cell / "HoSc98_series.parquet", index=False)
    assert module.cell_done("S1", 7, "HoSc98", root=tmp_path)


# --- Step 3's runner: staleness, not just presence ------------------------


def _load_runner():
    import importlib.util

    from gn_next_gen.paths import SCRIPTS

    spec = importlib.util.spec_from_file_location(
        "run_network_calibration", SCRIPTS / "run_network_calibration.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_run_is_done_only_if_it_carries_the_current_columns(tmp_path):
    """ "The file is there" is not "the file is what this code would write".

    Provenance: the first real Step 3 grid finished R1 and R2 -- the two
    *released* series -- before ``first_year`` was added to the observer table. A
    presence-only check would have skipped them on every relaunch and published
    the stale schema. Step 2 hit the same thing once and fixed it the same way.
    """
    import pandas as pd

    runner = _load_runner()
    root = tmp_path / "runs"

    assert not runner.is_done("R1", root=root)

    directory = root / "R1"
    directory.mkdir(parents=True)
    pd.DataFrame({"date_ord": [1], "gn": [1.0]}).to_parquet(
        directory / "series.parquet", index=False
    )
    (directory / "meta.json").write_text("{}")
    # Series and meta present, observers missing: not done.
    assert not runner.is_done("R1", root=root)

    # Missing a *result* column: redo it.
    stale = pd.DataFrame({"station": [1], "factor": [1.0]})
    stale.to_parquet(directory / "observers.parquet", index=False)
    assert not runner.is_done("R1", root=root), "a stale schema must be redone"

    # All the result columns present: keep it, even without the graph diagnostics
    # that decorate a figure. The guard is there to stop stale *answers* being
    # published, not to force a refit over a column that costs 0.3 s to recompute
    # -- the first version demanded `first_year` and would have thrown away
    # thirteen valid runs including both released series.
    current = stale.assign(factor_sd=[0.1], recovered_threshold_msh=[30.0])
    current.to_parquet(directory / "observers.parquet", index=False)
    assert runner.is_done("R1", root=root)


def test_the_runner_pins_the_cpu_before_importing_jax():
    """The bug that lost 101 of 102 benchmark cells to CUDA OOM.

    The pin has to happen before *anything* imports JAX, so it lives above the
    package imports rather than inside ``main``. Pinning it afterwards is a no-op
    that looks correct.
    """
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "run_network_calibration.py").read_text()
    pin = source.index('os.environ.setdefault("JAX_PLATFORMS"')
    first_package_import = source.index("from gn_next_gen")
    assert pin < first_package_import, "the device pin must precede any JAX import"
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" in source


def test_the_orchestrator_exports_the_device_and_checks_progress_files():
    """A stage that achieved nothing must not be able to print "ok"."""
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "run_step3_grid.sh").read_text()
    assert "export JAX_PLATFORMS=" in source
    assert "stage_failures" in source
    # The path the failures are actually recorded at, which the first version got
    # wrong and so reported nothing.
    assert "outputs/step2/logs/baselines_progress.json" in source
    assert "outputs/step3/runs/progress.json" in source


def test_a_run_under_a_different_bootstrap_is_stale(tmp_path):
    """Mixing bootstrap sizes in one grid makes ``median_inflation`` meaningless.

    §8 of the results doc reads that column *across* runs -- it is how R1's 10.02
    was spotted against the replicates' 3.3-4.2 -- so a grid half at 200
    resamples and half at 2000 would be comparing bootstrap sizes rather than
    configurations.  Asking for an override therefore makes every run fitted
    under a different one pending again, while the default keeps the old
    behaviour exactly.
    """
    import json

    import pandas as pd

    runner = _load_runner()
    root = tmp_path / "runs"
    directory = root / "R1"
    directory.mkdir(parents=True)
    pd.DataFrame({"date_ord": [1], "gn": [1.0]}).to_parquet(
        directory / "series.parquet", index=False
    )
    pd.DataFrame(
        {"station": [1], "factor": [1.0], "factor_sd": [0.1], "recovered_threshold_msh": [30.0]}
    ).to_parquet(directory / "observers.parquet", index=False)
    (directory / "meta.json").write_text(json.dumps({"n_bootstrap": 200, "n_draws": 400}))

    # No override: the bootstrap is not inspected at all.
    assert runner.is_done("R1", root=root)
    assert runner.is_done("R1", root=root, uncertainty={})

    assert runner.is_done("R1", root=root, uncertainty={"n_bootstrap": 200})
    assert not runner.is_done("R1", root=root, uncertainty={"n_bootstrap": 2000})
    assert not runner.is_done("R1", root=root, uncertainty={"n_draws": 800})

    # A run fitted before the key existed cannot be shown to match it.
    (directory / "meta.json").write_text(json.dumps({"n_bootstrap": 200}))
    assert not runner.is_done("R1", root=root, uncertainty={"n_draws": 400})


def test_the_runner_can_override_the_config_bootstrap():
    """The override exists so the uncertainty can be re-measured without editing
    a YAML file that thirteen runs on disk were produced from."""
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "run_network_calibration.py").read_text()
    assert '"--n-bootstrap"' in source
    assert '"--n-draws"' in source
    # The override has to reach the fit, not just the parser.
    assert 'uncertainty = {**params["uncertainty"], **(uncertainty_overrides or {})}' in source


def test_step2_figures_never_draw_a_later_steps_methods(tmp_path):
    """The regression F10: Step 3 writes into the same `scores.csv`.

    `make_step2_figures.py` drew whatever the scorer's table held, so the first
    rebuild after Step 3's grid returned Step 2's committed figures with `NetCal`
    rows in them -- while Step 3 §9 says it redraws those comparisons under its
    own codes and leaves Step 2's alone.
    """
    import pandas as pd

    from gn_next_gen.viz.benchmark import STEP2_METHODS

    module = _load("make_step2_figures")
    table = tmp_path / "scores.csv"
    pd.DataFrame(
        {
            "scenario": ["S2"] * 4,
            "seed": [1, 1, 1, 1],
            "method": ["HoSc98", "naive-median", "NetCal", "NetCal-M"],
            "crmse_yearly": [0.3, 0.4, 0.5, 0.6],
        }
    ).to_csv(table, index=False)

    kept = module._read(table)
    assert set(kept["method"]) == {"HoSc98", "naive-median"}
    assert "NetCal" not in set(kept["method"])
    # The eleven are the seven baselines and the four floors, and nothing else.
    assert len(STEP2_METHODS) == 11
    assert not any(m.startswith("NetCal") for m in STEP2_METHODS)


def test_step2_figures_pass_through_a_table_without_methods(tmp_path):
    """The filter must not swallow the tables that have no `method` column."""
    import pandas as pd

    module = _load("make_step2_figures")
    table = tmp_path / "cut.csv"
    pd.DataFrame({"year": [1700, 1701], "edges": [0, 2]}).to_csv(table, index=False)
    assert len(module._read(table)) == 2
    assert module._read(tmp_path / "absent.csv") is None


def test_a_run_fitted_without_the_repair_is_stale_under_it(tmp_path):
    """The repair knobs have to make an old run pending, or a grid mixes fits.

    ``--bounded`` and ``--settle`` change the mode, not just the interval around
    it, so a grid that resumed over runs fitted without them would hold two
    different estimators under one name -- and the thing §8 compares across runs
    is exactly ``median_inflation``. Same mechanism as the bootstrap override,
    which is why it is checked the same way: these are the keys a resumed grid
    would otherwise silently honour.
    """
    import json

    import pandas as pd

    runner = _load_runner()
    root = tmp_path / "runs"
    directory = root / "R1"
    directory.mkdir(parents=True)
    pd.DataFrame({"date_ord": [1], "gn": [1.0]}).to_parquet(
        directory / "series.parquet", index=False
    )
    pd.DataFrame(
        {"station": [1], "factor": [1.0], "factor_sd": [0.1], "recovered_threshold_msh": [30.0]}
    ).to_parquet(directory / "observers.parquet", index=False)
    (directory / "meta.json").write_text(
        json.dumps({"n_bootstrap": 200, "n_draws": 400, "bounded": False, "settle": False})
    )

    assert runner.is_done("R1", root=root)
    for key in ("bounded", "settle"):
        assert not runner.is_done("R1", root=root, uncertainty={key: True}), (
            f"a run fitted with {key}=False must be pending when {key}=True is asked for"
        )
    # And asking for what it already has leaves it done.
    assert runner.is_done("R1", root=root, uncertainty={"bounded": False, "settle": False})


def _centred_guards():
    return _load("run_benchmark_truth")


def test_the_reused_null_must_sit_on_the_centred_arms_own_grid(tmp_path):
    """A mismatched grid stops the run; it does not produce a number.

    The centred arm's whole saving is that it reads the walk arm's persisted
    ``pinned`` fit instead of refitting one.  If that fit were on a different slot
    grid -- a world regenerated, a different ``min_overlap_days`` -- every
    objective below it would be a difference of two functions rather than of two
    points, and it would look like an ordinary number.
    """
    import types

    import numpy as np
    import pandas as pd

    module = _centred_guards()
    cell = tmp_path / "S7" / "seed-1"
    (cell / "pinned").mkdir(parents=True)
    pd.DataFrame(
        {"station": [1, 1, 2], "year": [1874, 1875, 1874], "n_days": [10, 10, 10]}
    ).to_parquet(cell / "pinned" / "slots.parquet", index=False)

    matching = types.SimpleNamespace(
        inputs=types.SimpleNamespace(
            slot_station=np.array([1, 1, 2]), slot_year=np.array([1874, 1875, 1874])
        )
    )
    module._check_same_grid_as_pinned(matching, cell)  # must not raise

    for bad in (
        np.array([1, 1, 2]),  # same stations, different years below
        np.array([1, 2, 2]),
    ):
        mismatched = types.SimpleNamespace(
            inputs=types.SimpleNamespace(slot_station=bad, slot_year=np.array([1874, 1876, 1874]))
        )
        with pytest.raises(SystemExit, match="different slot grid"):
            module._check_same_grid_as_pinned(mismatched, cell)


def test_a_null_that_is_not_shared_between_the_drift_models_stops_the_run(monkeypatch):
    """The reuse is checked **exactly**, and a disagreement is fatal.

    Under ``freeze_drift`` the walk and the centred walk are the same function, so
    the persisted null serves both arms.  That is pinned on a real network by
    ``test_a_frozen_drift_block_makes_the_two_models_the_same_function``; what is
    checked here is the other half -- that if it ever stopped being true, the
    script would stop rather than quietly report every Delta against the wrong
    null.  An approximate agreement is not good enough and is not accepted.
    """
    import numpy as np

    module = _centred_guards()
    calls = {"n": 0}

    def disagreeing(vector, inputs, layout, static):
        calls["n"] += 1
        return float(calls["n"])  # a different value each call

    monkeypatch.setattr(module.nw, "composite_loglik", disagreeing)
    monkeypatch.setattr(module.nw, "layout_for", lambda inputs, **kw: object())
    with pytest.raises(SystemExit, match="not the same function"):
        module._check_pinned_is_shared(np.zeros(3), object(), {})


def _cell_tree(root: Path) -> None:
    """A scenario with one released cell and one re-scored cell beside it."""
    for tag in ("", "__covdrift", "__structural"):
        directory = root / "S2" / f"seed-4242{tag}"
        directory.mkdir(parents=True)
        for method in ("NetCal", "CEA17"):
            (directory / f"{method}_series.parquet").write_bytes(b"")


def test_the_scorer_keeps_a_re_scored_arm_out_of_the_released_table(tmp_path):
    """A tagged cell must never be counted as another realization of its world.

    The re-score writes ``seed-NNNN__covdrift`` next to ``seed-NNNN``, and both
    carry a ``NetCal_series.parquet`` for the same (scenario, seed). If the glob
    did not split on the tag, the released table would silently gain a second
    NetCal row per world -- fitted under a different covariance -- and the
    before/after comparison would be against a pool containing the after.
    """
    score = _load("score_benchmark")
    _cell_tree(tmp_path)

    released = score._cells(tmp_path, tagged=False)
    assert {c[3] for c in released} == {""}
    assert len(released) == 2  # two methods, one untagged cell

    covdrift = score._cells(tmp_path, tagged=True, tag_wanted="covdrift")
    assert {c[3] for c in covdrift} == {"covdrift"}
    assert len(covdrift) == 2

    # And the seed survives the tag: the re-scored cell is the *same world* as
    # the released one, which is the only reason the pairing is legitimate.
    assert {c[1] for c in covdrift} == {c[1] for c in released} == {4242}


def test_asking_for_one_tag_does_not_sweep_up_every_other(tmp_path):
    """``tagged=True`` alone would pool the covariance arm with the structural one.

    Both are tagged directories under the same scenario, and they answer
    different questions on different fits; one table holding both would be
    meaningless. The structural ensemble is what ``--structural`` has always
    meant, so the tag selector has to be narrower than it.
    """
    score = _load("score_benchmark")
    _cell_tree(tmp_path)

    everything_tagged = score._cells(tmp_path, tagged=True)
    assert {c[3] for c in everything_tagged} == {"covdrift", "structural"}

    only_one = score._cells(tmp_path, tagged=True, tag_wanted="structural")
    assert {c[3] for c in only_one} == {"structural"}


# --- arm reuse must not cross a code change (the A1 guard) ----------------


def _arm_on_disk(root: Path, arm: str, run: str, *, spectrum=True, lineage=None):
    """Lay down an arm's directory the way a finished fit leaves it."""
    import json

    directory = root / arm / run
    directory.mkdir(parents=True, exist_ok=True)
    meta = {"n_parameters": 7510}
    if spectrum:
        meta["drift_spectrum"] = {"d_eff": 4905.2, "n_block": 5439}
    (directory / "meta.json").write_text(json.dumps(meta))
    if lineage is not None:
        (directory / "lineage.json").write_text(json.dumps(lineage))
    return directory


def test_an_arm_fitted_at_other_code_is_not_reused(tmp_path):
    """The defect that cost Step 3 a published number.

    Three arms fitted before the ridge removal were read beside three fitted
    after it. Both families had a perfectly good ``drift_spectrum`` dict, which
    was the whole test, so the stale three counted as done and the 112x ratio
    taken off the pair measured the commit between them as much as either axis.
    """
    module = _load("run_drift_spectrum_experiment")
    run = module.ALL_ARMS["mu-0"][0]

    _arm_on_disk(
        tmp_path,
        "mu-0",
        run,
        lineage={"code_state": {"commit": "a" * 40, "source_sha256": "a" * 64}},
    )
    reason = module.arm_staleness("mu-0", root=tmp_path)
    assert reason is not None and reason.startswith("stale:")
    assert not module.arm_done("mu-0", root=tmp_path)
    # Knowingly reusable, and it has to be said out loud to happen.
    assert module.arm_done("mu-0", root=tmp_path, allow_stale=True)


def test_an_arm_at_this_code_is_reused(tmp_path):
    """The guard must not make every run a refit, or it will be turned off."""
    from gn_next_gen.config import code_state

    module = _load("run_drift_spectrum_experiment")
    run = module.ALL_ARMS["mu-0"][0]
    _arm_on_disk(tmp_path, "mu-0", run, lineage={"code_state": code_state()})
    assert module.arm_staleness("mu-0", root=tmp_path) is None
    assert module.arm_done("mu-0", root=tmp_path)


def test_an_unfinished_arm_is_never_forgiven(tmp_path):
    """``--allow-stale`` forgives a different model, never a missing answer.

    These runs are detached and may be interrupted. An arm stopped mid-spectrum
    must be re-run even when the operator has said stale results are acceptable,
    or a partial fit becomes a published one.
    """
    from gn_next_gen.config import code_state

    module = _load("run_drift_spectrum_experiment")
    run = module.ALL_ARMS["mu-0"][0]
    _arm_on_disk(tmp_path, "mu-0", run, spectrum=False, lineage={"code_state": code_state()})
    reason = module.arm_staleness("mu-0", root=tmp_path)
    assert reason is not None and reason.startswith("incomplete:")
    assert not module.arm_done("mu-0", root=tmp_path, allow_stale=True)


def test_an_arm_with_no_recorded_code_state_is_stale(tmp_path):
    """Every arm fitted before this guard existed, which is the point."""
    module = _load("run_drift_spectrum_experiment")
    run = module.ALL_ARMS["mu-0"][0]
    _arm_on_disk(tmp_path, "mu-0", run)  # no lineage.json at all
    reason = module.arm_staleness("mu-0", root=tmp_path)
    assert reason is not None and reason.startswith("stale:")


def test_the_six_ordering_arms_are_one_registry():
    """They must be fittable in one invocation, hence one code state.

    Two scripts fitting one comparison is what let the families diverge; the
    centre of both sweeps is a single fit and has to be shared, not copied.
    """
    module = _load("run_drift_spectrum_experiment")
    assert set(module.SENSITIVITY_ORDERING) <= set(module.ALL_ARMS)
    assert module.HEADLINE in module.SENSITIVITY_ORDERING
    for arm in module.SENSITIVITY_ORDERING:
        assert module.ALL_ARMS[arm][1] == module.ALL_ARMS[module.HEADLINE][1], (
            f"{arm} must carry the headline's flags, or the axes are not comparable"
        )


# --- A21: the break detections have to survive the trip to disk -----------
#
# The detector has always run; two links dropped its output, so `break_pod`,
# `break_far` and `break_heidke` were NaN in all 663 scored rows for all 13
# methods.  These pin both links, because fixing only the first leaves Heidke
# NaN: its sample space comes from `break_opportunities`, which lives in the
# JSON, not in the frame.


def _script(name: str):
    """Import a script by path without running it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_netcal_cell_without_its_detections_is_rerun(tmp_path):
    """A fit written before the detections were persisted carries no break skill.

    The series columns are current, so the schema check passes and only the
    missing parquet can force the refit.
    """
    import pandas as pd

    module = _script("run_baselines")
    cell = module.cell_dir("S1", 7, root=tmp_path)
    cell.mkdir(parents=True)
    series = pd.DataFrame(
        {"date_ord": [1], "gn": [1.0], "gn_sd": [0.5], "gn_sd_factor": [0.4], "gn_sd_spread": [0.3]}
    )
    series.to_parquet(cell / "NetCal_series.parquet", index=False)
    assert not module.cell_done("S1", 7, "NetCal", root=tmp_path)

    pd.DataFrame({"station": [3], "date_ord": [10]}).to_parquet(
        cell / "NetCal_breaks.parquet", index=False
    )
    assert module.cell_done("S1", 7, "NetCal", root=tmp_path)

    # A method with no detector is not held to a file it never writes.
    series.to_parquet(cell / "HoSc98_series.parquet", index=False)
    assert module.cell_done("S1", 7, "HoSc98", root=tmp_path)


def test_the_scorer_reloads_both_halves_of_the_break_evidence(tmp_path):
    """`_load` must restore the frame *and* the Heidke sample space.

    Restoring only the frame is the half-fix that leaves `break_heidke` NaN.
    """
    import json

    import numpy as np
    import pandas as pd

    from gn_next_gen.benchmark.scoring import break_detection_skill

    module = _script("score_benchmark")
    cell = tmp_path / "seed-0007"
    cell.mkdir(parents=True)
    pd.DataFrame({"date_ord": [1], "gn": [1.0]}).to_parquet(
        cell / "NetCal_series.parquet", index=False
    )
    (cell / "NetCal_meta.json").write_text(json.dumps({"break_opportunities": 4287}))
    detections = pd.DataFrame({"station": [3], "date_ord": [10_000]})
    detections.to_parquet(cell / "NetCal_breaks.parquet", index=False)

    result = module._load(cell, "NetCal")
    assert result.meta["break_opportunities"] == 4287
    pd.testing.assert_frame_equal(result.meta["break_detections"], detections)

    # End to end: the same call `score()` makes now returns finite skill.
    truth = pd.DataFrame({"station": [3], "date_ord": [10_000], "jump": [0.5]})
    skill = break_detection_skill(
        result.meta.get("break_detections"),
        truth,
        n_opportunities=result.meta.get("break_opportunities"),
    )
    assert skill["break_pod"] == 1.0
    assert np.isfinite(skill["break_heidke"])


def test_every_swept_value_in_the_step3_config_is_a_number():
    """A sweep value that loads as a string is a silent misconfiguration.

    YAML 1.1 needs a **signed** exponent: ``1.0e12`` parses as the string
    ``"1.0e12"`` while ``1.0e+12`` parses as a float.  The OU nesting arm uses a
    very long correlation length and was written the first way, so it loaded as a
    string, was carried into the run spec as one, and would have reached the
    recorded metadata as one -- where an arm comparison keyed on a numeric
    ``drift_ell`` would silently not match it.

    This checks every swept value rather than that one, because the next long
    constant anybody adds will hit the same rule.
    """
    import yaml

    config = yaml.safe_load((REPO_ROOT / "configs" / "step3_network.yaml").read_text())
    sensitivities = config["params"]["sensitivities"]

    def bad(value) -> bool:
        return not isinstance(value, (int, float)) or isinstance(value, bool)

    offenders = [
        f"{key}.{field}[{i}] = {value!r}"
        for key, block in sensitivities.items()
        if isinstance(block, dict)
        for field, values in block.items()
        if isinstance(values, list)
        for i, value in enumerate(values)
        if bad(value)
    ]
    # ``arms`` is a list of runs rather than a field of lists, and its numeric
    # overrides carry the same hazard: a scale or a ceiling that loads as a
    # string reaches meta.json as one, and an arm comparison keyed on the number
    # silently fails to match it.  ``drift_model`` is a string on purpose.
    offenders += [
        f"arms[{i}].model.{field} = {value!r}"
        for i, entry in enumerate(sensitivities.get("arms", []))
        for field, value in entry.get("model", {}).items()
        if field.endswith(("_msh", "_mean", "_ell", "_weight", "_penalty")) and bad(value)
    ]
    assert not offenders, "swept values that are not numbers: " + "; ".join(offenders)


def test_the_adr016_arms_are_six_distinct_configurations():
    """A 2x2 plus a scale sweep, and no two cells the same.

    The one-key sensitivity loop cannot express this: it varies a single field
    against the base, and the drift parameterization and the acuity ceiling have
    to move together or the difference is charged to whichever moved first.
    """
    from gn_next_gen.config import load_run_config

    plan = _load("run_network_calibration").run_plan(
        load_run_config(REPO_ROOT / "configs" / "step3_network.yaml")
    )
    arms = {run["name"]: run for run in plan if run["name"].startswith("A-")}
    assert len(arms) == 6
    cells = {
        (run["drift_model"], run["threshold_hi_msh"], run["drift_linear_sigma_msh"])
        for run in arms.values()
    }
    assert len(cells) == 6, "two arms carry the same configuration"
    assert ("walk", 500.0, 4.48) in cells  # the released configuration, the baseline
    assert ("linear_step", 200.0, 4.48) in cells  # the new default at the measured scale


def test_the_linear_scale_is_only_swept_under_the_model_that_reads_it():
    """The bug this arms block replaced.

    ``drift_linear_sigma_msh`` is unread under ``drift_model: walk``, so sweeping
    it against a base whose model is ``walk`` produced identical runs under
    different names. Every run that varies it must carry ``linear_step``.
    """
    from gn_next_gen.config import load_run_config

    plan = _load("run_network_calibration").run_plan(
        load_run_config(REPO_ROOT / "configs" / "step3_network.yaml")
    )
    default = next(r for r in plan if r["name"] == "R1")["drift_linear_sigma_msh"]
    for run in plan:
        if run["drift_linear_sigma_msh"] != default:
            assert run["drift_model"] == "linear_step", (
                f"{run['name']} varies the linear scale under drift_model="
                f"{run['drift_model']!r}, which never reads it"
            )


def _correction_arm_on_disk(root, arm, run, digest):
    """One arm of a --measure batch, with the files its reader needs."""
    import json

    import pandas as pd

    directory = root / arm / run
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(
        json.dumps({"total_seconds": 1.0, "mode_grad_max": 1.0, "tolerance": 2, "acf": [1.0, 0.8]})
    )
    (directory / "lineage.json").write_text(
        json.dumps({"code_state": {"commit": "a" * 40, "source_sha256": digest}})
    )
    frame = pd.DataFrame({"gn": [1.0, 2.0], "gn_sd": [0.1, 0.2]})
    for column in ("gn_sd_factor", "gn_sd_spread"):
        frame[column] = 0.0
    frame.to_parquet(directory / "series.parquet")
    pd.DataFrame({"threshold_msh": [10.0, 20.0]}).to_parquet(directory / "slots.parquet")
    return directory


@pytest.mark.parametrize(
    ("script", "arms", "run_of"),
    [
        (
            "run_step3_correction_arms",
            ("A0-neither", "A1-lag", "A2-binning", "A3-both"),
            lambda module, arm: "R1",
        ),
        (
            "run_step3_tolerance_sweep",
            (2, 5, 10),
            lambda module, arm: module.ARMS[arm],
        ),
    ],
)
def test_the_one_code_state_guard_actually_fires(tmp_path, monkeypatch, script, arms, run_of):
    """A guard whose passing says nothing is the defect report 24 is about.

    Both ``--measure`` paths read ``source_sha256`` from the *top level* of
    ``lineage.json`` until 2026-12-14.  It lives under ``code_state``, so every
    arm read ``None``, every set of digests had size one, and the check passed
    on any mixture of code states.  This plants a mismatch and requires it to be
    caught -- the half that was never exercised.
    """
    module = _load(script)
    root = tmp_path / "arms"
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "CSV", tmp_path / "out.csv")

    for index, arm in enumerate(arms):
        name = arm if isinstance(arm, str) else f"tol-{arm}"
        # The last arm is planted at a different code state.
        digest = ("b" if index == len(arms) - 1 else "a") * 64
        _correction_arm_on_disk(root, name, run_of(module, arm), digest)

    with pytest.raises(SystemExit, match="different code states"):
        module.measure()
