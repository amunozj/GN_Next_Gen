"""Truth must not be reachable from anything that fits a model to the data.

The spec asks for truth "stored separately from what fitting code may read (API
discipline; tests enforce it)".  This file is that enforcement, and it is static:
an import audit over the source, not a runtime check, so a path that is never
exercised still fails the suite.

What this does *not* claim: that the benchmark is blind in the HOME sense.  One
developer writes both the generator and the baselines here, where HOME had 25
outside groups submit before the answer was revealed.  Blindness is enforced by
API and audited here, the baselines are frozen by commit before the scoring run,
and the results doc says all of that plainly instead of claiming a blind trial.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from gn_next_gen.paths import REPO_ROOT

SRC = REPO_ROOT / "src" / "gn_next_gen"

#: Modules that may read truth: the container itself, the store's sealed readers,
#: the scorer, and the scenario builder that creates a world in the first place.
TRUTH_READERS = {
    "benchmark/truth.py",
    "benchmark/store.py",
    "benchmark/scoring.py",
    "benchmark/scenarios.py",
    "benchmark/case_studies.py",
    "benchmark/observers.py",
    "benchmark/generators/replay.py",
    "benchmark/generators/__init__.py",
    "benchmark/__init__.py",
    # Projects a world's sealed acuities into the model's parameter vector, so
    # the objective can be evaluated *at the truth*.  It is the most dangerous
    # module in this list -- it hands out a ``theta`` -- which is why the test
    # below names it specifically rather than relying on this set alone.
    "benchmark/projection.py",
    # Builds the forward drift matcher's inputs for a world whose drift was
    # planted: the base acuity and the activity come from the sealed half on
    # purpose, because the question is whether the matcher recovers a *known*
    # scale.  Safe only because nothing under ``baselines/`` or ``models/``
    # imports it -- the test below is what keeps that true.
    "benchmark/drift_forward.py",
}

#: Modules that hand truth-derived *parameters* out.  Importing one from a
#: fitting package would not trip the ``sealed`` audit, because the leak would be
#: an ordinary-looking vector rather than a sealed path.
TRUTH_DERIVED_PARAMETERS = ("benchmark.projection",)

#: Packages that fit models to data and must stay blind.
BLIND_PACKAGES = ("baselines", "models", "inference")

#: Names that reach sealed data, by import or by path.
SEALED_NAMES = ("benchmark.truth", "read_sealed", "sealed_dir", "read_truth")


def _python_files(package: str) -> list[Path]:
    root = SRC / package
    return sorted(root.rglob("*.py")) if root.is_dir() else []


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


@pytest.mark.parametrize("package", BLIND_PACKAGES)
def test_fitting_code_does_not_import_the_truth_module(package):
    offenders = []
    for path in _python_files(package):
        imports = _imported_modules(path)
        if any("benchmark.truth" in name for name in imports):
            offenders.append(str(path.relative_to(SRC)))
        if any(name.endswith(".read_sealed_truth") for name in imports):
            offenders.append(str(path.relative_to(SRC)))
    assert offenders == [], f"{package} reaches truth: {offenders}"


@pytest.mark.parametrize("package", BLIND_PACKAGES)
def test_fitting_code_does_not_import_the_truth_projection(package):
    """A theta built from truth is a leak the sealed-path audit cannot see.

    ``benchmark.projection`` returns a parameter vector.  Nothing about that
    vector looks sealed -- it is floats in the model's own layout -- so a fitting
    module that imported it would pass every other check in this file while
    starting its optimizer at the answer.  Hence a named ban rather than a
    pattern.
    """
    offenders = []
    for path in _python_files(package):
        imports = _imported_modules(path)
        if any(banned in name for name in imports for banned in TRUTH_DERIVED_PARAMETERS):
            offenders.append(str(path.relative_to(SRC)))
    assert offenders == [], f"{package} imports a truth-derived parameter vector: {offenders}"


def _sealed_references(path: Path) -> list[str]:
    """Code (not prose) in a file that names the sealed half.

    A docstring explaining *why* a module must not read truth is not a leak, and
    an earlier version of this test failed on exactly that.  So: identifiers and
    runtime string constants only, with docstrings excluded.
    """
    tree = ast.parse(path.read_text())
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                docstrings.add(doc)

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and "sealed" in node.id:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and "sealed" in node.attr:
            found.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "sealed" in node.value and node.value not in docstrings:
                found.append(node.value[:40])
    return found


@pytest.mark.parametrize("package", BLIND_PACKAGES)
def test_fitting_code_never_names_the_sealed_directory(package):
    """A string literal or an identifier is a leak waiting to happen."""
    offenders = {
        str(path.relative_to(SRC)): names
        for path in _python_files(package)
        if (names := _sealed_references(path))
    }
    assert offenders == {}, f"{package} names the sealed half in code: {offenders}"


def test_the_blindness_audit_would_catch_a_real_leak(tmp_path):
    """The guard needs its own guard: prose passes, code does not."""
    prose = tmp_path / "prose.py"
    prose.write_text('"""This module must never read the sealed truth."""\n')
    assert _sealed_references(prose) == []

    leak = tmp_path / "leak.py"
    leak.write_text("from gn_next_gen.benchmark.store import sealed_dir\nx = sealed_dir\n")
    assert _sealed_references(leak)


def test_only_the_declared_modules_read_truth():
    """A new module that reads truth has to be added to TRUTH_READERS on purpose."""
    readers = []
    for path in sorted(SRC.rglob("*.py")):
        relative = str(path.relative_to(SRC))
        text = path.read_text()
        if any(name in text for name in SEALED_NAMES):
            readers.append(relative)
    unexpected = set(readers) - TRUTH_READERS
    assert unexpected == set(), f"undeclared truth readers: {sorted(unexpected)}"


def test_no_fitting_path_can_reach_the_forward_matchers_truth_reader(tmp_path):
    """``drift_forward`` reads truth, so nothing a method runs may import it.

    It is on the declared list because a validation module is allowed to see a
    planted scale.  That permission is only safe while the module stays out of
    every path a baseline or a model takes, and a plain import would be enough
    to break it without changing a single number.
    """
    offenders = []
    for package in ("baselines", "models", "graph", "inference"):
        for path in sorted((SRC / package).rglob("*.py")):
            if "drift_forward" in path.read_text():
                offenders.append(str(path.relative_to(SRC)))
    assert offenders == [], f"fitting code imports the truth reader: {offenders}"


def test_the_two_halves_are_written_to_different_directories(tmp_path):
    from gn_next_gen.benchmark.store import open_dir, sealed_dir

    assert open_dir("S1", 0, root=tmp_path) != sealed_dir("S1", 0, root=tmp_path)
    assert "sealed" not in str(open_dir("S1", 0, root=tmp_path))


def test_the_open_half_carries_no_truth_column():
    """Observations, statements and documented breaks -- nothing else."""
    import numpy as np

    from gn_next_gen.benchmark.scenarios import SCENARIOS, build_realization

    scenario = SCENARIOS["S1"]
    _truth, network, _config = build_realization(scenario, seed=0)

    assert set(network.observations.columns) == {"station", "date_ord", "groups"}
    assert set(network.statements.columns) == {
        "station",
        "year",
        "kind",
        "n_days",
        "n_active_days",
    }
    assert set(network.metadata.columns) == {"station", "date_ord", "note"}
    # The acuity trajectory and the parameters are sealed, not open.
    assert "threshold_msh" not in network.observations.columns
    assert np.isfinite(network.parameters["base_threshold_msh"]).all()
