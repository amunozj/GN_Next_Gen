"""The Step 3 claims check, run in CI.

[scripts/check_step3_claims.py](../scripts/check_step3_claims.py) re-derives the numbers Step 3's
reports quote from the CSVs committed beside them. It exists because the
[logical audit](../docs/results/step-3-13-logical-audit.md) found several defects that were pure
arithmetic -- a caption reading 4,294x where its table said 4,289x, a KS bar quoted once for
methods covering different spans, a parameter count that did not close -- and none was caught for
three weeks because nothing re-ran the arithmetic.

One test per check group, so a failure names the group rather than a count.
"""

from __future__ import annotations

import importlib.util
import sys

import pytest

from gn_next_gen.paths import REPO_ROOT


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "_check_step3_claims", REPO_ROOT / "scripts" / "check_step3_claims.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script()


@pytest.mark.parametrize("group", SCRIPT.CHECK_GROUPS, ids=lambda g: g.__name__)
def test_check_group_passes(group) -> None:
    """Every claim this group re-derives still reproduces from its CSV."""
    checks = SCRIPT.Checks()
    group(checks)
    failures = [f"{name}: {detail}" for ok, name, detail in checks.rows if not ok]
    assert checks.rows, f"{group.__name__} recorded no checks at all"
    assert not failures, "\n".join(failures)


def test_every_group_is_registered() -> None:
    """A new ``check_*`` function must be added to ``CHECK_GROUPS`` to run."""
    defined = {
        name
        for name in dir(SCRIPT)
        if name.startswith("check_") and callable(getattr(SCRIPT, name))
    }
    registered = {group.__name__ for group in SCRIPT.CHECK_GROUPS}
    assert defined == registered, f"unregistered check groups: {sorted(defined - registered)}"
