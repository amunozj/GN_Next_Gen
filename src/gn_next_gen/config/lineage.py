"""Per-run data lineage (ADR-002).

Every run writes a ``lineage.json`` naming each raw input, its manifest SHA-256
and the role it played, plus an explicit statement of whether any proxy-derived
information entered.  The firewall is a claim about a run; this is the evidence.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from gn_next_gen.config.run_config import (
    CIRCULAR_KINDS,
    FIREWALLED_KINDS,
    SUNSPOT_ONLY,
    RunConfig,
)
from gn_next_gen.io.cache import manifest_checksum
from gn_next_gen.paths import REPO_ROOT


def code_state() -> dict:
    """The commit the run was fitted at, and whether the tree was dirty.

    **Why a run records this at all.** Step 3's sensitivity ordering set three
    arms fitted on 2026-11-27 beside three fitted on 2026-12-02 and read a
    112x ratio off the pair.  Commit ``aa83c6b`` landed between them and removed
    three likelihood ridges unconditionally, so the two families answered
    different models: their drift blocks are 6,492 and 5,439 parameters.  Nothing
    on disk recorded that, because ``lineage.json`` carried the release, the seed
    and the Python version but not the code.  The flags were identical, which is
    what made the mistake survive review -- flag equality is not model equality
    when the model can change without a flag.

    ``dirty`` is reported rather than refused: a run from a working tree is
    legitimate while a result is being developed, and the record's job is to say
    so, not to prevent it.  A missing git, or a tarball with no ``.git``, yields
    ``None`` rather than an error -- lineage must never be the reason a finished
    fit fails to write.
    """

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
        "source_sha256": _source_digest(),
    }


#: What is hashed into ``source_sha256``: the code that can change a fit.
#:
#: ``viz`` is out because a caption is not a model, and the figure scripts are
#: out for the same reason.  ``run_network_calibration`` is in because it chooses
#: the flags a run is fitted under.
_FIT_PATH_ROOTS: tuple[str, ...] = (
    "src/gn_next_gen",
    "scripts/run_network_calibration.py",
)
#: Inside the package but unable to change a fit: figures are drawn from a
#: finished run, :mod:`gn_next_gen.detach` only decides which *session* a
#: process runs in, and :mod:`gn_next_gen.graph.drift_variogram` measures the
#: record directly and is imported by no part of the fit.  All three were
#: learned the hard way -- each, when in scope, made arms of one comparison
#: record different digests while the only thing that had changed was a caption,
#: a launcher, or an analysis module written while the arms were still running.
#: The variogram cost three digests across four arms of one sweep.
#:
#: **The general hazard, since this is now the third instance.**
#: :data:`_FIT_PATH_ROOTS` takes ``src/gn_next_gen`` wholesale, so *adding* any
#: new module under it changes every subsequent fit's digest even when the fit
#: cannot import it.  That default is the right way round -- a file is assumed to
#: matter until shown otherwise -- but it means a measurement written alongside a
#: running sweep will invalidate that sweep's provenance.  Write the module
#: first, or fit first; do not interleave.  Add to this list only when an edit to
#: the file provably cannot move a number, and pin the proof with a test.
_FIT_PATH_EXCLUDED: tuple[str, ...] = (
    "src/gn_next_gen/viz",
    "src/gn_next_gen/detach.py",
    "src/gn_next_gen/graph/drift_variogram.py",
)


def _fit_path_sources() -> list[Path]:
    """Every ``*.py`` that can change a fit, in a stable order."""
    found: list[Path] = []
    for entry in _FIT_PATH_ROOTS:
        target = REPO_ROOT / entry
        if target.is_file():
            found.append(target)
        elif target.is_dir():
            found.extend(sorted(target.rglob("*.py")))
    keep = []
    for path in found:
        relative = path.relative_to(REPO_ROOT).as_posix()
        if any(relative.startswith(skip) for skip in _FIT_PATH_EXCLUDED):
            continue
        keep.append(path)
    return sorted(set(keep))


def _semantic_digest(source: str) -> str:
    """A file's code with its docstrings removed, as a canonical string.

    Hashing raw bytes was the first attempt and it does not work.  Within twenty
    minutes of using it, six arms fitted from the same model recorded three
    different digests, because docstrings and a figure caption were edited while
    they ran: the guard called them mutually incomparable when nothing that
    computes a fit had changed.  A guard with false positives at that rate gets
    switched off permanently, which is the state this one exists to leave.

    So the comparison is the parsed syntax tree with docstrings stripped.  A
    comment, a reflowed line or a rewritten explanation leaves the digest alone;
    any change to a statement, a constant or a default does not.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, annotate_fields=True, include_attributes=False)


def _source_digest() -> str | None:
    """A hash of the code that can run a fit, dirty tree included.

    **Why the commit is not enough.** A result fitted from a working tree records
    a commit that does not describe it, and "dirty" alone cannot say how far off
    it is -- two dirty trees at one commit are different code.  Refusing to fit
    from a dirty tree would be worse: that is the normal state while a result is
    being developed, and it would mean committing in order to measure.  Hashing
    the sources instead pins the state exactly either way, so two runs are
    comparable when their digests match and not otherwise, which is the question
    anyone actually asks of a pair of arms.

    See :func:`_semantic_digest` for why this is the syntax tree rather than the
    bytes, and :data:`_FIT_PATH_ROOTS` for what is in scope.  A file that will
    not parse falls back to its bytes rather than being skipped: a syntax error
    is still a code state, and silently dropping a file would make two different
    trees agree.
    """
    digest = hashlib.sha256()
    for path in _fit_path_sources():
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            return None
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode())
        try:
            digest.update(_semantic_digest(source).encode())
        except SyntaxError:
            digest.update(source.encode())
    return digest.hexdigest()


def _device_record() -> dict:
    """Which device the fit actually ran on, read from JAX if JAX is loaded.

    **Why the device belongs in lineage.** The mode is device-dependent on this
    model, and by more than anyone guessed.  Report 03 put it at 0.5% on the
    pre-removal fit; refitting one arm of the ordering experiment on CPU moved
    its mean 7.6800 -> 8.1949, **6.7%** (step3_device_probe.csv).  The drift
    block's reported ``d_eff`` agreed to 0.005% across the same pair, but that
    is a clamped statistic: ``d_eff_raw`` moved 7.8% and ``eigen_max`` 2.7x, so
    the spectrum is device-dependent too and only the summary is not.  When this
    guard was written the drift-scale sensitivity on
    record was a 0.96% spread -- *below* the floor now measured.  Refitting at
    one code state moved that spread to 68%, comfortably clear of it, but the
    precondition is unchanged: the next quantity measured on this model will not
    announce its own size in advance.

    **Read from ``sys.modules``, never imported.** Importing JAX here would make
    a config module pull in the whole backend and could initialize a device in a
    process that wanted none.  Every caller that fits something has imported JAX
    long before it writes lineage, so looking the module up is enough; a caller
    that has not gets ``None``, which is the honest answer.
    """
    jax = sys.modules.get("jax")
    if jax is None:
        return {"backend": None, "devices": None}
    try:
        devices = jax.devices()
        return {
            "backend": jax.default_backend(),
            "devices": [f"{d.platform}:{d.id} {d.device_kind}" for d in devices],
            # Without this the record cannot tell two cards apart: JAX renumbers
            # whatever CUDA_VISIBLE_DEVICES exposes to it as device 0, so every
            # sharded arm claims "gpu:0" however many cards the run used.
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    except Exception:  # pragma: no cover - a backend that refuses to enumerate
        return {"backend": None, "devices": None}


def lineage_record(config: RunConfig, *, extra: dict | None = None) -> dict:
    """Build the lineage record for a run."""
    inputs = []
    for dataset in config.datasets:
        entry = {"path": dataset.path, "role": dataset.role, "kind": dataset.kind}
        resolved = dataset.resolved
        if resolved.is_file():
            try:
                entry["sha256"] = manifest_checksum(resolved)
            except KeyError:
                entry["sha256"] = None
        else:
            entry["sha256"] = "directory"
        inputs.append(entry)

    calibration_kinds = {d.kind for d in config.datasets_in_role("calibration")}
    firewalled = sorted(calibration_kinds & set(FIREWALLED_KINDS))
    # Recorded separately from the proxy firewall, and in its own words: a
    # published GN series is sunspot data, so calling it proxy-derived would make
    # the statement below false. validate_run_config refuses such a run outright;
    # this is here because lineage is evidence about what a run actually read,
    # and a caller that skipped validation must still be caught by the record.
    circular = sorted(calibration_kinds & set(CIRCULAR_KINDS))
    return {
        "run": config.name,
        "variant": config.variant,
        "seed": config.seed,
        "written_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "release": config.release,
        "kmas_role": config.kmas_role,
        "duplicate_rule": config.duplicate_rule,
        "surveys": list(config.surveys),
        "thresholds": list(config.thresholds),
        "inputs": inputs,
        "firewall": {
            "variant_is_sunspot_only": config.variant == SUNSPOT_ONLY,
            "proxy_derived_calibration_inputs": firewalled,
            "published_series_calibration_inputs": circular,
            "statement": (
                "No isotope, aurora, proxy or SILSO input entered calibration."
                if not firewalled
                else f"Calibration used proxy-derived inputs: {firewalled}."
            ),
            "circularity_statement": (
                "No published group-number series entered calibration."
                if not circular
                else f"Calibration used published series: {circular}."
            ),
        },
        "code_state": code_state(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": _device_record(),
        },
        **(extra or {}),
    }


def write_lineage(
    config: RunConfig,
    out_dir: str | Path,
    *,
    extra: dict | None = None,
    filename: str = "lineage.json",
) -> Path:
    """Write a lineage record into a run's output directory and return its path.

    ``filename`` exists because several scripts can share one output directory.
    ADR-002 wants lineage **per run**, so two runs writing ``lineage.json`` side
    by side would leave only the last one's provenance -- and if they overlap in
    time, a torn file. Scripts that share a directory pass distinct names.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename
    path.write_text(json.dumps(lineage_record(config, extra=extra), indent=2) + "\n")
    return path
