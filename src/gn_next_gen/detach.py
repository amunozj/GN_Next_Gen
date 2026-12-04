"""Relaunch a long experiment in its own session, so it outlives its launcher.

A Step 3 grid once died eight minutes in because it was started with ``nohup ... &``.
``nohup`` blocks ``SIGHUP``, but it leaves the job in the launching shell's process
group and session, so the job still goes away with the session -- and a job started
from an agent's tool call has a bash wrapper as its visible pid, with the real worker
as a child, so it is neither reliably detached nor pinnable. ``setsid`` plus
``start_new_session=True`` puts the worker in a session of its own and prints its true
pid, which is what both the PI and a later session need in order to find it again.

Two scripts need this -- :mod:`scripts.run_drift_spectrum_experiment` and
:mod:`scripts.run_sensitivity_ordering_experiment` -- so it lives here rather than
being copied, which is how the two would drift apart.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from shutil import which

__all__ = ["DETACH_HELP", "has_setsid", "relaunch_detached", "rotate_log"]

#: The ``--detach`` flag's help text, shared so both scripts say why.
DETACH_HELP = (
    "run in its own session with setsid, so it survives this shell, the terminal "
    "and the agent that launched it going away. nohup alone does not: it blocks "
    "SIGHUP but leaves the job in the launching session's process group, which is "
    "how an earlier Step 3 grid died eight minutes in."
)


def has_setsid() -> bool:
    """Whether ``setsid`` is on the path."""
    return which("setsid") is not None


def rotate_log(log: Path) -> Path | None:
    """Move a non-empty ``log`` aside, timestamped, and return where it went.

    Never overwritten: a run that dies without a message is the one case where the
    previous log is the only evidence there is.
    """
    if not (log.is_file() and log.stat().st_size):
        return None
    moved = log.with_name(f"{log.stem}-{time.strftime('%Y%m%d-%H%M%S')}{log.suffix}")
    log.rename(moved)
    return moved


def relaunch_detached(script: Path, *, log: Path, flag: str = "--detach") -> int:
    """Re-run ``script`` with this process's arguments, minus ``flag``, detached.

    Parameters
    ----------
    script
        The script to relaunch; pass ``Path(__file__)``.
    log
        Where stdout and stderr go. An existing log is rotated, not overwritten.
    flag
        The argument to strip, so the child does not detach again.

    Returns
    -------
    int
        ``0``, to be returned straight from the caller's ``main``.
    """
    launcher = ["setsid"] if has_setsid() else []
    if not launcher:
        print("note: setsid not found; the run may not survive this shell closing")
    log.parent.mkdir(parents=True, exist_ok=True)
    rotate_log(log)
    forwarded = [a for a in sys.argv[1:] if a != flag]
    command = [*launcher, "nohup", sys.executable, "-u", str(script.resolve()), *forwarded]
    with open(log, "w") as handle:
        process = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(f"launched: pid {process.pid}, log {log}")
    print(f"watch with: python {script.name} --status")
    return 0
