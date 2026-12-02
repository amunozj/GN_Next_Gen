"""Render f67-f69: the marginal drift scale, profiled on a grid.

Reads the tables this experiment commits and nothing else, so a figure cannot
show a number no CSV carries::

    docs/results/data/step3_marginal_profile.csv    the shared-scale profiles
    docs/results/data/step3_laplace_validation.csv  Laplace against quadrature

**The fitted per-observer arm is deliberately not plotted.**  Every cell of it
stopped between ``grad_max`` 10,446 and 330,626 against a mode bar of 1.0, so by
this harness's own rule those cells are *not measured*; a figure built on them
would show an optimizer failing, not a drift scale.

Usage::

    JAX_PLATFORMS=cpu taskset -c 0-7 python scripts/profile_marginal_scale.py
    python scripts/make_step3_marginal_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import (  # noqa: E402
    marginal_caveats_figure,
    marginal_gate_figure,
    marginal_profile_figure,
)
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=str(DATA / "step3_marginal_profile.csv"))
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)

    profile_path = Path(args.profile)
    if not profile_path.is_file():
        print(f"missing {profile_path}; run scripts/profile_marginal_scale.py first")
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    profile = pd.read_csv(profile_path)

    written = []
    written += save_both_modes(
        lambda mode: marginal_profile_figure(profile, mode), out, "f67_marginal_profile"
    )
    written += save_both_modes(
        lambda mode: marginal_gate_figure(profile, mode), out, "f68_marginal_gate"
    )
    written += save_both_modes(
        lambda mode: marginal_caveats_figure(profile, mode), out, "f69_marginal_caveats"
    )

    for path in written:
        print(f"wrote {path} ({Path(path).stat().st_size // 1024} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
