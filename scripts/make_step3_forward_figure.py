"""Render f81: the forward matcher on the drift ladder, and why it reads nothing.

Reads only committed tables::

    docs/results/data/step3_forward_ladder.csv    the rungs and G-F1, per noise model
    docs/results/data/step3_forward_curves.csv    observed against simulated, per world
    docs/results/data/step3_pair_noise_floor.csv  the floor measured on the days
    docs/results/data/step3_forward_record.csv    the same scan on the **real record**

The last one is what keeps the panels honest about what the repair was worth:
the ladder says the noise model was wrong, and the record says that correcting
it leaves the declared constant where it was.

Usage::

    # each noise model in turn, floor first and committed, then the rungs
    for arm in "--noise poisson" "--noise measured" "--noise measured --white intercept"; do
      taskset -c 32-55 env JAX_PLATFORMS=cpu \\
        python scripts/validate_drift_on_known_worlds.py --forward --floor-only $arm
      taskset -c 32-55 env JAX_PLATFORMS=cpu \\
        python scripts/validate_drift_on_known_worlds.py --forward $arm
    done
    python scripts/make_step3_forward_figure.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import forward_ladder_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args(argv)

    data = Path(args.data)
    written = save_both_modes(
        lambda mode: forward_ladder_figure(
            pd.read_csv(data / "step3_forward_ladder.csv"),
            pd.read_csv(data / "step3_forward_curves.csv"),
            pd.read_csv(data / "step3_pair_noise_floor.csv"),
            pd.read_csv(data / "step3_forward_record.csv"),
            mode,
        ),
        args.out,
        "f81_forward_ladder",
    )
    print(f"wrote {written[0]} and its dark variant")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
