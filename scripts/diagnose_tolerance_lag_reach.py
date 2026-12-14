"""How far defect 1 reached, as a function of day tolerance.

The off-by-one in ``reference_autocorrelation`` gave every pair the correlation
of the *next* lag up, and the top lag fell back on the fill value 1.0 -- which
sends the pair down ``pairwise_loglik_conditional``'s plain-binomial branch and
scores it as exactly simultaneous.  Two shares follow, and both are properties
of the **graph**, not of the fit:

* a pair row is given the wrong rho whenever ``|lag| >= 1``, since ``acf[0]`` is
  1.0 under either indexing;
* it is scored as simultaneous whenever ``|lag| == tolerance``, the entry that
  fell back on the fill.

**Both are reported per row and per observation, and the two differ a lot.**  A
collapsed row stands for ``weight`` identical observations, and the lag-0 rows
are by far the most collapsed, so a share of rows overstates how much of the
*data* the defect touched.  Report 24's 27.0% and 9.7% are shares of rows, which
is what report 01 measured; the observation shares are smaller and are the
better guide to how much likelihood was affected.

No fit: the pair table is built and counted, so this costs graph construction
only.

Usage::

    python scripts/diagnose_tolerance_lag_reach.py      # ~10 min, 8 cores
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.config import load_run_config  # noqa: E402
from gn_next_gen.graph.overlap import build_overlap_graph, pair_table  # noqa: E402
from gn_next_gen.io import load_observations  # noqa: E402
from gn_next_gen.models import network as nw  # noqa: E402
from gn_next_gen.paths import CONFIGS, DOCS  # noqa: E402

CONFIG = CONFIGS / "step3_network.yaml"
CSV = DOCS / "results" / "data" / "step3_tolerance_lag_reach.csv"
TOLERANCES = (2, 5, 10)


def _network() -> tuple[pd.DataFrame, dict]:
    config = load_run_config(str(CONFIG))
    loader = importlib.util.spec_from_file_location(
        "_rnc", Path(__file__).resolve().parent / "run_network_calibration.py"
    )
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    spec = next(s for s in module.run_plan(config) if s["name"] == "R1")

    options = dict(config.params["observations"])
    anchor_rows, _threshold = nw.anchor_observations(spec["anchoring"])
    observations = load_observations(
        release=config.release,
        duplicate_rule=config.duplicate_rule,
        kmas_role=config.kmas_role,
        include_extension=options.get("include_extension", True),
        extension_threshold=options.get("extension_threshold", "anchor"),
        extension_post_v13_only=options.get("extension_post_v13_only", False),
    )
    network = pd.concat(
        [
            observations[["date_ord", "station", "groups"]],
            anchor_rows[["date_ord", "station", "groups"]],
        ],
        ignore_index=True,
    )
    return network, dict(config.params["graph"])


def main() -> int:
    network, graph_options = _network()
    rows = []
    for tolerance in TOLERANCES:
        options = {**graph_options, "day_tolerance": tolerance}
        graph = build_overlap_graph(network, **options)
        # ``collapse=True`` as ``build_inputs`` does, so the weights and the
        # row count match what the likelihood actually read.
        pairs = pair_table(network, graph, collapse=True)
        lag = np.abs(np.asarray(pairs.lag))
        weight = np.asarray(pairs.weight, dtype=float)
        total = weight.sum()
        rows.append(
            {
                "day_tolerance": tolerance,
                "n_pair_rows": int(len(lag)),
                "n_pair_observations": float(total),
                # Wrong rho: every lag but 0, since acf[0] is 1.0 either way.
                "share_rows_wrong_rho": float((lag >= 1).mean()),
                # Scored as exactly simultaneous: the top lag, on the 1.0 fill.
                "share_rows_simultaneous": float((lag == tolerance).mean()),
                "share_obs_wrong_rho": float(weight[lag >= 1].sum() / total),
                "share_obs_simultaneous": float(weight[lag == tolerance].sum() / total),
                "share_obs_lag_zero": float(weight[lag == 0].sum() / total),
            }
        )
        print(rows[-1], flush=True)

    frame = pd.DataFrame(rows)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CSV, index=False)
    print(frame.to_string(index=False))
    print(f"\nwrote {CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
