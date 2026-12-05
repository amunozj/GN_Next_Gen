r"""What the pair log-ratio's counting-noise floor actually is, against Poisson.

**Why this exists.** :func:`~gn_next_gen.graph.drift_conversion.forward_variogram`
adds counting noise as two *independent* Poisson draws, ``sd = 1/sqrt(total)``
each, so the variogram floor it simulates is

.. math::  V_{\text{white}} = 2\,\overline{(1/\Sigma_a + 1/\Sigma_b)}

-- the same ``expected_white`` :func:`drift_variogram.variogram` reports.  Two
observers of the same Sun on the same days are **not** independent: they are two
thinnings of one shared group population, so the shared fluctuation cancels in
their log ratio.  Against that, each observer's own counts are **over**-dispersed
relative to Poisson.  Which effect wins is an empirical question and this script
answers it, on the record and on the planted worlds, with the days themselves.

**The estimator** is :func:`~gn_next_gen.graph.drift_conversion.pair_noise_variance`,
which is also what :func:`forward_variogram` now simulates from -- one
implementation, so the floor this script reports and the floor the matcher
builds cannot drift apart.  ``V(tau)`` differences two years, so it inherits
twice the per-year variance; pooled over edge-years exactly as
``expected_white`` pools, the two numbers are directly comparable.

It does assume days within a year are independent of each other.  Group
lifetimes are days to weeks, so consecutive days are not -- which makes this an
**under**-estimate of the true floor, and therefore a conservative reading of
how far Poisson overstates it.  ``--inflation`` applies a measured correction;
``scripts/measure_serial_inflation.py`` is what measures it.

Usage::

    taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/measure_pair_noise_floor.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_observer_overlap_drift import (  # noqa: E402
    MIN_STATION_DAYS,
    build_pairs,
    network_activity,
)

from gn_next_gen.benchmark import store  # noqa: E402
from gn_next_gen.config import load_run_config  # noqa: E402
from gn_next_gen.graph.drift_conversion import pair_noise_variance  # noqa: E402
from gn_next_gen.graph.drift_variogram import (  # noqa: E402
    MAX_LAG,
    MIN_PAIRED_DAYS,
    MIN_YEARS,
    control_for_activity,
    variogram,
    yearly_log_ratios,
)
from gn_next_gen.graph.overlap import build_overlap_graph, pair_table  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"

#: One seed each.  The floor is a property of a world's calendar and totals, and
#: the two seeds of a scenario differ in neither by much; the ladder's own tables
#: carry both seeds where the *answer* depends on the realization.
WORLDS: tuple[tuple[str, int], ...] = (
    ("S7", 20268122),
    ("S11", 20268122),
    ("S12", 20268122),
    ("S13", 20268122),
    ("S9", 20268122),
)


def measured_floor(
    pairs: pd.DataFrame, controlled: pd.DataFrame, *, inflation: float
) -> tuple[float, float, int]:
    """``(measured, poisson, n_edge_years)`` -- both as ``V`` floors, times two.

    Restricted to the edge-years the drift measurement actually kept, so the
    pooling matches ``expected_white``'s.
    """
    keep = set(zip(controlled["edge"], controlled["year"], strict=True))
    wanted = [
        (int(e), int(y)) in keep
        for e, y in zip(pairs["edge"].to_numpy(), pairs["year"].to_numpy(), strict=True)
    ]
    rows = controlled[["edge", "year", "sum_a", "sum_b"]].reset_index(drop=True)
    variance, meta = pair_noise_variance(pairs[wanted], rows, inflation=inflation)
    poisson = 1.0 / rows["sum_a"].to_numpy(dtype=float) + 1.0 / rows["sum_b"].to_numpy(dtype=float)
    # Only the rows that were really measured speak to how wrong Poisson is; an
    # imputed row is Poisson rescaled, so including it would be circular.
    measured_only = meta["n_measured"] > 0
    return (
        2 * float(np.mean(variance)),
        2 * float(np.mean(poisson)),
        int(meta["n_measured"]) if measured_only else 0,
    )


def world_pairs(scenario: str, seed: int, graph_options: dict):
    observations = store.read_observations(scenario, seed)
    network = observations[["date_ord", "station", "groups"]].copy()
    table = pair_table(network, build_overlap_graph(network, **graph_options), collapse=True)
    pairs = pd.DataFrame(
        {
            "edge": table.edge,
            "year": table.year,
            "count_a": table.count_a,
            "count_b": table.count_b,
            "weight": table.weight,
        }
    )
    return pairs, network


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-config", default="configs/step3_network.yaml")
    parser.add_argument("--out", default=str(DATA))
    parser.add_argument("--skip-record", action="store_true")
    parser.add_argument(
        "--inflation",
        type=float,
        default=1.0,
        help="multiplier for day-to-day serial correlation, which this estimator "
        "cannot see and which can only raise the floor. Default leaves it uncorrected.",
    )
    args = parser.parse_args(argv)

    config = load_run_config(args.graph_config)
    graph_options = dict(config.params["graph"])
    rows = []

    cases: list[tuple[str, int | None]] = [(name, seed) for name, seed in WORLDS]
    if not args.skip_record:
        cases.append(("record", None))

    for name, seed in cases:
        if seed is None:
            pairs, network, _meta = build_pairs(config, quick=False)
            station_days = 50
        else:
            pairs, network = world_pairs(name, seed, graph_options)
            station_days = MIN_STATION_DAYS
        ratios = yearly_log_ratios(pairs, min_paired_days=MIN_PAIRED_DAYS)
        controlled = control_for_activity(
            ratios,
            network_activity(network, min_station_days=station_days),
            min_years=MIN_YEARS,
        )
        observed = variogram(controlled, column="residual", max_lag=MAX_LAG)
        measured, poisson, n = measured_floor(pairs, controlled, inflation=args.inflation)
        rows.append(
            {
                "case": name,
                "seed": seed if seed is not None else -1,
                "n_edge_years": n,
                "floor_measured": measured,
                "floor_poisson": poisson,
                "poisson_over_measured": poisson / measured,
                "observed_intercept": float(observed.intercept),
                "poisson_over_intercept": poisson / float(observed.intercept),
                "measured_over_intercept": measured / float(observed.intercept),
                "inflation": float(args.inflation),
                "observed_v1": float(observed.value[0]),
                "observed_vmax": float(observed.value[-1]),
            }
        )
        print(
            f"{name:7s} seed {seed}: measured floor {measured:.5f}, Poisson {poisson:.5f} "
            f"({poisson / measured:.2f}x), observed intercept {float(observed.intercept):.5f} "
            f"-- the floor is {measured / float(observed.intercept):.0%} of it",
            flush=True,
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "step3_pair_noise_floor.csv", index=False, lineterminator="\n")
    print(f"\nwrote {out / 'step3_pair_noise_floor.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
