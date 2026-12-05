r"""The one assumption the pair-noise estimator makes, measured.

:func:`~gn_next_gen.graph.drift_conversion.pair_noise_variance` reads the
day-level variance of the disagreement ``r_d = y_a - c*y_b`` and multiplies by
``n``, which assumes matched days within a year are **independent of each
other**.  Group lifetimes are days to weeks, so a group sitting near one
observer's threshold can be missed for its whole life -- which would make ``r_d``
serially correlated and the estimator a lower bound on the floor.

This measures the factor directly, with a Bartlett (Newey-West) sum::

    inflation(L) = [ g0 + 2 sum_{k=1..L} (1 - k/(L+1)) gk ] / g0

over the day-ordered ``r_d`` of each edge-year.  ``1.0`` means the independence
assumption holds; above it the floor is understated by that factor.

**The pair table carries no day, only a year and a lag**, so the series is
rebuilt from the observations with an **exact-date** match rather than the
measurement's two-day tolerance.  That is a sub-sample of the pairs the floor is
pooled over, and it is the price of having a day order at all; the factor it
returns describes the exact-date series.

Only edge-years with at least ``--min-days`` matched days are read: a Bartlett
sum at bandwidth ``L`` on a series much shorter than ``L`` measures its own
truncation, which is visible in the output as the factor falling below 1 at the
widest bandwidth.

Usage::

    taskset -c 32-55 env JAX_PLATFORMS=cpu python scripts/measure_serial_inflation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_observer_overlap_drift import build_pairs  # noqa: E402

from gn_next_gen.benchmark import store  # noqa: E402
from gn_next_gen.config import load_run_config  # noqa: E402
from gn_next_gen.graph.overlap import (  # noqa: E402
    build_overlap_graph,
    decimal_year,
    pair_table,
)
from gn_next_gen.paths import DOCS  # noqa: E402

DATA = DOCS / "results" / "data"

#: Bartlett bandwidths, in days.  **10 is the headline**: group lifetimes run
#: days to a fortnight, so a window of ten days spans the persistence a shared
#: group could produce, while 40 is long enough that the truncation bias shows.
BANDWIDTHS: tuple[int, ...] = (5, 10, 20, 40)
HEADLINE_BANDWIDTH = 10

#: The planted worlds to read.  S7 is the null -- no drift and no breaks -- so
#: its disagreement is the generator's detection noise and nothing else, which
#: is the cleanest case for this question.
WORLDS: tuple[tuple[str, int], ...] = (("S7", 20268122), ("S9", 20268122))


def edge_year_inflation(
    observations: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    n_edges: int,
    min_days: int,
    seed: int,
) -> dict[int, np.ndarray]:
    """One inflation factor per edge-year, per bandwidth, over a sample of edges."""
    rng = np.random.default_rng(seed)
    by_station = {
        int(s): g.sort_values("date_ord") for s, g in observations.groupby("station", sort=False)
    }
    chosen = rng.choice(len(edges), size=min(n_edges, len(edges)), replace=False)
    out: dict[int, list[float]] = {lag: [] for lag in BANDWIDTHS}
    for index in chosen:
        a = int(edges["station_a"].iloc[index])
        b = int(edges["station_b"].iloc[index])
        if a not in by_station or b not in by_station:
            continue
        matched = by_station[a][["date_ord", "groups"]].merge(
            by_station[b][["date_ord", "groups"]], on="date_ord", suffixes=("_a", "_b")
        )
        if len(matched) < min_days:
            continue
        matched["year"] = np.floor(decimal_year(matched["date_ord"].to_numpy())).astype(np.int64)
        for _year, block in matched.groupby("year", sort=False):
            y_a = block["groups_a"].to_numpy(dtype=float)
            y_b = block["groups_b"].to_numpy(dtype=float)
            n = len(y_a)
            if n < min_days or y_a.sum() <= 0 or y_b.sum() <= 0:
                continue
            residual = y_a - (y_a.sum() / y_b.sum()) * y_b
            residual = residual - residual.mean()
            gamma0 = float(np.mean(residual * residual))
            if gamma0 <= 0:
                continue
            for lag in BANDWIDTHS:
                total = gamma0
                for k in range(1, min(lag, n - 1) + 1):
                    total += (
                        2.0 * (1.0 - k / (lag + 1.0)) * float(np.mean(residual[k:] * residual[:-k]))
                    )
                out[lag].append(max(total, 0.0) / gamma0)
    return {lag: np.array(values) for lag, values in out.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-config", default="configs/step3_network.yaml")
    parser.add_argument("--n-edges", type=int, default=80)
    parser.add_argument("--min-days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args(argv)

    config = load_run_config(args.graph_config)
    graph_options = dict(config.params["graph"])
    rows = []

    cases: list[tuple[str, int | None]] = [(name, seed) for name, seed in WORLDS]
    cases.append(("record", None))
    for name, seed in cases:
        if seed is None:
            _pairs, network, meta = build_pairs(config, quick=False)
            edges = meta["edges"]
        else:
            observations = store.read_observations(name, seed)
            network = observations[["date_ord", "station", "groups"]].copy()
            table = pair_table(
                network, build_overlap_graph(network, **graph_options), collapse=True
            )
            edges = table.edges
        factors = edge_year_inflation(
            network, edges, n_edges=args.n_edges, min_days=args.min_days, seed=args.seed
        )
        for lag, values in factors.items():
            rows.append(
                {
                    "case": name,
                    "seed": seed if seed is not None else -1,
                    "bandwidth_days": lag,
                    "n_edge_years": int(len(values)),
                    "inflation_median": float(np.median(values)) if len(values) else np.nan,
                    "inflation_q1": float(np.quantile(values, 0.25)) if len(values) else np.nan,
                    "inflation_q3": float(np.quantile(values, 0.75)) if len(values) else np.nan,
                    "inflation_mean": float(np.mean(values)) if len(values) else np.nan,
                }
            )
        headline = factors[HEADLINE_BANDWIDTH]
        print(
            f"{name:7s} seed {seed}: {len(headline)} edge-years, inflation at "
            f"L={HEADLINE_BANDWIDTH} median {np.median(headline):.3f} "
            f"(IQR {np.quantile(headline, 0.25):.3f}-{np.quantile(headline, 0.75):.3f})",
            flush=True,
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "step3_serial_inflation.csv", index=False, lineterminator="\n")
    print(f"\nwrote {out / 'step3_serial_inflation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
