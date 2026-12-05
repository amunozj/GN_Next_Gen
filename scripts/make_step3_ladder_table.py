"""The drift ladder: does the estimator recover a planted scale once converted?

Five worlds, one population, five drift scales -- S7 at 0, S11/S12/S13 at
0.25x/0.5x/1.0x and S9 at 1.75x -- with the **same** 54 planted breaks on every
rung above zero.  That is what makes the ladder a calibration rather than two
comparisons: the contamination is a constant, so a regression of recovered
against planted separates it from the drift.

In count space the estimator returns ``sigma_c``, and the model's parameter is
``sigma_T``.  Under the conversion they are related by

    sigma_c^2  =  floor^2  +  (s_bar * sigma_T)^2

so a straight line through ``(sigma_T^2, sigma_c^2)`` reads **the conversion
factor off its slope** and the null floor plus the break contamination off its
intercept.  ``s_bar`` measured that way has been through the entire generator --
logistic detection, seeing, splitting, merging, MNAR omission, day matching,
graph construction -- and owes nothing to the detection table.

It is then compared against the **generator's own** elasticity, computed
analytically from the detection law ``observe_one`` actually applies:

    P(detect | A) = E_eps[ logistic( (log A + eps - log theta) / w ) ],
    eps ~ N(0, seeing_sigma^2)

differentiated in ``log theta`` over the world's real group-day areas.  Two
routes to one number again, and their agreement is the check that neither is an
artifact of how it was computed.

**This is not the real record's conversion factor** and must not be quoted as
one: the generator detects per group with a logistic and the model reads a
tabulated survival ratio.  What transfers is whether the *procedure* recovers a
planted scale, which is the thing report 14 never tested.

Usage::

    python scripts/validate_drift_on_known_worlds.py      # writes the ladder
    python scripts/make_step3_ladder_table.py             # the tables, G-C1 and f79
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.benchmark import store  # noqa: E402
from gn_next_gen.paths import DOCS  # noqa: E402
from gn_next_gen.viz.network import drift_ladder_figure  # noqa: E402
from gn_next_gen.viz.style import save_both_modes  # noqa: E402

DATA = DOCS / "results" / "data"
FIGURES = DOCS / "results" / "figures" / "step-3"

#: The ladder, in planted order.
RUNGS: tuple[str, ...] = ("S7", "S11", "S12", "S13", "S9")

#: Gauss-Hermite nodes for the seeing integral.  21 is far more than the
#: smoothness of a logistic needs and costs nothing at this size.
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(21)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()

#: Step in ``log theta`` for the generator-side derivative.  Large enough to
#: average over the logistic's own curvature, small enough to stay local against
#: a drift scale of ~0.1.
_LOG_STEP = 0.05


def detection_rate(log_areas: np.ndarray, log_theta: float, softness: float, seeing: float):
    """``k(theta)``: the share of group-days this observer detects.

    The generator's own law, integrated over the seeing noise rather than
    sampled, so the derivative below is not a difference of two Monte Carlo
    draws.  A hard threshold (``softness <= 0``) is the logistic's limit and is
    handled separately because the limit is not continuous in the code.
    """
    shifted = log_areas[:, None] + seeing * _NODES[None, :]
    if softness <= 0:
        detected = (shifted > log_theta).astype(float)
    else:
        detected = expit((shifted - log_theta) / softness)
    return float((detected * _WEIGHTS[None, :]).sum(axis=1).mean())


def generator_elasticity(scenario: str, seed: int) -> pd.DataFrame:
    """``|d log k / d log theta|`` for every observer, in the generator's own terms.

    Splitting and merging multiply an observer's count by a factor that does not
    depend on its threshold, so they cancel in a log derivative; MNAR omission
    drops whole zero-days and is second order here.  Both are stated rather than
    modelled, because the comparison this feeds is an order-of-magnitude one.
    """
    parameters = store.read_sealed_parameters(scenario, seed)
    areas = store.read_reference_areas(scenario, seed)
    log_areas = np.log(areas["area_msh"].to_numpy(dtype=float))

    rows = []
    for row in parameters.itertuples():
        log_theta = float(np.log(row.base_threshold_msh))
        up = detection_rate(log_areas, log_theta + _LOG_STEP, row.softness, row.seeing_sigma)
        down = detection_rate(log_areas, log_theta - _LOG_STEP, row.softness, row.seeing_sigma)
        slope = (np.log(max(up, 1e-12)) - np.log(max(down, 1e-12))) / (2.0 * _LOG_STEP)
        rows.append(
            {
                "station": int(row.station),
                "base_threshold_msh": float(row.base_threshold_msh),
                "s_abs": abs(float(slope)),
            }
        )
    return pd.DataFrame(rows)


def ladder_fit(block: pd.DataFrame) -> dict:
    """Fit ``sigma_c^2 = floor^2 + (s_bar sigma_T)^2`` across the rungs."""
    planted = block["true_sigma_rms"].to_numpy(dtype=float) ** 2
    recovered = np.nan_to_num(block["sigma_rms"].to_numpy(dtype=float), nan=0.0) ** 2
    design = np.column_stack([np.ones(len(planted)), planted])
    solution, *_ = np.linalg.lstsq(design, recovered, rcond=None)
    intercept, slope = float(solution[0]), float(solution[1])
    predicted = design @ solution
    total = float(((recovered - recovered.mean()) ** 2).sum())
    residual = float(((recovered - predicted) ** 2).sum())
    return {
        "n_rungs": int(len(planted)),
        "intercept": intercept,
        "floor": float(np.sqrt(max(intercept, 0.0))),
        "slope": slope,
        "s_bar": float(np.sqrt(max(slope, 0.0))),
        "r_squared": float(1.0 - residual / total) if total > 0 else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", default=str(DATA / "step3_drift_validation.csv"))
    parser.add_argument("--out", default=str(DATA))
    parser.add_argument("--tolerance", type=float, default=0.20)
    parser.add_argument("--figures", default=str(FIGURES))
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.out)
    frame = pd.read_csv(args.validation)
    frame = frame[frame["scenario"].isin(RUNGS)]
    missing = set(RUNGS) - set(frame["scenario"])
    if missing:
        raise SystemExit(
            f"the ladder is incomplete: {sorted(missing)} absent from {args.validation}"
        )

    # --- the generator's own elasticity, one number per world ---
    analytic = []
    for scenario in RUNGS:
        for seed in sorted(frame.loc[frame["scenario"] == scenario, "seed"].unique()):
            per_observer = generator_elasticity(scenario, int(seed))
            analytic.append(
                {
                    "scenario": scenario,
                    "seed": int(seed),
                    "s_analytic_median": float(per_observer["s_abs"].median()),
                    "s_analytic_mean": float(per_observer["s_abs"].mean()),
                    "n_observers": int(len(per_observer)),
                }
            )
            print(
                f"{scenario} {seed}: generator |s| median {per_observer['s_abs'].median():.4f}",
                flush=True,
            )
    analytic = pd.DataFrame(analytic)
    analytic.to_csv(out / "step3_ladder_elasticity.csv", index=False, lineterminator="\n")

    # --- the regression, per (seed, covariate, cohort) ---
    rows: list[dict] = []
    per_rung: list[dict] = []
    for (seed, covariate, cohort), block in frame.groupby(["seed", "covariate", "cohort"]):
        block = block.set_index("scenario").reindex(RUNGS).reset_index()
        if block["sigma_rms"].isna().all():
            continue
        fit = ladder_fit(block)
        reference = float(analytic.loc[analytic["seed"] == seed, "s_analytic_median"].median())
        row = {
            "seed": int(seed),
            "covariate": covariate,
            "cohort": cohort,
            "s_analytic": reference,
            "s_over_analytic": fit["s_bar"] / reference if reference else np.nan,
            **fit,
        }
        # Convert every rung with the ladder's own factor and see how far each
        # lands from its planted truth.  This is G-C1.
        errors = []
        for rung in block.itertuples():
            if not np.isfinite(rung.sigma_rms) or rung.true_sigma_rms <= 0:
                continue
            excess = max(rung.sigma_rms**2 - fit["intercept"], 0.0)
            recovered = float(np.sqrt(excess)) / max(fit["s_bar"], 1e-9)
            errors.append(
                {
                    "scenario": rung.scenario,
                    "mu_true": float(np.log(rung.true_sigma_rms)),
                    "mu_hat": float(np.log(recovered)) if recovered > 0 else np.nan,
                }
            )
        if errors:
            table = pd.DataFrame(errors)
            table["error"] = table["mu_hat"] - table["mu_true"]
            row["max_abs_error"] = float(table["error"].abs().max())
            row["median_abs_error"] = float(table["error"].abs().median())
            row["n_rungs_converted"] = int(len(table))
            row["passes"] = bool(row["max_abs_error"] <= args.tolerance)
            for rung in table.itertuples():
                per_rung.append(
                    {
                        "seed": int(seed),
                        "covariate": covariate,
                        "cohort": cohort,
                        "scenario": rung.scenario,
                        "true_sigma_rms": float(np.exp(rung.mu_true)),
                        "sigma_count": float(
                            block.loc[block["scenario"] == rung.scenario, "sigma_rms"].iloc[0]
                        ),
                        "floor": fit["floor"],
                        "s_bar": fit["s_bar"],
                        "mu_true": rung.mu_true,
                        "mu_hat": rung.mu_hat,
                        "error": rung.error,
                    }
                )
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "step3_ladder_calibration.csv", index=False, lineterminator="\n")
    pd.DataFrame(per_rung).to_csv(out / "step3_ladder_rungs.csv", index=False, lineterminator="\n")

    print(f"\nwrote {out / 'step3_ladder_elasticity.csv'}  ({len(analytic)} rows)")
    print(f"wrote {out / 'step3_ladder_calibration.csv'}  ({len(summary)} rows)")
    print(f"wrote {out / 'step3_ladder_rungs.csv'}  ({len(per_rung)} rows)\n")

    if not args.no_figure:
        rung_table = pd.read_csv(out / "step3_ladder_rungs.csv")
        written = save_both_modes(
            lambda mode: drift_ladder_figure(rung_table, summary, mode),
            Path(args.figures),
            "f79_drift_ladder",
        )
        print(f"wrote {written[0]} and its dark variant\n")

    free = summary[summary["cohort"] != "all"]
    print("the ladder, by cohort and control (cohort 'all' excluded, as elsewhere):")
    print(
        free[
            [
                "seed",
                "covariate",
                "cohort",
                "floor",
                "s_bar",
                "s_analytic",
                "s_over_analytic",
                "r_squared",
                "max_abs_error",
                "passes",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if "passes" in free.columns and free["passes"].notna().any():
        print(
            f"\nG-C1 (|mu_hat - mu_true| <= {args.tolerance}): "
            f"{int(free['passes'].sum())} of {int(free['passes'].notna().sum())} arms pass"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
