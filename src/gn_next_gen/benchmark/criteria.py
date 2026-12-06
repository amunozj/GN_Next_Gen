"""The Step 3 acceptance card, as a table of criterion x method.

Step 3 declared thirteen acceptance criteria that produce a number, and
:mod:`scripts.make_step3_verification_figure` (f51) drew them for ``NetCal`` alone,
with the bars as literals inside the figure builder.  This module holds the card
once, so that f51 and the all-method scorecard cannot drift apart, and so that the
same criterion is measured the same way whichever method it is pointed at.

The bars are a mix, and the mix matters when the card is turned on a method other
than the one it was written for.  Two are *defined by a published method's own
score* -- point error by ``HoSc98`` and 90% interval width by ``CEA17``, both on the
same pool -- so those two methods score exactly 1.000 on their own criterion by
construction.  That cell is reported as :data:`DEFINES_BAR`, never as a pass.

A cell can also carry no ratio for two further reasons, which must not be
conflated:

``not-applicable``
    The criterion cannot be posed for this method -- ``Pathfinding`` cannot beat
    itself, a floor is not ranked against the floors, and the two naive floors
    return no interval at all, so coverage and width are undefined for them.

``no-estimate``
    The criterion is posed and the method returns nothing.  ``maunder_estimate`` is
    NaN for the five chained methods because they produce no estimate inside
    1645-1715: they never reach the window.  That is a result, not missing data.

Pooling is the step's own convention and is not reinvented here: the
scenario-balanced S2-S4 pool (30 worlds) from
:data:`~gn_next_gen.benchmark.scoring.POOLED_SCENARIOS`, except A15, which is S3
alone because only S3 holds a grand minimum.
"""

from __future__ import annotations

import datetime
import glob
import json
import pathlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gn_next_gen.benchmark.scoring import POOLED_SCENARIOS
from gn_next_gen.paths import OUTPUTS

#: Cell statuses.  ``pass``/``fail`` carry a ratio; the other three do not.
PASS = "pass"
FAIL = "fail"
DEFINES_BAR = "defines-bar"
NO_ESTIMATE = "no-estimate"
NOT_APPLICABLE = "not-applicable"

#: The thirteen methods scored on the identical 51 worlds and written to
#: ``outputs/step2/scores/``.  ``NetCal-H`` is deliberately absent: it was fitted in
#: a separate 51-cell job (``outputs/step2/scores_netcalh/``) and is not in
#: ``headline.csv``.  Order is the registry's, floors last.
SCORED_METHODS: tuple[str, ...] = (
    "HoSc98",
    "SvSc16",
    "VHS24",
    "CEA17",
    "UEA21",
    "GRP",
    "Pathfinding",
    "NetCal",
    "NetCal-M",
    "null-prior",
    "null-segmentation",
    "naive-mean",
    "naive-median",
)

#: Floors, never ranked with the methods (``baselines.NULLS``).
FLOOR_METHODS: frozenset[str] = frozenset(
    {"null-prior", "null-segmentation", "naive-mean", "naive-median"}
)

#: A18's comparison arm: the chained reference the step's thesis is stated against.
CHAINED_REFERENCE = "Pathfinding"

#: The floor the spec's second criterion is stated against.
RAW_FLOOR = "naive-median"


@dataclass(frozen=True)
class Criterion:
    """One acceptance criterion that produces a number.

    Parameters
    ----------
    key
        Stable identifier, used as the CSV column key and in the claims harness.
    label
        f51's own two-line label, kept verbatim so the figure is unchanged.
    bar
        The threshold.  Whether it is a ceiling or a floor is ``lower_better``.
    lower_better
        True when a smaller measured value is better.
    unit
        Suffix for the printed value (``"x"``, ``"s"`` or empty).
    defined_by
        The method whose own score *is* this bar, if any.  That method's cell is
        a tautology and is reported as :data:`DEFINES_BAR`.
    netcal_only
        True for the two runtime rows: only ``NetCal``'s ``meta.json`` records
        ``stage_seconds``, so no other method can be timed from committed output.
    estimators_only
        True when the criterion is undefined for the four floors.
    panel_label
        Label for the all-method panels, where f51's NetCal-centred wording
        ("concurrent beats chained") would name the wrong thing.
    short
        Two-line column header for the all-method matrix.
    """

    key: str
    label: str
    bar: float
    lower_better: bool
    unit: str = ""
    defined_by: str | None = None
    netcal_only: bool = False
    estimators_only: bool = False
    panel_label: str = field(default="")
    short: str = field(default="")

    def __post_init__(self) -> None:
        if not self.panel_label:
            object.__setattr__(self, "panel_label", self.label)
        if not self.short:
            object.__setattr__(self, "short", self.label)

    def ratio(self, measured: float) -> float:
        """Measured against the bar, so that ``> 1`` is a miss either direction.

        This is f51's rule, kept verbatim: a criterion where less is better divides
        by its bar, one where more is better divides the bar by it, and a method
        that measured exactly zero on a more-is-better criterion is infinitely bad.
        """
        if not np.isfinite(measured):
            return float("nan")
        if self.lower_better:
            if self.bar == 0:
                return float("inf") if measured > 0 else 1.0
            return float(measured / self.bar)
        if measured == 0:
            return float("inf")
        return float(self.bar / measured)


#: The thirteen, in f51's order.  The bars are f51's literals, unchanged.
CRITERIA: tuple[Criterion, ...] = (
    Criterion(
        key="point_error",
        label="point error\ncRMSE yearly",
        bar=0.335,
        lower_better=True,
        defined_by="HoSc98",
        panel_label="point error, cRMSE yearly\n(bar: HoSc98's own score)",
        short="point\nerror",
    ),
    Criterion(
        key="floor_win",
        label="beats the raw-median\nfloor (of 30 worlds)",
        bar=25.0,
        lower_better=False,
        estimators_only=True,
        panel_label="beats the raw-median floor\n(worlds won, of 30)",
        short="beats the\nfloor",
    ),
    Criterion(
        key="width_90",
        label="90% interval width\n(groups)",
        bar=2.49,
        lower_better=True,
        defined_by="CEA17",
        panel_label="90% interval width, groups\n(bar: CEA17's own width)",
        short="90%\nwidth",
    ),
    *(
        Criterion(
            key=f"coverage_{level}",
            label=f"coverage error\nat {level}% nominal",
            bar=0.10,
            lower_better=True,
            short=f"coverage\n{level}%",
        )
        for level in (50, 68, 90, 95)
    ),
    Criterion(
        key="a14_reach",
        label="A14 reach: share of\nobserved years estimated",
        bar=0.95,
        lower_better=False,
        short="A14\nreach",
    ),
    Criterion(
        key="a15_maunder",
        label="A15 Maunder level\n(x true, S3)",
        bar=3.0,
        lower_better=True,
        unit="x",
        short="A15\nMaunder",
    ),
    Criterion(
        key="a16_confound",
        label="A16 activity confound\n|Spearman rho|",
        bar=0.25,
        lower_better=True,
        estimators_only=True,
        short="A16\nconfound",
    ),
    Criterion(
        key="a18_vs_chained",
        label="A18 concurrent beats\nchained (of 30 worlds)",
        bar=20.0,
        lower_better=False,
        panel_label=f"beats the chained reference\n{CHAINED_REFERENCE} (of 30 worlds)",
        short="A18 beats\nthe chain",
    ),
    Criterion(
        key="runtime_mode",
        label="runtime: R1 mode stage\non 1610-2026",
        bar=600.0,
        lower_better=True,
        unit="s",
        netcal_only=True,
        short="runtime\nmode",
    ),
    Criterion(
        key="runtime_bootstrap",
        label="runtime: R1 B=200\nbootstrap",
        bar=3600.0,
        lower_better=True,
        unit="s",
        netcal_only=True,
        short="runtime\nbootstrap",
    ),
)

CRITERIA_BY_KEY: dict[str, Criterion] = {c.key: c for c in CRITERIA}

#: The criteria that transfer to every method: the thirteen minus the two runtime
#: rows, which exist only for ``NetCal``.
TRANSFERABLE: tuple[Criterion, ...] = tuple(c for c in CRITERIA if not c.netcal_only)

#: The spec's own numeric criteria, and the ones the plan added (A14-A18).  The
#: split is report 04's: it tables them separately.
SPEC_KEYS: tuple[str, ...] = (
    "point_error",
    "floor_win",
    "width_90",
    "coverage_50",
    "coverage_68",
    "coverage_90",
    "coverage_95",
)
PLAN_KEYS: tuple[str, ...] = ("a14_reach", "a15_maunder", "a16_confound", "a18_vs_chained")


@dataclass
class ScoreTables:
    """The committed score tables the card is read from, loaded once."""

    headline: pd.DataFrame
    floors: pd.DataFrame
    scores: pd.DataFrame
    cases: pd.DataFrame
    reach: pd.DataFrame | None = None
    runtime: dict[str, float] = field(default_factory=dict)

    @property
    def pooled(self) -> pd.DataFrame:
        """``scores`` restricted to the unperturbed S2-S4 pool."""
        return self.scores[self.scores["scenario"].isin(POOLED_SCENARIOS)]

    def emits_intervals(self, method: str) -> bool:
        """True when the method ever returned a 90% interval width."""
        rows = self.scores[self.scores["method"] == method]
        return bool(np.isfinite(rows["interval_width_90"].to_numpy(dtype=float)).any())

    def estimates_thresholds(self, method: str) -> bool:
        """True when the method recovers an acuity threshold rather than a scale factor.

        Only the two fingerprint methods and the two NetCal arms do: the three
        linear scalings, ``CEA17`` and ``Pathfinding`` return a factor and leave
        ``recovered_threshold_msh`` empty, so A16's correlation has nothing to
        correlate.
        """
        rows = self.cases[self.cases["method"] == method]
        return bool(np.isfinite(rows["recovered_threshold_msh"].to_numpy(dtype=float)).any())


def load_tables(
    *,
    scores_dir: pathlib.Path | None = None,
    baselines_dir: pathlib.Path | None = None,
    worlds_dir: pathlib.Path | None = None,
    step3_dir: pathlib.Path | None = None,
    methods: Sequence[str] = SCORED_METHODS,
    with_reach: bool = True,
    with_runtime: bool = True,
) -> ScoreTables:
    """Read the committed score tables, and optionally the two slow inputs.

    ``with_reach`` walks one parquet per world per method and takes a minute or
    two; ``with_runtime`` needs ``outputs/step3/runs/R1/meta.json``.  Both are off
    the critical path for a caller that wants only the score-table criteria.
    """
    scores_dir = scores_dir or OUTPUTS / "step2" / "scores"
    baselines_dir = baselines_dir or OUTPUTS / "step2" / "baselines"
    worlds_dir = worlds_dir or OUTPUTS / "benchmark"
    step3_dir = step3_dir or OUTPUTS / "step3"

    scores = pd.read_csv(scores_dir / "scores.csv")
    # f51's filter: the perturbation arms are a separate experiment.
    scores = scores[scores["perturbation"].astype("string").fillna("") == ""]

    tables = ScoreTables(
        headline=pd.read_csv(scores_dir / "headline.csv"),
        floors=pd.read_csv(scores_dir / "floors.csv"),
        scores=scores,
        cases=pd.read_csv(scores_dir / "case_study_observers.csv"),
    )
    if with_reach:
        tables.reach = earliest_years(methods, baselines_dir=baselines_dir, worlds_dir=worlds_dir)
    if with_runtime:
        meta = json.loads((step3_dir / "runs" / "R1" / "meta.json").read_text())
        tables.runtime = dict(meta["stage_seconds"])
    return tables


def earliest_years(
    methods: Sequence[str] = SCORED_METHODS,
    *,
    baselines_dir: pathlib.Path | None = None,
    worlds_dir: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Earliest year with a finite estimate, and the share of observed years covered.

    One row per ``(scenario, seed, method)`` over the pooled worlds.  This is f51's
    ``_earliest_years`` widened from the two NetCal arms to every method; the
    observations file is read once per world rather than once per method.
    """
    baselines_dir = baselines_dir or OUTPUTS / "step2" / "baselines"
    worlds_dir = worlds_dir or OUTPUTS / "benchmark"
    pattern = f"S[{''.join(s[1:] for s in POOLED_SCENARIOS)}]"

    rows: list[dict[str, object]] = []
    for world in sorted(glob.glob(str(worlds_dir / pattern / "seed-*"))):
        path = pathlib.Path(world)
        scenario, seed = path.parts[-2], path.name.split("-")[1]
        observed = pd.read_parquet(path / "open" / "observations.parquet", columns=["date_ord"])
        observed_years = {
            datetime.date.fromordinal(int(o)).year for o in observed["date_ord"].unique()
        }
        for method in methods:
            series = baselines_dir / scenario / f"seed-{seed}" / f"{method}_series.parquet"
            if not series.is_file():
                continue
            frame = pd.read_parquet(series)
            good = frame[np.isfinite(frame["gn"])]
            if good.empty:
                continue
            years = {datetime.date.fromordinal(int(o)).year for o in good["date_ord"].unique()}
            rows.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "method": method,
                    "earliest": min(years),
                    "share": len(observed_years & years) / len(observed_years),
                }
            )
    return pd.DataFrame(rows)


def _pooled_headline(headline: pd.DataFrame, method: str, metric: str) -> float:
    row = headline[
        (headline["pool"] == "pooled")
        & (headline["method"] == method)
        & (headline["metric"] == metric)
    ]
    if row.empty:
        return float("nan")
    return float(row["value"].iloc[0])


def _floor_wins(floors: pd.DataFrame, method: str) -> float:
    row = floors[
        (floors["pool"] == "pooled")
        & (floors["floor"] == RAW_FLOOR)
        & (floors["metric"] == "crmse_yearly")
        & (floors["method"] == method)
    ]
    if row.empty:
        return float("nan")
    return float(row["n_wins"].iloc[0])


def _maunder(tables: ScoreTables, method: str) -> float:
    grand = tables.scores[(tables.scores["scenario"] == "S3") & (tables.scores["method"] == method)]
    if grand.empty:
        return float("nan")
    ratio = grand["maunder_estimate"] / grand["maunder_truth"]
    return float(ratio.median())


def _confound(cases: pd.DataFrame, method: str) -> float:
    usable = cases[
        (cases["method"] == method)
        & np.isfinite(cases["recovered_threshold_msh"])
        & np.isfinite(cases["era_mean_truth"])
    ]
    if len(usable) < 3:
        return float("nan")
    rho = usable[["era_mean_truth", "recovered_threshold_msh"]].corr(method="spearman").iloc[0, 1]
    return float(abs(rho))


def _beats_chained(tables: ScoreTables, method: str) -> float:
    wide = tables.pooled.pivot_table(
        index=["scenario", "seed"], columns="method", values="crmse_yearly"
    )
    if method not in wide.columns or CHAINED_REFERENCE not in wide.columns:
        return float("nan")
    paired = wide[[method, CHAINED_REFERENCE]].dropna()
    if paired.empty:
        return float("nan")
    return float((paired[method] < paired[CHAINED_REFERENCE]).sum())


def _reach_share(reach: pd.DataFrame | None, method: str) -> float:
    if reach is None or reach.empty:
        return float("nan")
    rows = reach[reach["method"] == method]
    if rows.empty:
        return float("nan")
    return float(rows["share"].mean())


def _measure(criterion: Criterion, tables: ScoreTables, method: str) -> float:
    """The measured value, or NaN when the method produced none."""
    key = criterion.key
    if key == "point_error":
        return _pooled_headline(tables.headline, method, "crmse_yearly")
    if key == "floor_win":
        return _floor_wins(tables.floors, method)
    if key == "width_90":
        return _pooled_headline(tables.headline, method, "interval_width_90")
    if key.startswith("coverage_"):
        level = int(key.split("_")[1])
        value = _pooled_headline(tables.headline, method, f"coverage_{level}")
        return float(abs(value - level / 100)) if np.isfinite(value) else float("nan")
    if key == "a14_reach":
        return _reach_share(tables.reach, method)
    if key == "a15_maunder":
        return _maunder(tables, method)
    if key == "a16_confound":
        return _confound(tables.cases, method)
    if key == "a18_vs_chained":
        return _beats_chained(tables, method)
    if key == "runtime_mode":
        return float(tables.runtime.get("mode", float("nan")))
    if key == "runtime_bootstrap":
        return float(tables.runtime.get("correction", float("nan")))
    raise KeyError(f"no measurement is defined for criterion {key!r}")


def _blocked(criterion: Criterion, tables: ScoreTables, method: str) -> tuple[str, str] | None:
    """``(status, note)`` when the criterion cannot be posed for this method."""
    if criterion.netcal_only and method != "NetCal":
        return NOT_APPLICABLE, "no timing recorded; only NetCal's meta.json has stage_seconds"
    if criterion.estimators_only and method in FLOOR_METHODS:
        if criterion.key == "floor_win" and method == RAW_FLOOR:
            return NOT_APPLICABLE, "is the floor; cannot beat itself"
        return NOT_APPLICABLE, "a floor, never ranked with the methods"
    if criterion.key == "a18_vs_chained" and method == CHAINED_REFERENCE:
        return NOT_APPLICABLE, "is the chained reference; cannot beat itself"
    if criterion.key == "a16_confound" and not tables.estimates_thresholds(method):
        return NOT_APPLICABLE, "estimates a scale factor, not an acuity threshold"
    if (
        criterion.key == "width_90" or criterion.key.startswith("coverage_")
    ) and not tables.emits_intervals(method):
        return NOT_APPLICABLE, "returns a point estimate with no interval"
    return None


def score_criteria(
    methods: Iterable[str] = SCORED_METHODS,
    *,
    criteria: Sequence[Criterion] = CRITERIA,
    tables: ScoreTables | None = None,
    **load_kwargs: object,
) -> pd.DataFrame:
    """Score every ``(method, criterion)`` cell of the acceptance card.

    Returns one row per cell with columns ``method, key, label, panel_label,
    measured, bar, lower_better, unit, ratio, passed, status, note``.  ``ratio`` and
    ``passed`` are NaN for the three statuses that carry no ratio; read ``status``,
    not ``passed``, to tell a miss from a cell that was never a question.

    The slow inputs are loaded only when a criterion needs them, so a caller asking
    for the score-table criteria alone does not walk 30 worlds of parquet.
    """
    methods = list(methods)
    keys = {c.key for c in criteria}
    if tables is None:
        tables = load_tables(
            methods=methods,
            with_reach="a14_reach" in keys,
            with_runtime=bool(keys & {"runtime_mode", "runtime_bootstrap"}),
            **load_kwargs,  # type: ignore[arg-type]
        )

    rows: list[dict[str, object]] = []
    for method in methods:
        for criterion in criteria:
            blocked = _blocked(criterion, tables, method)
            if blocked is not None:
                status, note = blocked
                measured, ratio, passed = float("nan"), float("nan"), None
            else:
                measured = _measure(criterion, tables, method)
                if not np.isfinite(measured):
                    status, note = NO_ESTIMATE, "the method returned no number"
                    ratio, passed = float("nan"), None
                else:
                    ratio = criterion.ratio(measured)
                    if criterion.defined_by == method:
                        status = DEFINES_BAR
                        note = "this method's own score is the bar"
                        passed = None
                    else:
                        passed = bool(ratio <= 1.0)
                        status = PASS if passed else FAIL
                        note = ""
            rows.append(
                {
                    "method": method,
                    "key": criterion.key,
                    "label": criterion.label,
                    "panel_label": criterion.panel_label,
                    "measured": measured,
                    "bar": criterion.bar,
                    "lower_better": criterion.lower_better,
                    "unit": criterion.unit,
                    "ratio": ratio,
                    "passed": passed,
                    "status": status,
                    "note": note,
                }
            )
    return pd.DataFrame(rows)


def tally(card: pd.DataFrame) -> pd.DataFrame:
    """Per-method counts of each status, plus the pass share of the posed cells."""
    counts = (
        card.pivot_table(index="method", columns="status", values="key", aggfunc="count")
        .fillna(0)
        .astype(int)
    )
    for column in (PASS, FAIL, DEFINES_BAR, NO_ESTIMATE, NOT_APPLICABLE):
        if column not in counts.columns:
            counts[column] = 0
    counts["posed"] = counts[PASS] + counts[FAIL]
    counts["pass_share"] = np.where(
        counts["posed"] > 0, counts[PASS] / counts["posed"].replace(0, np.nan), np.nan
    )
    ordered = [m for m in SCORED_METHODS if m in counts.index]
    return counts.loc[
        ordered, [PASS, FAIL, DEFINES_BAR, NO_ESTIMATE, NOT_APPLICABLE, "posed", "pass_share"]
    ]
