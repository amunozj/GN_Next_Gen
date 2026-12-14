"""The six scenarios, and the one function that turns a scenario into a world.

Each scenario declares its **anchoring** (ADR-009), because the estimand is a
reference-equivalent count and the scorer must never compare two anchorings'
numbers as though they were the same quantity.

===  ==========================  ====  ===============================================
id   scenario                    reps  what it is for
===  ==========================  ====  ===============================================
S1   modern sub-network          20    development, and enough worlds for coverage
S2   full network 1610-2026      10    the headline
S3   grand minimum               10    the Maunder question, by whole-group deletion
S4   synchronous breaks          10    era-wide acuity change: where pairwise methods
                                       fail and common-mode drift looks like trend
S5   sampling-only (Hay)         1     perfect observers on real calendars, so any
                                       bias is the sampling pattern alone
S6   structural ensemble         --    no new data: S2 re-scored with each baseline's
                                       free choices perturbed
===  ==========================  ====  ===============================================

S6 generates nothing, which is deliberate: a structural ensemble perturbs the
*method's* free choices, not the world, so it reuses S2's worlds and lives in the
baseline runner.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from gn_next_gen.benchmark.calendars import observer_calendars
from gn_next_gen.benchmark.case_studies import apply_case_studies
from gn_next_gen.benchmark.generators.replay import replay_truth
from gn_next_gen.benchmark.observers import (
    ObservedNetwork,
    ObserverParams,
    draw_population,
    observe,
)
from gn_next_gen.benchmark.store import GENERATOR_VERSION
from gn_next_gen.benchmark.truth import ANCHORINGS, Truth

#: Station id of the reference observer.  Far above any real station number so it
#: cannot collide with a transplanted calendar.
REFERENCE_STATION = 9001


def _ord(year: int, month: int = 1, day: int = 1) -> int:
    return dt.date(year, month, day).toordinal()


#: How much of a world's true acuity may sit outside the fitting model's clip.
#:
#: **Not zero, and that is a measurement rather than a concession.**  The
#: generator drifts each observer as an unbounded random walk while
#: ``log_rate_ratio`` clips acuity to a finite interval, so over a long career
#: some excursion is a tail event rather than a bug, and *every* drifting world
#: already on disk has one.  A hard zero would refuse to generate the benchmark
#: this project reports.
#:
#: The bound is set where the production worlds already sit, which is why it
#: moves when the clip does.
#:
#: **0.01 -> 0.05 on 2026-12-13, when the acuity ceiling moved 500 -> 200 MSH**
#: (ADR-016).  At the old ceiling the worst seed of each scenario put 0.99% of
#: station-days out of reach (S1), 0.96% (S2), 0.86% (S3), 0.32% (S3p), 0.33%
#: (S4).  At 200 MSH the same seeds read **3.77%, 3.05%, 3.31%, 2.69%, 3.73%**,
#: and S9 -- the monotonicity arm -- **4.51%**.  Fifty-nine of the 73 worlds on
#: disk breach the old bar at the new ceiling.
#:
#: **This changes what the benchmark measures, and the change is the point of
#: recording it here.**  About 3% of planted station-days in the scored worlds
#: S2, S3 and S4 now have no parameter vector that reaches them, against about
#: 1% before.  A score on those worlds is to that extent a score against the
#: clip.  The alternative was a ceiling the record does not need -- R1's coarsest
#: observer sits at 205 MSH -- and the PI took the ceiling.
#:
#: It is still tight enough to catch what it was built to catch: S8's 4x drift
#: puts **12.4%** of station-days out of reach at 200 MSH, and S8 keeps the
#: explicit full exemption that records why.  0.05 is also the stop bar the
#: step-3-25 plan committed to before any of this was measured.
REPRESENTABILITY_TOLERANCE = 0.05


@dataclass(frozen=True)
class Scenario:
    """One benchmark scenario.

    Attributes
    ----------
    grand_minimum
        ``(start_ord, end_ord)`` over which cycle amplitudes are divided by
        ``grand_minimum_factor``.  Whole groups are deleted, never shrunk.
    synchronous_break
        ``(date_ord, log_jump)`` applied to **every** observer: an era-wide
        telescope improvement.  This is the MULTITEST lesson -- synchronous
        breaks defeat pairwise methods and are confounded with real trend.
    perfect_observers
        Detection error switched off entirely.  Only S5 uses it: with a perfect
        observer, every residual bias is the observing calendar's doing, which is
        the Hay et al. sampling-only diagnostic.
    """

    name: str
    first_ord: int
    last_ord: int
    n_realizations: int
    donor_survey: str = "rgo"
    anchoring: str = "rgo_15_19"
    grand_minimum: tuple[int, int] | None = None
    grand_minimum_factor: float = 30.0
    synchronous_break: tuple[int, float] | None = None
    perfect_observers: bool = False
    #: Multiplier on every observer's drift scale, and on nothing else.  At 0 it
    #: also clears the career breaks, so the world has no acuity change of any
    #: kind; above 1 it scales the drawn ``drift_sigma`` and leaves the rest of
    #: the population alone.  It exists to calibrate a *measurement* -- an
    #: estimate of how many drift degrees of freedom a record supports has to
    #: return ~0 on a world with no drift and rise on one with more of it, and
    #: nothing else in the grid can ask that question.
    drift_scale: float = 1.0
    #: Plant a **linear-step** walk instead of the drawn proportional one, at this
    #: many MSH per sqrt-year (ADR-016).  ``None`` leaves the drawn log walk alone,
    #: which is every released world.  Set, it overwrites ``drift_sigma`` with
    #: ``sigma_lin / max(T_o, floor)`` after the case studies, exactly where
    #: ``drift_scale`` acts and for the same reason.
    #:
    #: Mutually exclusive with ``drift_scale``: both rewrite the same field, and a
    #: world that had been through both would have a planted truth that is neither
    #: ladder's.
    drift_linear_sigma_msh: float | None = None
    #: The floor in that division.  It has to match the floor the fitting model and
    #: the conversion divide by, or a recovery measures the gap between two floors.
    drift_linear_t_floor_msh: float = 20.0
    #: The share of station-days whose true acuity may sit outside the fitting
    #: model's clip before generation refuses.  See ``REPRESENTABILITY_TOLERANCE``
    #: for why this is a tolerance and not zero.
    max_unrepresentable_share: float = REPRESENTABILITY_TOLERANCE
    min_calendar_days: int = 50
    #: Build the truth as *another scenario's* truth, then impose this scenario's
    #: grand minimum on it by deleting whole groups inside the window.  The point
    #: is a controlled contrast: the paired world then differs from its donor
    #: **only** inside the window.
    #:
    #: Sharing a seed is not enough to achieve that, which is why this exists.
    #: ``_amplitudes`` divides the already-drawn amplitudes, which lowers
    #: ``wanted``, which widens ``eligible``, which selects a different donor
    #: cycle, whose group count sets how many draws ``_shift_cycle`` consumes --
    #: so the RNG stream desynchronizes and every synthetic cycle *after* the
    #: window differs by chance too.  Deriving the truth instead leaves the stream
    #: alone.
    derive_minimum_from: str | None = None
    description: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.drift_linear_sigma_msh is not None and self.drift_scale != 1.0:
            raise ValueError(
                f"scenario {self.name!r} sets both drift_scale={self.drift_scale} and "
                f"drift_linear_sigma_msh={self.drift_linear_sigma_msh}; they rewrite the "
                "same field, so the planted truth would be neither ladder's"
            )
        if self.drift_linear_sigma_msh is not None and self.drift_linear_sigma_msh <= 0:
            raise ValueError(
                f"scenario {self.name!r} has drift_linear_sigma_msh="
                f"{self.drift_linear_sigma_msh}; use drift_scale=0.0 for a null world, "
                "which also clears the breaks"
            )

    def as_dict(self) -> dict:
        return asdict(self)


#: The scenario grid.  Realization counts follow the approved plan.
SCENARIOS: dict[str, Scenario] = {
    "S1": Scenario(
        name="S1",
        first_ord=_ord(1874),
        last_ord=_ord(2026, 12, 31),
        n_realizations=20,
        description="Modern sub-network: the cheap scenario, used for development "
        "and for enough worlds to pin interval coverage.",
    ),
    "S2": Scenario(
        name="S2",
        first_ord=_ord(1610),
        last_ord=_ord(2026, 12, 31),
        n_realizations=10,
        description="The full network over the whole record. The headline scenario.",
    ),
    "S3": Scenario(
        name="S3",
        first_ord=_ord(1610),
        last_ord=_ord(2026, 12, 31),
        n_realizations=10,
        grand_minimum=(_ord(1645), _ord(1715, 12, 31)),
        grand_minimum_factor=30.0,
        description="A Maunder-like grand minimum inserted by deleting whole groups. "
        "Thinned modern groups are not a real regime change -- see the results doc.",
    ),
    "S3p": Scenario(
        name="S3p",
        first_ord=_ord(1610),
        last_ord=_ord(2026, 12, 31),
        n_realizations=10,
        grand_minimum=(_ord(1645), _ord(1715, 12, 31)),
        grand_minimum_factor=30.0,
        derive_minimum_from="S2",
        description="S2's world with a grand minimum imposed on it: the paired arm. "
        "Same seed, same observers, same truth everywhere outside 1645-1715, so the "
        "minimum is the only difference from the S2 world of the same seed. S3 keeps "
        "its independent seeding and stays in the pool; this is the controlled "
        "contrast the realism pair needs and S3 cannot provide.",
    ),
    "S4": Scenario(
        name="S4",
        first_ord=_ord(1610),
        last_ord=_ord(2026, 12, 31),
        n_realizations=10,
        synchronous_break=(_ord(1850), -0.45),
        description="An era-wide acuity improvement in 1850, applied to every observer "
        "at once: common-mode drift that looks exactly like real solar change.",
    ),
    "S5": Scenario(
        name="S5",
        first_ord=_ord(1610),
        last_ord=_ord(2026, 12, 31),
        n_realizations=1,
        perfect_observers=True,
        description="Hay-style sampling-only: perfect observers on real calendars, so "
        "any bias in a naive estimator comes from the sampling pattern alone.",
    ),
}

SCENARIOS["S7"] = Scenario(
    name="S7",
    first_ord=_ord(1874),
    last_ord=_ord(2026, 12, 31),
    n_realizations=2,
    drift_scale=0.0,
    description="The drift null: every observer's acuity is fixed for life and no "
    "career carries a break. Not a benchmark world -- it calibrates the drift "
    "degrees-of-freedom measurement, which must return ~0 here or it is counting "
    "the parameterization rather than the record.",
)

SCENARIOS["S8"] = Scenario(
    name="S8",
    first_ord=_ord(1874),
    last_ord=_ord(2026, 12, 31),
    n_realizations=2,
    drift_scale=4.0,
    # **Retired as a gate arm, kept for the record.**  At 4x, 36 and 43 of 374
    # observers drift outside the model's acuity clip, covering 5.0% and 7.4% of
    # station-days, so a measurement here is partly a measurement of the clip --
    # and the first monotonicity test, which found d_eff *falling* as the drift
    # rose, was run on exactly this.  S9 replaces it.  The exemption is explicit
    # so the world stays regenerable and the reason travels with it.
    max_unrepresentable_share=1.0,
    description="The same world with every drift scale multiplied by four. "
    "SUPERSEDED by S9 as the monotonicity arm: 5-7% of station-days drift outside "
    "the fitting model's acuity clip, where no parameter vector reaches the truth, "
    "so a measurement here cannot separate the drift from the saturation.",
)

SCENARIOS["S9"] = Scenario(
    name="S9",
    first_ord=_ord(1874),
    last_ord=_ord(2026, 12, 31),
    n_realizations=2,
    # **The largest scale that stays inside the tolerance, measured not derived.**
    # Generating both seeds at each candidate gives 0.24% of station-days outside
    # the clip at 1.0x, 0.68% at 1.25x, 0.59% at 1.5x, 0.88% at 1.75x and 2.30% at
    # 2.0x (worst seed of two).  An attempt to predict these from S8 by linear
    # scaling was wrong -- the drawn steps do scale, but ``observe`` keeps drawing
    # after the thresholds and those draws depend on what was detected, so the
    # stream diverges between scales.  That is also why the sequence is not
    # monotone, and why the margin here is thin: 0.88% against a 1% bound, on two
    # seeds whose spread is wide.  **If a future seed trips the generation check,
    # drop to 1.5 rather than raising the tolerance** -- the arm's job is to differ
    # from a world with exactly no drift, which 1.5x does just as well.
    drift_scale=1.75,
    description="The monotonicity arm: S7's world with every drift scale raised to "
    "1.75x, so a measurement of drift degrees of freedom has to rise. Replaces S8, "
    "whose 4x drift left the fitting model's acuity clip. A method returning the "
    "same number for S7 and S9 is measuring its prior, not the data.",
)

# **The drift ladder.**  S7 and S9 are two points -- zero and 1.75x -- and two
# points cannot tell a scale error from an offset.  These three fill the gap, so
# that recovered drift can be regressed on planted drift and the slope (the
# conversion factor) separated from the intercept (the null floor plus the break
# contamination).
#
# ``_scale_drift`` scales ``drift_sigma`` and leaves the breaks **untouched**
# except at exactly zero, where it removes them.  That is what makes the ladder
# work: every rung above zero carries the *same* 54 planted jumps, so the
# contamination is a constant across the ladder and the drift is the only thing
# that moves.  S7 at zero gives the floor with no contamination at all, which is
# what separates the two parts of the intercept.
#
# Strictly additive: no generator change, no ``GENERATOR_VERSION`` bump, and no
# existing world's ``dataset_digest`` moves.
for _name, _scale in (("S11", 0.25), ("S12", 0.5), ("S13", 1.0)):
    SCENARIOS[_name] = Scenario(
        name=_name,
        first_ord=_ord(1874),
        last_ord=_ord(2026, 12, 31),
        n_realizations=2,
        drift_scale=_scale,
        description=(
            f"Drift ladder rung at {_scale}x: S7's world with every observer's "
            "drift scaled, and S9's breaks left at full size. Not a benchmark "
            "world -- it calibrates a drift measurement, by giving the "
            "recovered-against-planted regression a point that is neither the "
            "null nor the top of the range."
        ),
    )

# **The linear-step drift ladder** (ADR-016, gate G-25-5).  The ladder above
# plants a *proportional* walk, so it calibrates the log-space conversion and
# nothing else.  ``DRIFT_LINEAR_SIGMA_MSH`` is a different constant in different
# units, and ADR-014 rule 4 wants it recovered through the whole pipeline on a
# world whose truth was planted -- which, until these rungs existed, no world was.
#
# S7 is the null for **both** ladders: a world with ``drift_sigma = 0`` and no
# breaks has no acuity change to attribute, whichever space the walk would have
# been taken in.  So this ladder adds rungs and no second null.
#
# **The rungs are not a clean factor of two.**  1.12, 2.24 and 4.48 are the
# declared scale quartered, halved and itself; the fourth is 5.60, not 8.96.  At
# 8.96 MSH/sqrt-year the planted truth leaves the fitting model's 200 MSH ceiling
# on 6.6-7.8% of station-days against a 5% tolerance, so generation refuses it --
# the same failure that retired S8.  That refusal is a result, not an obstacle
# routed around: **the acuity ceiling bounds how much linear-step drift a
# benchmark world can carry**, and at twice the declared scale no representable
# world exists.  5.60 reads 3.2% on both seeds, which leaves room for a third.
#
# Strictly additive, like the ladder above: no generator change, no
# ``GENERATOR_VERSION`` bump, and no existing world's files move.
for _name, _sigma in (("L1", 1.12), ("L2", 2.24), ("L3", 4.48), ("L4", 5.60)):
    SCENARIOS[_name] = Scenario(
        name=_name,
        first_ord=_ord(1874),
        last_ord=_ord(2026, 12, 31),
        n_realizations=2,
        drift_linear_sigma_msh=_sigma,
        description=(
            f"Linear-step drift ladder rung at {_sigma} MSH per sqrt-year: S7's "
            "world with every observer's drift replaced by a step constant in MSH "
            "rather than proportional, and S9's breaks left at full size. Not a "
            "benchmark world -- it is the ADR-014 rule 4 recovery for "
            "DRIFT_LINEAR_SIGMA_MSH, whose declared value is the L3 rung."
        ),
    )

#: S6 adds no world; it perturbs each baseline's free choices over S2's worlds.
STRUCTURAL_ENSEMBLE_SOURCE = "S2"


def reference_calendar(anchoring: str) -> np.ndarray:
    """The anchor epoch's own observing days.

    ADR-003 defines GN as the count a **fixed reference observer** would have
    made, and ADR-009 fixes that observer as a survey over whole cycles.  The
    reference is therefore an observer in the network like any other, with a real
    calendar covering only its own epoch -- which is what makes the benchmark
    hard: every method has to carry the anchor's scale out to 1610 along the
    overlap graph, and that carrying is what the scorer measures.
    """
    import pandas as pd

    from gn_next_gen.io import load_day_status
    from gn_next_gen.paths import REFERENCE_CYCLE_COVERAGE

    spec = ANCHORINGS[anchoring]
    coverage = pd.read_csv(REFERENCE_CYCLE_COVERAGE)
    rows = coverage[(coverage["survey"] == spec["survey"]) & coverage["cycle"].isin(spec["cycles"])]
    low, high = int(rows["first_ord"].min()), int(rows["last_ord"].max())

    status = load_day_status(surveys=[spec["survey"]])
    observed = status[
        (status["day_status"] > 0) & (status["date_ord"] >= low) & (status["date_ord"] <= high)
    ]
    return np.sort(observed["date_ord"].to_numpy(dtype=np.int64))


def representability(
    thresholds: pd.DataFrame,
    *,
    threshold_lo_msh: float | None = None,
    threshold_hi_msh: float | None = None,
) -> dict:
    """How much of a world's true acuity the fitting model can actually hold.

    ``log_rate_ratio`` clips every slot's acuity to the fit's own acuity interval,
    so a truth outside it has **no parameter vector that reaches it**.  A
    measurement taken on such a world is partly a measurement of the clip, and the
    previous round learned that the expensive way: the 4x-drift arm asked whether
    ``d_eff`` rises with the drift on worlds where 5-7% of observer-days had
    drifted out of the model's support, and ``d_eff`` fell.

    Pass the bounds the run will actually use.  The clip is a run parameter since
    2026-12-13, so the defaults -- the module constants -- answer the question for
    *a* fit rather than for *the* fit, and the ceiling's move from 500 to 200 MSH
    is exactly a case where those differ: the share outside rises from 0.144% to
    1.66% across the benchmark's worlds.

    Returns the counts rather than a verdict, so a caller can refuse, warn, or
    record.  Imported lazily: this is the only thing in the generator that needs
    to know about the fitting model, and a module-level import would tie world
    generation to it.
    """
    from gn_next_gen.models.network import THRESHOLD_HI_MSH, THRESHOLD_LO_MSH

    low = THRESHOLD_LO_MSH if threshold_lo_msh is None else float(threshold_lo_msh)
    high = THRESHOLD_HI_MSH if threshold_hi_msh is None else float(threshold_hi_msh)

    values = thresholds["threshold_msh"].to_numpy(dtype=float)
    outside = (values < low) | (values > high)
    per_station = thresholds.assign(outside=outside).groupby("station")["outside"].any()
    log_range = (
        thresholds.assign(log_threshold=np.log(values))
        .groupby("station")["log_threshold"]
        .agg(lambda x: float(x.max() - x.min()))
    )
    return {
        "n_station_days_outside": int(outside.sum()),
        "share_station_days_outside": float(outside.mean()),
        "n_stations_outside": int(per_station.sum()),
        "n_stations": int(len(per_station)),
        "max_log_range": float(log_range.max()) if len(log_range) else 0.0,
        "clip_log_span": float(np.log(high / low)),
        "threshold_lo_msh": low,
        "threshold_hi_msh": high,
    }


def _scale_drift(params: ObserverParams, factor: float) -> ObserverParams:
    """Scale an observer's drift, and at zero remove its breaks as well.

    Deliberately narrow: thresholds, seeing, splitting, merging and MNAR omission
    are all left exactly as drawn, so a pair of worlds differing only in this
    factor differs only in how much the observers' acuity *moves*.  That is what
    makes the pair a calibration of a drift measurement rather than two unrelated
    worlds.
    """
    if factor == 1.0:
        return params
    if factor == 0.0:
        return replace(params, drift_sigma=0.0, break_days=(), break_jumps=(), break_documented=())
    return replace(params, drift_sigma=params.drift_sigma * factor)


def _linear_step_drift(
    params: ObserverParams, sigma_lin_msh: float, floor_msh: float
) -> ObserverParams:
    """Replace an observer's proportional drift with a constant step in MSH.

    ``drift_sigma`` is the innovation sd of **log** acuity, so a step that is
    constant in MSH is ``sigma_lin / max(T_o, floor)``: a coarse observer's log
    drift is correspondingly smaller, which is the whole of ADR-016.

    As narrow as :func:`_scale_drift`, and applied at the same point for the same
    reason -- thresholds, seeing, splitting, merging, MNAR omission and the career
    breaks are all left exactly as drawn, so a linear rung and a log rung built
    from one seed differ in how acuity *moves* and in nothing else.
    """
    return replace(
        params,
        drift_sigma=sigma_lin_msh / max(params.base_threshold_msh, floor_msh),
    )


def _perfect(params: ObserverParams, threshold: float) -> ObserverParams:
    """Strip every detection effect, leaving only the calendar."""
    return replace(
        params,
        base_threshold_msh=threshold,
        softness=0.0,
        seeing_sigma=0.0,
        p_split=0.0,
        p_merge=0.0,
        mnar_omega=0.0,
        drift_sigma=0.0,
        break_days=(),
        break_jumps=(),
        break_documented=(),
        copies_of=None,
        blanket=False,
        kind="perfect",
    )


def _with_synchronous_break(
    params: ObserverParams, when: int, jump: float, days: np.ndarray
) -> ObserverParams:
    """Add one common break to an observer whose career spans it."""
    if not (days[0] < when < days[-1]):
        return params
    return replace(
        params,
        break_days=tuple(sorted((*params.break_days, when))),
        break_jumps=(*params.break_jumps, jump),
        break_documented=(*params.break_documented, False),
    )


def _impose_minimum(
    truth: Truth,
    window: tuple[int, int] | None,
    factor: float,
    seed: int,
    *,
    donor: str,
) -> Truth:
    """Delete whole groups inside ``window`` from an already-generated truth.

    The same mechanism ``S3`` uses -- whole groups removed, never shrunk, because
    a weaker Sun has fewer active regions rather than smaller fragments of the
    same ones -- applied *after* the draw instead of during it.  That is the whole
    point: everything outside the window is the donor's truth untouched, byte for
    byte, so a paired comparison measures the minimum and nothing else.

    A group is inside the window if it emerged there, so a group straddling the
    edge is deleted whole.  Keeping half of one would shrink a region, which is
    exactly what the scenario promises not to do.

    The thinning draws from its own generator, keyed off the seed and offset well
    clear of the truth's stream and the population's, so imposing a minimum cannot
    perturb anything else about the world.
    """
    if window is None:
        return truth
    low, high = window
    emergence = truth.groups["emergence_ord"].to_numpy()
    inside = (emergence >= low) & (emergence <= high)
    rng = np.random.default_rng(seed + 2_000_000)
    survives = rng.random(int(inside.sum())) < (1.0 / float(factor))

    doomed = np.zeros(len(truth.groups), dtype=bool)
    doomed[np.flatnonzero(inside)[~survives]] = True
    removed = set(truth.groups["group_id"].to_numpy()[doomed])

    groups = truth.groups[~doomed].reset_index(drop=True)
    group_days = truth.group_days[~truth.group_days["group_id"].isin(removed)].reset_index(
        drop=True
    )
    return replace(
        truth,
        groups=groups,
        group_days=group_days,
        meta={
            **truth.meta,
            "derived_from": donor,
            "grand_minimum": [int(low), int(high)],
            "grand_minimum_factor": float(factor),
            "groups_deleted": int(doomed.sum()),
            "groups_in_window": int(inside.sum()),
        },
    )


def build_realization(
    scenario: Scenario, seed: int, *, degrees: dict[int, int] | None = None
) -> tuple[Truth, ObservedNetwork, dict]:
    """Generate one world: truth, the network that observed it, and its config.

    Every random draw descends from ``seed``, and the two consumers are seeded
    apart so that changing the observer population does not reshuffle the truth.
    """
    if scenario.derive_minimum_from is not None:
        donor = SCENARIOS[scenario.derive_minimum_from]
        truth = replay_truth(
            donor.first_ord,
            donor.last_ord,
            survey=donor.donor_survey,
            anchoring=donor.anchoring,
            seed=seed,
            grand_minimum=donor.grand_minimum,
            grand_minimum_factor=donor.grand_minimum_factor,
        )
        truth = _impose_minimum(
            truth,
            scenario.grand_minimum,
            scenario.grand_minimum_factor,
            seed,
            donor=donor.name,
        )
    else:
        truth = replay_truth(
            scenario.first_ord,
            scenario.last_ord,
            survey=scenario.donor_survey,
            anchoring=scenario.anchoring,
            seed=seed,
            grand_minimum=scenario.grand_minimum,
            grand_minimum_factor=scenario.grand_minimum_factor,
        )

    calendars = observer_calendars(
        scenario.first_ord, scenario.last_ord, min_days=scenario.min_calendar_days
    )
    rng = np.random.default_rng(seed + 1_000_000)
    population = draw_population(calendars, rng)

    if scenario.perfect_observers:
        population = [_perfect(p, truth.reference_threshold_msh) for p in population]
    else:
        population = apply_case_studies(population, calendars, rng, degrees=degrees)

    if scenario.drift_scale != 1.0:
        # After the case studies on purpose: ``slow-drift`` is an archetype that
        # sets its own drift, and a null world that still contained it would not
        # be a null world.
        population = [_scale_drift(p, scenario.drift_scale) for p in population]

    if scenario.drift_linear_sigma_msh is not None:
        # Same placement, same reason.
        population = [
            _linear_step_drift(
                p, scenario.drift_linear_sigma_msh, scenario.drift_linear_t_floor_msh
            )
            for p in population
        ]

    if scenario.synchronous_break is not None:
        when, jump = scenario.synchronous_break
        population = [
            _with_synchronous_break(p, when, jump, calendars[p.station]) for p in population
        ]

    # The reference observer joins the network, openly declared.  It is the one
    # observer whose scale every method may assume (ADR-003), and it sees only
    # its own epoch.
    anchor_days = reference_calendar(scenario.anchoring)
    inside = (anchor_days >= scenario.first_ord) & (anchor_days <= scenario.last_ord)
    anchor_days = anchor_days[inside]
    if len(anchor_days) == 0:
        raise ValueError(
            f"anchoring {scenario.anchoring!r} has no observing day inside "
            f"{scenario.first_ord}-{scenario.last_ord}"
        )
    calendars = {**calendars, REFERENCE_STATION: anchor_days}
    population = [
        *population,
        replace(
            _perfect(
                ObserverParams(REFERENCE_STATION, truth.reference_threshold_msh),
                truth.reference_threshold_msh,
            ),
            kind="reference",
        ),
    ]

    network = observe(truth, population, calendars, rng)

    # **A world the model cannot represent is not a harder world; it is a
    # different question.**  Refused at generation rather than discovered after a
    # three-hour fit, and opt-out rather than override, so a scenario that wants
    # to sit outside the clip has to say so in its own definition.
    reach = representability(network.thresholds)
    if reach["share_station_days_outside"] > scenario.max_unrepresentable_share:
        raise ValueError(
            f"scenario {scenario.name!r} seed {seed}: "
            f"{reach['n_stations_outside']} of {reach['n_stations']} observers drift outside "
            f"the model's acuity clip, covering {reach['share_station_days_outside']:.2%} of "
            f"station-days against a tolerance of {scenario.max_unrepresentable_share:.2%} "
            f"(max per-observer log range {reach['max_log_range']:.2f}, clip span "
            f"{reach['clip_log_span']:.2f}). Lower drift_scale, or raise "
            "max_unrepresentable_share if the world is meant to sit outside."
        )

    # The anchor survey's catalogue, as published data rather than as truth.
    visible = truth.group_days[truth.group_days["date_ord"].isin(set(anchor_days.tolist()))]
    network.reference_areas = visible.rename(columns={"area_msh": "area_msh"}).reset_index(
        drop=True
    )

    config = {
        **scenario.as_dict(),
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "n_observers": len(population),
        "n_groups": truth.n_groups,
        "reference_station": REFERENCE_STATION,
    }
    return truth, network, config
