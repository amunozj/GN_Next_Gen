"""Figures are the Step 1 deliverable, so they get tested like code.

These do not judge whether a figure is beautiful. They check the things that would
silently produce a misleading picture: a palette that cycles, a dark mode that is an
automatic inversion rather than its own steps, a figure builder that mutates global
state, and a target line drawn as if it were a verdict.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402

from gn_next_gen.stats.discrepancy import TARGETS  # noqa: E402
from gn_next_gen.viz import checks  # noqa: E402
from gn_next_gen.viz.style import (  # noqa: E402
    CATEGORICAL_DARK,
    CATEGORICAL_LIGHT,
    ROLE_SLOT,
    SURVEY_COLORS,
    THEMES,
    figure_style,
    palette,
    rc_params,
    role_color,
    save_both_modes,
    sequential_colors,
    wrap_caption,
)

MODES = ("light", "dark")


# --- the palette ----------------------------------------------------------


def test_both_modes_are_defined_with_their_own_steps():
    """Dark is a selected palette, not an inversion of light."""
    assert set(THEMES) == set(MODES)
    assert CATEGORICAL_LIGHT != CATEGORICAL_DARK
    assert len(CATEGORICAL_LIGHT) == len(CATEGORICAL_DARK) == 8
    assert palette("light")["surface"] != palette("dark")["surface"]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown mode"):
        palette("sepia")


def test_roles_keep_a_fixed_colour_across_every_figure():
    """Observed is always slot 1 and simulated always slot 2, so the reader learns it once."""
    for mode in MODES:
        assert role_color("observed", mode) == palette(mode)["categorical"][0]
        assert role_color("simulated", mode) == palette(mode)["categorical"][1]
    assert len(set(ROLE_SLOT.values())) == len(ROLE_SLOT)


def test_surveys_use_the_first_three_slots():
    """Forms that compare every pair at once are only safe on the first three slots."""
    for mode in MODES:
        colours = [SURVEY_COLORS[mode][s] for s in ("rgo", "debrecen", "kmas")]
        assert colours == palette(mode)["categorical"][:3]
        assert len(set(colours)) == 3


def test_sequential_ramp_is_ordered_and_single_hue():
    """An ordered quantity gets the ramp, never categorical hues."""
    for mode in MODES:
        ramp = sequential_colors(5, mode)
        assert len(ramp) == 5
        assert len(set(ramp)) == 5
        assert all(c in palette(mode)["sequential"] for c in ramp)
    assert sequential_colors(1)[0] in palette("light")["sequential"]


def test_rc_params_do_not_cycle_colours_beyond_the_palette():
    cycle = rc_params("light")["axes.prop_cycle"].by_key()["color"]
    assert cycle == CATEGORICAL_LIGHT


def test_style_does_not_leak_into_global_state():
    before = dict(plt.rcParams)
    from gn_next_gen.viz.style import figure_style

    with figure_style("dark"):
        pass
    assert plt.rcParams["figure.facecolor"] == before["figure.facecolor"]


# --- the figure builders --------------------------------------------------


@pytest.fixture
def acf_table():
    rows = []
    for survey in ("rgo", "debrecen"):
        for detrended in (False, True):
            for lag in range(1, 31):
                rows.append(
                    {
                        "survey": survey,
                        "detrended": detrended,
                        "lag": lag,
                        "observed": 0.9**lag,
                        "simulated": 0.88**lag,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture
def score_table():
    rows = []
    for survey in ("rgo", "debrecen"):
        for threshold in (0.0, 30.0):
            for n_classes in (1, 2):
                row = {
                    "survey": survey,
                    "threshold_msh": threshold,
                    "n_classes": n_classes,
                    "aggregate": 1.3,
                }
                row.update({measure: target * 0.8 for measure, target in TARGETS.items()})
                rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("mode", MODES)
def test_check_figures_build_in_both_modes(acf_table, score_table, mode):
    figure = checks.acf_figure(acf_table, mode)
    assert figure.get_facecolor()[:3] == matplotlib.colors.to_rgb(palette(mode)["surface"])
    plt.close(figure)

    bins = pd.DataFrame(
        {
            "bin": range(5),
            "observed": np.linspace(0.8, 0.0, 5),
            "simulated": np.linspace(0.85, 0.0, 5),
        }
    )
    pmf = pd.DataFrame(
        {"count": range(10), "observed": np.full(10, 0.1), "simulated": np.full(10, 0.1)}
    )
    runs = pd.DataFrame(
        {"length": range(1, 8), "observed": np.arange(7, 0, -1), "simulated": np.arange(7, 0, -1)}
    )
    plt.close(checks.zero_and_counts_figure(bins, pmf, runs, mode))
    plt.close(checks.scores_figure(score_table, mode))

    # The Check B figures: the law itself, and its activity dependence.
    from gn_next_gen.reference.area_law import AreaLawParams

    base = AreaLawParams(
        survey="rgo",
        k_W=0.45,
        log_lambda_W=float(np.log(5.7)),
        mu_LN=5.47,
        sigma_LN=0.89,
        pi_W=0.79,
        sigma_floor=0.17,
        threshold_msh=28.08,
    )
    rng = np.random.default_rng(0)
    groups = pd.DataFrame({"area_corr": rng.lognormal(5.47, 0.89, 3000)})
    plt.close(checks.area_law_figure({"rgo": (groups, base)}, None, mode))

    stage2 = pd.DataFrame(
        {
            "survey": ["rgo"] * 5 + ["kmas"] * 5,
            "activity": list(np.linspace(0.05, 0.5, 5)) * 2,
            "mu_LN": list(np.linspace(5.4, 5.7, 5)) * 2,
            "sigma_LN": list(np.linspace(0.85, 0.95, 5)) * 2,
            "c_LN": list(np.linspace(0.2, 0.4, 5)) * 2,
            "n_groups": [1500] * 10,
        }
    )
    power = pd.DataFrame(
        {
            "survey": ["rgo", "rgo", "rgo", "kmas", "kmas", "kmas"],
            "parameter": ["mu_LN", "sigma_LN", "c_LN"] * 2,
            "a": [5.7, 0.94, 0.23, 5.9, 0.97, 0.34],
            "b": [0.025, 0.03, 0.057, 0.021, 0.109, 0.289],
        }
    )
    gate = [
        {"survey": "rgo", "parameter": "k_W", "spearman_rho": -0.1},
        {"survey": "rgo", "parameter": "lambda_W", "spearman_rho": 0.2},
    ]
    plt.close(checks.activity_dependence_figure(stage2, power, gate, mode))

    timings = pd.DataFrame(
        {
            "device": ["cpu", "cpu", "gpu", "gpu"],
            "states": [41, 1681, 41, 1681],
            "n_days": [10_000, 10_000, 10_000, 10_000],
            "seconds": [0.04, 0.27, 0.45, 0.64],
        }
    )
    plt.close(checks.filter_benchmark_figure(timings, mode))


def test_acf_figure_handles_a_single_survey(acf_table):
    """The panel grid must not transpose itself when there is one column."""
    single = acf_table[acf_table["survey"] == "rgo"]
    figure = checks.acf_figure(single, "light")
    assert len(figure.axes) == 2
    plt.close(figure)


def test_scores_figure_draws_the_target_as_a_reference_not_a_verdict(score_table):
    """Thresholds are advisory on this pass, so nothing may be coloured pass/fail."""
    figure = checks.scores_figure(score_table, "light")
    texts = [t.get_text() for ax in figure.axes for t in ax.texts]
    assert any("advisory" in t or "target" in t for t in texts)
    plt.close(figure)


@pytest.mark.parametrize("mode", MODES)
def test_network_figure_draws_every_node_including_the_unreachable(mode):
    """f28's point is the observers the anchor cannot reach, so none may be dropped."""
    from gn_next_gen.viz import benchmark

    nodes = pd.DataFrame(
        {
            "station": [1, 2, 3, 4],
            "mid_year": [1700.5, 1800.0, 1900.0, 1990.0],
            "resistance": [np.inf, 1e-2, 1e-4, 0.0],
        }
    )
    edges = pd.DataFrame({"station_a": [2, 3], "station_b": [3, 4], "overlap_days": [120, 4000]})
    cut = pd.DataFrame(
        {
            "year": [1750, 1850, 1950],
            "n_edges": [0, 1, 2],
            "overlap_days": [0, 120, 4120],
            "n_before": [1, 2, 3],
            "n_after": [3, 2, 1],
        }
    )
    figure = benchmark.network_figure(nodes, edges, cut, [(2, 3)], mode, min_side=1)
    scatters = [
        c
        for c in figure.axes[0].collections
        if isinstance(c, matplotlib.collections.PathCollection)
    ]
    # Every station once, plus the anchor again as the star that marks it.
    assert sum(len(c.get_offsets()) for c in scatters) == len(nodes) + 1
    labels = [t.get_text() for t in figure.axes[0].get_legend().get_texts()]
    assert any("unreachable (1)" in label for label in labels)
    assert any("bridge (1)" in label for label in labels)
    plt.close(figure)


def test_each_method_keeps_one_marker_and_they_are_all_distinct():
    """Shape is a method's identity, so no two methods may share one."""
    from gn_next_gen.viz import benchmark

    markers = benchmark._method_markers(benchmark.METHOD_ORDER)
    assert set(markers) == set(benchmark.METHOD_ORDER)
    assert len(set(markers.values())) == len(benchmark.METHOD_ORDER)
    # f22 draws the default-setting run as a grey cross, which is not a method.
    assert "x" not in set(markers.values())
    # A method the module has not met yet still gets a shape of its own.
    extended = benchmark._method_markers([*benchmark.METHOD_ORDER, "NewPort"])
    assert extended["NewPort"] not in {markers[m] for m in benchmark.METHOD_ORDER}
    assert all(extended[m] == markers[m] for m in benchmark.METHOD_ORDER)


def test_a_method_keeps_its_colour_when_the_others_are_absent():
    """f23 draws two methods and f20 draws nine; UEA21 is the same colour in both."""
    from gn_next_gen.viz import benchmark

    full = benchmark._method_colors(benchmark.METHOD_ORDER, "light")
    subset = benchmark._method_colors(["UEA21", "GRP"], "light")
    assert subset["UEA21"] == full["UEA21"]
    assert subset["GRP"] == full["GRP"]
    # The floors share one recessive grey by design, and a *variant* shares its
    # parent's hue, so what this pins is that the independent *methods* never
    # collide.
    coloured = [
        m
        for m in benchmark.METHOD_ORDER
        if not benchmark.is_floor(m) and not benchmark.is_variant(m)
    ]
    assert len({full[m] for m in coloured}) == len(coloured)

    # A variant takes its parent's colour exactly, and is told apart by shape and
    # linestyle instead.
    for variant, parent in benchmark.VARIANT_OF.items():
        if variant in benchmark.METHOD_ORDER:
            assert full[variant] == full[parent]
            assert benchmark._linestyle(variant) != benchmark._linestyle(parent)

    # The palette is eight slots and must never be cycled (CLAUDE.md). This is the
    # guard that would have caught adding a ninth coloured method: NetCal-M was
    # first added as one, and wrapped onto HoSc98's blue.
    from gn_next_gen.viz.style import palette as _palette

    assert len(coloured) <= len(_palette("light")["categorical"])


# --- f41, f42: the error through time -------------------------------------


def _pooled_frame():
    """A pooled table where HoSc98 leads early and CEA17 leads in the anchor epoch."""
    rows = []
    for year in range(1700, 2027):
        anchor = 1912 <= year <= 1969
        for method, early, late in (
            ("HoSc98", 0.30, 0.30),
            ("CEA17", 1.50, 0.10),
            ("naive-median", 0.40, 0.40),
            ("null-prior", 2.40, 2.40),
        ):
            # GRP and UEA21 are the only two that reach the 17th century; here
            # CEA17 is given the same gap so the "line stops" behaviour is covered.
            if method == "CEA17" and year < 1774:
                continue
            rmse = late if anchor else early
            rows.append(
                {
                    "method": method,
                    "year": year,
                    "mse": rmse**2,
                    "rmse": rmse,
                    "bias": -0.1,
                    "truth": 2.0,
                    "n_scenarios": 3,
                    "n_worlds": 30,
                    "n_years": 30,
                }
            )
    return pd.DataFrame(rows)


def _era_frame():
    from gn_next_gen.benchmark.scoring import ERA_ORDER

    rows = []
    for era in ERA_ORDER:
        for method in ("HoSc98", "CEA17", "naive-median", "null-prior"):
            rows.append(
                {
                    "scenario": "pooled",
                    "method": method,
                    "era": era,
                    "rmse": 0.3,
                    "bias": -0.1,
                    "truth": 2.0,
                    "reached": 1.0,
                    "coverage_50": np.nan if method == "naive-median" else 0.4,
                    "coverage_90": np.nan if method == "naive-median" else 0.8,
                    "n_years": 30,
                    "n_worlds": 30,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("mode", MODES)
def test_the_time_figures_build_in_both_modes(mode):
    from gn_next_gen.viz import benchmark

    for figure in (
        benchmark.error_through_time_figure(_pooled_frame(), mode),
        benchmark.bias_and_era_coverage_figure(_pooled_frame(), _era_frame(), mode),
    ):
        assert figure.get_facecolor()[:3] == matplotlib.colors.to_rgb(palette(mode)["surface"])
        plt.close(figure)


def test_the_winner_ribbon_ranks_only_the_real_methods_and_checks_the_floor():
    """A method can lead the seven in an era where all seven are worse than the floor."""
    from gn_next_gen.viz import benchmark

    winners = benchmark._winner_by_year(_pooled_frame()).set_index("year")
    # HoSc98 at 0.30 leads outside the anchor epoch; CEA17 at 0.10 leads inside it.
    assert winners.loc[1800, "method"] == "HoSc98"
    assert winners.loc[1940, "method"] == "CEA17"
    # Never a floor, however good it is: null-prior and naive-median are the bar.
    assert not winners["method"].map(benchmark.is_floor).any()
    # 0.30 beats the 0.40 floor; and inside the anchor epoch 0.10 beats it by more.
    assert bool(winners.loc[1800, "beats_floor"])
    assert bool(winners.loc[1940, "beats_floor"])


def test_a_year_no_method_wins_outright_still_reports_whether_the_floor_was_beaten():
    from gn_next_gen.viz import benchmark

    pooled = _pooled_frame()
    # Make the floor better than every real method in 1800.
    pooled.loc[(pooled["year"] == 1800) & (pooled["method"] == "naive-median"), "rmse"] = 0.01
    winners = benchmark._winner_by_year(pooled).set_index("year")
    assert winners.loc[1800, "method"] == "HoSc98"
    assert not bool(winners.loc[1800, "beats_floor"])


def test_the_ribbon_paints_each_winner_in_that_methods_own_colour():
    from gn_next_gen.viz import benchmark

    figure = benchmark.error_through_time_figure(_pooled_frame(), "light")
    ribbon = figure.axes[3]
    colors = benchmark._method_colors(["HoSc98", "CEA17", "naive-median", "null-prior"], "light")
    painted = {matplotlib.colors.to_hex(patch.get_facecolor()) for patch in ribbon.patches}
    assert matplotlib.colors.to_hex(colors["HoSc98"]) in painted
    assert matplotlib.colors.to_hex(colors["CEA17"]) in painted
    plt.close(figure)


def test_a_cycle_window_ratio_survives_a_floor_that_passes_through_zero():
    """The year-by-year ratio spiked past 1000 where the floor's RMSE crossed ~0."""
    from gn_next_gen.viz import benchmark

    pooled = _pooled_frame()
    floor = (pooled["method"] == "naive-median") & (pooled["year"] == 1878)
    pooled.loc[floor, ["rmse", "mse"]] = [0.0008, 0.0008**2]
    figure = benchmark.error_through_time_figure(pooled, "light")
    relative = figure.axes[2]
    drawn = np.concatenate(
        [line.get_ydata() for line in relative.lines if len(line.get_ydata()) > 2]
    )
    assert np.nanmax(drawn) < 50.0
    plt.close(figure)


def test_save_both_modes_writes_one_file_per_mode(tmp_path):
    def builder(mode):
        figure, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], color=role_color("observed", mode))
        return figure

    written = save_both_modes(builder, tmp_path, "toy")
    assert {p.name for p in written} == {"toy_light.png", "toy_dark.png"}
    assert all(p.stat().st_size > 1000 for p in written)


def _figure_folders():
    """Every committed step folder, so a new step is covered the day it lands."""
    from gn_next_gen.paths import DOCS

    return sorted(p for p in (DOCS / "results" / "figures").glob("step-*") if p.is_dir())


def test_every_committed_figure_has_both_modes():
    """The results doc can only offer a dark variant if every figure has one."""
    folders = _figure_folders()
    if not folders:
        pytest.skip("figures not built in this checkout")
    for folder in folders:
        stems = {p.name.rsplit("_", 1)[0] for p in folder.glob("*.png")}
        for stem in stems:
            assert (folder / f"{stem}_light.png").is_file(), f"{folder.name}/{stem}"
            assert (folder / f"{stem}_dark.png").is_file(), f"{folder.name}/{stem}"


# --- the caption, and the geometry it used to wreck -------------------------


SHORT_CAPTION = "The truth is the real record, day for day."

LONG_CAPTION = (
    "Bars are the pooled score over S2-S4; markers are the same score on one scenario. "
    "Filled markers are the realism pair (S2, no grand minimum; S3, one imposed), open "
    "grey are the stress arm and the two scenarios that are reported but never pooled. "
    "S1 is easier than the pool for every method that uses the data, and S5, with "
    "detection off, is exact for some -- which is why neither is in the bar."
)


def test_wrap_caption_leaves_a_caption_that_already_fits():
    """A short caption must come back byte-identical.

    This is what keeps the f90-f98 frames pinned: their captions fit at 12 in, so
    wrapping is a no-op for them and their canvas cannot move.
    """
    with figure_style("light"):
        figure = plt.figure(figsize=(10.0, 4.4))
        assert wrap_caption(figure, SHORT_CAPTION) == SHORT_CAPTION
        plt.close(figure)


def test_wrap_caption_breaks_a_caption_that_does_not_fit():
    """A long caption is broken into lines, and no line is wider than the figure."""
    with figure_style("light"):
        figure = plt.figure(figsize=(11.4, 4.2))
        wrapped = wrap_caption(figure, LONG_CAPTION)
        assert "\n" in wrapped, "a 390-character caption on an 11 in figure must wrap"
        assert wrapped.replace("\n", " ") == LONG_CAPTION, "wrapping must not lose words"
        renderer = figure.canvas.get_renderer()
        limit = figure.get_size_inches()[0] * figure.dpi
        for line in wrapped.split("\n"):
            drawn = Text(0, 0, line, fontsize=8, figure=figure)
            assert drawn.get_window_extent(renderer).width <= limit, line
        plt.close(figure)


def test_wrap_caption_respects_a_caption_broken_by_hand():
    """An author's own line breaks win, however long the lines are."""
    by_hand = "A line the author chose to break here\n" + LONG_CAPTION
    with figure_style("light"):
        figure = plt.figure(figsize=(4.0, 3.0))
        assert wrap_caption(figure, by_hand) == by_hand
        plt.close(figure)


def test_an_unwrapped_caption_would_have_widened_the_canvas():
    """The bug this all exists to prevent, pinned as a test.

    ``save_both_modes`` crops with ``bbox_inches="tight"``, which *grows* the canvas
    to enclose text hanging off the edge.  f49 was built at 11.4 in and came out
    2802 px -- nearly twice its nominal width -- with half the image blank.  So a
    wrapped caption must leave the canvas near its nominal width, and the unwrapped
    one must not.
    """
    import io

    def saved_width(text):
        with figure_style("light"):
            figure, axes = plt.subplots(1, 3, figsize=(11.4, 4.2))
            for ax in axes:
                ax.plot([0, 1], [0, 1])
            figure.canvas.draw()
            figure.supxlabel(text, fontsize=8)
            buffer = io.BytesIO()
            figure.savefig(buffer, bbox_inches="tight")
            plt.close(figure)
        return Image.open(buffer).size[0]

    nominal = 11.4 * 130
    assert saved_width(LONG_CAPTION) > nominal * 1.5, (
        "the unwrapped caption no longer widens the canvas -- "
        "if matplotlib changed, this guard is now vacuous"
    )
    with figure_style("light"):
        probe = plt.figure(figsize=(11.4, 4.2))
        probe.canvas.draw()
        wrapped = wrap_caption(probe, LONG_CAPTION)
        plt.close(probe)
    assert saved_width(wrapped) < nominal * 1.1


# --- the shape a figure is read at ------------------------------------------


def _non_frame_light_figures():
    """Committed light figures that are *not* pinned slide frames."""
    from gn_next_gen.paths import DOCS

    folder = DOCS / "results" / "figures"
    return [
        path
        for path in sorted(folder.glob("step-*/*_light.png"))
        if not path.name.startswith(FRAME_PREFIXES)
    ]


#: Figures pinned to the slide canvas on purpose (PI, 2026-12-07) and so exempt
#: from the shape rules below; their own tests cover them.  A frame that is
#: deliberately half empty -- the opening frame of every sequence -- is exactly
#: what the blank-paper rule is written to catch, so it has to be listed here.
#: f90-f98 are the step-2 explainers; f101-f111 are step-3's (step-3-23).
FRAME_PREFIXES = (
    "f90",
    "f91",
    "f92",
    "f93",
    "f94",
    "f95",
    "f96",
    "f97",
    "f98",
    "f101",
    "f102",
    "f103",
    "f104",
    "f105",
    "f106",
    "f109",
    "f110",
    "f111",
)

#: Aspect a figure may be and still read at full page width (~830 px).  Wider than
#: the ceiling and the text is scaled into illegibility; f14, which the PI called
#: right, sits at 2.25.  The floor is loose because height is cheap -- a reader
#: scrolls past it -- while width is fixed by the page.  Kept in step with
#: ``scripts/audit_figure_geometry.py``.
ASPECT_BAND = (0.85, 3.2)

#: Figures allowed outside the band, with the reason.  Empty today, and worth
#: keeping that way: an entry here is a figure the reader has to work harder at.
ASPECT_EXEMPT: dict[str, str] = {}


def test_every_non_frame_figure_reads_at_page_width():
    """No committed figure is so wide that page width makes it unreadable.

    This is the guard on the caption bug and on over-wide ``figsize`` tuples alike:
    both show up here as an aspect ratio outside the band.  It is a *committed
    artefact* test, like the 400 kB one -- it checks the PNG a reader will open, not
    the intent of the code that drew it.
    """
    figures = _non_frame_light_figures()
    if not figures:
        pytest.skip("figures not built in this checkout")
    low, high = ASPECT_BAND
    for path in figures:
        stem = path.name[: -len("_light.png")]
        if stem in ASPECT_EXEMPT:
            continue
        width, height = Image.open(path).size
        aspect = width / height
        assert low <= aspect <= high, (
            f"{path.parent.name}/{path.name} is {width}x{height} (aspect {aspect:.2f}), "
            f"outside {low}-{high}:1"
        )


def test_no_committed_figure_wastes_its_width_on_blank_paper():
    """A figure whose plot sits in the middle of a blank canvas wastes page width.

    Measured the way ``scripts/audit_figure_geometry.py`` measures it, so the test
    and the audit cannot disagree: the blank margin either side of the plotting
    region, with the caption strip excluded.
    """
    figures = _non_frame_light_figures()
    if not figures:
        pytest.skip("figures not built in this checkout")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_figure_geometry import MAX_SIDE_GUTTER, measure

    for path in figures:
        row = measure(path)
        # Both sides: a centred caption that overhangs grows the canvas
        # symmetrically, while one blank side is an ordinary sparse panel.
        gutter = min(row["gutter_left"], row["gutter_right"])
        assert gutter <= MAX_SIDE_GUTTER, (
            f"{path.parent.name}/{path.name} wastes {gutter:.0%} of its width as "
            f"blank margin on each side -- is its caption wrapping?"
        )


def test_committed_figures_stay_small():
    """Only small summary figures are committed; the rest live in git-ignored outputs/."""
    folders = _figure_folders()
    if not folders:
        pytest.skip("figures not built in this checkout")
    for folder in folders:
        for path in folder.glob("*.png"):
            assert path.stat().st_size < 400_000, (
                f"{folder.name}/{path.name} is {path.stat().st_size / 1e3:.0f} kB"
            )


def test_every_committed_figure_is_embedded_and_captioned():
    """CLAUDE.md's "Reports and figures" rule, as a test rather than as prose.

    A committed figure that no report shows is a figure the reader has to go hunting for,
    and an uncaptioned one makes the reader guess what it proves. Both are easy to do by
    accident and invisible in review.

    The embed must be the **light** variant in plain Markdown. A ``<picture>`` block with
    ``prefers-color-scheme`` was tried and reverted on 2026-11-22: GitHub resolves a
    relative path in ``<img src>`` but not in a ``<source srcset>``, so on a dark theme the
    matching source won with a dead path and the fallback was never reached -- every figure
    in the report broke at once. The dark variant still has to exist, for slides, which
    ``test_every_committed_figure_has_both_modes`` covers.
    """
    from gn_next_gen.paths import DOCS

    results = DOCS / "results"
    reports = {path: path.read_text() for path in results.glob("*.md")}
    if not reports:
        pytest.skip("no reports in this checkout")

    for light in sorted(results.glob("figures/step-*/*_light.png")):
        relative = light.relative_to(results).as_posix()
        code = light.name.split("_", 1)[0]
        hosts = [text for text in reports.values() if relative in text]
        assert hosts, f"{relative} is committed but no report embeds it"
        for text in hosts:
            assert f"]({relative})" in text, (
                f"{relative} is referenced but not embedded as a Markdown image; "
                "a <picture>/<img> embed breaks on GitHub in dark mode"
            )
            assert f"**Figure {code}**" in text, f"{relative} is embedded without a caption"


def test_reports_do_not_use_a_picture_embed():
    """The regression that sent this report's figures blank for dark-theme readers.

    GitHub rewrites a relative path in ``<img src>`` and leaves ``<source srcset>`` alone,
    so a ``<picture>`` block resolves in light mode and fails in dark mode -- which is the
    worst kind of breakage, because it passes a casual look.
    """
    from gn_next_gen.paths import DOCS

    for path in (DOCS / "results").glob("*.md"):
        # Markup only: a prose mention inside backticks is how the reports explain the revert.
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            stripped = line.strip()
            assert stripped != "<picture>", f"{path.name}:{number} opens a <picture> embed"
            assert 'srcset="' not in stripped, (
                f"{path.name}:{number} sets srcset, which GitHub leaves unresolved"
            )


# --- Step 3's comparison figures -------------------------------------------


def _forged_scores(n_methods_from: str = "HoSc98") -> pd.DataFrame:
    """Real score columns with NetCal rows forged from an existing method.

    The point is the *columns*: these figures run unattended at the end of a
    multi-hour grid, so the thing worth pinning is that they accept the table the
    scorer actually writes rather than a hand-made one that happens to fit.
    """
    import pandas as pd

    from gn_next_gen.paths import OUTPUTS

    path = OUTPUTS / "step2" / "scores" / "scores.csv"
    if not path.is_file():
        pytest.skip("no scored grid in this checkout")
    scores = pd.read_csv(path)
    if n_methods_from not in set(scores["method"]):
        pytest.skip(f"{n_methods_from} absent from the score table")
    forged = []
    for name in ("NetCal", "NetCal-M"):
        block = scores[scores["method"] == n_methods_from].copy()
        block["method"] = name
        forged.append(block)
    return pd.concat([scores, *forged], ignore_index=True)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_step3_comparison_figures_accept_the_real_score_columns(mode):
    """f31-f34 draw Step 3's methods beside Step 2's, from the scorer's own table."""
    import pandas as pd

    from gn_next_gen.paths import OUTPUTS
    from gn_next_gen.viz import benchmark as bviz
    from gn_next_gen.viz import network as nviz

    scores = _forged_scores()
    assert scores["method"].nunique() >= 13

    bviz.scores_figure(scores, mode)  # f32
    era_path = OUTPUTS / "step2" / "scores" / "era_scores.csv"
    era = pd.read_csv(era_path) if era_path.is_file() else None
    nviz.reach_and_maunder_figure(scores, era, mode)  # f34
    plt.close("all")


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_the_pooling_figure_draws_every_pool_and_survives_a_missing_one(mode):
    """f49/f50: the pool, beside the scenarios it leaves out.

    Built from `headline_scores`, so what is pinned here is that the figure
    tolerates the two shapes it will really meet: the full five-scenario table,
    and a grid where a scenario has not run yet.
    """
    from gn_next_gen.viz import benchmark as bviz

    scores = _forged_scores()
    bviz.pooling_figure(scores, mode)
    bviz.pooling_figure(scores, mode, methods=["HoSc98", "naive-median"])
    bviz.pooling_figure(scores[scores["scenario"].isin(["S2", "S1"])], mode)
    plt.close("all")


def test_the_pooling_figure_keeps_a_method_with_no_interval_in_its_row():
    """The floors report no coverage, and `pivot_table` drops an all-NaN row.

    Without the reindex the bars went out of step with the labels in the coverage
    panel -- every method below `naive-median` was drawn against the wrong row.
    """
    from gn_next_gen.viz import benchmark as bviz

    scores = _forged_scores()
    fig = bviz.pooling_figure(scores, "light")
    # The axes share a y, so only the first carries drawn labels; what has to
    # hold on all three is that there is one bar per method, in the same order.
    labels = [text.get_text() for text in fig.axes[0].get_yticklabels()]
    assert "naive-median" in labels
    coverage_panel = fig.axes[2]
    assert len(coverage_panel.containers[0]) == len(labels)
    assert [len(ax.containers[0]) for ax in fig.axes] == [len(labels)] * 3
    # The floor has no interval, so its coverage bar is absent rather than zero.
    heights = [patch.get_width() for patch in coverage_panel.containers[0]]
    assert np.isnan(heights[labels.index("naive-median")])
    plt.close("all")


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_kernel_disagreement_figure_builds_and_reports_the_median(mode):
    import pandas as pd

    from gn_next_gen.viz import network as nviz

    left = pd.DataFrame(
        {"station": [1, 2, 3], "factor": [1.1, 0.9, 1.3], "first_year": [1800, 1900, 1950]}
    )
    right = pd.DataFrame(
        {"station": [1, 2, 3], "factor": [1.05, 0.95, 1.9], "first_year": [1800, 1900, 1950]}
    )
    nviz.kernel_disagreement_figure(left, right, mode)
    # An empty overlap is a legitimate state early in a grid, not a crash.
    nviz.kernel_disagreement_figure(left.iloc[:0], right.iloc[:0], mode)
    plt.close("all")


def test_every_promised_step3_figure_has_a_builder():
    """The gap this test exists because of.

    The plan promised f29-f40 and the first implementation shipped seven of the
    twelve -- missing exactly the five that compare Step 3 against Step 2's
    methods, so the figure script printed "skipped" for them with no code behind
    it.  This pins the mapping from every promised code to something callable.
    """
    from gn_next_gen.viz import benchmark as bviz
    from gn_next_gen.viz import network as nviz

    builders = {
        "f29": nviz.resistance_figure,
        "f30": nviz.loop_closure_figure,
        "f31": bviz.acuity_recovery_figure,
        "f32": bviz.scores_figure,
        "f33": bviz.coverage_figure,
        "f34": nviz.reach_and_maunder_figure,
        "f35": nviz.series_figure,
        "f36": nviz.series_figure,
        "f37": nviz.parameter_figure,
        "f38": nviz.kernel_disagreement_figure,
        "f39": nviz.reach_figure,
        "f40": nviz.runtime_figure,
    }
    for code in (f"f{n}" for n in range(29, 41)):
        assert code in builders, f"{code} has no figure builder"
        assert callable(builders[code])


def test_the_figure_script_can_emit_every_promised_code():
    """And that the script knows how to call them, not just that they exist."""
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "make_step3_figures.py").read_text()
    for code in (f"f{n}" for n in range(29, 41)):
        assert code in source, f"make_step3_figures.py never mentions {code}"


def test_the_all_method_scorecard_script_emits_its_three_codes():
    """f82-f84 come from one script; a renamed stem must break here, not in a report."""
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "make_step3_criteria_matrix.py").read_text()
    for stem in (
        "f82_criteria_matrix",
        "f83_criteria_spec",
        "f84_criteria_plan",
        "f85_criteria_ratio_bars",
    ):
        assert stem in source, f"make_step3_criteria_matrix.py never mentions {stem}"


def test_the_period_card_script_emits_its_three_codes():
    """f86-f88 come from one script, and f88 is the one that justifies the other two."""
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "make_step3_period_card.py").read_text()
    for stem in (
        "f86_period_matrix",
        "f87_period_ratio_bars",
        "f88_world_connectivity",
    ):
        assert stem in source, f"make_step3_period_card.py never mentions {stem}"


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_the_break_skill_figure_draws_only_the_methods_that_tried(mode):
    """f51, and the absence that is the whole point of criterion A21.

    Eleven of the fourteen methods emit no detections, so they have no point here.
    They must be *absent*, not plotted at zero: zero is a skill score, a claim
    that a method tried and failed, where the true statement is that break
    attribution is something a joint model adds and the published methods do not
    attempt.
    """
    import numpy as np
    import pandas as pd

    from gn_next_gen.viz import benchmark as bviz

    rng = np.random.default_rng(3)
    rows = []
    for scenario in ("S2", "S3", "S4"):
        for seed in range(3):
            for method in ("HoSc98", "CEA17", "NetCal", "NetCal-M"):
                tries = method.startswith("NetCal")
                rows.append(
                    {
                        "method": method,
                        "scenario": scenario,
                        "seed": seed,
                        "break_pod": rng.uniform(0.2, 0.6) if tries else np.nan,
                        "break_far": rng.uniform(0.3, 0.7) if tries else np.nan,
                        "break_heidke": rng.uniform(0.1, 0.5) if tries else np.nan,
                        "break_pod_large": rng.uniform(0.5, 0.9) if tries else np.nan,
                    }
                )
    scores = pd.DataFrame(rows)

    fig = bviz.break_skill_figure(scores, mode)
    labels = {text.get_text() for text in fig.axes[0].get_legend().get_texts()}
    assert labels == {"NetCal", "NetCal-M"}
    # The right panel's bars are one per method that tried, and no more.
    assert [t.get_text() for t in fig.axes[1].get_yticklabels()] == ["NetCal", "NetCal-M"]
    plt.close("all")


def test_the_break_skill_figure_refuses_a_table_without_the_columns():
    """A silently empty panel at the end of a fourteen-hour grid is worse than a
    crash: the figure would commit, the report would embed it, and the absence
    would read as a measurement."""
    import pandas as pd

    from gn_next_gen.viz import benchmark as bviz

    with pytest.raises(ValueError, match="break_"):
        bviz.break_skill_figure(pd.DataFrame({"method": ["NetCal"], "scenario": ["S2"]}))


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_the_forward_ladder_figure_counts_each_noise_model_from_the_data(mode):
    """f81's per-model tallies are derived, so they cannot drift from the table.

    An earlier draft hard-coded "no scan turns over" in a title and one scan did
    turn over.  These assertions are on the strings the figure builds, which is
    where that error lived.
    """
    import numpy as np
    from matplotlib import pyplot as plt

    from gn_next_gen.viz.network import forward_ladder_figure

    truth = {"S7": np.nan, "S11": -3.75, "S12": -3.06, "S13": -2.37, "S9": -1.81}
    # Poisson reads nothing; the repair lands two of the four inside the bar.
    recovered = {
        "poisson": dict.fromkeys(truth, -4.5),
        "measured+white": {"S7": -4.4, "S11": -3.9, "S12": -3.1, "S13": -2.7, "S9": -2.6},
    }
    rungs, curves = [], []
    for reading, hats in recovered.items():
        for name, true in truth.items():
            rungs.append(
                {
                    "reading": reading,
                    "scenario": name,
                    "seed": 1,
                    "mu_true": true,
                    "mu_hat": hats[name],
                    "true_sigma_rms": 0.0 if name == "S7" else float(np.exp(true)),
                    "above_floor": bool(np.isfinite(true)),
                    "passes_gf1": bool(np.isfinite(true) and abs(hats[name] - true) <= 0.20),
                }
            )
            curves.append(
                pd.DataFrame(
                    {
                        "reading": reading,
                        "scenario": name,
                        "seed": 1,
                        "lag": np.arange(1, 16),
                        "observed": np.full(15, 0.04),
                        "simulated_zero": np.full(15, 0.10 if reading == "poisson" else 0.04),
                        "n_pairs": 100,
                    }
                )
            )
    floor = pd.DataFrame({"case": ["S7"], "floor_measured": [0.0346]})
    record = pd.DataFrame({"reading": ["poisson", "measured+white"], "mu": [-2.5, -2.5]}).set_index(
        "reading", drop=False
    )

    fig = forward_ladder_figure(pd.DataFrame(rungs), pd.concat(curves), floor, record, mode)
    legend = [
        text.get_text()
        for ax in fig.axes
        for text in (ax.get_legend().texts if ax.get_legend() else [])
    ]
    assert any(text.endswith("-- 0 of 4") for text in legend), legend
    assert any(text.endswith("-- 2 of 4") for text in legend), legend
    plt.close(fig)


# --- f89, the covariance pair ---------------------------------------------


def _covpair_frames():
    """The three tables `make_covpair_table.py` writes that f89 reads."""
    levels = {50: 0.63, 68: 0.71, 90: 0.79, 95: 0.82}
    drift = {50: 0.81, 68: 0.86, 90: 0.91, 95: 0.93}
    coverage = pd.DataFrame(
        [
            {
                "scenario": "pooled",
                "nominal": nominal / 100,
                "empirical_levels": levels[nominal],
                "deviation_levels": levels[nominal] - nominal / 100,
                "passes_levels": abs(levels[nominal] - nominal / 100) <= 0.10,
                "empirical_drift": drift[nominal],
                "deviation_drift": drift[nominal] - nominal / 100,
                "passes_drift": abs(drift[nominal] - nominal / 100) <= 0.10,
            }
            for nominal in (50, 68, 90, 95)
        ]
    )
    cost = pd.DataFrame(
        [
            {"method": m, "metric": k, "levels": a, "drift": b, "ratio_drift_over_levels": b / a}
            for m, k, a, b in (
                ("NetCal (one job)", "interval_width_90", 5.05, 8.34),
                ("NetCal (one job)", "crps_yearly", 0.51, 0.67),
                ("NetCal (one job)", "pit_ks", 0.34, 0.35),
                ("CEA17", "interval_width_90", 2.49, 2.49),
                ("CEA17", "crps_yearly", 0.43, 0.43),
                ("CEA17", "pit_ks", 0.14, 0.14),
                ("null-prior", "interval_width_90", 9.94, 9.94),
                ("null-prior", "crps_yearly", 1.39, 1.39),
                ("null-prior", "pit_ks", 0.21, 0.21),
            )
        ]
    )
    paired = pd.DataFrame(
        [
            {
                "contrast": contrast,
                "metric": metric,
                "n_worlds": 30,
                "mean_difference": 0.1,
                "sd_difference": 0.1,
                "standard_error": 0.02,
                "t": t_value,
                "n_positive": 25,
                "resolves": abs(t_value) > 2,
            }
            for contrast, metric, t_value in (
                ("drift block vs level block, one job", "crmse_yearly", -1.16),
                ("drift block vs level block, one job", "bias_yearly", -1.10),
                ("drift block vs level block, one job", "coverage_50", 7.45),
                ("drift block vs level block, one job", "coverage_68", 7.64),
                ("drift block vs level block, one job", "coverage_90", 6.72),
                ("drift block vs level block, one job", "coverage_95", 6.88),
                ("drift block vs level block, one job", "interval_width_90", 5.46),
                ("drift block vs level block, one job", "crps_yearly", 3.60),
                ("same arm, released vs covdrift job", "crmse_yearly", -0.47),
                ("same arm, released vs covdrift job", "coverage_90", 4.77),
                ("same arm, released vs covdrift job", "interval_width_90", 10.93),
            )
        ]
    )
    return coverage, cost, paired


@pytest.mark.parametrize("mode", MODES)
def test_the_covariance_pair_figure_builds_in_both_modes(mode):
    from gn_next_gen.viz.network import covpair_figure

    fig = covpair_figure(*_covpair_frames(), mode=mode)
    try:
        assert len(fig.axes) == 3
    finally:
        plt.close(fig)


def test_the_covariance_pair_figure_tolerates_a_contrast_missing_a_metric():
    """The cross-job series is scored on fewer metrics, and must not shift rows.

    Its markers have to land on the same rows as the paired series or the panel
    would compare two different things at the same height, which is the one error
    a reader could not see.
    """
    from gn_next_gen.viz.network import covpair_figure

    coverage, cost, paired = _covpair_frames()
    fig = covpair_figure(coverage, cost, paired, mode="light")
    try:
        lines = [ln for ln in fig.axes[2].lines if ln.get_linestyle() == "None"]
        assert len(lines) == 2
        full, partial = lines
        assert len(full.get_ydata()) == 8
        assert len(partial.get_ydata()) == 3
        # coverage_90 is row 4 in both series, and width row 6.
        assert list(partial.get_ydata()) == [0, 4, 6]
    finally:
        plt.close(fig)


# --- frame sequences: the f90-f98 explainer figures -------------------------
#
# These animate on slides, so the rule they have to meet is mechanical: every
# frame of a sequence is the same canvas with its axes in the same place. The
# house defaults work against that -- ``rc_params`` turns constrained layout on
# and ``save_both_modes`` crops tight -- so the checks below are what keep a
# frame from silently drifting by a few pixels and ruining the build.

FRAME_SEQUENCES = (
    "f90",
    "f91",
    "f92",
    "f93",
    "f94",
    "f101",
    "f102",
    "f103",
    "f104",
    "f105",
    "f106",
    "f109",
    "f110",
    "f111",
)


def test_the_world_build_script_emits_its_codes():
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "make_step2_world_figures.py").read_text()
    for stem in ("f90a_the_stage", "f90h_the_world", "f91a_the_window", "f91f_the_estimand"):
        code, slug = stem.split("_", 1)
        assert code in source and slug in source, f"the world script never mentions {stem}"


def test_the_netcal_catalogue_matches_what_is_committed():
    """step-3-23's catalogue is the single source of its codes.

    Unlike the step-2 scripts, ``make_step3_method_figures.py`` never names a
    code: it renders whatever ``netcalbuild.catalogue`` declares.  So the check
    that matters is the round trip -- every declared code is committed under its
    own slug, and nothing is committed that the catalogue does not declare.  A
    renamed slug fails here rather than leaving an orphan PNG behind.
    """
    from gn_next_gen.paths import DOCS
    from gn_next_gen.viz import netcalbuild

    # f114 is declared only when the lag table is present -- it is the one
    # measurement that needs data/raw -- so hand the catalogue a stub for it.
    declared = {f"{code}_{slug}" for code, slug, _builder in netcalbuild.catalogue({"lag": None})}
    assert declared, "the netcal catalogue is empty"

    folder = DOCS / "results" / "figures" / "step-3"
    if not folder.is_dir():
        pytest.skip("figures not built in this checkout")
    # f100 and below belong to the other step-3 reports, and f116 up to
    # ``make_step3_linear_step_figures.py`` (step-3-25); this module owns 101-115.
    owned = re.compile(r"^f1(0[1-9]|1[0-5])[a-z]?_")
    committed = {
        path.name[: -len("_light.png")]
        for path in folder.glob("f1*_light.png")
        if owned.match(path.name)
    }
    if not committed:
        pytest.skip("method figures not built in this checkout")

    assert not (declared - committed), f"declared but not committed: {sorted(declared - committed)}"
    assert not (committed - declared), f"committed but not declared: {sorted(committed - declared)}"


def test_the_observer_build_script_emits_its_codes():
    from gn_next_gen.paths import SCRIPTS

    source = (SCRIPTS / "make_step2_observer_figures.py").read_text()
    for stem in (
        "f95_reporting_layer",
        "f96_population_rules",
        "f97_archetype_gallery",
        "f98_scenario_surgery",
    ):
        assert stem in source, f"the observer script never mentions {stem}"


def test_frame_figure_pins_its_axes_and_switches_the_layout_engine_off():
    """A layout engine would re-solve the axes rectangle per frame."""
    from gn_next_gen.viz.style import FRAME_FIGSIZE, figure_style, frame_figure, frame_grid

    rects = frame_grid(2, 3)
    with figure_style("light"):
        figure, axes = frame_figure("light", rects=rects)
    try:
        assert tuple(figure.get_size_inches()) == FRAME_FIGSIZE
        assert len(axes) == 6
        for ax, rect in zip(axes, rects, strict=True):
            assert ax.get_position().bounds == pytest.approx(rect, abs=1e-9)
        # A real engine here would move them again at draw time.
        engine = figure.get_layout_engine()
        assert engine is None or type(engine).__name__ == "PlaceHolderLayoutEngine"
    finally:
        plt.close(figure)


def test_frame_grid_rejects_margins_that_leave_no_room():
    from gn_next_gen.viz.style import frame_grid

    with pytest.raises(ValueError, match="no room"):
        frame_grid(1, 1, left=0.5, right=0.5)
    with pytest.raises(ValueError, match="at least one row"):
        frame_grid(0, 3)


def test_a_tight_crop_would_not_give_frames_one_canvas(tmp_path):
    """The reason ``save_both_modes`` grew a ``bbox`` argument.

    Two frames differing only in content come out the same size with
    ``bbox=None`` and *different* sizes with the default tight crop. If this
    ever stops being true the frame sequences can go back to the default.
    """
    from PIL import Image

    from gn_next_gen.viz.style import FRAME_PIXELS, figure_style, frame_figure

    def build(mode, busy):
        with figure_style(mode):
            figure, (ax,) = frame_figure(mode)
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            if busy:
                # Content *outside* the axes rectangle is what moves a tight
                # crop: wide tick labels and a figure title, the two things
                # frames in a sequence most often differ by.
                ax.set_yticks(range(0, 11, 2))
                ax.set_yticklabels([f"{v * 1_000_000:,.2f}" for v in range(0, 11, 2)])
                figure.suptitle("a title only the busy frame carries")
            return figure

    sizes = {}
    for name, busy in (("plain", False), ("busy", True)):
        for crop, label in ((None, "frame"), ("tight", "tight")):
            written = save_both_modes(
                lambda mode, b=busy: build(mode, b), tmp_path, f"f00_{name}_{label}", bbox=crop
            )
            sizes[(name, label)] = Image.open(written[0]).size

    assert sizes[("plain", "frame")] == sizes[("busy", "frame")] == FRAME_PIXELS
    assert sizes[("plain", "tight")] != sizes[("busy", "tight")]


def test_every_frame_of_a_sequence_shares_one_canvas():
    """The acceptance criterion, read off the committed files.

    A reader drops these on consecutive slides and flips through them. One frame
    a few pixels taller than its neighbours makes the whole sequence jump, and
    nothing else in the suite would notice.
    """
    from PIL import Image

    folders = _figure_folders()
    if not folders:
        pytest.skip("figures not built in this checkout")

    for folder in folders:
        for prefix in FRAME_SEQUENCES:
            for mode in ("light", "dark"):
                frames = sorted(folder.glob(f"{prefix}?_*_{mode}.png"))
                if not frames:
                    continue
                assert len(frames) >= 2, f"{folder.name}/{prefix}/{mode} is not a sequence"
                sizes = {path.name: Image.open(path).size for path in frames}
                assert len(set(sizes.values())) == 1, (
                    f"{folder.name}/{prefix}/{mode} frames differ: {sizes}"
                )


def test_every_explainer_figure_uses_the_sixteen_by_six_canvas():
    """16:6, so a slide keeps room for a header and a footer (PI, 2026-12-07)."""
    from PIL import Image

    from gn_next_gen.viz.style import FRAME_PIXELS

    folders = _figure_folders()
    if not folders:
        pytest.skip("figures not built in this checkout")

    built = [
        path
        for folder in folders
        for path in sorted(folder.glob("*.png"))
        if path.name.startswith(FRAME_PREFIXES)
    ]
    if not built:
        pytest.skip("explainer figures not built in this checkout")
    for path in built:
        assert Image.open(path).size == FRAME_PIXELS, f"{path.name} is not the frame canvas"


def test_the_linear_step_catalogue_matches_what_is_committed():
    """step-3-25's catalogue is the single source of its codes.

    The same round trip the netcal catalogue gets, for the codes that report
    owns: every declared code is committed under its own slug, and no PNG is
    committed that the catalogue does not declare.  The ranges must not overlap
    either -- that is what sent f116-f119 into the wrong test once, and f120-f122
    into this one a second time.
    """
    import importlib.util

    from gn_next_gen.paths import DOCS

    script = Path(__file__).resolve().parents[1] / "scripts" / "make_step3_linear_step_figures.py"
    spec = importlib.util.spec_from_file_location("_linear_step_figures", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    declared = {f"{code}_{slug}" for code, slug, _builder in module.CATALOGUE}
    assert declared, "the linear-step catalogue is empty"

    folder = DOCS / "results" / "figures" / "step-3"
    if not folder.is_dir():
        pytest.skip("figures not built in this checkout")
    owned = re.compile(r"^f11[6-9][a-z]?_")
    committed = {
        path.name[: -len("_light.png")]
        for path in folder.glob("f1*_light.png")
        if owned.match(path.name)
    }
    if not committed:
        pytest.skip("linear-step figures not built in this checkout")

    assert not (declared - committed), f"declared but not committed: {sorted(declared - committed)}"
    assert not (committed - declared), f"committed but not declared: {sorted(committed - declared)}"


def test_the_correction_catalogue_matches_what_is_committed():
    """step-3-24's catalogue owns f120 upward.

    The open-ended tail is deliberate: it owns every code above the ranges the
    two tests before it claim, so a figure committed for a *later* report fails
    here rather than going unchecked.  When that happens, narrow this pattern
    and add the next catalogue's test -- do not widen it.
    """
    import importlib.util

    from gn_next_gen.paths import DOCS

    script = Path(__file__).resolve().parents[1] / "scripts" / "make_step3_correction_figures.py"
    spec = importlib.util.spec_from_file_location("_correction_figures", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    declared = {f"{code}_{slug}" for code, slug, _builder in module.CATALOGUE}
    assert declared, "the correction catalogue is empty"

    folder = DOCS / "results" / "figures" / "step-3"
    if not folder.is_dir():
        pytest.skip("figures not built in this checkout")

    owned = re.compile(r"^f1[2-9][0-9][a-z]?_")
    committed = {
        path.name[: -len("_light.png")]
        for path in folder.glob("f1*_light.png")
        if owned.match(path.name)
    }
    if not committed:
        pytest.skip("correction figures not built in this checkout")

    assert not (declared - committed), f"declared but not committed: {sorted(declared - committed)}"
    assert not (committed - declared), f"committed but not declared: {sorted(committed - declared)}"
