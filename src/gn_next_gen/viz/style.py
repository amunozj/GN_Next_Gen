"""House style for every Step 1 figure, in both light and dark.

Verification in this step is **figure-first** (PI, 2026-11-21): a script prints
progress and writes numbers to CSV, but what a reviewer reads is the figure.  That
only works if the figures are legible, consistent and honest, so the palette is not
chosen per plot.

The colours are the validated default palette of the ``dataviz`` skill, used
**unchanged**: categorical slots in fixed order (never cycled), a single-hue blue
ramp for ordered quantities such as the acuity thresholds, and the skill's own
light and dark surfaces.  Its published validation therefore applies as written --
worst adjacent-pair CVD Delta E 9.1 light / 8.4 dark, and the first three slots clear
the all-pairs floors in both modes.  Forms where every pair is compared at once
(scatter, small multiples) use at most those first three slots, which is why the
three Step 1 surveys map onto them exactly.  The skill's ``validate_palette.js``
could not be re-run here (no Node on this machine), which is precisely why nothing
is re-stepped or invented.

Rules carried from the skill that are easy to break by accident:

* identity is never colour alone -- every multi-series panel has a legend, and
  series are directly labelled where there is room;
* one y-axis per panel, never a twin scale;
* ordered quantities get the sequential ramp, not categorical hues;
* grid and spines recede; data is the darkest thing in the frame.
"""

from __future__ import annotations

import textwrap
from contextlib import contextmanager

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.text import Text

# --- the palette, unchanged from the skill's reference instance -------------

CATEGORICAL_LIGHT = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
]
CATEGORICAL_DARK = [
    "#3987e5",
    "#d95926",
    "#199e70",
    "#c98500",
    "#d55181",
    "#0ca30c",
    "#9085e9",
    "#e66767",
]

#: Blue, light -> dark.  Steps 250..700, so the lightest still clears 2:1 on the
#: light surface (the skill's ordinal rule).
SEQUENTIAL_LIGHT = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#184f95", "#0d366b"]
SEQUENTIAL_DARK = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]

STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}

THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "text_primary": "#0b0b0b",
        "text_secondary": "#52514e",
        "grid": "#d9d8d4",
        "categorical": CATEGORICAL_LIGHT,
        "sequential": SEQUENTIAL_LIGHT,
    },
    "dark": {
        "surface": "#1a1a19",
        "text_primary": "#f0efec",
        "text_secondary": "#c3c2b7",
        "grid": "#383835",
        "categorical": CATEGORICAL_DARK,
        "sequential": SEQUENTIAL_DARK,
    },
}

#: The three Step 1 surveys, mapped to the first three categorical slots -- the
#: ones that clear the all-pairs floors, which small multiples need.
SURVEY_COLORS = {"light": {}, "dark": {}}
for _mode in ("light", "dark"):
    for _i, _survey in enumerate(("rgo", "debrecen", "kmas")):
        SURVEY_COLORS[_mode][_survey] = THEMES[_mode]["categorical"][_i]

#: Observed against simulated: slot 1 against slot 2, everywhere, so the reader
#: learns the pairing once.
ROLE_SLOT = {"observed": 0, "simulated": 1, "alternative": 2}


def palette(mode: str = "light") -> dict:
    """The theme dictionary for one mode."""
    if mode not in THEMES:
        raise ValueError(f"unknown mode {mode!r}; expected 'light' or 'dark'")
    return THEMES[mode]


def role_color(role: str, mode: str = "light") -> str:
    """Colour for a fixed role (observed / simulated / alternative)."""
    return palette(mode)["categorical"][ROLE_SLOT[role]]


def sequential_colors(n: int, mode: str = "light") -> list[str]:
    """``n`` steps of the single-hue ramp, light to dark, for an ordered quantity."""
    ramp = palette(mode)["sequential"]
    if n <= 1:
        return [ramp[len(ramp) // 2]]
    step = (len(ramp) - 1) / (n - 1)
    return [ramp[round(i * step)] for i in range(n)]


def rc_params(mode: str = "light") -> dict:
    """Matplotlib settings for one mode: recessive frame, readable text, no cycling."""
    theme = palette(mode)
    return {
        "figure.facecolor": theme["surface"],
        "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"],
        "savefig.edgecolor": theme["surface"],
        "text.color": theme["text_primary"],
        "axes.labelcolor": theme["text_primary"],
        "axes.titlecolor": theme["text_primary"],
        "xtick.color": theme["text_secondary"],
        "ytick.color": theme["text_secondary"],
        "axes.edgecolor": theme["grid"],
        "grid.color": theme["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.0,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "figure.constrained_layout.use": True,
        "axes.prop_cycle": mpl.cycler(color=theme["categorical"]),
    }


@contextmanager
def figure_style(mode: str = "light"):
    """Apply the house style for one mode, then restore whatever was set."""
    with plt.rc_context(rc_params(mode)):
        yield palette(mode)


def annotate_target(
    ax, value: float, mode: str = "light", *, label: str = "target", orientation: str = "h"
) -> None:
    """Draw an advisory target line.

    Check A's thresholds are advisory on this first pass, so they are drawn as a
    reference line with a word on it, never as a pass/fail colour fill that would
    read as a verdict the data has not yet earned.
    """
    theme = palette(mode)
    drawer = ax.axhline if orientation == "h" else ax.axvline
    drawer(value, color=theme["text_secondary"], linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)
    if orientation == "h":
        ax.annotate(
            label,
            xy=(0.995, value),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=theme["text_secondary"],
        )


#: Fraction of the figure width a caption may fill before it is wrapped.  The
#: 4% that is left over keeps the wrap from depending on the renderer's rounding.
CAPTION_FILL = 0.96

#: Characters per inch at the caption's 8 pt, used only when the backend has no
#: renderer to measure with.  Deliberately low, so the fallback wraps early
#: rather than overflowing.
CAPTION_CHARS_PER_INCH = 17.0


def wrap_caption(fig, text: str, size: float = 8) -> str:
    """Break ``text`` into lines that fit inside ``fig``.

    An unwrapped caption is not merely ugly: :func:`save_both_modes` saves with
    ``bbox_inches="tight"``, which **grows** the canvas to enclose text that
    overhangs it.  f49 was built at 11.4 in wide and came out 2802 px -- nearly
    twice its nominal 1482 px -- with the three panels in the middle half of the
    image and blank paper either side.  The figure that is read at page width is
    then half gutter.  Wrapping here fixes that for every caller at once.

    Text that already contains a newline is returned unchanged, so a caption
    broken by hand keeps the breaks its author chose.
    """
    if "\n" in text:
        return text

    width_inches = fig.get_size_inches()[0]
    target = width_inches * fig.dpi * CAPTION_FILL

    try:
        renderer = fig.canvas.get_renderer()
        drawn = Text(0, 0, text, fontsize=size, figure=fig).get_window_extent(renderer)
        pixels = drawn.width
    except (AttributeError, RuntimeError):
        # A backend with no renderer, e.g. a pure-vector canvas.  Estimate from the
        # character count instead of raising: a figure is better wrapped early
        # than not drawn.
        pixels = len(text) / CAPTION_CHARS_PER_INCH * fig.dpi

    if pixels <= target:
        return text

    # One measurement is enough: at a fixed size the width of a line is close to
    # linear in its character count, and ``textwrap`` only ever breaks at a space.
    per_line = max(24, int(len(text) * target / pixels))
    return textwrap.fill(text, per_line)


def caption(fig, text: str, mode: str = "light", *, size: float = 8) -> None:
    """A line under the figure saying what the reader should take from it.

    Wrapped to the figure's own width -- see :func:`wrap_caption` for why that
    matters more than it sounds.
    """
    fig.supxlabel(
        wrap_caption(fig, text, size),
        fontsize=size,
        color=palette(mode)["text_secondary"],
        ha="center",
    )


def save_both_modes(builder, out_dir, stem: str, *, formats=("png",), bbox="tight") -> list:
    """Render ``builder(mode)`` once per mode and write ``<stem>_<mode>.<ext>``.

    ``builder`` takes a mode name and returns a figure.  Writing both modes from the
    same code is what keeps the dark variant a *selected* design rather than an
    automatic inversion: the palette's dark steps were chosen for the dark surface.

    ``bbox`` is passed to ``savefig`` as ``bbox_inches`` and defaults to the
    ``"tight"`` crop every figure before f90 was written against.  **A frame
    sequence must pass ``bbox=None``**: a tight crop sizes the canvas to the ink,
    so a frame that gains a legend entry or a longer tick label comes out a
    different size from its neighbours and the sequence no longer overlays.  See
    :func:`frame_figure`.
    """
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for mode in ("light", "dark"):
        fig = builder(mode)
        for ext in formats:
            path = out_dir / f"{stem}_{mode}.{ext}"
            fig.savefig(path, bbox_inches=bbox)
            written.append(path)
        plt.close(fig)
    return written


# --- fixed-geometry frames, for sequences that animate ----------------------
#
# A frame sequence is a set of figures meant to be flipped through on
# consecutive slides, so the axes must not move by a single pixel between them.
# Two defaults in this module would quietly defeat that:
#
# * ``rc_params`` sets ``figure.constrained_layout.use = True``, which re-solves
#   the axes rectangle from the content of each figure, and
# * ``save_both_modes`` crops with ``bbox_inches="tight"``, which sizes the
#   canvas to the ink.
#
# So a frame builder uses :func:`frame_figure` (layout engine off, axes at
# explicit rectangles) and saves with ``bbox=None``.  Together those make every
# frame of a sequence the same ``FRAME_PIXELS`` and put every axis in the same
# place.  ``tests/test_viz.py`` checks the committed files, not the intent.

#: 16:6, the aspect the PI asked for: a slide with room for a header and footer.
FRAME_FIGSIZE = (12.0, 4.5)

#: What that comes to on disk at the house ``savefig.dpi`` of 130.
FRAME_PIXELS = (1560, 585)


def frame_grid(
    nrows: int = 1,
    ncols: int = 1,
    *,
    left: float = 0.052,
    right: float = 0.988,
    bottom: float = 0.190,
    top: float = 0.895,
    wspace: float = 0.058,
    hspace: float = 0.060,
) -> list[tuple[float, float, float, float]]:
    """Explicit axes rectangles for a frame, in row-major order.

    Returns ``(x0, y0, width, height)`` in figure coordinates -- what
    ``fig.add_axes`` takes -- rather than letting a layout engine choose, because
    a layout engine chooses differently for each frame.

    The defaults leave room below the axes for an x-label *and* the
    :func:`caption` line, and above them for a title, so a frame that gains
    either later in the sequence does not push the axes up.
    """
    if nrows < 1 or ncols < 1:
        raise ValueError(f"need at least one row and column, got {nrows}x{ncols}")

    span_x = right - left
    span_y = top - bottom
    width = (span_x - wspace * (ncols - 1)) / ncols
    height = (span_y - hspace * (nrows - 1)) / nrows
    if width <= 0 or height <= 0:
        raise ValueError("margins leave no room for the axes")

    rects = []
    for row in range(nrows):
        # Row 0 is the top row, as a reader numbers them.
        y0 = top - height - row * (height + hspace)
        for col in range(ncols):
            rects.append((left + col * (width + wspace), y0, width, height))
    return rects


#: The four layouts the f90-f98 sequences use.  Named so a builder and its test
#: agree on the geometry by reference rather than by two copies of a number.
FRAME_RECT_FULL = frame_grid(1, 1)
FRAME_RECT_STACK2 = frame_grid(2, 1)
FRAME_RECT_THIRDS = frame_grid(1, 3)
FRAME_RECT_THIRDS_2ROW = frame_grid(2, 3)


def frame_figure(mode: str = "light", *, rects=FRAME_RECT_FULL, figsize=FRAME_FIGSIZE):
    """A figure whose axes are nailed to ``rects`` and stay there.

    Parameters
    ----------
    mode
        ``"light"`` or ``"dark"``; only used for the surface colour, since the
        caller is expected to be inside :func:`figure_style` already.
    rects
        Axes rectangles, e.g. from :func:`frame_grid`.
    figsize
        Inches.  Leave it alone unless the whole sequence changes.

    Returns
    -------
    tuple
        ``(fig, axes)`` with ``axes`` a list in the order ``rects`` was given.

    Notes
    -----
    The layout engine is switched off explicitly rather than by rcParams,
    because ``figure_style`` turns constrained layout *on* and a frame must not
    inherit it.
    """
    theme = palette(mode)
    fig = plt.figure(figsize=figsize, facecolor=theme["surface"])
    # Belt and braces: the rcParam is on inside ``figure_style``, and a layout
    # engine would move the axes we are about to pin.
    fig.set_layout_engine("none")
    axes = [fig.add_axes(rect) for rect in rects]
    for ax in axes:
        ax.set_facecolor(theme["surface"])
    return fig, axes
