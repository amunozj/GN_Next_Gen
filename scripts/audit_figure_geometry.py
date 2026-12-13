#!/usr/bin/env python
"""Measure the shape of every committed figure, and flag the ones wasting space.

A figure in a report is read at full page width (~830 px on GitHub and in VS
Code's preview), so what matters is not how many pixels it has but its *aspect*
and how many of those pixels carry ink.  Two things go wrong:

* **Aspect.**  A figure much wider than it is tall is scaled down to fit the page
  and its text becomes unreadable.
* **Side gutter.**  A caption longer than the figure overhangs the canvas, and the
  ``bbox_inches="tight"`` crop in :func:`gn_next_gen.viz.style.save_both_modes`
  then *grows* the saved canvas to enclose it.  The plot keeps its size and the
  extra width is blank.  This is measured here as the blank margin on each side of
  the plotting region, with the caption strip excluded -- otherwise the caption's
  own ink hides the very gap it caused.

The ``f9*`` explainer frames are reported but never flagged: they are pinned to
``FRAME_PIXELS`` on purpose so they overlay as PowerPoint slides.

Usage
-----
    python scripts/audit_figure_geometry.py [--out outputs/figure_geometry.csv]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gn_next_gen.paths import DOCS, OUTPUTS  # noqa: E402

#: Figures outside this aspect band read badly at page width.  The ceiling is the
#: binding one -- width is the scarce resource, and a figure wider than this is
#: scaled down until its text is unreadable.  The floor is loose on purpose: a
#: panel grid is taller than it is wide by construction (f87, a 4x3 grid, is
#: 0.91), and a reader scrolls past height but cannot zoom into width.
ASPECT_BAND = (0.85, 3.2)

#: Blank margin on *both* sides of the plotting region, as a fraction of the
#: width.  Both sides, not one: an overhanging caption is centred, so the canvas
#: it forces grows symmetrically, while a one-sided margin is an ordinary sparse
#: panel (f38's right panel carries a single line of text and nothing else).
#: A tight crop leaves ~1%; a caption overhang leaves 15-30% on each side.
MAX_SIDE_GUTTER = 0.08

#: Rows below this fraction of the height are the caption strip, excluded from the
#: gutter measurement so the caption's own ink does not mask the gap it caused.
PLOT_REGION = 0.86

#: Prefixes of the pinned slide frames: measured, never flagged.
FRAME_PREFIXES = ("f90", "f91", "f92", "f93", "f94", "f95", "f96", "f97", "f98")


def is_frame(stem: str) -> bool:
    """Is this one of the f90-f98 frames pinned to the slide canvas?"""
    return stem.startswith(FRAME_PREFIXES)


def measure(path: Path) -> dict:
    """Width, height, aspect and the blank side gutters of one PNG.

    The gutters are the distance from each edge to the first column holding ink,
    looking only at the top ``PLOT_REGION`` of the image.
    """
    grey = np.asarray(Image.open(path).convert("L")).astype(np.int16)
    background = int(np.bincount(grey.ravel(), minlength=256).argmax())
    ink = np.abs(grey - background) > 6
    height, width = ink.shape

    columns = ink[: int(height * PLOT_REGION)].any(axis=0)
    if columns.any():
        left = int(np.argmax(columns))
        right = int(np.argmax(columns[::-1]))
    else:  # pragma: no cover - an all-blank plotting region never happens
        left = right = 0

    return {
        "figure": path.name.rsplit("_", 1)[0],
        "width": width,
        "height": height,
        "aspect": round(width / height, 3),
        "gutter_left": round(left / width, 4),
        "gutter_right": round(right / width, 4),
        "plot_width": width - left - right,
        "kb": round(path.stat().st_size / 1000, 1),
    }


def flags(row: dict) -> list[str]:
    """Why this figure is a problem, or an empty list if it is not."""
    if is_frame(row["figure"]):
        return []
    reasons = []
    if row["aspect"] > ASPECT_BAND[1]:
        reasons.append(f"aspect {row['aspect']:.2f} > {ASPECT_BAND[1]}")
    if row["aspect"] < ASPECT_BAND[0]:
        reasons.append(f"aspect {row['aspect']:.2f} < {ASPECT_BAND[0]}")
    gutter = min(row["gutter_left"], row["gutter_right"])
    if gutter > MAX_SIDE_GUTTER:
        reasons.append(f"side gutter {gutter:.0%} on both sides")
    return reasons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, default=DOCS / "results" / "figures")
    parser.add_argument("--out", type=Path, default=OUTPUTS / "figure_geometry.csv")
    args = parser.parse_args()

    rows = [measure(p) for p in sorted(args.figures.glob("step-*/*_light.png"))]
    if not rows:
        print(f"no figures under {args.figures}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], "flags"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "flags": "; ".join(flags(row))})

    flagged = [(row, reasons) for row in rows if (reasons := flags(row))]
    frames = sum(is_frame(row["figure"]) for row in rows)
    print(f"{len(rows)} figures measured ({frames} pinned frames, never flagged)")
    print(f"wrote {args.out}")

    if not flagged:
        print("\nnothing flagged: every non-frame figure is in band")
        return 0

    print(f"\n{len(flagged)} flagged:\n")
    print(f"{'figure':32s} {'px':>11s} {'aspect':>6s} {'gutter':>6s}  why")
    for row, reasons in sorted(flagged, key=lambda item: -item[0]["aspect"]):
        gutter = min(row["gutter_left"], row["gutter_right"])
        size = f"{row['width']}x{row['height']}"
        print(
            f"{row['figure']:32s} {size:>11s} {row['aspect']:6.2f} "
            f"{gutter:6.1%}  {'; '.join(reasons)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
