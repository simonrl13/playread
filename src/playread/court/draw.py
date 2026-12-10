"""Draw a top-down court with matplotlib, in center-origin meter coordinates."""

from __future__ import annotations

import math

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Arc, Circle, Rectangle

from playread.court.spec import CourtSpec


def draw_court(
    ax: Axes,
    spec: CourtSpec,
    *,
    color: str = "#333333",
    lw: float = 1.5,
    floor: str | None = "#f3e3c3",
    margin: float = 1.0,
) -> Axes:
    """Draw court lines on `ax` and set equal aspect + limits. Returns `ax`."""
    L, W = spec.half_length, spec.half_width
    kw = dict(edgecolor=color, facecolor="none", lw=lw, zorder=1)

    if floor:
        ax.add_patch(Rectangle((-L, -W), spec.length, spec.width, facecolor=floor, zorder=0))
    ax.add_patch(Rectangle((-L, -W), spec.length, spec.width, **kw))
    ax.plot([0, 0], [-W, W], color=color, lw=lw, zorder=1)
    ax.add_patch(Circle((0, 0), spec.center_circle_radius, **kw))

    for side in (-1, 1):
        _draw_half(ax, spec, side, color=color, lw=lw)

    ax.set_xlim(-L - margin, L + margin)
    ax.set_ylim(-W - margin, W + margin)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def _draw_half(ax: Axes, spec: CourtSpec, side: int, *, color: str, lw: float) -> None:
    kw = dict(edgecolor=color, facecolor="none", lw=lw, zorder=1)
    L = spec.half_length
    baseline = side * L
    rx, _ = spec.rim(side)
    inward = -side  # direction from this baseline toward center court

    # Key (paint) and free-throw circle.
    ft_x = baseline + inward * spec.key_length
    x0 = min(baseline, ft_x)
    ax.add_patch(Rectangle((x0, -spec.key_width / 2), spec.key_length, spec.key_width, **kw))
    ax.add_patch(Circle((ft_x, 0), spec.ft_circle_radius, **kw))

    # Rim, backboard, restricted area.
    ax.add_patch(Circle((rx, 0), spec.rim_radius, edgecolor="#d35400", facecolor="none", lw=lw))
    bb_x = baseline + inward * spec.backboard_from_baseline
    ax.plot([bb_x, bb_x], [-spec.backboard_width / 2, spec.backboard_width / 2], color=color, lw=lw)
    theta1, theta2 = (90, 270) if side == 1 else (-90, 90)
    d = 2 * spec.restricted_radius
    ax.add_patch(Arc((rx, 0), d, d, theta1=theta1, theta2=theta2, **kw))

    # Three-point line: straight corner segments + arc.
    c = spec.three_pt_corner
    corner_x = baseline + inward * spec.three_pt_corner_depth
    for sy in (-1, 1):
        ax.plot([baseline, corner_x], [sy * c, sy * c], color=color, lw=lw, zorder=1)
    phi = math.degrees(math.asin(c / spec.three_pt_radius))
    angles = np.radians(np.linspace(-phi, phi, 100))
    ax.plot(
        rx + inward * spec.three_pt_radius * np.cos(angles),
        spec.three_pt_radius * np.sin(angles),
        color=color,
        lw=lw,
        zorder=1,
    )
