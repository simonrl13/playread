"""Court specifications in meters.

Coordinate convention used everywhere in playread (see CLAUDE.md):
origin at the center of the court, x along the length (baseline to baseline),
y along the width. The left rim is at x < 0, the right rim at x > 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

FT_TO_M = 0.3048


@dataclass(frozen=True)
class CourtSpec:
    """Line geometry of a basketball court, all distances in meters."""

    name: str
    length: float  # baseline to baseline
    width: float  # sideline to sideline
    rim_from_baseline: float  # baseline to rim center
    rim_radius: float  # inner radius of the ring
    backboard_from_baseline: float
    backboard_width: float
    three_pt_radius: float  # rim center to arc
    three_pt_corner: float  # rim center to the straight corner lines (lateral, along y)
    key_width: float
    key_length: float  # baseline to free-throw line
    ft_circle_radius: float
    center_circle_radius: float
    restricted_radius: float  # no-charge semicircle, measured from rim center

    @property
    def half_length(self) -> float:
        return self.length / 2

    @property
    def half_width(self) -> float:
        return self.width / 2

    def rim(self, side: int) -> tuple[float, float]:
        """Rim center for side -1 (left, x < 0) or +1 (right, x > 0)."""
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        return (side * (self.half_length - self.rim_from_baseline), 0.0)

    @property
    def three_pt_corner_depth(self) -> float:
        """Distance from the baseline at which the corner lines meet the arc."""
        dx = math.sqrt(self.three_pt_radius**2 - self.three_pt_corner**2)
        return self.rim_from_baseline + dx


# FIBA Official Basketball Rules (2024) — used for NBB.
FIBA = CourtSpec(
    name="FIBA",
    length=28.0,
    width=15.0,
    rim_from_baseline=1.575,
    rim_radius=0.225,
    backboard_from_baseline=1.2,
    backboard_width=1.8,
    three_pt_radius=6.75,
    three_pt_corner=6.6,
    key_width=4.9,
    key_length=5.8,
    ft_circle_radius=1.8,
    center_circle_radius=1.8,
    restricted_radius=1.25,
)


def _ft(v: float) -> float:
    return v * FT_TO_M


# NBA court, defined in feet and converted to meters.
NBA = CourtSpec(
    name="NBA",
    length=_ft(94),
    width=_ft(50),
    rim_from_baseline=_ft(5.25),
    rim_radius=_ft(0.75),
    backboard_from_baseline=_ft(4),
    backboard_width=_ft(6),
    three_pt_radius=_ft(23.75),
    three_pt_corner=_ft(22),
    key_width=_ft(16),
    key_length=_ft(19),
    ft_circle_radius=_ft(6),
    center_circle_radius=_ft(6),
    restricted_radius=_ft(4),
)

SPECS: dict[str, CourtSpec] = {"FIBA": FIBA, "NBA": NBA, "NBB": FIBA}


def get_spec(name: str) -> CourtSpec:
    try:
        return SPECS[name.upper()]
    except KeyError as e:
        raise ValueError(f"unknown court spec {name!r}; options: {sorted(SPECS)}") from e
