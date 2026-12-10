"""Attack-direction convention, shared by every producer (SportVU now, CV later).

Physical sidelines are not identified (SportVU doesn't say which sideline is y = 0, and a
broadcast camera can be on either side). Instead every possession is normalized so that
**the offense attacks the basket at x > 0**. This is a 180° rotation about center court
(x, y) -> (-x, -y) for possessions attacking x < 0: a rotation, not a mirror, so the
offense's left stays its left.

After normalization, a player facing the basket looks along +x, so their **left is +y**
and their right is -y. "left / right" in plays/ and reports always means this: from the
offense's point of view, facing the basket it attacks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ATTACK_X = 1  # normalized offense always attacks the basket on the +x side


def normalize_xy(x, y, attack_side):
    """Rotate coordinates so that `attack_side` (+1 / -1, per row or scalar) becomes +1."""
    s = np.asarray(attack_side, dtype=float)
    if not np.isin(s, (-1.0, 1.0)).all():
        raise ValueError("attack_side must be +1 or -1")
    return np.asarray(x, dtype=float) * s, np.asarray(y, dtype=float) * s


def normalize_frame(df: pd.DataFrame, attack_side: int) -> pd.DataFrame:
    """Copy of a TrackingFrame slice rotated so the offense attacks +x."""
    out = df.copy()
    out["x"], out["y"] = normalize_xy(out["x"], out["y"], attack_side)
    return out


def side_label(y, middle_half_width: float):
    """'left' / 'middle' / 'right' from the offense's view, for normalized y (scalar or array)."""
    y = np.asarray(y, dtype=float)
    right_or_middle = np.where(y < -middle_half_width, "right", "middle")
    lab = np.where(y > middle_half_width, "left", right_or_middle)
    return lab.item() if lab.ndim == 0 else lab
