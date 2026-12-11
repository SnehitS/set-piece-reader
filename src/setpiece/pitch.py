"""Pitch geometry and coordinate conventions (see CLAUDE.md section 4).

All pitch coordinates are metres on a 105 x 68 pitch, origin at the bottom-left
corner flag, y pointing "up" the touchline.

Normalised frame: the attacking team attacks toward x = 105.
  - Facing the goal at x = 105, the attacker's LEFT is +y, so the corner flag at
    (105, 68) is a LEFT corner and (105, 0) is a RIGHT corner.
Canonical frame: normalised, then mirrored (y -> 68 - y) so every corner is
taken from the (105, 0) flag. Mirroring is the reflection symmetry TacticAI uses.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HALF_WIDTH = PITCH_WIDTH / 2

GOAL_X = PITCH_LENGTH
GOAL_CENTER = (PITCH_LENGTH, HALF_WIDTH)
GOAL_HALF_WIDTH = 7.32 / 2
NEAR_POST_Y = HALF_WIDTH - GOAL_HALF_WIDTH  # 30.34 (canonical: near post is low y)
FAR_POST_Y = HALF_WIDTH + GOAL_HALF_WIDTH  # 37.66

SIX_YARD_DEPTH = 5.5
SIX_YARD_HALF_WIDTH = GOAL_HALF_WIDTH + 5.5  # 9.16
PEN_BOX_DEPTH = 16.5
PEN_BOX_HALF_WIDTH = GOAL_HALF_WIDTH + 16.5  # 20.16
PEN_SPOT_X = PITCH_LENGTH - 11.0
PEN_SPOT = (PEN_SPOT_X, HALF_WIDTH)

SIX_YARD_X = PITCH_LENGTH - SIX_YARD_DEPTH  # 99.5
PEN_BOX_X = PITCH_LENGTH - PEN_BOX_DEPTH  # 88.5
SIX_YARD_Y = (HALF_WIDTH - SIX_YARD_HALF_WIDTH, HALF_WIDTH + SIX_YARD_HALF_WIDTH)
PEN_BOX_Y = (HALF_WIDTH - PEN_BOX_HALF_WIDTH, HALF_WIDTH + PEN_BOX_HALF_WIDTH)

CANONICAL_FLAG = (PITCH_LENGTH, 0.0)

Side = Literal["L", "R"]


def normalise_direction(xy: np.ndarray, attacking_right: bool) -> np.ndarray:
    """Rotate 180 degrees if needed so the attacking team attacks toward x = 105."""
    xy = np.asarray(xy, dtype=float)
    if attacking_right:
        return xy.copy()
    out = xy.copy()
    out[..., 0] = PITCH_LENGTH - out[..., 0]
    out[..., 1] = PITCH_WIDTH - out[..., 1]
    return out


def side_from_flag(flag_xy: tuple[float, float] | np.ndarray) -> Side:
    """Corner side in the normalised frame: flag at high y is LEFT, low y is RIGHT."""
    return "L" if float(flag_xy[1]) > HALF_WIDTH else "R"


def mirror_y(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float).copy()
    xy[..., 1] = PITCH_WIDTH - xy[..., 1]
    return xy


def to_canonical(xy: np.ndarray, side: Side) -> np.ndarray:
    """Normalised -> canonical (every corner from the (105, 0) flag)."""
    return mirror_y(xy) if side == "L" else np.asarray(xy, dtype=float).copy()


def from_canonical(xy: np.ndarray, side: Side) -> np.ndarray:
    """Canonical -> normalised. Mirroring is its own inverse."""
    return to_canonical(xy, side)


def in_penalty_box(x: float, y: float) -> bool:
    return x >= PEN_BOX_X and PEN_BOX_Y[0] <= y <= PEN_BOX_Y[1]


def in_six_yard_box(x: float, y: float) -> bool:
    return x >= SIX_YARD_X and SIX_YARD_Y[0] <= y <= SIX_YARD_Y[1]


def dist(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
