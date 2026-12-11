"""Delivery target zones, in the CANONICAL frame only (corner from the (105, 0) flag).

The near post is therefore at low y (30.34) and the far post at high y (37.66).

Grid inside the penalty box (x >= 88.5, 13.84 <= y <= 54.16):

    depth band            y < 30.34      30.34..37.66   y > 37.66
    x >= 99.5 (6-yd deep)  NEAR_POST      GK_AREA        FAR_POST
    94 <= x < 99.5         NEAR_POST      PEN_SPOT       FAR_POST
    88.5 <= x < 94         NEAR_POST*     PEN_SPOT       FAR_POST*

    * only in the central strip 24.84..43.16 is it PEN_SPOT; wider is NEAR/FAR_POST.

Outside the box:
    SHORT       near side (y < 34), within 25 m of the corner flag
    BEYOND_FAR  past the far edge of the box (y > 54.16) with x >= 88.5
    EDGE_BOX    75 <= x < 88.5 across the box width
    OTHER       anything else (e.g. recycled back toward halfway)
"""

from __future__ import annotations

from enum import StrEnum

from setpiece.pitch import (
    CANONICAL_FLAG,
    FAR_POST_Y,
    HALF_WIDTH,
    NEAR_POST_Y,
    PEN_BOX_X,
    PEN_BOX_Y,
    SIX_YARD_X,
    SIX_YARD_Y,
    dist,
    in_penalty_box,
)

PEN_SPOT_BAND_X = 94.0
EDGE_BOX_MIN_X = 75.0
SHORT_RADIUS = 25.0


class Zone(StrEnum):
    SHORT = "SHORT"
    NEAR_POST = "NEAR_POST"
    GK_AREA = "GK_AREA"
    FAR_POST = "FAR_POST"
    PEN_SPOT = "PEN_SPOT"
    EDGE_BOX = "EDGE_BOX"
    BEYOND_FAR = "BEYOND_FAR"
    OTHER = "OTHER"


def zone_of(x: float, y: float) -> Zone:
    """Zone of a canonical-frame point (typically the first-contact location)."""
    if in_penalty_box(x, y):
        if x >= SIX_YARD_X:
            if y < NEAR_POST_Y:
                return Zone.NEAR_POST
            if y <= FAR_POST_Y:
                return Zone.GK_AREA
            return Zone.FAR_POST
        if x >= PEN_SPOT_BAND_X:
            if y < NEAR_POST_Y:
                return Zone.NEAR_POST
            if y <= FAR_POST_Y:
                return Zone.PEN_SPOT
            return Zone.FAR_POST
        if y < SIX_YARD_Y[0]:
            return Zone.NEAR_POST
        if y <= SIX_YARD_Y[1]:
            return Zone.PEN_SPOT
        return Zone.FAR_POST

    if y < HALF_WIDTH and dist((x, y), CANONICAL_FLAG) <= SHORT_RADIUS:
        return Zone.SHORT
    if x >= PEN_BOX_X and y > PEN_BOX_Y[1]:
        return Zone.BEYOND_FAR
    if EDGE_BOX_MIN_X <= x < PEN_BOX_X and PEN_BOX_Y[0] <= y <= PEN_BOX_Y[1]:
        return Zone.EDGE_BOX
    return Zone.OTHER
