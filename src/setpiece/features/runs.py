"""Rule-based run classification for attackers (setup position -> position at contact).

Rules are applied in order; the first match wins:

1. SHORT_OPTION    starts or ends outside the box within `short_radius` of the flag
2. GK_SCREEN       stays within `gk_radius` of the GK and moves less than `static_disp`
3. EDGE_RECYCLE    starts outside the box (x < 88.5) and stays at/near its edge
4. static players (moves < `static_disp`):
     BLOCKER       a defender within `blocker_def_radius`
     DECOY         otherwise
5. moving players:
     NEAR_POST_RUN ends deep (x >= `post_zone_x`) on the near-post side
     FAR_POST_RUN  ends deep on the far-post side
     PEEL_OFF      ends at least `peel_gain` further from the crowd centroid than it started
     CENTRAL_ATTACK ends central (x >= `central_x`) and closer to goal
     DECOY         anything else
"""

from __future__ import annotations

import numpy as np

from setpiece.pitch import (
    CANONICAL_FLAG,
    FAR_POST_Y,
    GOAL_CENTER,
    NEAR_POST_Y,
    PEN_BOX_X,
    PEN_BOX_Y,
    dist,
    in_penalty_box,
)
from setpiece.schema import Run, Setup

RUN_THRESHOLDS = {
    "short_radius": 20.0,
    "gk_radius": 2.5,
    "static_disp": 1.5,
    "blocker_def_radius": 2.5,
    "edge_tol": 1.5,  # end x < PEN_BOX_X + edge_tol still counts as edge
    "post_zone_x": 97.0,
    "post_margin": 1.0,  # near: y < NEAR_POST_Y + m; far: y > FAR_POST_Y - m
    "central_x": 92.0,
    "central_margin": 3.0,  # central strip = posts +- this
    "peel_gain": 2.0,
}

RUN_TYPES = (
    "NEAR_POST_RUN",
    "FAR_POST_RUN",
    "GK_SCREEN",
    "BLOCKER",
    "CENTRAL_ATTACK",
    "PEEL_OFF",
    "EDGE_RECYCLE",
    "SHORT_OPTION",
    "DECOY",
)

XY = tuple[float, float]


def crowd_centroid(setup: Setup, taker_id: int | None = None) -> XY | None:
    """Centroid of all outfield players inside the box at setup (taker excluded)."""
    pts = [
        (p.x, p.y)
        for p in setup.attackers + setup.defenders
        if p.track_id != taker_id and in_penalty_box(p.x, p.y)
    ]
    if not pts:
        return None
    a = np.asarray(pts)
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def classify_run(
    start: XY,
    end: XY,
    gk_start: XY | None = None,
    gk_end: XY | None = None,
    defenders: list[XY] | None = None,
    centroid: XY | None = None,
) -> str:
    """Run type for one attacker (canonical frame)."""
    th = RUN_THRESHOLDS
    disp = dist(start, end)

    def short(p: XY) -> bool:
        return not in_penalty_box(*p) and dist(p, CANONICAL_FLAG) <= th["short_radius"]

    if short(start) or short(end):
        return "SHORT_OPTION"
    if gk_start is not None and disp < th["static_disp"]:
        gk_end = gk_end or gk_start
        if dist(start, gk_start) <= th["gk_radius"] and dist(end, gk_end) <= th["gk_radius"]:
            return "GK_SCREEN"
    if (
        start[0] < PEN_BOX_X
        and end[0] < PEN_BOX_X + th["edge_tol"]
        and PEN_BOX_Y[0] <= end[1] <= PEN_BOX_Y[1]
    ):
        return "EDGE_RECYCLE"
    if disp < th["static_disp"]:
        if defenders and min(dist(start, d) for d in defenders) <= th["blocker_def_radius"]:
            return "BLOCKER"
        return "DECOY"
    if end[0] >= th["post_zone_x"]:
        if end[1] < NEAR_POST_Y + th["post_margin"]:
            return "NEAR_POST_RUN"
        if end[1] > FAR_POST_Y - th["post_margin"]:
            return "FAR_POST_RUN"
    if centroid is not None and dist(end, centroid) - dist(start, centroid) >= th["peel_gain"]:
        return "PEEL_OFF"
    m = th["central_margin"]
    if (
        end[0] >= th["central_x"]
        and NEAR_POST_Y - m <= end[1] <= FAR_POST_Y + m
        and dist(end, GOAL_CENTER) < dist(start, GOAL_CENTER)
    ):
        return "CENTRAL_ATTACK"
    return "DECOY"


def classify_runs(
    setup: Setup,
    end_positions: dict[int, XY],
    taker_id: int | None = None,
    gk_end: XY | None = None,
) -> list[Run]:
    """Runs for every attacker except the taker. Attackers without an end position are skipped."""
    gk_start = (setup.gk.x, setup.gk.y) if setup.gk else None
    defenders = [(d.x, d.y) for d in setup.defenders]
    centroid = crowd_centroid(setup, taker_id)
    runs = []
    for p in setup.attackers:
        if p.track_id == taker_id or p.track_id not in end_positions:
            continue
        end = end_positions[p.track_id]
        if not np.all(np.isfinite(end)):
            continue
        start = (p.x, p.y)
        runs.append(
            Run(
                track_id=p.track_id,
                name=p.name,
                type=classify_run(start, end, gk_start, gk_end, defenders, centroid),
                start=(round(p.x, 2), round(p.y, 2)),
                end=(round(float(end[0]), 2), round(float(end[1]), 2)),
            )
        )
    return runs
