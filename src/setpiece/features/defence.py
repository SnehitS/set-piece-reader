"""Defensive scheme estimate at setup: man markers, zonal defenders, post players."""

from __future__ import annotations

from setpiece.pitch import FAR_POST_Y, GOAL_CENTER, GOAL_X, NEAR_POST_Y, dist, in_penalty_box
from setpiece.schema import DefenceScheme, Setup

DEFENCE_THRESHOLDS = {
    "post_radius": 1.5,  # defender this close to a post (on the goal line) = post player
    "mark_radius": 1.5,  # defender this close to an attacker = candidate man marker
    "goal_side_tol": 0.3,  # marker may be at most this much further from goal than the attacker
    "man_frac": 0.65,  # share of (man + zonal) at or above which the label is "man"
    "zonal_frac": 0.35,  # at or below which the label is "zonal"
}


def classify_defenders(setup: Setup, taker_id: int | None = None) -> dict[int, str]:
    """Role per outfield defender index: 'post', 'man', 'zonal' or 'other' (outside the box)."""
    th = DEFENCE_THRESHOLDS
    posts = [(GOAL_X, NEAR_POST_Y), (GOAL_X, FAR_POST_Y)]
    attackers = [(a.x, a.y) for a in setup.attackers if a.track_id != taker_id]
    roles: dict[int, str] = {}
    for i, d in enumerate(setup.defenders):
        p = (d.x, d.y)
        if min(dist(p, q) for q in posts) <= th["post_radius"]:
            roles[i] = "post"
        elif any(
            dist(p, a) <= th["mark_radius"]
            and dist(p, GOAL_CENTER) <= dist(a, GOAL_CENTER) + th["goal_side_tol"]
            for a in attackers
        ):
            roles[i] = "man"
        elif in_penalty_box(*p):
            roles[i] = "zonal"
        else:
            roles[i] = "other"
    return roles


def defence_scheme(setup: Setup, taker_id: int | None = None) -> DefenceScheme:
    """Counts and a zonal / man / mixed label (unknown if no defender is in the box)."""
    th = DEFENCE_THRESHOLDS
    roles = list(classify_defenders(setup, taker_id).values())
    man, zonal, post = roles.count("man"), roles.count("zonal"), roles.count("post")
    total = man + zonal
    if total == 0:
        label = "unknown"
    elif man / total >= th["man_frac"]:
        label = "man"
    elif man / total <= th["zonal_frac"]:
        label = "zonal"
    else:
        label = "mixed"
    return DefenceScheme(zonal=zonal, man_markers=man, post_players=post, label=label)
