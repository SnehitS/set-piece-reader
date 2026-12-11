"""Deterministic synthetic corner tracks (canonical frame) for testing without video.

`make_corner(...)` returns a tracks table in the `setpiece.schema` format plus a ground
truth dict. 25 fps, t = -3 s .. +3 s, kick at t = 0. The ball sits on the (105, 0) flag
until the kick, then follows a quadratic Bezier curve to the first-contact player (bulging
left of travel = turning toward goal for inswingers, see `features.delivery`), then leaves
in a new direction (header / shot / flick / lay-off).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from setpiece.features.taker import expected_swing
from setpiece.features.zones import zone_of
from setpiece.pitch import CANONICAL_FLAG, GOAL_CENTER, NEAR_POST_Y, in_penalty_box
from setpiece.schema import BALL_TRACK_ID, FPS, TRACK_COLUMNS

FLAVOURS = ("gk_crowd_far_post", "near_post_flick", "short", "edge_recycle", "outswing_pen_spot")
SCHEMES = ("zonal", "man", "mixed")

T_START, T_END = -3.0, 3.0
GK_POS = (104.0, 33.5)
TAKER_POS = (104.3, -0.9)
TAKER_AFTER = (103.0, 1.5)
REF_POS = (88.0, 12.0)
POST_PLAYER = (104.6, NEAR_POST_Y + 0.6)
EDGE_DEFENDER = (83.5, 27.0)
SHORT_GUARD = (96.5, 12.0)  # only sent out against short routines
ZONAL_LINE = [(99.5, y) for y in (27.0, 30.5, 34.0, 37.5, 41.0)]
MIXED_ZONAL = [(99.5, y) for y in (30.5, 34.0, 37.5)]
MAN_EXTRA_ZONAL = [(100.5, 27.5)]
MARK_OFFSET = 1.0  # man markers stand this far goal-side of their attacker
MARK_TRAIL = 1.2  # ... and end this far behind a runner at contact

BULGE = {"in": 0.06, "out": 0.06, "driven": 0.005, "short": 0.0}  # x chord length
SPEED = {"in": 20.0, "out": 20.0, "driven": 28.0, "short": 11.0}  # m/s
AFTER_SPEED = 12.0

NAMES = [
    "Gabriel",
    "Saliba",
    "White",
    "Havertz",
    "Trossard",
    "Odegaard",
    "Saka",
    "Timber",
    "Merino",
    "Martinelli",
    "Partey",
    "Jesus",
    "Rice",
]


@dataclass(frozen=True)
class Role:
    run: str
    start: tuple[float, float]
    end: tuple[float, float]
    target: bool = False


_SCREENS = [
    Role("GK_SCREEN", (103.6, 32.4), (103.5, 32.5)),
    Role("GK_SCREEN", (103.6, 35.0), (103.6, 34.9)),
    Role("GK_SCREEN", (103.0, 34.0), (103.1, 33.8)),
]
_BLOCKER = Role("BLOCKER", (97.5, 34.0), (97.7, 34.1))
_EDGE = Role("EDGE_RECYCLE", (86.5, 30.0), (87.0, 31.0))

ROLES: dict[str, list[Role]] = {
    "gk_crowd_far_post": [
        Role("FAR_POST_RUN", (96.5, 31.0), (102.5, 39.0), target=True),
        *_SCREENS,
        Role("CENTRAL_ATTACK", (93.0, 40.0), (97.5, 35.0)),
        _BLOCKER,
        _EDGE,
    ],
    "near_post_flick": [
        Role("NEAR_POST_RUN", (95.5, 33.0), (101.8, 28.5), target=True),
        _SCREENS[0],
        _SCREENS[1],
        Role("FAR_POST_RUN", (95.5, 37.5), (101.5, 40.0)),
        _BLOCKER,
        _EDGE,
    ],
    "short": [
        Role("SHORT_OPTION", (99.0, 10.0), (100.0, 7.5), target=True),
        _SCREENS[0],
        _SCREENS[1],
        Role("FAR_POST_RUN", (96.5, 31.0), (101.5, 38.5)),
        Role("CENTRAL_ATTACK", (93.0, 40.0), (96.0, 35.0)),
        _EDGE,
    ],
    "edge_recycle": [
        Role("EDGE_RECYCLE", (86.0, 31.0), (86.5, 32.5), target=True),
        _SCREENS[0],
        _SCREENS[1],
        Role("NEAR_POST_RUN", (96.0, 30.0), (101.0, 28.0)),
        Role("FAR_POST_RUN", (95.5, 37.5), (101.5, 40.0)),
        _BLOCKER,
    ],
    "outswing_pen_spot": [
        Role("CENTRAL_ATTACK", (90.5, 38.0), (94.5, 34.5), target=True),
        _SCREENS[2],
        Role("PEEL_OFF", (98.0, 36.0), (94.0, 41.5)),
        Role("NEAR_POST_RUN", (96.0, 30.0), (101.0, 28.0)),
        _BLOCKER,
        Role("EDGE_RECYCLE", (86.0, 36.0), (86.5, 35.0)),
    ],
}

# extra box players added when n_box asks for more than the flavour has
FILLERS = [
    Role("GK_SCREEN", (103.5, 31.9), (103.5, 32.0)),
    Role("DECOY", (92.0, 26.0), (92.0, 26.0)),
    Role("DECOY", (91.5, 44.0), (91.5, 44.0)),
    Role("DECOY", (90.0, 33.0), (90.0, 33.0)),
]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.hypot(*v)


def _after_direction(flavour: str, contact: tuple[float, float]) -> np.ndarray:
    """Direction of the ball after first contact."""
    if flavour == "short":
        target = (103.0, 22.0)  # lay-off cross into the box
    elif flavour == "near_post_flick":
        target = (104.0, 42.0)  # flick-on toward the back post
    else:
        target = GOAL_CENTER  # header / shot at goal
    return _unit(np.subtract(target, contact))


def _select_roles(flavour: str, n_box: int | None) -> list[Role]:
    roles = list(ROLES[flavour])
    if n_box is None:
        return roles
    box = [r for r in roles if in_penalty_box(*r.start)]
    while len(box) > n_box:
        drop = next((r for r in reversed(box) if not r.target), None)
        if drop is None:
            break
        roles.remove(drop)
        box.remove(drop)
    roles.extend(FILLERS[: max(0, n_box - len(box))])
    return roles


def _linear(start, end, t: np.ndarray, t0: float, t1: float) -> np.ndarray:
    a = np.clip((t - t0) / max(t1 - t0, 1e-9), 0.0, 1.0)[:, None]
    return np.asarray(start) * (1 - a) + np.asarray(end) * a


def make_corner(
    flavour: str = "gk_crowd_far_post",
    side: str = "L",
    taker_name: str = "Rice",
    taker_foot: str = "R",
    n_box: int | None = None,
    scheme: str = "zonal",
    noise: float = 0.0,
    missing_prob: float = 0.0,
    swing: str | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Synthetic corner tracks plus ground truth.

    swing: None = from the flavour ("outswing_pen_spot" -> "out", "short" -> short pass,
    else expected swing from side + foot), or force "in" / "out" / "driven".
    Tracks are canonical regardless of `side`; side only drives the expected swing.
    """
    if flavour not in FLAVOURS:
        raise ValueError(f"unknown flavour {flavour!r}")
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}")
    rng = np.random.default_rng(seed)

    frames = np.arange(round((T_END - T_START) * FPS) + 1)
    t = np.round(T_START + frames / FPS, 6)
    kick_idx = int(np.argmin(np.abs(t)))

    if flavour == "short":
        kind = "short"
    elif swing is not None:
        kind = swing
    elif flavour == "outswing_pen_spot":
        kind = "out"
    else:
        kind = expected_swing(side, taker_foot) or "in"

    roles = _select_roles(flavour, n_box)
    target = next(r for r in roles if r.target)
    p0 = np.asarray(CANONICAL_FLAG, dtype=float)
    p1 = np.asarray(target.end, dtype=float)
    chord = float(np.hypot(*(p1 - p0)))
    n_flight = max(2, round(chord / SPEED[kind] * FPS))
    tc = float(t[kick_idx + n_flight])

    # --- ball -------------------------------------------------------------------------
    u = (p1 - p0) / chord
    left = np.array([-u[1], u[0]])
    sign = -1.0 if kind == "out" else 1.0  # in: bulge left of travel; out: right
    ctrl = (p0 + p1) / 2 + left * sign * 2 * BULGE[kind] * chord
    ball = np.tile(p0, (len(t), 1))
    s = np.clip(t / tc, 0, 1)[:, None]
    bez = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * ctrl + s**2 * p1
    ball[t >= 0] = bez[t >= 0]
    after = t > tc
    ball[after] = (
        p1 + _after_direction(flavour, target.end) * AFTER_SPEED * (t[after] - tc)[:, None]
    )

    rows: list[pd.DataFrame] = []

    def add(track_id: int, kind_: str, team: str, name: str, xy: np.ndarray) -> None:
        rows.append(
            pd.DataFrame(
                {
                    "frame": frames,
                    "t": t,
                    "track_id": track_id,
                    "kind": kind_,
                    "team": team,
                    "name": name,
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                }
            )
        )

    add(BALL_TRACK_ID, "ball", "ball", "", ball)

    # --- attackers ----------------------------------------------------------------------
    names = [n for n in NAMES if n != taker_name]
    add(1, "player", "att", taker_name, _linear(TAKER_POS, TAKER_AFTER, t, 0.0, 1.0))
    att_paths: list[tuple[Role, np.ndarray]] = []
    truth_runs: dict[str, str] = {}
    for i, role in enumerate(roles):
        name = names[i % len(names)]
        xy = _linear(role.start, role.end, t, 0.0, tc)
        add(2 + i, "player", "att", name, xy)
        att_paths.append((role, xy))
        if role.run != "DECOY":
            truth_runs[name] = role.run
        if role.target:
            contact_name = name

    # --- defenders ----------------------------------------------------------------------
    box_att = [(r, xy) for r, xy in att_paths if in_penalty_box(*r.start)]
    static: list[tuple[float, float]] = [POST_PLAYER, EDGE_DEFENDER]
    if flavour == "short":
        static.append(SHORT_GUARD)
    marked: list[tuple[Role, np.ndarray]] = []
    if scheme == "zonal":
        static += ZONAL_LINE
    elif scheme == "man":
        static += MAN_EXTRA_ZONAL
        marked = box_att
    else:
        static += MIXED_ZONAL
        marked = [(r, xy) for r, xy in box_att if r.run != "GK_SCREEN"][:3]
    tid = 101
    for pos in static:
        add(tid, "player", "def", "", np.tile(pos, (len(t), 1)))
        tid += 1
    for role, xy in marked:
        # goal-side at setup; a runner who moves gets away from his marker, who ends trailing
        goal_side = _unit(np.subtract(GOAL_CENTER, role.start)) * MARK_OFFSET
        offset = np.tile(goal_side, (len(t), 1))
        run = np.subtract(role.end, role.start)
        if np.hypot(*run) > 1.5:
            trail = -_unit(run) * MARK_TRAIL
            offset = _linear(goal_side, trail, t, 0.0, tc)
        add(tid, "player", "def", "", xy + offset)
        tid += 1
    add(200, "goalkeeper", "def", "", np.tile(GK_POS, (len(t), 1)))
    add(300, "referee", "ref", "", np.tile(REF_POS, (len(t), 1)))

    df = pd.concat(rows, ignore_index=True)[TRACK_COLUMNS]
    if noise > 0:
        df["x"] += rng.normal(0, noise, len(df))
        df["y"] += rng.normal(0, noise, len(df))
    if missing_prob > 0:
        drop = rng.random(len(df)) < missing_prob
        df.loc[drop, ["x", "y"]] = np.nan

    delivery = {"in": "INSWING", "out": "OUTSWING", "driven": "DRIVEN", "short": "SHORT"}[kind]
    truth = {
        "flavour": flavour,
        "side": side,
        "taker": taker_name,
        "taker_foot": taker_foot,
        "expected_swing": expected_swing(side, taker_foot),
        "delivery": delivery,
        "observed_swing": kind if kind in ("in", "out") else None,
        "target_zone": zone_of(*target.end),
        "first_contact": contact_name,
        "first_contact_team": "att",
        "contact_t": tc,
        "contact_xy": tuple(target.end),
        "runs": truth_runs,
        "defence": scheme,
        "gk_crowd": sum(
            np.hypot(r.start[0] - GK_POS[0], r.start[1] - GK_POS[1]) <= 2.0 for r in roles
        ),
        "att_in_box": len([r for r in roles if in_penalty_box(*r.start)]),
    }
    return df, truth


__all__ = ["FLAVOURS", "ROLES", "SCHEMES", "Role", "make_corner"]
