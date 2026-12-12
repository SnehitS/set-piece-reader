"""Deterministic synthetic corner tracks (canonical frame) for testing without video.

`make_corner(...)` returns a tracks table in the `setpiece.schema` format plus a ground
truth dict. 25 fps, t = -3 s .. +3 s, kick at t = 0. The ball sits on the (105, 0) flag
until the kick, then follows a quadratic Bezier curve to the first-contact player (bulging
left of travel = turning toward goal for inswingers, see `features.delivery`), then leaves
in a new direction (header / shot / flick / lay-off).

`variation` (0 = fixed templates, 1 = "realistic") adds per-corner messiness: jittered
setups, shuffled role assignment, disguised setups borrowed from another routine, early or
late runs, blocked runs, delivery error (the ball can reach another attacker or be won by a
defender / the GK), variable player counts and players off screen. The truth dict always
describes what the tracks show; `intended_flavour` / `intended_target` / `intended_zone`
keep the plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from setpiece.features.taker import expected_swing
from setpiece.features.zones import zone_of
from setpiece.pitch import (
    CANONICAL_FLAG,
    GOAL_CENTER,
    NEAR_POST_Y,
    in_penalty_box,
    in_six_yard_box,
)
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


# --- variation (per-corner messiness, opt-in) ------------------------------------------------

JITTER_START = 1.6  # m, per axis, setup position spread at variation 1
JITTER_SCREEN = 0.6  # GK screens stay on the keeper
JITTER_END = 1.0  # end of a moving run
JITTER_DEF = 0.7  # zonal / static defenders
P_DISGUISE = 0.3  # setup copied from another routine's template
P_DROP_ROLE = 0.35  # one attacker fewer
P_ADD_ROLE = 0.3  # one attacker more
P_BLOCKED = 0.15  # a non-target run is blocked / cut short by a defender
P_DEF_WINS = {"delivered": 0.25, "short": 0.08}  # a defender (or the GK) wins first contact
P_OTHER_ATT = 0.15  # the delivery reaches a different attacker
LANDING_ERR = {"intended": 0.8, "defender": 1.5, "other": 0.5}  # m, contact-point error
RUN_T0 = (-0.3, 0.15)  # run start times (s, relative to the kick) at variation 1
SPEED_ERR = 0.15  # relative delivery speed spread
BULGE_ERR = 0.4  # relative swing (bulge) spread
AFTER_TURN_DEG = 15.0
P_OFFSCREEN_WIDE = 0.25  # players far from the box (edge, short area) missing from the view
P_OFFSCREEN_BOX = 0.02
STATIC_RUN = 1.5  # a template run shorter than this counts as a static role


@dataclass
class _Att:
    role: Role
    start: np.ndarray
    end: np.ndarray
    t0: float = 0.0
    disrupted: bool = False


def _clip_xy(p) -> np.ndarray:
    return np.array([min(float(p[0]), 104.7), min(max(float(p[1]), 0.5), 67.5)])


def _vary_attackers(
    flavour: str, roles: list[Role], v: float, vrng: np.random.Generator
) -> tuple[list[_Att], str]:
    """Jittered, permuted, possibly disguised attackers. Returns (attackers, setup flavour)."""
    roles = list(roles)
    others = [r for r in roles if not r.target]
    if len(others) > 2 and vrng.random() < P_DROP_ROLE * v:
        roles.remove(others[int(vrng.integers(len(others)))])
    if vrng.random() < P_ADD_ROLE * v:
        roles.append(FILLERS[int(vrng.integers(len(FILLERS)))])

    starts = [np.asarray(r.start, dtype=float) for r in roles]
    setup_flavour = flavour
    delivered = [f for f in FLAVOURS if f not in (flavour, "short")]
    if flavour != "short" and vrng.random() < P_DISGUISE * v:
        setup_flavour = delivered[int(vrng.integers(len(delivered)))]
        tmpl = ROLES[setup_flavour]
        ti = next(i for i, r in enumerate(roles) if r.target)
        starts[ti] = np.asarray(next(r for r in tmpl if r.target).start, dtype=float)
        rest_i = [i for i in range(len(roles)) if i != ti]
        rest_t = [r for r in tmpl if not r.target]
        cost = np.array(
            [[np.hypot(*np.subtract(roles[i].start, r.start)) for r in rest_t] for i in rest_i]
        )
        for a, b in zip(*linear_sum_assignment(cost)):
            starts[rest_i[a]] = np.asarray(rest_t[b].start, dtype=float)

    atts = []
    for role, s0 in zip(roles, starts):
        run = np.subtract(role.end, role.start)
        static = np.hypot(*run) < STATIC_RUN
        sig = JITTER_SCREEN if role.run == "GK_SCREEN" else JITTER_START
        start = _clip_xy(s0 + vrng.normal(0, sig * v, 2))
        if static:
            end = (
                _clip_xy(start + run)
                if setup_flavour == flavour
                else _clip_xy(np.asarray(role.end) + vrng.normal(0, sig * v, 2))
            )
            t0 = 0.0
        else:
            end = _clip_xy(np.asarray(role.end) + vrng.normal(0, JITTER_END * v, 2))
            t0 = float(vrng.uniform(RUN_T0[0] * v, RUN_T0[1] * v))
        a = _Att(role, start, end, t0)
        if not role.target and not static and vrng.random() < P_BLOCKED * v:
            a.end = start + vrng.uniform(0.2, 0.5) * (end - start)
            a.disrupted = True
        atts.append(a)
    order = vrng.permutation(len(atts))
    return [atts[i] for i in order], setup_flavour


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
    variation: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Synthetic corner tracks plus ground truth.

    swing: None = from the flavour ("outswing_pen_spot" -> "out", "short" -> short pass,
    else expected swing from side + foot), or force "in" / "out" / "driven".
    Tracks are canonical regardless of `side`; side only drives the expected swing.

    variation: 0 = the fixed routine templates (exactly the original output). > 0 adds
    per-corner realism scaled by the value (1.0 = "realistic"): jittered start positions
    (~1.6 m per axis), random role-to-player assignment, disguised setups (prob 0.3 * v the
    setup comes from another delivered routine's template while runs and delivery follow
    `flavour`), varied run timing, blocked runs, delivery error (the ball may reach another
    attacker, or a defender / the GK wins first contact), variable attacker and defender
    counts and players missing off screen. Truth describes what the tracks show; the plan is
    in `intended_flavour`, `intended_target`, `intended_zone` and `setup_flavour`.
    """
    if flavour not in FLAVOURS:
        raise ValueError(f"unknown flavour {flavour!r}")
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}")
    if variation < 0:
        raise ValueError("variation must be >= 0")
    v = float(variation)
    rng = np.random.default_rng(seed)
    vrng = np.random.default_rng([seed, 0x5E7]) if v > 0 else None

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
    setup_flavour = flavour
    if v > 0:
        atts, setup_flavour = _vary_attackers(flavour, roles, v, vrng)
    else:
        atts = [_Att(r, np.asarray(r.start, float), np.asarray(r.end, float)) for r in roles]
    ti = next(i for i, a in enumerate(atts) if a.role.target)
    intended_end = atts[ti].end.copy()
    names = [n for n in NAMES if n != taker_name]
    att_names = [names[i % len(names)] for i in range(len(atts))]

    # --- defenders (positions; markers follow their attacker) ---------------------------
    box_idx = [i for i, a in enumerate(atts) if in_penalty_box(*a.start)]
    static: list[tuple[float, float]] = [POST_PLAYER, EDGE_DEFENDER]
    if flavour == "short":
        static.append(SHORT_GUARD)
    marked: list[int] = []
    if scheme == "zonal":
        zonal = list(ZONAL_LINE)
    elif scheme == "man":
        zonal = list(MAN_EXTRA_ZONAL)
        marked = box_idx
    else:
        zonal = list(MIXED_ZONAL)
        marked = [i for i in box_idx if atts[i].role.run != "GK_SCREEN"][:3]
    if v > 0:
        if len(zonal) > 1 and vrng.random() < 0.3 * v:
            zonal.pop(int(vrng.integers(len(zonal))))
        if vrng.random() < 0.3 * v:
            zonal.append((float(vrng.uniform(97.5, 101.0)), float(vrng.uniform(26.0, 42.0))))
    static += zonal
    if v > 0:
        static = [
            tuple(
                _clip_xy(
                    np.asarray(p) + vrng.normal(0, (0.3 if p == POST_PLAYER else JITTER_DEF) * v, 2)
                )
            )
            for p in static
        ]

    def marker_offsets(a: _Att) -> tuple[np.ndarray, np.ndarray | None]:
        """(goal-side offset at setup, trailing offset at contact or None if he stays)."""
        goal_side = _unit(np.subtract(GOAL_CENTER, a.start)) * MARK_OFFSET
        run = np.subtract(a.end, a.start)
        if np.hypot(*run) > 1.5 and not a.disrupted:
            return goal_side, -_unit(run) * MARK_TRAIL
        return goal_side, None

    # --- who gets the ball ----------------------------------------------------------------
    outcome = "intended"
    contact_att: int | None = ti
    contact_def: int | None = None  # index into def_ends (static, then markers, then GK)
    landing = intended_end.copy()
    if v > 0:
        ends = [np.asarray(p, float) for p in static]
        for i in marked:
            go, tr = marker_offsets(atts[i])
            ends.append(atts[i].end + (tr if tr is not None else go))
        ends.append(np.asarray(GK_POS, float))
        p_def = P_DEF_WINS["short" if kind == "short" else "delivered"] * v
        p_other = 0.0 if kind == "short" else P_OTHER_ATT * v
        u = vrng.random()
        if u < p_def:
            outcome = "defender"
            landing = _clip_xy(intended_end + vrng.normal(0, LANDING_ERR["defender"] * v, 2))
            cand = list(range(len(ends) - 1))
            if in_six_yard_box(*landing):
                cand.append(len(ends) - 1)  # the keeper can claim in his six-yard box
            contact_def = min(cand, key=lambda j: np.hypot(*(ends[j] - landing)))
            contact_att = None
        elif u < p_def + p_other:
            pool = [i for i in range(len(atts)) if i != ti]
            w = np.array([np.exp(-np.hypot(*(atts[i].end - intended_end)) / 6.0) for i in pool])
            j = pool[int(vrng.choice(len(pool), p=w / w.sum()))]
            outcome = "other_attacker"
            landing = _clip_xy(atts[j].end + vrng.normal(0, LANDING_ERR["other"] * v, 2))
            atts[j].end = landing
            atts[j].disrupted = False
            contact_att = j
            if vrng.random() < 0.5:  # the intended target was held / blocked
                a = atts[ti]
                a.end = a.start + vrng.uniform(0.3, 0.7) * (a.end - a.start)
                a.disrupted = True
        else:
            landing = _clip_xy(intended_end + vrng.normal(0, LANDING_ERR["intended"] * v, 2))
            atts[ti].end = landing

    p0 = np.asarray(CANONICAL_FLAG, dtype=float)
    p1 = np.asarray(landing, dtype=float)
    chord = float(np.hypot(*(p1 - p0)))
    speed = SPEED[kind] * (1 + vrng.uniform(-SPEED_ERR, SPEED_ERR) * v if v > 0 else 1.0)
    bulge = BULGE[kind] * (1 + vrng.uniform(-BULGE_ERR, BULGE_ERR) * v if v > 0 else 1.0)
    n_flight = max(2, round(chord / speed * FPS))
    tc = float(t[kick_idx + n_flight])

    # --- ball -------------------------------------------------------------------------
    u = (p1 - p0) / chord
    left = np.array([-u[1], u[0]])
    sign = -1.0 if kind == "out" else 1.0  # in: bulge left of travel; out: right
    ctrl = (p0 + p1) / 2 + left * sign * 2 * bulge * chord
    ball = np.tile(p0, (len(t), 1))
    s = np.clip(t / tc, 0, 1)[:, None]
    bez = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * ctrl + s**2 * p1
    ball[t >= 0] = bez[t >= 0]
    after = t > tc
    if contact_def is not None:  # clearance away from goal
        aim = (p1[0] - 20.0, p1[1] + vrng.uniform(-12.0, 12.0))
        after_dir = _unit(np.subtract(aim, p1))
    else:
        after_dir = _after_direction(flavour, tuple(p1) if v > 0 else atts[ti].role.end)
        if v > 0:
            a = np.radians(vrng.normal(0, AFTER_TURN_DEG * v))
            after_dir = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ after_dir
    ball[after] = p1 + after_dir * AFTER_SPEED * (t[after] - tc)[:, None]

    tracks: list[tuple[int, str, str, str, np.ndarray]] = []  # (id, kind, team, name, xy)
    tracks.append((BALL_TRACK_ID, "ball", "ball", "", ball))

    # --- attackers ----------------------------------------------------------------------
    tracks.append((1, "player", "att", taker_name, _linear(TAKER_POS, TAKER_AFTER, t, 0.0, 1.0)))
    att_xy: list[np.ndarray] = []
    for i, a in enumerate(atts):
        xy = _linear(a.start, a.end, t, a.t0, tc)
        tracks.append((2 + i, "player", "att", att_names[i], xy))
        att_xy.append(xy)

    # --- defenders ----------------------------------------------------------------------
    tid = 101
    def_tids: list[int] = []
    for pos in static:
        tracks.append((tid, "player", "def", "", np.tile(pos, (len(t), 1))))
        def_tids.append(tid)
        tid += 1
    for i in marked:
        # goal-side at setup; a runner who moves gets away from his marker, who ends trailing
        a = atts[i]
        goal_side, trail = marker_offsets(a)
        offset = np.tile(goal_side, (len(t), 1))
        if trail is not None:
            offset = _linear(goal_side, trail, t, max(a.t0, 0.0), tc)
        tracks.append((tid, "player", "def", "", att_xy[i] + offset))
        def_tids.append(tid)
        tid += 1
    tracks.append((200, "goalkeeper", "def", "", np.tile(GK_POS, (len(t), 1))))
    def_tids.append(200)
    tracks.append((300, "referee", "ref", "", np.tile(REF_POS, (len(t), 1))))

    contact_tid = 2 + contact_att if contact_att is not None else def_tids[contact_def]
    if contact_def is not None:  # the defender attacks the ball and meets it at tc
        k = next(j for j, tr in enumerate(tracks) if tr[0] == contact_tid)
        tid_, kind_, team_, name_, xy = tracks[k]
        delta = p1 - xy[kick_idx + n_flight]
        xy = xy + _linear((0.0, 0.0), delta, t, max(0.0, tc - 1.2), tc)
        tracks[k] = (tid_, kind_, team_, name_, xy)

    # --- players off screen ---------------------------------------------------------------
    dropped: set[int] = set()
    if v > 0:
        for tid_, kind_, team_, _, xy in tracks:
            if kind_ != "player" or tid_ in (1, contact_tid):
                continue
            x0, y0 = xy[kick_idx - 1]
            wide = x0 < 90.0 or y0 < 16.0
            if vrng.random() < (P_OFFSCREEN_WIDE if wide else P_OFFSCREEN_BOX) * v:
                dropped.add(tid_)

    rows = [
        pd.DataFrame(
            {
                "frame": frames,
                "t": t,
                "track_id": tid_,
                "kind": kind_,
                "team": team_,
                "name": name_,
                "x": xy[:, 0],
                "y": xy[:, 1],
            }
        )
        for tid_, kind_, team_, name_, xy in tracks
        if tid_ not in dropped
    ]
    df = pd.concat(rows, ignore_index=True)[TRACK_COLUMNS]
    if noise > 0:
        df["x"] += rng.normal(0, noise, len(df))
        df["y"] += rng.normal(0, noise, len(df))
    if missing_prob > 0:
        drop = rng.random(len(df)) < missing_prob
        df.loc[drop, ["x", "y"]] = np.nan

    # --- truth: what the tracks show --------------------------------------------------------
    visible = [i for i in range(len(atts)) if 2 + i not in dropped]
    setup_xy = {i: att_xy[i][kick_idx - 1] for i in visible}
    truth_runs = {
        att_names[i]: atts[i].role.run
        for i in visible
        if atts[i].role.run != "DECOY" and not atts[i].disrupted
    }
    if contact_att is not None:
        fc_name, fc_team, fc_gk = att_names[contact_att], "att", False
    else:
        fc_name, fc_team, fc_gk = "", "def", contact_tid == 200
    delivery = {"in": "INSWING", "out": "OUTSWING", "driven": "DRIVEN", "short": "SHORT"}[kind]
    truth = {
        "flavour": flavour,
        "side": side,
        "taker": taker_name,
        "taker_foot": taker_foot,
        "expected_swing": expected_swing(side, taker_foot),
        "delivery": delivery,
        "observed_swing": kind if kind in ("in", "out") else None,
        "target_zone": zone_of(*p1),
        "first_contact": fc_name,
        "first_contact_team": fc_team,
        "contact_t": tc,
        "contact_xy": tuple(p1) if v > 0 else tuple(atts[ti].role.end),
        "runs": truth_runs,
        "defence": scheme,
        "gk_crowd": sum(
            np.hypot(xy[0] - GK_POS[0], xy[1] - GK_POS[1]) <= 2.0 for xy in setup_xy.values()
        ),
        "att_in_box": len([xy for xy in setup_xy.values() if in_penalty_box(*xy)]),
    }
    if v > 0:
        truth.update(
            {
                "variation": v,
                "intended_flavour": flavour,
                "setup_flavour": setup_flavour,
                "intended_target": att_names[ti],
                "intended_zone": zone_of(*intended_end),
                "delivery_outcome": outcome,
                "first_contact_is_gk": fc_gk,
                "first_contact_track_id": contact_tid,
                "disrupted_runs": [att_names[i] for i in visible if atts[i].disrupted],
                "n_attackers": len(visible) + 1,
                "n_defenders": sum(1 for d in def_tids if d not in dropped),
                "off_screen": len(dropped),
            }
        )
    else:
        truth.update({"intended_flavour": flavour, "intended_target": att_names[ti]})
    return df, truth


__all__ = ["FLAVOURS", "ROLES", "SCHEMES", "Role", "make_corner"]
