r"""Delivery: first contact, target zone, delivery type and observed swing.

Sign convention (canonical frame, corner from the (105, 0) flag)::

    y ^                     goal line x = 105
      |                            |
      |                 far post --+ 37.66
      |    OUT       IN            |
      |     \       /              |
      |      )     (     near post-+ 30.34
      |     /       \              |
      |    outswing  inswing       |
      |    bows +x,  bows -x,      |
      |    turns     turns         |
      |    away (-x) in (+x)       |
      |                            * (105, 0) flag, ball travels +y
      +------------------------------> x

The ball leaves the flag travelling roughly +y. Its right-hand side is +x, i.e. toward
the goal line, so an INSWINGER turns clockwise. A path that turns clockwise bulges to
the LEFT of its chord (start -> contact). We measure the signed lateral deviation of the
path from the chord, positive = left of the direction of travel, so

    curvature > 0  ->  bulge left, turns clockwise    ->  INSWING ("in")
    curvature < 0  ->  bulge right, turns anticlockwise -> OUTSWING ("out")

`curvature` is the mean deviation over the middle of the flight divided by chord length.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from setpiece.features.setup import PLAYER_KINDS, track_meta
from setpiece.features.zones import Zone, zone_of
from setpiece.pitch import CANONICAL_FLAG
from setpiece.schema import FPS, Contact, Delivery, Swing

DELIVERY_THRESHOLDS = {
    "min_t": 0.2,  # ignore the first 0.2 s after the kick (taker's own foot)
    "ball_max_gap": 8,  # interpolate ball gaps up to 8 frames (0.32 s)
    "player_max_gap": 12,
    "contact_radius": 1.5,  # ball within this of a player = possible contact
    "turn_radius": 2.0,  # sharp turn counts as contact if a player is this close
    "turn_deg": 40.0,  # sharp direction change
    "turn_k": 4,  # frames either side used for the direction estimate
    "smooth": 5,  # centred rolling-mean window (frames) for ball and players in contact search
    "turn_window": 15,  # a sharp turn this many frames after first proximity wins
    "leave_margin": 0.5,  # stop the proximity walk once the ball moves this far past its best
    "short_dist": 20.0,  # chord to an attacker under this = SHORT
    "straight": 0.02,  # |curvature| below this = straight path
    "min_swing": 0.008,  # |curvature| below this = no visible swing
    "driven_speed": 24.0,  # m/s average over the flight
    "no_contact_t": 2.0,  # flight used for swing when no contact is found
    # trust the ball only where it was actually seen (not bridged by interpolation):
    "flag_radius": 3.0,  # the ball before the kick must be this close to the flag
    "contact_seen_frames": 3,  # a real ball sighting this close to the contact frame
    # with a fitted 3D flight (attrs["flight"]): how sure to be before saying who touched it
    "toucher_share": 0.35,
    "team_share": 0.5,
    "min_flight_seen": 0.5,  # share of the flight frames with a real sighting, for the swing
}


@dataclass
class DeliveryResult:
    contact: Contact | None = None
    contact_frame: int | None = None
    target_zone: Zone | None = None
    delivery: Delivery = "UNKNOWN"
    observed_swing: Swing | None = None
    curvature: float | None = None
    speed: float | None = None


def _frame_grid(tracks: pd.DataFrame) -> pd.Series:
    """t for every frame index between the first and last frame."""
    ft = tracks.groupby("frame")["t"].first()
    frames = np.arange(int(ft.index.min()), int(ft.index.max()) + 1)
    # fill t for frames absent from the table using the fps
    t = pd.Series(np.nan, index=frames)
    t.loc[ft.index] = ft.to_numpy()
    if t.isna().any():
        f0, t0 = ft.index[0], ft.iloc[0]
        t = t.fillna(pd.Series(t0 + (frames - f0) / FPS, index=frames))
    return t


def _smooth(df: pd.DataFrame) -> pd.DataFrame:
    w = DELIVERY_THRESHOLDS["smooth"]
    return df.rolling(w, center=True, min_periods=1).mean() if w > 1 else df


def ball_path(
    tracks: pd.DataFrame, max_gap: int | None = None, smooth: bool = False
) -> pd.DataFrame:
    """Ball x, y per frame (index=frame, columns t, x, y), short gaps interpolated,
    optionally smoothed with a centred rolling mean."""
    max_gap = DELIVERY_THRESHOLDS["ball_max_gap"] if max_gap is None else max_gap
    grid = _frame_grid(tracks)
    ball = tracks[tracks["kind"] == "ball"].groupby("frame")[["x", "y"]].mean()
    out = ball.reindex(grid.index)
    out = out.interpolate(limit=max_gap, limit_area="inside")
    if smooth:
        out = _smooth(out)
    out.insert(0, "t", grid)
    return out


def _player_arrays(tracks: pd.DataFrame, frames: pd.Index, exclude: set) -> tuple:
    pl = tracks[tracks["kind"].isin(PLAYER_KINDS) & ~tracks["track_id"].isin(exclude)]
    gap = DELIVERY_THRESHOLDS["player_max_gap"]
    xs = pl.pivot_table(index="frame", columns="track_id", values="x").reindex(frames)
    ys = pl.pivot_table(index="frame", columns="track_id", values="y").reindex(frames)
    xs = _smooth(xs.interpolate(limit=gap, limit_area="inside").ffill(limit=3).bfill(limit=3))
    ys = _smooth(ys.interpolate(limit=gap, limit_area="inside").ffill(limit=3).bfill(limit=3))
    return xs.columns.to_numpy(), xs.to_numpy(float), ys.to_numpy(float)


def _turn_angles(bx: np.ndarray, by: np.ndarray, k: int) -> np.ndarray:
    """Angle (deg) between the ball's direction over the k frames before and after each frame."""
    n = len(bx)
    ang = np.full(n, np.nan)
    for i in range(k, n - k):
        v1 = np.array([bx[i] - bx[i - k], by[i] - by[i - k]])
        v2 = np.array([bx[i + k] - bx[i], by[i + k] - by[i]])
        n1, n2 = np.hypot(*v1), np.hypot(*v2)
        if not (n1 > 0.3 and n2 > 0.3):  # ball (nearly) stopped: direction undefined
            continue
        c = np.clip(v1 @ v2 / (n1 * n2), -1, 1)
        ang[i] = np.degrees(np.arccos(c))
    return ang


def _direction(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Unit direction of travel of a short stretch of ball path (least-squares line)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    pts = np.column_stack([x[ok], y[ok]])
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
    u = vt[0]
    return u if u @ (pts[-1] - pts[0]) >= 0 else -u


def _refine_turn(rx: np.ndarray, ry: np.ndarray, idx: int, k: int = 7, gap: int = 2) -> int:
    """Frame of the apex of a turn near idx, on the raw (unsmoothed) ball path.

    With u the incoming and v the outgoing direction, the contact is the point furthest
    along u - v: the corner of a turn, or the furthest point reached on a rebound.
    """
    lo_in = max(0, idx - gap - k)
    u = _direction(rx[lo_in : idx - gap + 1], ry[lo_in : idx - gap + 1])
    v = _direction(rx[idx + gap : idx + gap + k + 1], ry[idx + gap : idx + gap + k + 1])
    if u is None or v is None:
        return idx
    w = u - v
    lo, hi = max(0, idx - 3), min(len(rx), idx + 4)
    proj = rx[lo:hi] * w[0] + ry[lo:hi] * w[1]
    if not np.isfinite(proj).any():
        return idx
    return lo + int(np.nanargmax(proj))


def detect_first_contact(
    tracks: pd.DataFrame, taker_id: int | None = None
) -> tuple[int | None, Contact | None]:
    """First contact after the kick: (frame, Contact) or (None, None).

    1. After `min_t`, find the first frame where the ball is within `contact_radius` of a
       player (taker excluded).
    2. If the ball turns sharply (>= `turn_deg`) near a player within `turn_window` frames of
       that (or there was no proximity at all), the sharpest turn is the contact.
    3. Otherwise walk forward from the first proximity frame while the ball keeps getting
       closer to someone and take the closest approach (handles flicks and passes the ball
       makes past a marker before reaching the intended player).
    """
    th = DELIVERY_THRESHOLDS
    if tracks.empty or not (tracks["kind"] == "ball").any():
        return None, None
    path = ball_path(tracks, smooth=True)
    path = path[path["t"] >= th["min_t"]]
    if path.empty:
        return None, None
    frames = path.index
    exclude = {taker_id} if taker_id is not None else set()
    ids, px, py = _player_arrays(tracks, frames, exclude)
    if len(ids) == 0:
        return None, None
    bx, by = path["x"].to_numpy(float), path["y"].to_numpy(float)
    d = np.hypot(px - bx[:, None], py - by[:, None])
    d_all_nan = np.all(np.isnan(d), axis=1)
    dmin = np.where(d_all_nan, np.inf, np.nanmin(np.where(np.isnan(d), np.inf, d), axis=1))
    dmin = np.where(np.isnan(bx), np.inf, dmin)
    ang = _turn_angles(bx, by, th["turn_k"])

    near = np.flatnonzero(dmin <= th["contact_radius"])
    sharp = np.flatnonzero((np.nan_to_num(ang) >= th["turn_deg"]) & (dmin <= th["turn_radius"]))
    i0 = int(near[0]) if len(near) else None

    idx: int | None = None
    is_turn = bool(len(sharp) and (i0 is None or sharp[0] <= i0 + th["turn_window"]))
    if is_turn:
        s0 = int(sharp[0])
        cluster = sharp[sharp <= s0 + 2 * th["turn_k"]]
        idx = int(cluster[np.argmax(ang[cluster])])
    elif i0 is not None:
        idx = best = i0
        for i in range(i0 + 1, len(dmin)):
            if dmin[i] < dmin[best]:
                best = i
            elif dmin[i] > dmin[best] + th["leave_margin"]:
                break
        idx = best
    if idx is None:
        return None, None

    # smoothing rounds off the corner at the contact, so locate it with the raw ball
    raw = ball_path(tracks).loc[frames]
    rx, ry = raw["x"].to_numpy(float), raw["y"].to_numpy(float)
    if is_turn:
        idx = _refine_turn(rx, ry, idx)
    cx, cy = (rx[idx], ry[idx]) if np.isfinite([rx[idx], ry[idx]]).all() else (bx[idx], by[idx])
    dc = np.hypot(px[idx] - cx, py[idx] - cy)
    j = int(np.nanargmin(np.where(np.isnan(dc), np.inf, dc)))
    tid = ids[j]
    meta = track_meta(tracks).loc[tid]
    team = meta["team"] if meta["team"] in ("att", "def") else "unknown"
    contact = Contact(
        team=team,
        name=str(meta["name"]),
        track_id=int(tid),
        x=float(cx),
        y=float(cy),
        t=float(path["t"].iloc[idx]),
    )
    return int(frames[idx]), contact


def flight_contact(tracks: pd.DataFrame) -> tuple[int | None, Contact | None]:
    """First contact from the fitted flight (`vision.ball_flight`): (frame, Contact).

    The place is reliable, the player in a crowd often is not: the name is given only if one
    player holds `toucher_share` of the weight, the team only if its players together hold
    `team_share`. Teams and names come from the tracks, so the labeller's corrections count.
    """
    th, fl = DELIVERY_THRESHOLDS, tracks.attrs["flight"]
    frame = int(fl["touch_frame"])
    t = tracks.loc[tracks["frame"] == frame, "t"]
    if t.empty:
        return None, None
    contact = Contact(team="unknown", x=float(fl["x"]), y=float(fl["y"]), t=float(t.iloc[0]))
    first = fl["touched"][0]
    if first["kind"] != "player":
        contact.woodwork = True
        return frame, contact
    meta = track_meta(tracks)
    teams = {"att": 0.0, "def": 0.0}
    for thing in fl["touched"]:
        if thing["track_id"] in meta.index and meta.loc[thing["track_id"], "team"] in teams:
            teams[meta.loc[thing["track_id"], "team"]] += thing["share"]
    team = max(teams, key=lambda k: teams[k])
    if teams[team] >= th["team_share"]:
        contact.team = team
    who = first["track_id"]
    if who in meta.index and first["share"] >= th["toucher_share"] and meta.loc[who, "team"] == contact.team:
        contact.track_id, contact.name = int(who), str(meta.loc[who, "name"])
    return frame, contact


def curvature(xy: np.ndarray) -> float | None:
    """Signed mean deviation from the chord / chord length (> 0 = inswing, see module doc)."""
    xy = xy[~np.isnan(xy).any(axis=1)]
    if len(xy) < 5:
        return None
    p0, p1 = xy[0], xy[-1]
    chord = p1 - p0
    length = float(np.hypot(*chord))
    if length < 1.0:
        return None
    u = chord / length
    rel = xy - p0
    along = rel @ u / length
    lateral = u[0] * rel[:, 1] - u[1] * rel[:, 0]  # cross(u, p - p0): + = left of travel
    mid = (along >= 0.15) & (along <= 0.85)
    if mid.sum() < 2:
        return None
    return float(lateral[mid].mean() / length)


def classify_delivery(
    curv: float | None,
    chord: float,
    speed: float | None,
    zone: Zone | None,
    contact_team: str | None,
) -> tuple[Delivery, Swing | None]:
    """(delivery, observed_swing) from path shape, distance and the contact zone."""
    th = DELIVERY_THRESHOLDS
    if zone == Zone.SHORT or (contact_team == "att" and chord < th["short_dist"]):
        return "SHORT", None
    if curv is None:
        return "UNKNOWN", None
    swing: Swing | None = None
    if abs(curv) >= th["min_swing"]:
        swing = "in" if curv > 0 else "out"
    if abs(curv) < th["straight"]:
        if speed is not None and speed >= th["driven_speed"]:
            return "DRIVEN", swing
        if swing is None:
            return "UNKNOWN", None
    return ("INSWING" if curv > 0 else "OUTSWING"), swing


def seen_ball_frames(tracks: pd.DataFrame) -> np.ndarray:
    """Frames where the ball was detected (not filled in by track interpolation)."""
    b = tracks[tracks["kind"] == "ball"]
    if "interpolated" in b:
        b = b[~b["interpolated"].astype(bool)]
    return np.unique(b["frame"].to_numpy(int))


def analyse_delivery(tracks: pd.DataFrame, taker_id: int | None = None) -> DeliveryResult:
    """Contact, target zone, delivery type and observed swing for one corner.

    Broadcast ball detection is patchy (small, in the air against the crowd), and long gaps are
    bridged by straight lines. A contact is kept only if the ball was really seen within
    `contact_seen_frames` of it, and the swing only if the ball was seen in at least
    `min_flight_seen` of the flight. Otherwise those fields stay empty rather than wrong.
    """
    th = DELIVERY_THRESHOLDS
    res = DeliveryResult()
    if tracks.empty or not (tracks["kind"] == "ball").any():
        return res
    seen = seen_ball_frames(tracks)
    if "flight" in tracks.attrs:
        frame, contact = flight_contact(tracks)
    else:
        frame, contact = detect_first_contact(tracks, taker_id)
    if "flight" not in tracks.attrs and frame is not None and not (np.abs(seen - frame) <= th["contact_seen_frames"]).any():
        frame, contact = None, None
    path = ball_path(tracks)
    # a corner is struck from the arc: a "ball" seen elsewhere before the kick is another one
    pre = path[path["t"] < 0].dropna()
    pre = pre[np.hypot(pre["x"] - CANONICAL_FLAG[0], pre["y"] - CANONICAL_FLAG[1]) <= th["flag_radius"]]
    p0 = (
        np.array([pre["x"].iloc[-5:].median(), pre["y"].iloc[-5:].median()])
        if len(pre)
        else np.array(CANONICAL_FLAG)
    )
    if contact is not None:
        res.contact, res.contact_frame = contact, frame
        res.target_zone = zone_of(contact.x, contact.y)
        flight = path[(path["t"] >= 0) & (path.index <= frame)]
        t_end = contact.t
    else:
        flight = path[(path["t"] >= 0) & (path["t"] <= DELIVERY_THRESHOLDS["no_contact_t"])]
        flight = flight.dropna()
        t_end = float(flight["t"].iloc[-1]) if len(flight) else None
    xy = np.vstack([p0, flight[["x", "y"]].to_numpy(float)])
    xy_ok = xy[~np.isnan(xy).any(axis=1)]
    if len(xy_ok) < 2 or not t_end:
        return res
    chord = float(np.hypot(*(xy_ok[-1] - xy_ok[0])))
    res.speed = chord / t_end if t_end > 0 else None
    fl = flight.index.to_numpy(int)
    seen_share = np.isin(fl, seen).mean() if len(fl) else 0.0
    res.curvature = curvature(xy) if seen_share >= th["min_flight_seen"] else None
    res.delivery, res.observed_swing = classify_delivery(
        res.curvature, chord, res.speed, res.target_zone, contact.team if contact else None
    )
    return res
