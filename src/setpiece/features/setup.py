"""Pre-kick setup: frame selection, positions and counts.

Also holds small track helpers shared by the other feature modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from setpiece.features.zones import EDGE_BOX_MIN_X
from setpiece.pitch import PEN_BOX_X, PEN_BOX_Y, dist, in_penalty_box, in_six_yard_box
from setpiece.schema import PlayerPos, Setup

SETUP_LOOKBACK_S = 2.0  # setup frame is searched in [-2 s, 0)
SETUP_SMOOTH_S = 0.2  # positions = median over [t_setup - 0.2 s, t_setup]
SHORT_RADIUS = 20.0  # attackers outside the box within this of the taker are "short"
GK_CROWD_RADIUS = 2.0

PLAYER_KINDS = ("player", "goalkeeper")


def track_meta(tracks: pd.DataFrame) -> pd.DataFrame:
    """One row per track_id: most common kind, team and non-empty name."""
    cols = {}
    for col in ("kind", "team", "name"):
        s = tracks[["track_id", col]].astype({col: str})
        if col == "name":
            s = s[s[col] != ""]
        counts = s.groupby(["track_id", col]).size().sort_values(ascending=False)
        top = counts.reset_index().drop_duplicates("track_id").set_index("track_id")[col]
        cols[col] = top
    out = pd.DataFrame(cols).reindex(pd.Index(tracks["track_id"].unique(), name="track_id"))
    out["name"] = out["name"].fillna("")
    return out


def window_positions(tracks: pd.DataFrame, t_lo: float, t_hi: float) -> pd.DataFrame:
    """Median (x, y) per track over visible samples with t_lo <= t <= t_hi."""
    w = tracks[(tracks["t"] >= t_lo) & (tracks["t"] <= t_hi)].dropna(subset=["x", "y"])
    return w.groupby("track_id")[["x", "y"]].median()


def positions_at(
    tracks: pd.DataFrame, t: float, window: float = 0.12, max_gap: float = 0.5
) -> pd.DataFrame:
    """(x, y) per track at time t: median within +-window, else linear interpolation
    between visible samples no further than max_gap away. Tracks with no estimate are dropped."""
    out = window_positions(tracks, t - window, t + window)
    rest = tracks[~tracks["track_id"].isin(out.index)].dropna(subset=["x", "y"])
    rows = {}
    for tid, g in rest.groupby("track_id"):
        g = g.sort_values("t")
        ts = g["t"].to_numpy()
        if np.min(np.abs(ts - t)) > max_gap:
            continue
        rows[tid] = (float(np.interp(t, ts, g["x"])), float(np.interp(t, ts, g["y"])))
    if rows:
        extra = pd.DataFrame.from_dict(rows, orient="index", columns=["x", "y"])
        out = pd.concat([out, extra])
    out.index.name = "track_id"
    return out


def select_setup_frame(tracks: pd.DataFrame) -> int | None:
    """Last pre-kick frame with the most visible players (None if nothing is visible)."""
    pre = tracks[
        (tracks["t"] < 0) & (tracks["t"] >= -SETUP_LOOKBACK_S) & tracks["kind"].isin(PLAYER_KINDS)
    ].dropna(subset=["x", "y"])
    if pre.empty:
        return None
    counts = pre.groupby("frame").size()
    best = counts[counts == counts.max()]
    return int(best.index.max())


def setup_positions(tracks: pd.DataFrame) -> pd.DataFrame:
    """Setup positions of all players/GKs, joined with track metadata."""
    frame = select_setup_frame(tracks)
    if frame is None:
        return pd.DataFrame(columns=["x", "y", "kind", "team", "name"])
    t_setup = float(tracks.loc[tracks["frame"] == frame, "t"].iloc[0])
    pos = window_positions(tracks, t_setup - SETUP_SMOOTH_S, min(t_setup, -1e-9))
    # players missing around the setup frame: fall back to the whole pre-kick window
    missing = set(tracks["track_id"]) - set(pos.index)
    if missing:
        fb = window_positions(tracks[tracks["track_id"].isin(missing)], -SETUP_LOOKBACK_S, -1e-9)
        pos = pd.concat([pos, fb])
    meta = track_meta(tracks)
    pos = pos.join(meta, how="inner")
    return pos[pos["kind"].isin(PLAYER_KINDS) & pos["team"].isin(["att", "def"])]


def _player(tid, row) -> PlayerPos:
    return PlayerPos(
        track_id=int(tid),
        name=str(row["name"]),
        team=row["team"],
        is_gk=row["kind"] == "goalkeeper",
        x=float(row["x"]),
        y=float(row["y"]),
    )


def setup_counts(setup: Setup, taker_id: int | None) -> dict[str, int]:
    """Box/six/edge/short counts and GK crowding (taker excluded; GK not a defender)."""
    att = [p for p in setup.attackers if p.track_id != taker_id]
    taker = next((p for p in setup.attackers if p.track_id == taker_id), None)
    ref = (taker.x, taker.y) if taker else (105.0, 0.0)
    gk = setup.gk

    def edge(p: PlayerPos) -> bool:
        return EDGE_BOX_MIN_X <= p.x < PEN_BOX_X and PEN_BOX_Y[0] <= p.y <= PEN_BOX_Y[1]

    return {
        "att_in_six": sum(in_six_yard_box(p.x, p.y) for p in att),
        "att_in_box": sum(in_penalty_box(p.x, p.y) for p in att),
        "att_edge_box": sum(edge(p) for p in att),
        "att_short": sum(
            not in_penalty_box(p.x, p.y) and dist((p.x, p.y), ref) <= SHORT_RADIUS for p in att
        ),
        "def_in_six": sum(in_six_yard_box(p.x, p.y) for p in setup.defenders),
        "def_in_box": sum(in_penalty_box(p.x, p.y) for p in setup.defenders),
        "gk_crowd": (
            sum(dist((p.x, p.y), (gk.x, gk.y)) <= GK_CROWD_RADIUS for p in att) if gk else 0
        ),
    }


def build_setup(tracks: pd.DataFrame, taker_id: int | None = None) -> Setup:
    """Setup model (attackers incl. taker, outfield defenders, defending GK) plus counts."""
    pos = setup_positions(tracks)
    attackers, defenders, gk = [], [], None
    for tid, row in pos.iterrows():
        if row["team"] == "att":
            if row["kind"] == "player":
                attackers.append(_player(tid, row))
        elif row["kind"] == "goalkeeper":
            if gk is None:
                gk = _player(tid, row)
        else:
            defenders.append(_player(tid, row))
    setup = Setup(attackers=attackers, defenders=defenders, gk=gk)
    setup.counts = setup_counts(setup, taker_id)
    return setup
