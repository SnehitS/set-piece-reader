"""Pre-kick feature builder for the prediction stage (CLAUDE.md, Stage 6 "Prediction").

Only information available BEFORE the kick may be used. Every `CornerRecord` field is
classified as pre-kick or post-kick below; the builder works on a view that holds the
pre-kick fields only (`pre_kick_view`), so post-kick information (runs, delivery, target
zone, first contact, ball path, outcome, routine label, quality) cannot leak into features.
`tests/test_predict.py` asserts the partition covers every schema field, so a new schema
field forces a decision here.

Coordinates are canonical (every corner from the (105, 0) flag): the near post is low y.

Role features (`near_{landmark}_role`, `n_att_extra`) read `PlayerPos.role` on the setup
attackers. Those roles are assigned from setup positions only (`playbook.roles`), so they
are pre-kick; the templates behind them must be fitted on training corners only
(`CornerPredictor.fit` and `predict.folds` do that). Records without roles give '?' / 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from setpiece.features.zones import EDGE_BOX_MIN_X
from setpiece.pitch import (
    FAR_POST_Y,
    GOAL_X,
    HALF_WIDTH,
    NEAR_POST_Y,
    PEN_BOX_X,
    PEN_SPOT,
    in_penalty_box,
)
from setpiece.schema import CornerRecord

# --- leakage guard -----------------------------------------------------------------------
PRE_KICK_FIELDS = frozenset(
    {
        "corner_id",  # identifiers: used for grouping only, never as features
        "source",
        "match_id",
        "team",
        "opponent",
        "season",
        "jover_era",
        "minute",
        "score_state",
        "side",
        "taker",
        "taker_foot",
        "expected_swing",  # f(side, foot): known before the kick
        "setup",
        "defence",  # estimated from the setup frame only (features.defence)
    }
)
POST_KICK_FIELDS = frozenset(
    {
        "observed_swing",
        "delivery",
        "runs",
        "target_zone",
        "first_contact",
        "ball_path",
        "outcome",
        "routine_id",  # playbook label uses runs + delivery zone
        "quality",  # computed over the whole clip, incl. post-kick frames
    }
)

ARTETA_FIRST_SEASON = 2019  # 2019/20 -> season index 0
DEFAULT_GK = (104.0, HALF_WIDTH)
LANDMARKS: dict[str, tuple[float, float] | None] = {
    "near_post": (GOAL_X, NEAR_POST_Y),
    "gk": None,  # the defending GK's setup position (DEFAULT_GK if not visible)
    "far_post": (GOAL_X, FAR_POST_Y),
    "pen_spot": PEN_SPOT,
    "edge_box": ((EDGE_BOX_MIN_X + PEN_BOX_X) / 2 + 2.0, HALF_WIDTH),  # (83.75, 34)
}
NEAR_RADIUS = 3.0  # attackers within this of a landmark are counted
N_SORTED = 6  # box attackers' sorted x / y slots (NaN padded)
COUNT_KEYS = (
    "att_in_six",
    "att_in_box",
    "att_edge_box",
    "att_short",
    "def_in_six",
    "def_in_box",
    "gk_crowd",
)
UNKNOWN = "?"

CATEGORICAL = [
    "side",
    "taker",
    "taker_foot",
    "expected_swing",
    "defence_label",
    *[f"near_{k}_name" for k in LANDMARKS],
    *[f"near_{k}_role" for k in LANDMARKS],
]
NUMERIC = [
    *COUNT_KEYS,
    "def_zonal",
    "def_man",
    "def_post",
    "n_att",
    "n_def",
    "gk_visible",
    "gk_x",
    "gk_y",
    *[f"att_{a}_{s}" for a in ("x", "y") for s in ("mean", "std", "min", "max")],
    *[f"box_x_sorted_{i}" for i in range(N_SORTED)],
    *[f"box_y_sorted_{i}" for i in range(N_SORTED)],
    *[f"near_{k}_dist" for k in LANDMARKS],
    *[f"n_att_near_{k}" for k in LANDMARKS],
    "n_att_extra",
    "minute",
    "score_state",
    "season_idx",
    "jover_era",
]
FEATURES = CATEGORICAL + NUMERIC


def season_index(season: str | None) -> float:
    """'2019/20' -> 0, '2024/25' -> 5; NaN if unparseable."""
    try:
        return float(int(str(season)[:4]) - ARTETA_FIRST_SEASON)
    except (TypeError, ValueError):
        return float("nan")


def pre_kick_view(record: CornerRecord | dict) -> dict[str, Any]:
    """Plain dict with ONLY the pre-kick fields of a record. Feature code reads nothing else."""
    if isinstance(record, CornerRecord):
        return record.model_dump(include=set(PRE_KICK_FIELDS))
    return {k: v for k, v in record.items() if k in PRE_KICK_FIELDS}


def _cat(v) -> str:
    return UNKNOWN if v is None or v == "" else str(v)


def _num(v) -> float:
    return float("nan") if v is None else float(v)


def build_features(record: CornerRecord | dict) -> dict[str, Any]:
    """Feature dict (keys = `FEATURES`) from the pre-kick part of one corner."""
    v = pre_kick_view(record)
    setup = v.get("setup") or {}
    defence = v.get("defence") or {}
    counts = setup.get("counts") or {}
    taker_id = setup.get("taker_track_id")
    taker_name = v.get("taker") or ""

    att = [
        a
        for a in setup.get("attackers") or []
        if not (taker_id is not None and a.get("track_id") == taker_id)
    ]
    if taker_id is None and taker_name:  # fall back to dropping the taker by name
        att = [a for a in att if a.get("name") != taker_name]
    defenders = setup.get("defenders") or []
    gk = setup.get("gk")
    gk_xy = (gk["x"], gk["y"]) if gk else DEFAULT_GK

    f: dict[str, Any] = {
        "side": _cat(v.get("side")),
        "taker": _cat(taker_name),
        "taker_foot": _cat(v.get("taker_foot")),
        "expected_swing": _cat(v.get("expected_swing")),
        "defence_label": _cat(defence.get("label")),
    }
    for k in COUNT_KEYS:
        f[k] = _num(counts.get(k))
    f["def_zonal"] = _num(defence.get("zonal"))
    f["def_man"] = _num(defence.get("man_markers"))
    f["def_post"] = _num(defence.get("post_players"))
    f["n_att"] = float(len(att))
    f["n_def"] = float(len(defenders))
    f["gk_visible"] = 1.0 if gk else 0.0
    f["gk_x"] = float(gk["x"]) if gk else float("nan")
    f["gk_y"] = float(gk["y"]) if gk else float("nan")

    xy = np.array([(a["x"], a["y"]) for a in att], dtype=float).reshape(-1, 2)
    for j, axis in enumerate(("x", "y")):
        col = xy[:, j]
        f[f"att_{axis}_mean"] = float(col.mean()) if len(col) else float("nan")
        f[f"att_{axis}_std"] = float(col.std()) if len(col) else float("nan")
        f[f"att_{axis}_min"] = float(col.min()) if len(col) else float("nan")
        f[f"att_{axis}_max"] = float(col.max()) if len(col) else float("nan")

    box = np.array([p for p in xy if in_penalty_box(*p)], dtype=float).reshape(-1, 2)
    xs = sorted(box[:, 0], reverse=True)  # deepest first
    ys = sorted(box[:, 1])  # near side first
    for i in range(N_SORTED):
        f[f"box_x_sorted_{i}"] = float(xs[i]) if i < len(xs) else float("nan")
        f[f"box_y_sorted_{i}"] = float(ys[i]) if i < len(ys) else float("nan")

    names = [a.get("name") or "" for a in att]
    roles = [a.get("role") or "" for a in att]
    f["n_att_extra"] = float(sum(r == "EXTRA" for r in roles))
    for key, point in LANDMARKS.items():
        p = gk_xy if point is None else point
        if len(xy):
            d = np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1])
            i = int(np.argmin(d))
            f[f"near_{key}_dist"] = float(d[i])
            f[f"near_{key}_name"] = _cat(names[i])
            f[f"near_{key}_role"] = _cat(roles[i])
            f[f"n_att_near_{key}"] = float((d <= NEAR_RADIUS).sum())
        else:
            f[f"near_{key}_dist"] = float("nan")
            f[f"near_{key}_name"] = UNKNOWN
            f[f"near_{key}_role"] = UNKNOWN
            f[f"n_att_near_{key}"] = 0.0

    f["minute"] = _num(v.get("minute"))
    f["score_state"] = _num(v.get("score_state"))
    f["season_idx"] = season_index(v.get("season"))
    f["jover_era"] = 1.0 if v.get("jover_era") else 0.0
    return {k: f[k] for k in FEATURES}


def feature_frame(records: list[CornerRecord]) -> pd.DataFrame:
    """One row per record (index = corner_id), columns = `FEATURES`."""
    rows = [build_features(r) for r in records]
    idx = pd.Index([r.corner_id for r in records], name="corner_id")
    df = pd.DataFrame(rows, index=idx, columns=FEATURES)
    df[CATEGORICAL] = df[CATEGORICAL].astype(str)
    df[NUMERIC] = df[NUMERIC].astype(float)
    return df


__all__ = [
    "CATEGORICAL",
    "FEATURES",
    "NUMERIC",
    "POST_KICK_FIELDS",
    "PRE_KICK_FIELDS",
    "build_features",
    "feature_frame",
    "pre_kick_view",
    "season_index",
]
