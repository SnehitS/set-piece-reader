"""Labelling store: everything the Streamlit labeller does, without streamlit.

Files (all under the project root, see CLAUDE.md section 3/5):

    data/meta/corners_index.csv          corners to label (`ingest.index.load_index`)
    data/clips/{corner_id}.mp4           cut clip (optional: without it only the radar shows)
    data/tracks/{corner_id}.parquet      vision output (`schema` tracks table)
    data/meta/lineups/{match_id}.json    {"ARS": [{"name", "number", "foot", "pos"}], "OPP": [...]}
    data/labels/{corner_id}.edits.json   edit log (ops + overrides), replayable on new tracks
    data/corners/{corner_id}.json        verified CornerRecord (quality.manual_ids = True)

Edits are small JSON operations applied to the tracks table, in order:

    {"op": "assign_name", "track_id": 7, "name": "Gabriel"}   whole track
    {"op": "merge", "keep": 7, "drop": 12}                    ID-switch fix
    {"op": "swap_team", "track_id": 7}                        att <-> def
    {"op": "set_team", "track_id": 7, "team": "att"}
    {"op": "set_kind", "track_id": 7, "kind": "goalkeeper"}
    {"op": "delete", "track_id": 7}
    {"op": "set_kick", "frame": 201}                          re-zero t at this frame

Any track reference (`track_id`, `keep`, `drop`) may carry an anchor
`"{key}_anchor": [frame, x, y]` (added by `make_op`). Replaying with `remap=True` resolves
the track as the one nearest that point at that frame, so the log survives a vision
re-run that renumbers tracks.

The field overrides (taker, delivery, target zone, ...) are stored in the same log, so
"re-run vision -> replay edits -> rebuild record" reproduces the verified corner.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from setpiece.features.build import build_corner_record
from setpiece.features.taker import expected_swing
from setpiece.features.zones import Zone
from setpiece.ingest.index import load_index
from setpiece.schema import (
    BALL_TRACK_ID,
    FPS,
    TEAMS,
    Contact,
    CornerRecord,
    Delivery,
    Foot,
    Quality,
    validate_tracks,
)
from setpiece.scope import opponent_of, require_in_scope

EDIT_LOG_VERSION = 1
ANCHOR_TOL_M = 2.0  # remap: nearest track within this distance of the anchor point
TRACK_KEYS = ("track_id", "keep", "drop")
OPS = ("assign_name", "merge", "swap_team", "set_team", "set_kind", "delete", "set_kick")
PLAYER_KINDS = ("player", "goalkeeper", "referee")
PLAYER_TEAMS = tuple(sorted(TEAMS - {"ball"}))


# ----------------------------------------------------------------------------- paths


@dataclass(frozen=True)
class DataPaths:
    """File layout under a project root (default: current directory)."""

    root: Path = Path(".")

    @property
    def data(self) -> Path:
        return Path(self.root) / "data"

    @property
    def index(self) -> Path:
        return self.data / "meta" / "corners_index.csv"

    def clip(self, corner_id: str) -> Path:
        return self.data / "clips" / f"{corner_id}.mp4"

    def tracks(self, corner_id: str) -> Path:
        return self.data / "tracks" / f"{corner_id}.parquet"

    def lineup(self, match_id: str) -> Path:
        return self.data / "meta" / "lineups" / f"{match_id}.json"

    def edits(self, corner_id: str) -> Path:
        return self.data / "labels" / f"{corner_id}.edits.json"

    def record(self, corner_id: str) -> Path:
        return self.data / "corners" / f"{corner_id}.json"


def match_id_of(corner_id: str) -> str:
    """'{match_id}_{NN}' -> match_id (scope-checked)."""
    mid, _, no = corner_id.rpartition("_")
    if not mid or not no.isdigit():
        raise ValueError(f"bad corner_id {corner_id!r}; expected '{{match_id}}_{{NN}}'")
    require_in_scope(mid)
    return mid


def find_clip(paths: DataPaths, corner_id: str) -> Path | None:
    p = paths.clip(corner_id)
    return p if p.exists() else None


def load_tracks(paths: DataPaths, corner_id: str) -> pd.DataFrame | None:
    """Vision tracks for a corner, or None if not produced yet. Keeps parquet attrs
    (kick_frame, wide_frames, mean_reproj_px) written by the vision pipeline."""
    p = paths.tracks(corner_id)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    attrs = dict(df.attrs)
    df = validate_tracks(df).reset_index(drop=True)
    df.attrs.update(attrs)
    return df


# ----------------------------------------------------------------------------- lineups


class LineupPlayer(BaseModel):
    name: str = ""
    number: int | None = None
    foot: Foot | None = None
    pos: str = ""


class Lineup(BaseModel):
    ARS: list[LineupPlayer] = Field(default_factory=list)
    OPP: list[LineupPlayer] = Field(default_factory=list)

    def names(self, team: Literal["att", "def", "ARS", "OPP"], arsenal_attacking: bool = True):
        """Non-blank names for a tracks-table team ('att'/'def') or a lineup key."""
        key = team
        if team in ("att", "def"):
            key = "ARS" if (team == "att") == arsenal_attacking else "OPP"
        return [p.name for p in getattr(self, key) if p.name.strip()]

    def foot_of(self, name: str) -> Foot | None:
        for p in [*self.ARS, *self.OPP]:
            if p.name == name and name:
                return p.foot
        return None


def load_lineup(paths: DataPaths, match_id: str) -> Lineup | None:
    require_in_scope(match_id)
    p = paths.lineup(match_id)
    if not p.exists():
        return None
    return Lineup.model_validate_json(p.read_text(encoding="utf-8"))


def write_lineup_template(
    paths: DataPaths,
    match_id: str,
    ars: list[dict] | None = None,
    opp: list[dict] | None = None,
    n_slots: int = 18,
    overwrite: bool = False,
) -> Path:
    """Write `data/meta/lineups/{match_id}.json` with the given players, padded with blank
    slots up to `n_slots` per team, ready to fill in by hand."""
    require_in_scope(match_id)
    p = paths.lineup(match_id)
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pass overwrite=True to replace it")

    def _side(players: list[dict] | None) -> list[LineupPlayer]:
        out = [LineupPlayer.model_validate(x) for x in (players or [])]
        out += [LineupPlayer() for _ in range(max(0, n_slots - len(out)))]
        return out

    lineup = Lineup(ARS=_side(ars), OPP=_side(opp))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(lineup.model_dump_json(indent=2), encoding="utf-8")
    return p


# ----------------------------------------------------------------------------- edits


def _copy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.attrs = dict(df.attrs)
    return out


def _finish(df: pd.DataFrame, attrs: dict) -> pd.DataFrame:
    df = df.sort_values(["frame", "track_id"], kind="stable").reset_index(drop=True)
    df["track_id"] = df["track_id"].astype(int)
    df.attrs = dict(attrs)
    return df


def _track_ids(df: pd.DataFrame) -> set[int]:
    return set(int(i) for i in df["track_id"].unique()) - {BALL_TRACK_ID}


def _resolve(df: pd.DataFrame, op: dict, key: str, remap: bool) -> int:
    tid = int(op[key])
    anchor = op.get(f"{key}_anchor")
    if remap and anchor is not None:
        frame, x, y = anchor
        rows = df[(df["frame"] == int(frame)) & (df["track_id"] != BALL_TRACK_ID)]
        rows = rows.dropna(subset=["x", "y"])
        if len(rows):
            d = np.hypot(rows["x"].to_numpy() - x, rows["y"].to_numpy() - y)
            i = int(np.argmin(d))
            if d[i] <= ANCHOR_TOL_M:
                return int(rows["track_id"].iloc[i])
    return tid


def _require_track(df: pd.DataFrame, tid: int) -> None:
    if tid == BALL_TRACK_ID:
        raise ValueError("the ball track cannot be edited with this operation")
    if tid not in _track_ids(df):
        raise KeyError(f"track {tid} not in tracks")


def apply_edit(tracks: pd.DataFrame, op: dict, remap: bool = False) -> pd.DataFrame:
    """Apply one edit operation and return a new tracks table (input untouched).

    Raises KeyError if a referenced track does not exist, ValueError for a bad op.
    """
    kind = op.get("op")
    if kind not in OPS:
        raise ValueError(f"unknown edit op {kind!r}; expected one of {OPS}")
    attrs = dict(tracks.attrs)
    df = _copy(tracks)

    if kind == "set_kick":
        frame = int(op["frame"])
        if frame not in set(df["frame"].astype(int)):
            raise KeyError(f"frame {frame} not in tracks")
        df["t"] = np.round((df["frame"].astype(float) - frame) / FPS, 6)
        attrs["kick_frame"] = frame
        return _finish(df, attrs)

    if kind == "merge":
        keep = _resolve(df, op, "keep", remap)
        drop = _resolve(df, op, "drop", remap)
        _require_track(df, keep)
        _require_track(df, drop)
        if keep == drop:
            raise ValueError("cannot merge a track with itself")
        k = df[df["track_id"] == keep]
        d = df[df["track_id"] == drop]
        rest = df[~df["track_id"].isin([keep, drop])]
        # Overlapping frames: keep's row wins unless it has no position there.
        k_vis = set(k.loc[k["x"].notna() & k["y"].notna(), "frame"].astype(int))
        d = d[~d["frame"].isin(k_vis)]
        k = k[~k["frame"].isin(set(d["frame"].astype(int)))]  # only invisible keep rows
        merged = pd.concat([k, d], ignore_index=True)
        ident = k if len(k) else d
        merged["track_id"] = keep
        merged["kind"] = ident["kind"].mode().iat[0]
        merged["team"] = ident["team"].mode().iat[0]
        names = [n for n in (*k["name"].astype(str), *d["name"].astype(str)) if n]
        k_names = [n for n in k["name"].astype(str) if n]
        merged["name"] = (pd.Series(k_names).mode().iat[0] if k_names
                          else pd.Series(names).mode().iat[0] if names else "")
        return _finish(pd.concat([rest, merged], ignore_index=True), attrs)

    tid = _resolve(df, op, "track_id", remap)
    _require_track(df, tid)
    m = df["track_id"] == tid

    if kind == "assign_name":
        df.loc[m, "name"] = str(op.get("name") or "")
    elif kind == "delete":
        df = df[~m]
    elif kind == "set_team":
        team = op["team"]
        if team not in PLAYER_TEAMS:
            raise ValueError(f"team {team!r} must be one of {PLAYER_TEAMS}")
        df.loc[m, "team"] = team
    elif kind == "swap_team":
        cur = set(df.loc[m, "team"])
        if not cur <= {"att", "def"} or len(cur) != 1:
            raise ValueError(f"swap_team needs an att/def track; track {tid} is {sorted(cur)}")
        df.loc[m, "team"] = "def" if cur == {"att"} else "att"
    elif kind == "set_kind":
        k = op["kind"]
        if k not in PLAYER_KINDS:
            raise ValueError(f"kind {k!r} must be one of {PLAYER_KINDS}")
        df.loc[m, "kind"] = k
        if k == "referee":
            df.loc[m, ["team", "name"]] = ["ref", ""]
        elif set(df.loc[m, "team"]) == {"ref"}:
            df.loc[m, "team"] = "unknown"
    return _finish(df, attrs)


def apply_edits(
    tracks: pd.DataFrame, ops: list[dict], remap: bool = False, strict: bool = True
) -> pd.DataFrame:
    """Replay an edit log. With `strict=False` ops that no longer apply (e.g. a track that
    vanished after a vision re-run) are skipped and listed in `attrs['skipped_ops']`."""
    df = _copy(tracks)
    skipped: list[dict] = []
    for op in ops:
        try:
            df = apply_edit(df, op, remap=remap)
        except (KeyError, ValueError):
            if strict:
                raise
            skipped.append(op)
    if not strict:
        df.attrs["skipped_ops"] = skipped
    return df


def _anchor(df: pd.DataFrame, tid: int, frame: int | None) -> list[float] | None:
    rows = df[(df["track_id"] == tid)].dropna(subset=["x", "y"])
    if rows.empty:
        return None
    if frame is not None and (rows["frame"] == frame).any():
        r = rows[rows["frame"] == frame].iloc[0]
    else:
        r = rows.iloc[0]
    return [int(r["frame"]), round(float(r["x"]), 3), round(float(r["y"]), 3)]


def make_op(tracks: pd.DataFrame, op: str, at_frame: int | None = None, **kw: Any) -> dict:
    """Build an op dict with anchors for its track references (taken at `at_frame` if the
    track is visible there, else at its first visible frame)."""
    out: dict[str, Any] = {"op": op, **kw}
    for key in TRACK_KEYS:
        if key in out:
            out[key] = int(out[key])
            a = _anchor(tracks, out[key], at_frame)
            if a is not None:
                out[f"{key}_anchor"] = a
    return out


# ----------------------------------------------------------------------------- frame views


def frame_list(tracks: pd.DataFrame) -> list[int]:
    return sorted(int(f) for f in tracks["frame"].unique())


def t_of_frame(tracks: pd.DataFrame, frame: int) -> float:
    t = tracks.loc[tracks["frame"] == frame, "t"]
    return float(t.iloc[0]) if len(t) else float("nan")


def kick_frame(tracks: pd.DataFrame) -> int:
    """Frame with t closest to 0."""
    ft = tracks.groupby("frame")["t"].first()
    return int(ft.index[np.argmin(np.abs(ft.to_numpy()))])


def rows_at_frame(tracks: pd.DataFrame, frame: int) -> pd.DataFrame:
    """Non-ball tracks at a frame: track_id, kind, team, name, x, y (sorted by team)."""
    r = tracks[(tracks["frame"] == frame) & (tracks["track_id"] != BALL_TRACK_ID)]
    cols = ["track_id", "kind", "team", "name", "x", "y"]
    return r[cols].sort_values(["team", "kind", "track_id"]).reset_index(drop=True)


def track_summary(tracks: pd.DataFrame) -> pd.DataFrame:
    """One row per (non-ball) track: identity and visible frame span."""
    p = tracks[tracks["track_id"] != BALL_TRACK_ID]
    vis = p.dropna(subset=["x", "y"])
    g = p.groupby("track_id")
    out = pd.DataFrame({
        "kind": g["kind"].agg(lambda s: s.mode().iat[0]),
        "team": g["team"].agg(lambda s: s.mode().iat[0]),
        "name": g["name"].agg(lambda s: s.mode().iat[0] if len(s) else ""),
        "first_frame": g["frame"].min(),
        "last_frame": g["frame"].max(),
        "n_visible": vis.groupby("track_id").size(),
    }).fillna({"n_visible": 0})
    out["n_visible"] = out["n_visible"].astype(int)
    return out.reset_index()


def duplicate_names(tracks: pd.DataFrame) -> list[str]:
    """Names assigned to two tracks visible in the same frame (always a labelling error)."""
    r = tracks[(tracks["name"].astype(str) != "") & tracks["x"].notna()]
    c = r.groupby(["frame", "name"])["track_id"].nunique()
    return sorted(set(c[c > 1].index.get_level_values("name")))


def read_video_frame(clip: str | Path, frame: int) -> np.ndarray | None:
    """RGB image of clip frame `frame` (tracks `frame` == clip frame index), or None."""
    import cv2

    cap = cv2.VideoCapture(str(clip))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, img = cap.read()
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else None
    finally:
        cap.release()


def clip_frame_count(clip: str | Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(clip))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    finally:
        cap.release()


# ----------------------------------------------------------------------------- record


class Overrides(BaseModel):
    """Human corrections to the auto-read record. None = keep the automatic value."""

    taker: str | None = None
    taker_foot: Foot | None = None
    delivery: Delivery | None = None
    target_zone: Zone | None = None
    first_contact_name: str | None = None
    first_contact_team: Literal["att", "def", "unknown"] | None = None
    shot: bool | None = None
    goal: bool | None = None
    xg: float | None = Field(default=None, ge=0.0, le=1.0)
    minute: int | None = None
    score_state: int | None = None
    notes: str = ""


@dataclass
class CornerMeta:
    """What the index knows about a corner (defaults for the record)."""

    corner_id: str
    match_id: str
    side: Literal["L", "R"]
    taker: str = ""
    taker_foot: Foot | None = None
    minute: int | None = None
    score_state: int | None = None

    def __post_init__(self) -> None:
        require_in_scope(self.match_id)
        if not self.corner_id.startswith(self.match_id + "_"):
            raise ValueError("corner_id must be '{match_id}_{NN}'")

    @classmethod
    def from_index_row(cls, row: pd.Series | dict) -> CornerMeta:
        def _opt(v):
            return None if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or v == "" else v

        minute = _opt(row.get("minute"))
        return cls(
            corner_id=row["corner_id"],
            match_id=row["match_id"],
            side=row["side"],
            taker=_opt(row.get("taker")) or "",
            taker_foot=_opt(row.get("taker_foot")),
            minute=int(minute) if minute is not None else None,
        )


def _locate(rec: CornerRecord, name: str):
    s = rec.setup
    for p in s.attackers:
        if p.name == name:
            return p, "att", False
    for p in s.defenders:
        if p.name == name:
            return p, "def", False
    if s.gk is not None and s.gk.name == name:
        return s.gk, "def", True
    return None, None, False


def apply_overrides(rec: CornerRecord, ov: Overrides) -> CornerRecord:
    """Return a copy of `rec` with the overrides applied (expected swing recomputed)."""
    d = rec.model_dump()
    if ov.taker is not None:
        d["taker"] = ov.taker
    if ov.taker_foot is not None:
        d["taker_foot"] = ov.taker_foot
    d["expected_swing"] = expected_swing(d["side"], d["taker_foot"])
    if ov.delivery is not None:
        d["delivery"] = ov.delivery
    if ov.target_zone is not None:
        d["target_zone"] = ov.target_zone
    for k in ("minute", "score_state"):
        if getattr(ov, k) is not None:
            d[k] = getattr(ov, k)
    for k in ("shot", "goal", "xg"):
        if getattr(ov, k) is not None:
            d["outcome"][k] = getattr(ov, k)
    if d["outcome"].get("goal"):
        d["outcome"]["shot"] = True

    if ov.first_contact_name is not None or ov.first_contact_team is not None:
        fc = dict(d["first_contact"] or {"team": "unknown"})
        if ov.first_contact_name is not None:
            fc["name"] = ov.first_contact_name
            pos, team, is_gk = _locate(rec, ov.first_contact_name)
            if pos is not None:
                fc.update(team=team, is_gk=is_gk, track_id=pos.track_id)
        if ov.first_contact_team is not None:
            fc["team"] = ov.first_contact_team
        d["first_contact"] = Contact.model_validate(fc).model_dump()
    return CornerRecord.model_validate(d)


def _quality(tracks: pd.DataFrame) -> Quality:
    def _f(k):
        v = tracks.attrs.get(k)
        return float(v) if v is not None and np.isfinite(v) else None

    return Quality(wide_frames=_f("wide_frames"), mean_reproj_px=_f("mean_reproj_px"),
                   manual_ids=True)


def build_labelled_record(
    tracks: pd.DataFrame,
    meta: CornerMeta,
    overrides: Overrides | None = None,
    lineup: Lineup | None = None,
) -> CornerRecord:
    """Edited tracks + index metadata + overrides -> verified CornerRecord.

    Taker foot falls back to the lineup when neither the index nor the overrides give it.
    Raises scope.OutOfScopeError for non-Arteta-Arsenal matches.
    """
    ov = overrides or Overrides()
    rec = build_corner_record(
        tracks,
        meta.corner_id,
        meta.match_id,
        side=meta.side,
        taker_foot=meta.taker_foot,
        taker_name=meta.taker or None,
        minute=meta.minute,
        score_state=meta.score_state,
    )
    if rec.taker_foot is None and lineup is not None:
        foot = lineup.foot_of(ov.taker or rec.taker)
        if foot is not None:
            rec = rec.model_copy(update={"taker_foot": foot})
    rec = apply_overrides(rec, ov)
    return rec.model_copy(update={"quality": _quality(tracks)})


# ----------------------------------------------------------------------------- edit log


class EditLog(BaseModel):
    version: int = EDIT_LOG_VERSION
    corner_id: str
    ops: list[dict[str, Any]] = Field(default_factory=list)
    overrides: Overrides = Field(default_factory=Overrides)
    base: dict[str, Any] = Field(default_factory=dict)  # fingerprint of the vision tracks
    updated: str = ""

    def model_post_init(self, __context) -> None:
        match_id_of(self.corner_id)  # scope guard

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> EditLog:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def tracks_fingerprint(tracks: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_rows": len(tracks),
        "n_tracks": len(_track_ids(tracks)),
        "frames": [int(tracks["frame"].min()), int(tracks["frame"].max())] if len(tracks) else [],
        "kick_frame": int(tracks.attrs.get("kick_frame", kick_frame(tracks))) if len(tracks) else None,
    }


def load_edit_log(paths: DataPaths, corner_id: str) -> EditLog | None:
    p = paths.edits(corner_id)
    return EditLog.load(p) if p.exists() else None


class LabelSession:
    """One corner being labelled: base vision tracks + an ordered op list + overrides."""

    def __init__(
        self,
        meta: CornerMeta,
        base_tracks: pd.DataFrame,
        ops: list[dict] | None = None,
        overrides: Overrides | None = None,
        lineup: Lineup | None = None,
        remap: bool = False,
    ):
        self.meta = meta
        self.base = validate_tracks(_copy(base_tracks))
        self.base.attrs = dict(base_tracks.attrs)
        self.lineup = lineup
        self.overrides = overrides or Overrides()
        self.ops: list[dict] = []
        self.skipped: list[dict] = []
        self._tracks = _copy(self.base)
        for op in ops or []:
            try:
                self._tracks = apply_edit(self._tracks, op, remap=remap)
                self.ops.append(op)
            except (KeyError, ValueError):
                self.skipped.append(op)

    @property
    def tracks(self) -> pd.DataFrame:
        return self._tracks

    def apply(self, op: str | dict, at_frame: int | None = None, **kw: Any) -> pd.DataFrame:
        """Apply an op (dict, or op name + kwargs, anchored at `at_frame`) and log it."""
        o = make_op(self._tracks, op, at_frame, **kw) if isinstance(op, str) else dict(op)
        self._tracks = apply_edit(self._tracks, o)
        self.ops.append(o)
        return self._tracks

    def undo(self) -> dict | None:
        if not self.ops:
            return None
        last = self.ops.pop()
        self._tracks = apply_edits(self.base, self.ops)
        return last

    def reset(self) -> None:
        self.ops = []
        self._tracks = _copy(self.base)

    def record(self) -> CornerRecord:
        return build_labelled_record(self._tracks, self.meta, self.overrides, self.lineup)

    def edit_log(self) -> EditLog:
        return EditLog(
            corner_id=self.meta.corner_id,
            ops=list(self.ops),
            overrides=self.overrides,
            base=tracks_fingerprint(self.base),
            updated=datetime.now(UTC).isoformat(timespec="seconds"),
        )

    def save(self, paths: DataPaths) -> tuple[Path, Path]:
        """Write the edit log and the verified record; returns (edits_path, record_path)."""
        rec = self.record()
        ep = self.edit_log().save(paths.edits(self.meta.corner_id))
        rp = paths.record(self.meta.corner_id)
        rec.save(rp)
        return ep, rp

    @classmethod
    def open(
        cls,
        paths: DataPaths,
        meta: CornerMeta,
        remap: bool = False,
        tracks: pd.DataFrame | None = None,
    ) -> LabelSession:
        """Load tracks (or use `tracks`), the lineup and any saved edit log (replayed
        leniently: ops that no longer apply land in `session.skipped`)."""
        base = tracks if tracks is not None else load_tracks(paths, meta.corner_id)
        if base is None:
            raise FileNotFoundError(f"no tracks for {meta.corner_id}: {paths.tracks(meta.corner_id)}")
        log = load_edit_log(paths, meta.corner_id)
        return cls(
            meta,
            base,
            ops=log.ops if log else None,
            overrides=log.overrides if log else None,
            lineup=load_lineup(paths, meta.match_id),
            remap=remap,
        )


# ----------------------------------------------------------------------------- progress

STATUSES = ("labelled", "unlabelled", "missing_tracks", "missing_clip")


def _is_labelled(paths: DataPaths, corner_id: str) -> bool:
    rp, ep = paths.record(corner_id), paths.edits(corner_id)
    if not (rp.exists() and ep.exists()):
        return False
    try:
        return bool(json.loads(rp.read_text(encoding="utf-8"))["quality"]["manual_ids"])
    except (KeyError, ValueError, TypeError):
        return False


def progress(paths: DataPaths, index: pd.DataFrame | None = None) -> pd.DataFrame:
    """Status of every corner in the index.

    status: labelled (verified record + edit log) > unlabelled (tracks present) >
    missing_tracks (clip but no tracks) > missing_clip (nothing yet).
    Raises scope.OutOfScopeError via `load_index` for out-of-scope matches.
    """
    idx = load_index(paths.index) if index is None else index
    rows = []
    for _, r in idx.iterrows():
        cid, mid = r["corner_id"], r["match_id"]
        has_clip = paths.clip(cid).exists()
        has_tracks = paths.tracks(cid).exists()
        labelled = _is_labelled(paths, cid)
        status = ("labelled" if labelled else "unlabelled" if has_tracks
                  else "missing_tracks" if has_clip else "missing_clip")
        rows.append({
            "corner_id": cid,
            "match_id": mid,
            "opponent": opponent_of(mid),
            "side": r["side"],
            "has_clip": has_clip,
            "has_tracks": has_tracks,
            "has_lineup": paths.lineup(mid).exists(),
            "has_record": paths.record(cid).exists(),
            "labelled": labelled,
            "status": status,
        })
    cols = ["corner_id", "match_id", "opponent", "side", "has_clip", "has_tracks",
            "has_lineup", "has_record", "labelled", "status"]
    return pd.DataFrame(rows, columns=cols)


def progress_summary(prog: pd.DataFrame) -> dict[str, int]:
    counts = prog["status"].value_counts() if len(prog) else pd.Series(dtype=int)
    out = {"total": len(prog)}
    out.update({s: int(counts.get(s, 0)) for s in STATUSES})
    return out


# ----------------------------------------------------------------------------- demo


DEMO_MATCHES = ["2024-11-23_ARS_NFO", "2025-01-15_ARS_TOT", "2025-03-09_MUN_ARS"]
DEMO_FLAVOURS = ["gk_crowd_far_post", "near_post_flick", "short", "edge_recycle",
                 "outswing_pen_spot"]
DEMO_SWITCH_ID = 900


@dataclass
class DemoCorner:
    meta: CornerMeta
    tracks: pd.DataFrame
    truth: dict = field(default_factory=dict)


def make_demo_corner(i: int) -> DemoCorner:
    """Synthetic corner with typical vision mistakes to fix: names blank, one attacker's
    track split by an ID switch half a second after the kick (new id DEMO_SWITCH_ID + i),
    and one defender with team 'unknown'."""
    from setpiece.synthetic import make_corner

    flavour = DEMO_FLAVOURS[i % len(DEMO_FLAVOURS)]
    side = "L" if i % 2 == 0 else "R"
    foot = "R" if i % 3 else "L"
    taker = "Rice" if foot == "R" else "Saka"
    tracks, truth = make_corner(flavour, side=side, taker_name=taker, taker_foot=foot,
                                noise=0.15, seed=i)
    df = tracks.copy()
    truth["names"] = (df[df["name"] != ""].groupby("track_id")["name"].first().to_dict())
    df["name"] = ""
    att = sorted(int(t) for t in df.loc[(df["team"] == "att") & (df["kind"] == "player"),
                                        "track_id"].unique())
    if att:
        victim = att[len(att) // 2]
        m = (df["track_id"] == victim) & (df["t"] > 0.5)
        df.loc[m, "track_id"] = DEMO_SWITCH_ID + i
        truth["id_switch"] = (victim, DEMO_SWITCH_ID + i)
    dfn = sorted(int(t) for t in df.loc[(df["team"] == "def") & (df["kind"] == "player"),
                                        "track_id"].unique())
    if dfn:
        df.loc[df["track_id"] == dfn[0], "team"] = "unknown"
        truth["unknown_team"] = dfn[0]
    df = validate_tracks(df.sort_values(["frame", "track_id"]).reset_index(drop=True))
    df.attrs.update(kick_frame=kick_frame(df), wide_frames=1.0)

    mid = DEMO_MATCHES[i % len(DEMO_MATCHES)]
    meta = CornerMeta(corner_id=f"{mid}_{i + 1:02d}", match_id=mid, side=side,
                      minute=10 + 7 * i)
    return DemoCorner(meta=meta, tracks=df, truth=truth)


def demo_lineup() -> Lineup:
    from setpiece.synthetic import NAMES

    feet = {"Saka": "L", "Martinelli": "R", "Gabriel": "L", "Rice": "R", "Odegaard": "L"}
    return Lineup(
        ARS=[LineupPlayer(name=n, number=None, foot=feet.get(n, "R")) for n in NAMES],
        OPP=[LineupPlayer(name=f"Opp {k}", number=k) for k in range(1, 12)],
    )


def write_demo_dataset(paths: DataPaths, n: int = 5, overwrite: bool = False) -> pd.DataFrame:
    """Materialise `n` demo corners under `paths` (index CSV, tracks parquet, lineups) so
    the labeller runs its normal file-based path before any real clip exists. Existing
    tracks/lineups are kept unless `overwrite`; saved labels are never touched."""
    from setpiece.ingest.index import INDEX_COLUMNS

    rows = []
    for i in range(n):
        dc = make_demo_corner(i)
        m = dc.meta
        tp = paths.tracks(m.corner_id)
        if overwrite or not tp.exists():
            tp.parent.mkdir(parents=True, exist_ok=True)
            dc.tracks.to_parquet(tp, index=False)
        lp = paths.lineup(m.match_id)
        if overwrite or not lp.exists():
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(demo_lineup().model_dump_json(indent=2), encoding="utf-8")
        rows.append({
            "match_id": m.match_id, "corner_no": i + 1, "half": 1 if m.minute < 45 else 2,
            "video_time": "00:00", "video_file": "", "side": m.side, "taker": "",
            "taker_foot": "", "minute": m.minute, "notes": f"demo: {dc.truth['flavour']}",
        })
    paths.index.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=INDEX_COLUMNS).to_csv(paths.index, index=False, lineterminator="\n")
    return load_index(paths.index)


def meta_for(index: pd.DataFrame, corner_id: str) -> CornerMeta:
    row = index.loc[index["corner_id"] == corner_id]
    if row.empty:
        raise KeyError(f"{corner_id} not in corners index")
    return CornerMeta.from_index_row(row.iloc[0])
