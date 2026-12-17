"""Multi-object tracking and short-gap interpolation (CLAUDE.md stage 2).

`track_people` is used when the clip is calibrated: it follows heads, with the camera's movement
taken out, and does not join people in different shirts. ByteTrack (below), which only looks at
box overlap, hops between players in a crowded box; it is the fallback without calibration.

`supervision` >= 0.27 no longer ships ByteTrack, so this wraps the ByteTrack implementation that
comes with Ultralytics (already a vision dependency) behind a supervision-Detections interface:
`PlayerTracker.update(sv.Detections) -> sv.Detections` with `tracker_id` set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import pandas as pd
import supervision as sv


class _Boxes:
    """Minimal Results-like view of sv.Detections for Ultralytics' BYTETracker."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)  # class-agnostic association

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> _Boxes:
        return _Boxes(self.xyxy[idx], self.conf[idx])


class PlayerTracker:
    """ByteTrack over people detections (players, goalkeepers, referees)."""

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 50,
        minimum_matching_threshold: float = 0.8,
        frame_rate: float = 25.0,
    ) -> None:
        self._args = SimpleNamespace(
            track_high_thresh=track_activation_threshold,
            track_low_thresh=0.1,
            new_track_thresh=track_activation_threshold,
            track_buffer=int(lost_track_buffer * frame_rate / 30.0),  # BYTETracker assumes 30 fps
            match_thresh=minimum_matching_threshold,
            fuse_score=True,
        )
        self._next_offset = 0
        self.reset()

    def reset(self) -> None:
        """Start fresh (e.g. after a shot cut). New ids never reuse old ones."""
        from ultralytics.trackers.byte_tracker import BYTETracker

        if hasattr(self, "_tracker"):
            self._next_offset = self._max_id
        self._tracker = BYTETracker(self._args)
        self._max_id = self._next_offset

    def update(self, dets: sv.Detections) -> sv.Detections:
        """Return the detections that belong to an active track, with `tracker_id` set."""
        conf = dets.confidence if dets.confidence is not None else np.ones(len(dets))
        out = self._tracker.update(_Boxes(dets.xyxy, conf))
        if len(out) == 0:
            tracked = dets[np.zeros(len(dets), dtype=bool)]
            tracked.tracker_id = np.zeros(0, dtype=int)
            return tracked
        out = np.asarray(out)
        idx = out[:, 7].astype(int)
        ids = out[:, 4].astype(int) + self._next_offset
        tracked = dets[idx]
        tracked.xyxy = out[:, :4].astype(np.float32)  # Kalman-filtered boxes
        tracked.tracker_id = ids
        self._max_id = max(self._max_id, int(ids.max()))
        return tracked


def torso_visible(boxes: np.ndarray) -> np.ndarray:
    """Share of each box's shirt region not covered by a person nearer the camera (lower feet)."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    t = np.column_stack([b[:, 0] + 0.2 * w, b[:, 1] + 0.15 * h, b[:, 2] - 0.2 * w, b[:, 1] + 0.5 * h])
    lo, hi = np.maximum(t[:, None, :2], b[None, :, :2]), np.minimum(t[:, None, 2:], b[None, :, 2:])
    cover = np.clip(hi - lo, 0, None).prod(axis=-1) / np.maximum((t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1]), 1e-9)
    cover[b[None, :, 3] <= b[:, None, 3]] = 0  # only people in front
    return 1 - cover.max(axis=1, initial=0)


TRACKING = {
    "max_gap": 25,  # frames a lost person is remembered
    "gate": 0.45,  # largest head movement off the prediction in one frame, in body heights
    "gate_growth": 0.06,  # added per frame of a gap
    "max_gate": 1.2,
    "look": 1.0,  # weight of the shirt colour distance (0 = same histogram, 2 = disjoint)
    "max_look": 0.9,  # never join shirts further apart than this (two teams: about 1.2)
    "clean": 0.6,  # shirt visible at least this much: its colour can be trusted
    "start_conf": 0.35,  # weaker detections may continue a track but not start one
    "min_length": 5,  # shorter tracks are dropped
}


def track_people(
    frames: np.ndarray,
    boxes: np.ndarray,
    conf: np.ndarray,
    looks: np.ndarray,
    Hs: Sequence[np.ndarray | None],
    shots: np.ndarray,
    cfg: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Track ids (from 1; -1 = dropped) for person detections of a calibrated clip.

    `frames` (n,), `boxes` (n, 4) and `conf` (n,) list all detections; `looks` (n, k) are unit
    shirt-colour features (`team.colour_feature`); `Hs` maps each frame's image to the pitch and
    `shots` gives its camera shot (tracks end at a cut).

    Each frame's people are assigned to the known ones at once (Hungarian). A person is expected
    where his head was, moved with the camera and his own velocity. Heads are used because legs
    disappear behind others; distances are measured in body heights.
    """
    from scipy.optimize import linear_sum_assignment

    c = {**TRACKING, **(cfg or {})}
    n = len(frames)
    ids = np.full(n, -1, dtype=int)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    heads = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1]])
    height = boxes[:, 3] - boxes[:, 1]
    live: list[dict] = []
    next_id, last_f, warp = 1, None, None
    for f in np.unique(frames):
        idx = np.flatnonzero(frames == f)
        clean = torso_visible(boxes[idx]) >= c["clean"]
        if last_f is None or shots[f] != shots[last_f] or Hs[f] is None or Hs[last_f] is None:
            live = []
        else:
            warp = np.linalg.inv(Hs[f]) @ Hs[last_f]  # image of the last frame -> this one
            for t in live:
                steps = f - last_f
                a = np.append(t["head"], 1.0) @ warp.T
                t["head"] = a[:2] / a[2] + t["v"] * steps
                t["v"] = t["v"] * (1.0 if t["gap"] == 0 else 0.85)
                t["gap"] += steps
            live = [t for t in live if t["gap"] <= c["max_gap"]]
        used: set[int] = set()
        if live and len(idx):
            H = np.array([t["h"] for t in live])[:, None]
            gap = np.array([t["gap"] for t in live])[:, None]
            d = np.linalg.norm(np.array([t["head"] for t in live])[:, None] - heads[idx][None], axis=-1) / H
            gate = np.minimum(c["gate"] + c["gate_growth"] * (gap - 1), c["max_gate"])
            look = ((np.array([t["look"] for t in live])[:, None] - looks[idx][None]) ** 2).sum(-1)
            both = np.array([t["clean"] for t in live])[:, None] & clean[None]
            size = np.abs(np.log(height[idx][None] / H))
            cost = d / gate + np.where(both, c["look"] * look, 0.3 * c["look"]) + 0.5 * size + 0.03 * gap
            cost[(d > gate) | (both & (look > c["max_look"]))] = 1e3
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] >= 1e3:
                    continue
                t, k = live[a], idx[b]
                move = (heads[k] - t["head"]) / t["gap"]  # what the prediction missed, per frame
                t["v"] = np.clip(t["v"] + 0.3 * move, -0.15 * t["h"], 0.15 * t["h"])
                t["head"], t["gap"] = heads[k].copy(), 0
                t["h"] += 0.2 * (height[k] - t["h"])
                if clean[b]:
                    t["look"] = looks[k] if not t["clean"] else 0.9 * t["look"] + 0.1 * looks[k]
                    t["clean"] = True
                ids[k] = t["id"]
                used.add(int(k))
        for b, k in enumerate(idx):
            if int(k) not in used and conf[k] >= c["start_conf"]:
                live.append({"id": next_id, "head": heads[k].copy(), "v": np.zeros(2), "gap": 0,
                             "h": height[k], "look": looks[k], "clean": bool(clean[b])})
                ids[k] = next_id
                next_id += 1
        last_f = f
    found, counts = np.unique(ids[ids > 0], return_counts=True)
    ids[np.isin(ids, found[counts < c["min_length"]])] = -1
    return ids


def interpolate_tracks(
    df: pd.DataFrame,
    max_gap: int = 10,
    cols: tuple[str, ...] = ("x", "y"),
    frame_col: str = "frame",
    id_col: str = "track_id",
) -> pd.DataFrame:
    """Linearly fill gaps of at most `max_gap` missing frames inside each track.

    Inserted rows copy the non-interpolated columns from the previous observed row and get
    `interpolated=True`. Longer gaps are left missing (not visible, CLAUDE.md hard problem 3).
    """
    if df.empty:
        return df.assign(interpolated=pd.Series(dtype=bool))
    parts = []
    for _, g in df.sort_values([id_col, frame_col]).groupby(id_col, sort=False):
        g = g.assign(interpolated=False)
        frames = g[frame_col].to_numpy()
        gaps = np.diff(frames) - 1
        new_rows = []
        for k in np.flatnonzero((gaps > 0) & (gaps <= max_gap)):
            a, b = g.iloc[k], g.iloc[k + 1]
            for f in range(int(frames[k]) + 1, int(frames[k + 1])):
                w = (f - frames[k]) / (frames[k + 1] - frames[k])
                row = a.copy()
                row[frame_col] = f
                for c in cols:
                    row[c] = (1 - w) * a[c] + w * b[c]
                row["interpolated"] = True
                new_rows.append(row)
        if new_rows:
            g = pd.concat([g, pd.DataFrame(new_rows)], ignore_index=True)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True).sort_values([frame_col, id_col], kind="stable")
    out[frame_col] = out[frame_col].astype(int)
    return out.reset_index(drop=True)


def drop_doubles(
    df: pd.DataFrame,
    box: tuple[str, str, str, str] = ("box_x1", "box_y1", "box_x2", "box_y2"),
    iou: float = 0.65,
    iou_filled: float = 0.55,
    head: float = 0.2,
) -> pd.DataFrame:
    """Remove second copies of one person in a frame.

    Two boxes are the same person if they overlap by `iou` (`iou_filled` if one of them was filled
    in by interpolation) and their heads (top centres) are within `head` body heights: people
    standing in front of each other differ in one or the other.
    The copy that goes is the one filled in by interpolation, else the one of the shorter track.
    """
    if df.empty:
        return df
    length = df.groupby("track_id")["frame"].transform("size").to_numpy()
    filled = df["interpolated"].to_numpy(bool) if "interpolated" in df else np.zeros(len(df), bool)
    boxes = df[list(box)].to_numpy(float)
    drop = np.zeros(len(df), dtype=bool)
    for idx in df.groupby("frame").indices.values():
        idx = idx[np.isfinite(boxes[idx]).all(axis=1)]
        # best copies first: seen before filled in, then the longer track
        idx = idx[np.lexsort((-length[idx], filled[idx]))]
        b = boxes[idx]
        m = sv.box_iou_batch(b, b)
        h = np.minimum.outer(b[:, 3] - b[:, 1], b[:, 3] - b[:, 1])
        top = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 1]])
        near = np.linalg.norm(top[:, None] - top[None], axis=-1) <= head * h
        kept: list[int] = []
        for i in range(len(idx)):
            limit = [iou_filled if filled[idx[i]] or filled[idx[k]] else iou for k in kept]
            if any(m[i, k] >= lim and near[i, k] for k, lim in zip(kept, limit)):
                drop[idx[i]] = True
            else:
                kept.append(i)
    return df[~drop]


def stitch_tracks(
    df: pd.DataFrame,
    fps: float = 25.0,
    max_gap_s: float = 1.0,
    base_m: float = 1.0,
    max_speed: float = 8.0,
    keys: tuple[str, ...] = ("kind", "team"),
    skip_kinds: tuple[str, ...] = ("ball",),
) -> pd.DataFrame:
    """Join track fragments of the same person (ID switches in a crowded box).

    Track B continues track A if they share `keys` (kind and team), B starts after A ends
    (gap at most `max_gap_s`) and B's first position is within `base_m + max_speed * gap` of
    A's last one (pitch metres). The closest pairs, relative to that allowance, are joined
    first; each track gets at most one predecessor and one successor, so the joined track
    never has two rows in one frame. Returns `df` with the joined ids (the earliest id wins).
    """
    if df.empty:
        return df
    vis = df[~df["kind"].isin(skip_kinds)].dropna(subset=["x", "y"]).sort_values("frame")
    info = {}
    for tid, g in vis.groupby("track_id"):
        info[tid] = {
            "key": tuple(g[k].mode().iloc[0] for k in keys),
            "start": int(g["frame"].iloc[0]),
            "end": int(g["frame"].iloc[-1]),
            "first": g[["x", "y"]].iloc[:3].median().to_numpy(float),
            "last": g[["x", "y"]].iloc[-3:].median().to_numpy(float),
        }
    max_gap = max_gap_s * fps
    pairs = []
    for a, A in info.items():
        for b, B in info.items():
            gap = B["start"] - A["end"]
            if a == b or A["key"] != B["key"] or not (0 < gap <= max_gap):
                continue
            allow = base_m + max_speed * gap / fps
            d = float(np.hypot(*(B["first"] - A["last"])))
            if d <= allow:
                pairs.append((d / allow, a, b))
    nxt, prv = {}, {}
    for _, a, b in sorted(pairs):
        if a not in nxt and b not in prv:
            nxt[a], prv[b] = b, a
    root = {}
    for tid in info:
        r = tid
        while r in prv:
            r = prv[r]
        root[tid] = r
    out = df.copy()
    out["track_id"] = out["track_id"].map(lambda t: root.get(t, t))
    return out
