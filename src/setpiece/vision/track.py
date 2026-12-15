"""Multi-object tracking (ByteTrack) and short-gap interpolation (CLAUDE.md stage 2).

`supervision` >= 0.27 no longer ships ByteTrack, so this wraps the ByteTrack implementation that
comes with Ultralytics (already a vision dependency) behind a supervision-Detections interface:
`PlayerTracker.update(sv.Detections) -> sv.Detections` with `tracker_id` set.
"""

from __future__ import annotations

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
