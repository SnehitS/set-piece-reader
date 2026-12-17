"""Second pass over a tracked clip: put the ball's 3D flight (`vision.flight`) into the tracks.

It runs after tracking because it needs the kick frame and the players. From the kick to the first
touch the ball rows become the fitted path: true pitch metres with height `z`, where a ground
homography puts a ball in the air metres off. `attrs["flight"]` says what it touched.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from setpiece.calib.camera import camera_from_homography
from setpiece.calib.manual import camera_motion
from setpiece.ingest.clips import iter_frames
from setpiece.pitch import CANONICAL_FLAG, from_canonical, normalise_direction, to_canonical
from setpiece.schema import BALL_TRACK_ID
from setpiece.vision.flight import (
    BALL_M,
    FLIGHT,
    Flight,
    Touch,
    find_turn,
    fit_flight,
    motion_candidates,
    resolve_contact,
)

BOX_COLUMNS = ["box_x1", "box_y1", "box_x2", "box_y2"]  # people's boxes in clip pixels (ball: NaN)
AFTER = 20  # frames looked at past the longest flight, for the turn after the touch
APART = 2  # a frame is compared with the ones this far before and after it


def add_flight(df: pd.DataFrame, clip: str | Path, Hs: list, fps: float = 25.0) -> pd.DataFrame:
    """`df` with the ball's flight written in, or unchanged (with a warning) if none is found.

    `Hs`: image -> broadcast pitch homography per frame, None outside the corner's camera shot.
    """
    side, right, kick = df.attrs["side"], df.attrs["attacking_right"], df.attrs["kick_frame"]
    start = tuple(_to_broadcast(np.array([CANONICAL_FLAG]), side, right)[0])
    frames = _read(clip, kick - APART, kick + round(FLIGHT["max_s"] * fps) + AFTER + APART)
    if not frames:
        warnings.warn("ball flight: the clip has no frames after the kick")
        return df
    height, width = next(iter(frames.values())).shape[:2]
    scale = height / 1080
    cams = {f: camera_from_homography(Hs[f], width, height) for f in frames if f < len(Hs) and Hs[f] is not None}
    cams = {f: c for f, c in cams.items() if c is not None}
    cands = _candidates(frames, cams, start)
    flight = fit_flight(cams, cands, kick, start, fps, scale)
    if flight is None:
        warnings.warn("ball flight not found; keeping the detected ball")
        return df
    turn = find_turn(flight, cams, cands, kick, start, fps, scale)
    people = df[df["kind"].isin(["player", "goalkeeper"])].dropna(subset=["x", "y", *BOX_COLUMNS])
    players: dict[int, dict[int, tuple]] = {}
    xy = _to_broadcast(people[["x", "y"]].to_numpy(float), side, right)
    for f, tid, at, box in zip(people["frame"], people["track_id"], xy, people[BOX_COLUMNS].to_numpy(float)):
        players.setdefault(int(f), {})[int(tid)] = (*at, *box)
    keepers = {int(t) for t in people.loc[people["kind"] == "goalkeeper", "track_id"].unique()}
    ended = resolve_contact(
        flight, cams, players, kick, start, keepers, fps=fps, scale=scale, turn=turn[0] if turn else None
    )
    if ended is None:
        warnings.warn("ball flight found, but nothing it can have touched; keeping the detected ball")
        return df
    return write_flight(df, *ended, fps)


def write_flight(df: pd.DataFrame, flight: Flight, touch: Touch, fps: float = 25.0) -> pd.DataFrame:
    """Replace the ball rows between the kick and the touch by the fitted path."""
    side, right, kick = df.attrs["side"], df.attrs["attacking_right"], df.attrs["kick_frame"]
    xy = _to_canonical(flight.xyz[:, :2], side, right)
    ball = pd.DataFrame({
        "frame": flight.frames, "t": (flight.frames - kick) / fps, "track_id": BALL_TRACK_ID,
        "kind": "ball", "team": "ball", "name": "", "x": xy[:, 0], "y": xy[:, 1], "z": flight.xyz[:, 2],
        "conf": flight.hit.astype(float), "interpolated": ~flight.hit,
    })
    old = (df["kind"] == "ball") & df["frame"].between(kick + 1, touch.frame)
    out = pd.concat([df[~old], ball], ignore_index=True).sort_values(["frame", "track_id"], kind="stable")
    out = out.reset_index(drop=True)
    x, y = _to_canonical(touch.xyz[None, :2], side, right)[0]
    things: list[tuple[str, int | None, float]] = [(touch.kind, touch.track_id, touch.share), *touch.others]
    summary: dict[str, Any] = {
        "touch_frame": int(touch.frame),
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "z": round(float(touch.xyz[2]), 2),
        # what it may have touched, likeliest first; teams and names are looked up in the tracks
        "touched": [
            {"kind": k, "track_id": None if i is None else int(i), "share": round(float(w), 3)}
            for k, i, w in things
        ],
        "kick_speed": round(flight.speed, 1),
        "apex": round(flight.apex, 2),
        "seen": round(float(flight.hit.mean()), 3),
        "rms_px": round(flight.rms_px, 2),
    }
    out.attrs = {**df.attrs, "flight": summary}
    return out


def _to_broadcast(xy: np.ndarray, side: str, attacking_right: bool) -> np.ndarray:
    return normalise_direction(from_canonical(xy, side), attacking_right)  # turning twice = not at all


def _to_canonical(xy: np.ndarray, side: str, attacking_right: bool) -> np.ndarray:
    return to_canonical(normalise_direction(xy, attacking_right), side)


def _read(clip: str | Path, first: int, last: int) -> dict[int, np.ndarray]:
    out = {}
    for i, frame in enumerate(iter_frames(clip)):
        if i > last:
            break
        if i >= first:
            out[i] = frame
    return out


def _candidates(frames: dict[int, np.ndarray], cams: dict, start: tuple[float, float]) -> dict[int, np.ndarray]:
    """Moving things the size of a ball in every calibrated frame."""
    grey = {f: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for f, img in frames.items()}
    step = {f: camera_motion(grey[f], grey[f + 1]) for f in frames if f + 1 in frames and f in cams and f + 1 in cams}
    out = {}
    for f, cam in cams.items():
        near = [step.get(f + k) for k in range(-APART, APART)]
        if any(M is None for M in near):
            continue
        before = near[1] @ near[0]
        after = np.linalg.inv(near[3] @ near[2])
        size = cam.f * BALL_M / float(cam.depth(np.array([[*start, 0.0]]))[0])
        out[f] = motion_candidates(frames[f - APART], frames[f], frames[f + APART], (before, after), size)
    return out
