"""Calibration check: draw the projected pitch lines and tracked players back onto the video.

This is the "look at it" test from CLAUDE.md section 9. If the drawn lines sit on the real
pitch markings and the dots sit on the players' feet, calibration and projection are right.

    python -m setpiece.viz.overlay <clip.mp4> <tracks.parquet> --side R --attacking-right \
        --out overlay.mp4 [--frame 100 --still frame.jpg]

Homographies are read from `<tracks>.homography.npz`, written by `setpiece.vision.pipeline`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from setpiece.calib.homography import project_points
from setpiece.ingest.clips import iter_frames, video_info
from setpiece.pitch import (
    GOAL_HALF_WIDTH,
    HALF_WIDTH,
    PEN_BOX_DEPTH,
    PEN_BOX_HALF_WIDTH,
    PITCH_LENGTH,
    PITCH_WIDTH,
    SIX_YARD_DEPTH,
    SIX_YARD_HALF_WIDTH,
    Side,
    from_canonical,
    normalise_direction,
)
from setpiece.vision.pipeline import homography_path, load_homographies

TEAM_BGR = {
    "att": (40, 40, 230),
    "def": (240, 240, 240),
    "ref": (30, 30, 30),
    "ball": (0, 220, 255),
    "unknown": (160, 160, 160),
}
LINE_BGR = (255, 0, 255)


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 40) -> np.ndarray:
    a = np.linspace(np.radians(a0), np.radians(a1), n)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def pitch_polylines() -> list[np.ndarray]:
    """Pitch markings as polylines in metres (105 x 68, origin bottom-left)."""
    L, W, c = PITCH_LENGTH, PITCH_WIDTH, HALF_WIDTH
    lines = [
        np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]]),
        np.array([[L / 2, 0], [L / 2, W]]),
        _arc(L / 2, c, 9.15, 0, 360, 80),
    ]
    for gx, s in ((0.0, 1.0), (L, -1.0)):
        for depth, hw in ((PEN_BOX_DEPTH, PEN_BOX_HALF_WIDTH), (SIX_YARD_DEPTH, SIX_YARD_HALF_WIDTH)):
            lines.append(
                np.array(
                    [[gx, c - hw], [gx + s * depth, c - hw], [gx + s * depth, c + hw], [gx, c + hw]]
                )
            )
        spot = gx + s * 11.0
        # penalty arc: the part of the 9.15 m circle outside the box
        half = np.degrees(np.arccos((PEN_BOX_DEPTH - 11.0) / 9.15))
        mid = 0.0 if s > 0 else 180.0
        lines.append(_arc(spot, c, 9.15, mid - half, mid + half))
        lines.append(np.array([[gx, c - GOAL_HALF_WIDTH], [gx, c + GOAL_HALF_WIDTH]]))
    return [ln.astype(float) for ln in lines]


def canonical_to_broadcast(xy: np.ndarray, side: Side, attacking_right: bool) -> np.ndarray:
    """Undo the pipeline's transforms: canonical -> normalised -> broadcast pitch frame."""
    return normalise_direction(from_canonical(xy, side), attacking_right)


def draw_frame(
    frame: np.ndarray,
    H: np.ndarray | None,
    rows: pd.DataFrame | None = None,
    side: Side = "R",
    attacking_right: bool = True,
) -> np.ndarray:
    """Return a copy of `frame` with pitch lines and players drawn using image->pitch `H`."""
    out = frame.copy()
    if H is None:
        cv2.putText(out, "no homography", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return out
    Hinv = np.linalg.inv(H)
    h, w = out.shape[:2]
    for line in pitch_polylines():
        img = project_points(Hinv, line)
        ok = np.isfinite(img).all(axis=1) & (np.abs(img) < 4 * max(w, h)).all(axis=1)
        if ok.sum() >= 2:
            cv2.polylines(out, [img[ok].astype(np.int32)], False, LINE_BGR, 2, cv2.LINE_AA)
    if rows is not None and len(rows):
        rows = rows[rows["x"].notna() & rows["y"].notna()]
        img = project_points(
            Hinv, canonical_to_broadcast(rows[["x", "y"]].to_numpy(float), side, attacking_right)
        )
        for (u, v), (_, r) in zip(img, rows.iterrows()):
            colour = TEAM_BGR.get(r["team"], TEAM_BGR["unknown"])
            radius = 6 if r["kind"] == "ball" else 9
            cv2.circle(out, (int(u), int(v)), radius, colour, -1, cv2.LINE_AA)
            cv2.circle(out, (int(u), int(v)), radius, (0, 0, 0), 1, cv2.LINE_AA)
            if r["kind"] != "ball":
                label = str(r["name"] or r["track_id"])
                cv2.putText(out, label, (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            colour, 1, cv2.LINE_AA)
    return out


def render_overlay(
    clip: str | Path,
    tracks: pd.DataFrame,
    homographies: list,
    side: Side,
    attacking_right: bool,
    out_path: str | Path,
    still_frame: int | None = None,
    still_path: str | Path | None = None,
) -> Path:
    """Write an overlay video (and optionally one still) for a clip and its tracks."""
    fps, _, (w, h) = video_info(clip)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    by_frame = dict(tuple(tracks.groupby("frame")))
    try:
        for i, frame in enumerate(iter_frames(clip)):
            H = homographies[i] if i < len(homographies) else None
            img = draw_frame(frame, H, by_frame.get(i), side, attacking_right)
            writer.write(img)
            if still_frame == i and still_path is not None:
                cv2.imwrite(str(still_path), img)
    finally:
        writer.release()
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Draw projected pitch lines and tracks onto a clip.")
    p.add_argument("clip", type=Path)
    p.add_argument("tracks", type=Path)
    p.add_argument("--side", choices=["L", "R"], default=None, help="default: from the tracks file")
    d = p.add_mutually_exclusive_group()
    d.add_argument("--attacking-right", dest="attacking_right", action="store_true")
    d.add_argument("--attacking-left", dest="attacking_right", action="store_false")
    p.set_defaults(attacking_right=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frame", type=int, default=None, help="also save this frame as a still")
    p.add_argument("--still", type=Path, default=None)
    a = p.parse_args(argv)
    tracks = pd.read_parquet(a.tracks)
    side = a.side or tracks.attrs.get("side")
    right = a.attacking_right if a.attacking_right is not None else tracks.attrs.get("attacking_right")
    if side is None or right is None:
        p.error("tracks file has no side/direction recorded; pass --side and --attacking-right/left")
    Hs = load_homographies(homography_path(a.tracks))
    render_overlay(a.clip, tracks, Hs, side, bool(right), a.out, a.frame, a.still)
    print(f"wrote {a.out}" + (f" and {a.still}" if a.still else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
