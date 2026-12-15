"""Click-to-calibrate tool (OpenCV window). Writes data/labels/{clip}.calib.json.

    python -m setpiece.calib.click data/clips/2025-12-13_ARS_WOL_04.mp4 [--frame 190] [--goal R]

Pick a wide frame of the setup, then click the landmark highlighted in the mini pitch (bottom
left). Skip any you cannot see. Four well-spread points are the minimum; 6+ is better. After
four clicks the fitted pitch lines are drawn live, snapped to the painted lines: if they sit on
the markings, press S.

Keys
    left click   place the highlighted landmark          right click   remove nearest point
    N / space    skip this landmark                      B             back to previous landmark
    A / D        frame -1 / +1                           Z / C         frame -10 / +10
    G            switch goal (left / right of image)     R             toggle line snapping
    S            save and quit                           Q / Esc       quit without saving

One anchor frame covers its whole camera shot; to cover another shot of the same clip, run
the tool again on a frame of that shot (anchors are added to the same file).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from setpiece.calib.homography import estimate_homography, project_points
from setpiece.calib.lines import pitch_polylines, refine_homography
from setpiece.calib.manual import (
    CORNER_ORDER_L,
    CORNER_ORDER_R,
    LANDMARKS,
    Anchor,
    ManualCalibration,
    calib_path,
    read_frames,
)
from setpiece.pitch import PITCH_LENGTH, PITCH_WIDTH

MAX_W = 1600
KEY_ESC = 27


def _mini_pitch(goal: str, current: str | None, done: set[str], sx: float = 4.0) -> np.ndarray:
    """Sketch of the attacked end seen from the pitch, goal at the top, current landmark circled.

    Looking at the right-hand goal the far touchline is on the left, as in the broadcast image;
    looking at the left-hand goal it is on the right.
    """
    depth, pad = 22.0, 6

    def to_px(p: np.ndarray) -> np.ndarray:
        q = np.asarray(p, float).reshape(-1, 2)
        if goal == "R":
            u, v = PITCH_WIDTH - q[:, 1], PITCH_LENGTH - q[:, 0]
        else:
            u, v = q[:, 1], q[:, 0]
        return np.c_[u * sx + pad, v * sx + pad].astype(np.int32)

    w, h = int(PITCH_WIDTH * sx) + 2 * pad, int(depth * sx) + 2 * pad + 14
    img = np.full((h, w, 3), (40, 110, 40), np.uint8)
    for line in pitch_polylines():
        p = to_px(line)
        cv2.polylines(img, [p], False, (230, 230, 230), 1, cv2.LINE_AA)
    for name, xy in LANDMARKS.items():
        if name.startswith(goal + "_"):
            (u, v), = to_px(xy)
            cv2.circle(img, (int(u), int(v)), 3, (0, 220, 0) if name in done else (150, 150, 150), -1)
    if current:
        (u, v), = to_px(LANDMARKS[current])
        cv2.circle(img, (int(u), int(v)), 8, (0, 255, 255), 2)
    left, right = ("far", "near (camera)") if goal == "R" else ("near (camera)", "far")
    cv2.putText(img, left, (4, h - 4), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(right, 0, 0.4, 1)
    cv2.putText(img, right, (w - tw - 4, h - 4), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class Clicker:
    def __init__(self, clip: Path, frames: list[np.ndarray], frame: int, goal: str,
                 calib: ManualCalibration) -> None:
        self.clip, self.frames, self.calib = clip, frames, calib
        self.i = int(np.clip(frame, 0, len(frames) - 1))
        self.goal = goal
        self.order = CORNER_ORDER_R if goal == "R" else CORNER_ORDER_L
        self.k = 0
        self.points: dict[str, tuple[float, float]] = {}
        self.snap = True
        self.scale = min(1.0, MAX_W / frames[0].shape[1])
        self._H: np.ndarray | None = None
        self._dirty = True
        existing = next((a for a in calib.anchors if a.frame == self.i), None)
        if existing:
            self.points = dict(existing.points)

    @property
    def current(self) -> str | None:
        return self.order[self.k] if self.k < len(self.order) else None

    def set_goal(self, goal: str) -> None:
        self.goal = goal
        self.order = CORNER_ORDER_R if goal == "R" else CORNER_ORDER_L
        self.k = 0

    def fit(self) -> np.ndarray | None:
        if not self._dirty:
            return self._H
        self._dirty = False
        self._H = None
        if len(self.points) < 4:
            return None
        anchor = Anchor(self.i, self.points)
        img, pitch = anchor.arrays()
        f = estimate_homography(img, pitch, 2.0)
        if f is None:
            return None
        H = f.H
        if self.snap:
            H = refine_homography(H, self.frames[self.i], anchors=(img, pitch)).H
        self._H = H
        return H

    def on_mouse(self, event: int, x: int, y: int, flags: int, _: object) -> None:
        u, v = x / self.scale, y / self.scale
        if event == cv2.EVENT_LBUTTONDOWN and self.current:
            self.points[self.current] = (u, v)
            self.k += 1
            self._dirty = True
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            name = min(self.points, key=lambda n: np.hypot(self.points[n][0] - u, self.points[n][1] - v))
            del self.points[name]
            self._dirty = True

    def render(self) -> np.ndarray:
        img = self.frames[self.i].copy()
        H = self.fit()
        if H is not None:
            Hinv = np.linalg.inv(H)
            h, w = img.shape[:2]
            for line in pitch_polylines():
                p = project_points(Hinv, line)
                ok = np.isfinite(p).all(axis=1) & (np.abs(p) < 4 * max(w, h)).all(axis=1)
                if ok.sum() >= 2:
                    cv2.polylines(img, [p[ok].astype(np.int32)], False, (255, 0, 255), 2, cv2.LINE_AA)
        for name, (u, v) in self.points.items():
            cv2.circle(img, (int(u), int(v)), 6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, name, (int(u) + 8, int(v) - 8), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        mini = _mini_pitch(self.goal, self.current, set(self.points))
        mh, mw = mini.shape[:2]
        img[-mh - 10 : -10, 10 : 10 + mw] = mini
        status = (
            f"frame {self.i}/{len(self.frames) - 1}  goal {self.goal}  "
            f"click: {self.current or '(all done)'}  points {len(self.points)}"
            f"  snap {'on' if self.snap else 'off'}  [S]ave [Q]uit"
        )
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(img, status, (8, 21), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def change_frame(self, d: int) -> None:
        j = int(np.clip(self.i + d, 0, len(self.frames) - 1))
        if j != self.i:
            self.i, self._dirty = j, True  # points stay: adjust them if the camera moved

    def run(self) -> bool:
        win = f"calibrate {self.clip.name}"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        while True:
            cv2.imshow(win, self.render())
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), KEY_ESC):
                cv2.destroyAllWindows()
                return False
            if key == ord("s"):
                if len(self.points) < 4:
                    print("need at least 4 points before saving")
                    continue
                cv2.destroyAllWindows()
                return True
            actions = {
                ord("n"): lambda: setattr(self, "k", min(self.k + 1, len(self.order))),
                ord(" "): lambda: setattr(self, "k", min(self.k + 1, len(self.order))),
                ord("b"): lambda: setattr(self, "k", max(self.k - 1, 0)),
                ord("a"): lambda: self.change_frame(-1),
                ord("d"): lambda: self.change_frame(1),
                ord("z"): lambda: self.change_frame(-10),
                ord("c"): lambda: self.change_frame(10),
                ord("g"): lambda: self.set_goal("L" if self.goal == "R" else "R"),
            }
            if key == ord("r"):
                self.snap, self._dirty = not self.snap, True
            elif key in actions:
                actions[key]()

    def anchor(self) -> Anchor:
        return Anchor(self.i, dict(self.points))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Hand-calibrate a corner clip by clicking landmarks.")
    p.add_argument("clip", type=Path)
    p.add_argument("--frame", type=int, default=None, help="start frame (default: ~0.5 s before the kick)")
    p.add_argument("--goal", choices=["L", "R"], default="R", help="goal at the left/right of the image")
    p.add_argument("--out", type=Path, default=None, help="default data/labels/{clip}.calib.json")
    a = p.parse_args(argv)
    out = a.out or calib_path(a.clip)
    calib = ManualCalibration.load(out) if out.exists() else ManualCalibration(a.clip.stem)
    frames = read_frames(a.clip)
    if not frames:
        print(f"error: no frames in {a.clip}", file=sys.stderr)
        return 1
    start = a.frame if a.frame is not None else min(len(frames) - 1, int(7.5 * 25))
    c = Clicker(a.clip, frames, start, a.goal, calib)
    if not c.run():
        print("not saved")
        return 0
    anchor = c.anchor()
    calib.anchors = [x for x in calib.anchors if x.frame != anchor.frame] + [anchor]
    calib.save(out)
    print(f"saved {len(anchor.points)} landmarks on frame {anchor.frame} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
