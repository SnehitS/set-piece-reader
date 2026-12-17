"""People detection for a crowded box: a general person detector, zoomed in where it matters.

The soccer detector (player / goalkeeper / referee classes) was trained on open play and misses
about a quarter of the people at a corner: the keeper against the net, players behind others and
the taker against the advertising boards. A large COCO person detector finds nearly all of them.
It also finds the crowd, the stewards and the photographers, so it needs the calibration: only
people whose feet are on the pitch count.

`PeopleDetector(frame, H)` looks at the whole frame and, zoomed in, at the goal mouth and the
corner flags (located with the homography). The soccer detector still says who is a referee or
goalkeeper, and finds the ball. Without a homography it is the soccer detector alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import supervision as sv

from setpiece.calib.homography import feet_points, project_points
from setpiece.pitch import PITCH_LENGTH, PITCH_WIDTH
from setpiece.vision.detect import KIND_KEY, FrameDetector, require_weights, resolve_device

Window = tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels

FLAGS = np.array([(x, y) for x in (0.0, PITCH_LENGTH) for y in (0.0, PITCH_WIDTH)])
OFF_PITCH_M = 1.5  # feet this far outside the lines still count (a run carried over the line)
RUN_UP_M = 5.0  # and this close to a flag (the taker steps back behind the line)
GOAL_DEPTH_M = 2.5  # inside the net
GOAL_HALF_WIDTH_M = 4.2


def on_pitch(xy: np.ndarray) -> np.ndarray:
    """Which pitch positions (n, 2) can be a player's: on the pitch, in a goal, or at a flag."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    with np.errstate(invalid="ignore"):
        off_x = np.maximum(-x, x - PITCH_LENGTH)
        off_y = np.maximum(-y, y - PITCH_WIDTH)
        field = (off_x <= OFF_PITCH_M) & (off_y <= OFF_PITCH_M)
        goal = (off_x <= GOAL_DEPTH_M) & (np.abs(y - PITCH_WIDTH / 2) <= GOAL_HALF_WIDTH_M)
        flag = (np.linalg.norm(xy[:, None] - FLAGS[None], axis=-1) <= RUN_UP_M).any(axis=1)
    return field | goal | flag


def zoom_windows(H: np.ndarray, width: int, height: int) -> list[Window]:
    """Image windows around the goal mouths and corner flags in view (H: image -> pitch)."""
    Hi = np.linalg.inv(H)
    centre = project_points(H, np.array([[width / 2, height / 2]]))[0]
    goal_x = PITCH_LENGTH if centre[0] > PITCH_LENGTH / 2 else 0.0
    inward = -1.0 if goal_x else 1.0
    out: list[Window] = []

    def window(pts: np.ndarray, up: float, pad: float) -> None:
        w = Hi @ np.vstack([pts.T, np.ones(len(pts))])
        depth = Hi @ np.append(project_points(H, np.array([[width / 2, height * 0.9]]))[0], 1.0)
        if (np.sign(w[2]) != np.sign(depth[2])).any():  # behind the camera
            return
        uv = (w[:2] / w[2]).T
        x1, y1 = uv.min(axis=0) - (pad, pad + up)
        x2, y2 = uv.max(axis=0) + pad
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x2 - x1 >= 64 and y2 - y1 >= 64:
            out.append((int(x1), int(y1), int(x2), int(y2)))

    k = height / 1080
    ys, xs = (24.0, 34.0, 44.0), (goal_x, goal_x + inward * 8.0)
    window(np.array([(x, y) for x in xs for y in ys]), up=110 * k, pad=40 * k)
    for y in (0.0, PITCH_WIDTH):
        window(np.array([(goal_x, y)]), up=60 * k, pad=110 * k)
    return out


def merge_boxes(xyxy: np.ndarray, conf: np.ndarray, iou: float = 0.7, inside: float = 0.9) -> np.ndarray:
    """Indices kept after removing duplicates, most confident first: boxes that overlap a kept
    one by `iou`, and parts of a body (`inside` of the box lies in a kept one 2x its size)."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    b = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep: list[int] = []
    for i in order:
        if keep:
            k = np.array(keep)
            wh = np.minimum(b[i, 2:], b[k, 2:]) - np.maximum(b[i, :2], b[k, :2])
            inter = np.clip(wh, 0, None).prod(axis=1)
            if (inter / (area[i] + area[k] - inter) >= iou).any():
                continue
            if ((inter / area[i] >= inside) & (area[k] >= 2 * area[i])).any():
                continue
        keep.append(int(i))
    return np.array(keep, dtype=int)


def group_boxes(xyxy: np.ndarray, inside: float = 0.8, cover: float = 0.8) -> np.ndarray:
    """Boxes drawn around two people who also have a box each: two others lie mostly inside and
    span (nearly) the whole box, without being the same person."""
    b = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    lo, hi = np.maximum(b[:, None, :2], b[None, :, :2]), np.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(axis=-1)
    out = np.zeros(len(b), dtype=bool)
    for i in range(len(b)):
        part = [j for j in np.flatnonzero(inter[:, i] >= inside * area) if j != i and area[j] < 0.9 * area[i]]
        for n, j in enumerate(part):
            for k in part[n + 1 :]:
                if inter[j, k] >= 0.5 * min(area[j], area[k]):
                    continue
                u = np.r_[np.minimum(b[j, :2], b[k, :2]), np.maximum(b[j, 2:], b[k, 2:])]
                wh = np.minimum(u[2:], b[i, 2:]) - np.maximum(u[:2], b[i, :2])
                out[i] |= bool(np.clip(wh, 0, None).prod() >= cover * area[i])
    return out


def extend_hidden_feet(xyxy: np.ndarray, min_boxes: int = 8, tol: float = 0.08) -> np.ndarray:
    """Lengthen boxes of people whose legs are hidden behind somebody nearer the camera.

    The detector boxes only what it sees, so a hidden player's "feet" would be his waist, metres
    further from the camera. Head height in the image tells where the feet should be: over one
    frame the bottom of a box is close to linear in its top and x. That line is fitted to the
    people in plain view, and used for boxes whose bottom edge is covered by a nearer person.
    """
    b = np.asarray(xyxy, dtype=float).reshape(-1, 4).copy()
    n = len(b)
    if n < min_boxes:
        return b
    h, cx = b[:, 3] - b[:, 1], (b[:, 0] + b[:, 2]) / 2
    over = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
    half = 0.5 * (b[:, 2] - b[:, 0])[:, None]
    covered = (  # j hides the bottom of i
        (over >= half)
        & (b[None, :, 3] > b[:, None, 3] + 0.1 * h[:, None])
        & (b[None, :, 1] < b[:, None, 3])
    )
    np.fill_diagonal(covered, False)
    hidden = covered.any(axis=1)
    A = np.column_stack([np.ones(n), b[:, 1], cx])
    fit = ~hidden
    for _ in range(5):  # drop people who bend, jump or are cut off
        if fit.sum() < min_boxes - 2:
            return b
        coef, *_ = np.linalg.lstsq(A[fit], b[fit, 3], rcond=None)
        r = b[:, 3] - A @ coef
        mad = np.median(np.abs(r[fit]))
        new = ~hidden & (np.abs(r) <= max(3 * mad, 0.05 * np.median(h)))
        if (new == fit).all():
            break
        fit = new
    expect = A @ coef
    short = hidden & (expect - b[:, 3] > tol * h) & (expect - b[:, 1] <= 2.5 * h)
    b[short, 3] = expect[short]
    return b


def cut_by_window(xyxy: np.ndarray, win: Window, width: int, height: int, tol: float = 2.0) -> np.ndarray:
    """Boxes touching a window edge that is not the image edge: only part of the person is seen."""
    x1, y1, x2, y2 = win
    return (
        ((xyxy[:, 0] <= x1 + tol) & (x1 > 0))
        | ((xyxy[:, 1] <= y1 + tol) & (y1 > 0))
        | ((xyxy[:, 2] >= x2 - tol) & (x2 < width))
        | ((xyxy[:, 3] >= y2 - tol) & (y2 < height))
    )


class PeopleDetector:
    """General person detector + soccer detector, called as `det(frame, H)`."""

    needs_homography = True

    def __init__(
        self,
        soccer: FrameDetector,
        weights: str | Path,
        conf: float = 0.2,
        imgsz: int = 1280,
        zoom: float = 2.0,
        iou: float = 0.7,
        device: str | None = "auto",
        model: Any = None,
    ) -> None:
        if model is None:
            from ultralytics import YOLO

            model = YOLO(str(require_weights(weights, "person detector")))
        self.soccer, self.model = soccer, model
        self.conf, self.imgsz, self.zoom, self.iou = conf, imgsz, zoom, iou
        self.device = resolve_device(device)

    def _persons(self, img: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        r = self.model.predict(
            img, conf=self.conf, iou=self.iou, imgsz=size, classes=[0], device=self.device, verbose=False
        )[0].boxes
        return r.xyxy.cpu().numpy().astype(float), r.conf.cpu().numpy().astype(float)

    def persons(self, frame: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """People standing on the pitch: (boxes, confidences)."""
        h, w = frame.shape[:2]
        boxes, confs = [], []
        for win in [(0, 0, w, h), *zoom_windows(H, w, h)]:
            x1, y1, x2, y2 = win
            whole = win == (0, 0, w, h)
            size = self.imgsz if whole else int(np.ceil(max(x2 - x1, y2 - y1) * self.zoom / 32) * 32)
            b, c = self._persons(frame[y1:y2, x1:x2], size)
            b = b + np.array([x1, y1, x1, y1])
            ok = ~cut_by_window(b, win, w, h)
            boxes.append(b[ok])
            confs.append(c[ok])
        b, c = np.concatenate(boxes), np.concatenate(confs)
        if len(b):
            ok = on_pitch(project_points(H, feet_points(b)))
            b, c = b[ok], c[ok]
        keep = merge_boxes(b, c, self.iou)
        b, c = b[keep], c[keep]
        single = ~group_boxes(b)
        return b[single], c[single]

    def __call__(self, frame: np.ndarray, H: np.ndarray | None = None) -> sv.Detections:
        soccer = self.soccer(frame)
        if H is None:
            return soccer
        b, c = self.persons(frame, H)
        kinds = np.asarray(soccer.data.get(KIND_KEY, np.zeros(0, dtype=str))).astype(str)
        names = label_kinds(b, soccer.xyxy, kinds)
        b = extend_hidden_feet(b)
        people = sv.Detections(xyxy=b.astype(np.float32), confidence=c.astype(np.float32),
                               class_id=np.zeros(len(b), dtype=int), data={KIND_KEY: names})
        ball = soccer[kinds == "ball"]
        if len(ball) == 0:
            return people
        if len(people) == 0:
            return ball
        ball = sv.Detections(xyxy=ball.xyxy.astype(np.float32), confidence=ball.confidence,
                             class_id=np.zeros(len(ball), dtype=int), data={KIND_KEY: np.full(len(ball), "ball")})
        return sv.Detections.merge([people, ball])


def label_kinds(boxes: np.ndarray, soccer_boxes: np.ndarray, soccer_kinds: Sequence[str],
                iou: float = 0.5) -> np.ndarray:
    """Kind of each person box: the soccer detector's, where it has a box on the same person."""
    out = np.full(len(boxes), "player", dtype="<U10")
    is_person = np.asarray(soccer_kinds, dtype=str) != "ball"
    if len(boxes) and is_person.any():
        sb, sk = np.asarray(soccer_boxes, float)[is_person], np.asarray(soccer_kinds, dtype=str)[is_person]
        m = sv.box_iou_batch(np.asarray(boxes, float), sb)
        j = m.argmax(axis=1)
        ok = m[np.arange(len(boxes)), j] >= iou
        out[ok] = sk[j[ok]]
    return out
