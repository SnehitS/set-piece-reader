"""Pitch line markings: the model in metres, line pixels in the image, and homography refinement.

`refine_homography` nudges an image -> pitch homography so the projected pitch markings sit on
the white line pixels of the frame (iterative closest line, robust least squares on a distance
transform). It turns a rough homography (a few hand clicks, or one carried over from the
previous frame) into an accurate one, and reports how well the lines agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from setpiece.calib.homography import project_points
from setpiece.ingest.shots import GRASS_HUE, GRASS_MIN_SAT, GRASS_MIN_VAL
from setpiece.pitch import (
    GOAL_HALF_WIDTH,
    HALF_WIDTH,
    PEN_BOX_DEPTH,
    PEN_BOX_HALF_WIDTH,
    PITCH_LENGTH,
    PITCH_WIDTH,
    SIX_YARD_DEPTH,
    SIX_YARD_HALF_WIDTH,
)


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


def sample_pitch_lines(step_m: float = 0.5) -> np.ndarray:
    """(N, 2) points every `step_m` metres along all pitch markings (goal mouth excluded:
    it is the goal line itself, already in the outline)."""
    pts = []
    for line in pitch_polylines()[:-1]:
        for a, b in zip(line[:-1], line[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_m)) + 1)
            pts.append(np.linspace(a, b, n, endpoint=False))
    return np.unique(np.round(np.vstack(pts), 3), axis=0)


def grass_mask(frame: np.ndarray) -> np.ndarray:
    """Bool mask of the playing surface: grass pixels, with lines and players filled in."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = ((h >= GRASS_HUE[0]) & (h <= GRASS_HUE[1]) & (s >= GRASS_MIN_SAT) & (v >= GRASS_MIN_VAL))
    g = g.astype(np.uint8)
    k = max(3, frame.shape[1] // 60) | 1  # ~32 px at 1080p: closes lines and most players
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return g.astype(bool)


def line_mask(frame: np.ndarray) -> np.ndarray:
    """Bool mask of white pitch-marking pixels (thin, bright, unsaturated, on the grass)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = max(5, frame.shape[1] // 128) | 1  # wider than a line at 1080p (~15 px)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bright = tophat > 25
    pale = hsv[..., 1] < 110
    pitch = cv2.erode(grass_mask(frame).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return bright & pale & pitch


def skeleton(mask: np.ndarray) -> np.ndarray:
    """Morphological skeleton: the centreline of each painted line (1-2 px wide)."""
    img = mask.astype(np.uint8)
    out = np.zeros_like(img)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(64):
        if not img.any():
            break
        eroded = cv2.erode(img, k)
        out |= img & ~cv2.dilate(eroded, k)
        img = eroded
    return out.astype(bool)


@dataclass
class LineFit:
    H: np.ndarray  # image -> pitch
    median_px: float  # median distance of projected marking samples to the nearest line pixel
    inlier_frac: float  # fraction of visible marking samples within `inlier_px`
    n_visible: int  # marking samples that project onto the visible pitch


def _params_to_Hinv(p: np.ndarray) -> np.ndarray:
    return np.append(p, 1.0).reshape(3, 3)


def line_fit_stats(
    H: np.ndarray, dist: np.ndarray, pitch: np.ndarray, samples: np.ndarray, inlier_px: float
) -> tuple[float, float, int, np.ndarray]:
    h, w = dist.shape
    img = project_points(np.linalg.inv(H), samples)
    ok = np.isfinite(img).all(axis=1)
    ok &= (img[:, 0] >= 0) & (img[:, 0] < w - 1) & (img[:, 1] >= 0) & (img[:, 1] < h - 1)
    idx = np.flatnonzero(ok)
    if len(idx):
        on = pitch[img[idx, 1].astype(int), img[idx, 0].astype(int)]
        idx = idx[on]
    if len(idx) == 0:
        return float("inf"), 0.0, 0, idx
    d = map_coordinates(dist, [img[idx, 1], img[idx, 0]], order=1)
    return float(np.median(d)), float((d <= inlier_px).mean()), len(idx), idx


def refine_homography(
    H: np.ndarray,
    frame: np.ndarray | None = None,
    *,
    lines: np.ndarray | None = None,
    pitch: np.ndarray | None = None,
    anchors: tuple[np.ndarray, np.ndarray] | None = None,
    anchor_weight: float = 0.3,
    search_px: float = 25.0,
    inlier_px: float = 3.0,
    iterations: int = 3,
    step_m: float = 0.5,
) -> LineFit:
    """Refine image -> pitch `H` so projected pitch markings land on detected line pixels.

    `anchors` = (image_pts, pitch_pts) of hand clicks: they keep the fit near the clicks
    (weighted by `anchor_weight` relative to one line sample). Samples further than
    `search_px` from any line pixel are ignored (occluded or not painted in this view); the
    window shrinks over `iterations` so a rough start can still converge.
    """
    if lines is None or pitch is None:
        if frame is None:
            raise ValueError("pass a frame or precomputed lines + pitch masks")
        lines = line_mask(frame) if lines is None else lines
        pitch = grass_mask(frame) if pitch is None else pitch
    centre = skeleton(lines)
    dist = cv2.distanceTransform((~centre).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
    samples = sample_pitch_lines(step_m)
    Hinv = np.linalg.inv(H)
    Hinv = Hinv / Hinv[2, 2]
    p = Hinv.ravel()[:8].copy()

    for it in range(iterations):
        window = search_px / (2**it) if it < iterations - 1 else max(inlier_px * 2, search_px / 4)
        _, _, _, idx = line_fit_stats(np.linalg.inv(_params_to_Hinv(p)), dist, pitch, samples, inlier_px)
        if len(idx) < 20:
            break
        img = project_points(_params_to_Hinv(p), samples[idx])
        d0 = map_coordinates(dist, [img[:, 1], img[:, 0]], order=1)
        use = samples[idx][d0 <= window]
        if len(use) < 20:
            break
        h, w = dist.shape

        def resid(q: np.ndarray, use: np.ndarray = use) -> np.ndarray:
            M = _params_to_Hinv(q)
            im = project_points(M, use)
            u = np.clip(im[:, 0], 0, w - 1.001)
            v = np.clip(im[:, 1], 0, h - 1.001)
            r = map_coordinates(dist, [v, u], order=1)
            if anchors is not None:
                a_img = project_points(M, anchors[1])
                ra = (a_img - anchors[0]).ravel() * anchor_weight
                r = np.concatenate([r, ra])
            return r

        sol = least_squares(resid, p, loss="soft_l1", f_scale=inlier_px, x_scale="jac", max_nfev=200)
        p = sol.x

    H_new = np.linalg.inv(_params_to_Hinv(p))
    H_new = H_new / H_new[2, 2]
    med, frac, n, _ = line_fit_stats(H_new, dist, pitch, samples, inlier_px)
    return LineFit(H=H_new, median_px=med, inlier_frac=frac, n_visible=n)
