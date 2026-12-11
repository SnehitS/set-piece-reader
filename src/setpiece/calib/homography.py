"""Pitch keypoint model and image -> pitch homography.

32 pitch keypoints, in the SAME ORDER as Roboflow `sports` `SoccerPitchConfiguration.vertices`
(so a keypoint model trained on that config is index-compatible). Index (0-based) : meaning,
with Roboflow x = along the length from the LEFT goal line, Roboflow y = from the FAR touchline:

     0 left goal line / far touchline (corner)     16 halfway / near touchline
     1 left goal line / far pen-box edge           17-20 right pen-box line: far edge,
     2 left goal line / far 6-yd edge                    far 6-yd, near 6-yd, near edge
     3 left goal line / near 6-yd edge             21 right penalty spot
     4 left goal line / near pen-box edge          22 right 6-yd line / far edge
     5 left goal line / near touchline (corner)    23 right 6-yd line / near edge
     6 left 6-yd line / far edge                   24 right goal line / far touchline (corner)
     7 left 6-yd line / near edge                  25-28 right goal line: far pen-box, far 6-yd,
     8 left penalty spot                                 near 6-yd, near pen-box
     9-12 left pen-box line: far edge, far 6-yd,   29 right goal line / near touchline (corner)
          near 6-yd, near edge                     30 centre circle / halfway axis, left side
    13 halfway / far touchline                     31 centre circle / halfway axis, right side
    14 halfway / centre circle far side
    15 halfway / centre circle near side

Mapping to our metres (CLAUDE.md section 4, origin bottom-left, y up). Roboflow uses cm on a
120 x 70 pitch with y pointing DOWN the image (far touchline at y=0). We do NOT scale linearly:
each keypoint keeps its meaning and gets its true position on a 105 x 68 pitch (box and spot
distances are the real ones from `setpiece.pitch`), and y is flipped (ours = 68 - theirs) so
the reconstruction keeps the broadcast handedness: seen from the main camera (near touchline at
the bottom of the image) x grows to the right and our (0, 0) is the near-left corner flag.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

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

CENTRE_CIRCLE_RADIUS = 9.15
PEN_SPOT_DISTANCE = 11.0
N_KEYPOINTS = 32


def _pitch_keypoints() -> np.ndarray:
    L, W, H = PITCH_LENGTH, PITCH_WIDTH, HALF_WIDTH
    # y written in Roboflow's "from the far touchline" sense, flipped at the end.
    pb_lo, pb_hi = H - PEN_BOX_HALF_WIDTH, H + PEN_BOX_HALF_WIDTH
    gb_lo, gb_hi = H - SIX_YARD_HALF_WIDTH, H + SIX_YARD_HALF_WIDTH
    r = CENTRE_CIRCLE_RADIUS
    pts = [
        (0, 0),
        (0, pb_lo),
        (0, gb_lo),
        (0, gb_hi),
        (0, pb_hi),
        (0, W),
        (SIX_YARD_DEPTH, gb_lo),
        (SIX_YARD_DEPTH, gb_hi),
        (PEN_SPOT_DISTANCE, H),
        (PEN_BOX_DEPTH, pb_lo),
        (PEN_BOX_DEPTH, gb_lo),
        (PEN_BOX_DEPTH, gb_hi),
        (PEN_BOX_DEPTH, pb_hi),
        (L / 2, 0),
        (L / 2, H - r),
        (L / 2, H + r),
        (L / 2, W),
        (L - PEN_BOX_DEPTH, pb_lo),
        (L - PEN_BOX_DEPTH, gb_lo),
        (L - PEN_BOX_DEPTH, gb_hi),
        (L - PEN_BOX_DEPTH, pb_hi),
        (L - PEN_SPOT_DISTANCE, H),
        (L - SIX_YARD_DEPTH, gb_lo),
        (L - SIX_YARD_DEPTH, gb_hi),
        (L, 0),
        (L, pb_lo),
        (L, gb_lo),
        (L, gb_hi),
        (L, pb_hi),
        (L, W),
        (L / 2 - r, H),
        (L / 2 + r, H),
    ]
    out = np.asarray(pts, dtype=float)
    out[:, 1] = W - out[:, 1]
    return out


PITCH_KEYPOINTS: np.ndarray = _pitch_keypoints()
assert PITCH_KEYPOINTS.shape == (N_KEYPOINTS, 2)
assert GOAL_HALF_WIDTH < SIX_YARD_HALF_WIDTH < PEN_BOX_HALF_WIDTH


@dataclass
class HomographyFit:
    H: np.ndarray  # 3x3, image pixels -> pitch metres
    inliers: np.ndarray  # bool mask over the input points
    reproj_px: float  # mean reprojection error of inliers, in image pixels


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a homography to (N, 2) points."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return pts.copy()
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H, dtype=float).T
    return hom[:, :2] / hom[:, 2:3]


def feet_points(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each (x1, y1, x2, y2) box: where the player touches the ground."""
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)


def reprojection_error(H: np.ndarray, image_pts: np.ndarray, pitch_pts: np.ndarray) -> float:
    """Mean distance in pixels between image points and pitch points mapped back to the image."""
    back = project_points(np.linalg.inv(H), pitch_pts)
    return float(np.mean(np.linalg.norm(back - np.asarray(image_pts, dtype=float), axis=1)))


def estimate_homography(
    image_pts: np.ndarray, pitch_pts: np.ndarray, ransac_threshold_m: float = 1.0
) -> HomographyFit | None:
    """RANSAC homography image -> pitch. None if < 4 points or the fit is degenerate."""
    image_pts = np.asarray(image_pts, dtype=np.float32).reshape(-1, 2)
    pitch_pts = np.asarray(pitch_pts, dtype=np.float32).reshape(-1, 2)
    if len(image_pts) < 4:
        return None
    H, mask = cv2.findHomography(image_pts, pitch_pts, cv2.RANSAC, ransac_threshold_m)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        return None
    inliers = mask.ravel().astype(bool)
    err = reprojection_error(H, image_pts[inliers], pitch_pts[inliers])
    return HomographyFit(H=H / H[2, 2], inliers=inliers, reproj_px=err)


def homography_from_keypoints(
    xy: np.ndarray,
    conf: np.ndarray,
    conf_threshold: float = 0.5,
    min_keypoints: int = 4,
    ransac_threshold_m: float = 1.0,
    max_reproj_px: float = float("inf"),
) -> HomographyFit | None:
    """Fit from a (32, 2) keypoint array + confidences (model output order)."""
    good = np.asarray(conf) >= conf_threshold
    if good.sum() < max(4, min_keypoints):
        return None
    fit = estimate_homography(np.asarray(xy)[good], PITCH_KEYPOINTS[good], ransac_threshold_m)
    if fit is None or fit.reproj_px > max_reproj_px:
        return None
    return fit


def carry_forward(
    Hs: list[np.ndarray | None], segments: np.ndarray | None = None
) -> list[np.ndarray | None]:
    """Fill frames without a homography with the last good one from the same shot.

    Frames at the start of a shot, before its first good homography, take the first good one
    (back-fill). Homographies are never carried across a shot boundary.
    """
    n = len(Hs)
    seg = np.zeros(n, dtype=int) if segments is None else np.asarray(segments)
    out: list[np.ndarray | None] = list(Hs)
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        last = None
        for i in idx:
            if out[i] is None:
                out[i] = last
            else:
                last = out[i]
        first = next((out[i] for i in idx if out[i] is not None), None)
        for i in idx:
            if out[i] is not None:
                break
            out[i] = first
    return out


def smooth_homographies(
    Hs: list[np.ndarray | None], window: int = 5, segments: np.ndarray | None = None
) -> list[np.ndarray | None]:
    """Centred moving average of normalised homographies (H / H[2, 2]) within each shot.

    Element-wise averaging is adequate for the small frame-to-frame camera motion of a corner.
    """
    n = len(Hs)
    if window <= 1:
        return list(Hs)
    seg = np.zeros(n, dtype=int) if segments is None else np.asarray(segments)
    half = window // 2
    out: list[np.ndarray | None] = [None] * n
    for i in range(n):
        if Hs[i] is None:
            continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        mats = [
            Hs[j] / Hs[j][2, 2] for j in range(lo, hi) if Hs[j] is not None and seg[j] == seg[i]
        ]
        out[i] = np.mean(mats, axis=0)
    return out
