"""Shot-boundary detection and the wide-view filter (CLAUDE.md stage 1, "Shot filtering").

Broadcasts cut between the main wide camera, close-ups of the taker and replays. We split a clip
into shots with an HSV-histogram difference between consecutive frames, call a frame "wide" when
enough pitch keypoints are visible on a mostly-green image, and keep whole shots that are mostly
wide.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

# Grass hue band in OpenCV HSV (H in 0..179).
GRASS_HUE = (35, 85)
GRASS_MIN_SAT = 40
GRASS_MIN_VAL = 40


def frame_histogram(frame: np.ndarray, bins: tuple[int, int] = (32, 16)) -> np.ndarray:
    """Normalised 2D hue/saturation histogram of a BGR frame (computed on a downscaled copy)."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
    return cv2.normalize(hist, None, alpha=1.0, norm_type=cv2.NORM_L1).astype(np.float32)


def histogram_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    """Bhattacharyya distance in [0, 1]; 0 = identical."""
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


class ShotBoundaryDetector:
    """Streaming detector: `update(frame)` returns True when `frame` starts a new shot."""

    def __init__(self, threshold: float = 0.4) -> None:
        self.threshold = threshold
        self._prev: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> bool:
        hist = frame_histogram(frame)
        cut = self._prev is not None and histogram_distance(self._prev, hist) > self.threshold
        self._prev = hist
        return cut


def segment_shots(frames: Iterable[np.ndarray], threshold: float = 0.4) -> np.ndarray:
    """Shot index (0, 1, 2, ...) for every frame."""
    det = ShotBoundaryDetector(threshold)
    ids: list[int] = []
    shot = 0
    for frame in frames:
        if det.update(frame):
            shot += 1
        ids.append(shot)
    return np.asarray(ids, dtype=int)


def green_fraction(frame: np.ndarray) -> float:
    """Fraction of grass-coloured pixels (downscaled frame)."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (h >= GRASS_HUE[0]) & (h <= GRASS_HUE[1]) & (s >= GRASS_MIN_SAT) & (v >= GRASS_MIN_VAL)
    return float(mask.mean())


def is_wide(
    frame: np.ndarray, keypoint_count: int, min_keypoints: int = 6, min_green: float = 0.25
) -> bool:
    """Wide-view classifier hook: enough good pitch keypoints and enough grass.

    Replace with a learned classifier later; keep this signature.
    """
    return keypoint_count >= min_keypoints and green_fraction(frame) >= min_green


def wide_mask(
    shot_ids: np.ndarray, frame_is_wide: np.ndarray, min_fraction: float = 0.5
) -> np.ndarray:
    """Per-frame mask: True for every frame of a shot whose frames are mostly wide.

    Using whole shots fills single-frame keypoint dropouts inside a wide shot and removes
    isolated false positives inside close-ups.
    """
    shot_ids = np.asarray(shot_ids)
    frame_is_wide = np.asarray(frame_is_wide, dtype=bool)
    out = np.zeros(len(shot_ids), dtype=bool)
    for s in np.unique(shot_ids):
        sel = shot_ids == s
        out[sel] = frame_is_wide[sel].mean() >= min_fraction
    return out
