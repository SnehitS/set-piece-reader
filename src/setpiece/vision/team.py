"""Team assignment (CLAUDE.md stage 4, the HSV fallback).

1. Torso crop of each player box -> HSV colour histogram with grass pixels masked out.
2. KMeans(k=2) over all crops of the clip (scikit-learn if installed, else numpy).
3. Majority vote per track -> cluster 0/1.
4. Attacking cluster = cluster of the player nearest the corner flag at the kick frame.
Goalkeepers are assigned by class and position, referees by class.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

import cv2
import numpy as np

from setpiece.ingest.shots import GRASS_HUE, GRASS_MIN_SAT
from setpiece.pitch import PITCH_LENGTH

HIST_BINS = (8, 4, 4)  # H, S, V


def torso_crop(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Shirt region: 15-50% of the box height, central 60% of its width."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    w, h = x2 - x1, y2 - y1
    ya, yb = int(y1 + 0.15 * h), int(y1 + 0.5 * h)
    xa, xb = int(x1 + 0.2 * w), int(x2 - 0.2 * w)
    H, W = frame.shape[:2]
    ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
    if yb <= ya or xb <= xa:
        return frame[0:0, 0:0]
    return frame[ya:yb, xa:xb]


def colour_feature(crop: np.ndarray) -> np.ndarray:
    """L1-normalised HSV histogram of non-grass pixels, square-rooted (Hellinger)."""
    n = int(np.prod(HIST_BINS))
    if crop.size == 0:
        return np.full(n, 1.0 / np.sqrt(n), dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (GRASS_HUE[0], GRASS_MIN_SAT, 0), (GRASS_HUE[1], 255, 255))
    mask = cv2.bitwise_not(grass)
    if cv2.countNonZero(mask) == 0:
        mask = None
    # Hue is circular (red sits at both 0 and 179): shift so the first bin is centred on 0.
    half_bin = 90 // HIST_BINS[0]
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + half_bin) % 180).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(HIST_BINS), [0, 180, 0, 256, 0, 256]).ravel()
    total = hist.sum()
    hist = hist / total if total > 0 else np.full(n, 1.0 / n)
    return np.sqrt(hist).astype(np.float32)


def kmeans(
    X: np.ndarray, k: int = 2, n_init: int = 10, n_iter: int = 100, seed: int = 0
) -> np.ndarray:
    """Cluster labels for rows of X. Uses scikit-learn when available, else numpy Lloyd + k-means++."""
    X = np.asarray(X, dtype=float)
    if len(X) <= k:
        return np.arange(len(X)) % k
    try:
        from sklearn.cluster import KMeans

        return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)
    except ImportError:
        pass
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        centres = [X[rng.integers(len(X))]]
        for _ in range(1, k):  # k-means++ seeding
            d2 = np.min([((X - c) ** 2).sum(1) for c in centres], axis=0)
            p = d2 / d2.sum() if d2.sum() > 0 else None
            centres.append(X[rng.choice(len(X), p=p)])
        C = np.array(centres)
        for _ in range(n_iter):
            labels = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            newC = np.array(
                [X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)]
            )
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels


def vote_per_track(track_ids: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    """Majority cluster label per track id."""
    votes: dict[int, Counter] = {}
    for t, lab in zip(np.asarray(track_ids).tolist(), np.asarray(labels).tolist()):
        votes.setdefault(int(t), Counter())[int(lab)] += 1
    return {t: c.most_common(1)[0][0] for t, c in votes.items()}


def attacking_cluster(
    positions: Mapping[int, np.ndarray],
    track_cluster: Mapping[int, int],
    flag_xy: tuple[float, float],
) -> int | None:
    """Cluster of the outfield player nearest the corner flag (positions at the kick frame)."""
    best, best_d = None, np.inf
    for tid, xy in positions.items():
        if tid not in track_cluster or not np.all(np.isfinite(xy)):
            continue
        d = float(np.hypot(xy[0] - flag_xy[0], xy[1] - flag_xy[1]))
        if d < best_d:
            best, best_d = tid, d
    return None if best is None else track_cluster[best]


def goalkeeper_team(x_normalised: float) -> str:
    """In the normalised frame the defending GK guards the goal at x = 105."""
    return "def" if x_normalised >= PITCH_LENGTH / 2 else "att"
