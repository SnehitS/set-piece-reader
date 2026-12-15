"""Kick frame from the corner flag itself ("flag watch").

The ball detector often misses the ball at the flag: it is small, next to the flag pole, half
hidden by the taker, and in winter a yellow ball the public models rarely saw. But the ball at
the arc is the one thing near the flag that stands still for seconds and then is gone for good.

Every wide frame is warped to a small top-down patch of the pitch around the flag (the frame's
image -> pitch homography makes the patch independent of camera pans and zooms). Then, for
every frame k of a camera shot:

1. template = per-pixel median of the `pre_frames` before k,
2. count the pixels that match the template before k, hardly ever in the `post_frames` after
   it, and show grass then: pixels of something that vanishes *at once* at k and leaves the
   pitch visible. The flag pole's streak (it swings as the camera pans) fades pixel by
   pixel, and somebody arriving at the flag leaves no grass,
3. kick = the earliest peak of that count that is at least `peak_frac` of the highest one
   (later peaks are the taker walking off or the camera panning away). When the corners
   index gives an expected kick time, the counts are first weighted toward it,
4. if the same pixels match again within `reseen_frames`, the taker was standing over the
   ball: the kick moves to just after the last such frame.

Only frames around k are used, so the result does not depend on how much footage follows the
kick. No clear peak (shot starts after the kick, flag off screen, ...) gives None and the
pipeline falls back to the ball track.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

KICKWATCH_DEFAULTS = {
    "radius_m": 2.0,  # patch half-size around the flag
    "res_m": 0.05,  # metres per patch pixel
    "spot_m": 1.0,  # only pixels this close to the flag can be ball pixels (1 m arc)
    "match_tol": 40.0,  # RGB distance for "same as the template"
    "pre_frames": 10,  # frames before k: template, and where ball pixels must match
    "post_frames": 15,  # frames after k, where they must not
    "min_pre": 5,  # frames needed before / after k
    "min_post": 8,
    "pre_match": 0.7,  # ball pixel: matches in at least this share of the frames before k
    "post_match": 0.2,  # ... and at most this share of the frames after k
    "min_ball_px": 60,  # 80-145 px on the real corners so far
    "peak_frac": 0.6,  # the earliest peak at least this share of the highest one is the kick
    "prior_frames": 100.0,  # with an expected kick frame: peaks are weighted by a Gaussian this wide
    "peak_frames": 8,  # frames over which one peak is spread
    "min_valid": 0.8,  # share of the spot that must be inside the image
    "reseen_frames": 12,  # ball seen again this soon after k: it was only hidden
    "reseen": 0.85,  # share of ball pixels that must match again to count as seen
    "bg_tol": 80.0,  # RGB distance to the patch's typical colour that counts as grass
}


def patch_transform(flag_xy: tuple[float, float], radius: float, res: float) -> np.ndarray:
    """Pitch metres -> patch pixels; the patch is centred on the flag, pitch y pointing up."""
    fx, fy = flag_xy
    return np.array(
        [[1 / res, 0, -(fx - radius) / res], [0, -1 / res, (fy + radius) / res], [0, 0, 1]]
    )


def flag_patch(
    frame: np.ndarray,
    H: np.ndarray,
    flag_xy: tuple[float, float],
    radius: float = KICKWATCH_DEFAULTS["radius_m"],
    res: float = KICKWATCH_DEFAULTS["res_m"],
) -> tuple[np.ndarray, np.ndarray] | None:
    """(patch, valid) top-down view of the pitch around `flag_xy` (broadcast pitch frame),
    or None if the flag is not in the image. `valid` marks patch pixels inside the image."""
    n = int(round(2 * radius / res))
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    p = Hi @ np.array([flag_xy[0], flag_xy[1], 1.0])
    if p[2] <= 0:
        return None
    u, v = p[0] / p[2], p[1] / p[2]
    h, w = frame.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    M = patch_transform(flag_xy, radius, res) @ H
    patch = cv2.warpPerspective(frame, M, (n, n), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(
        np.full((h, w), 255, np.uint8), M, (n, n), flags=cv2.INTER_NEAREST
    ) > 0
    return patch, valid


@dataclass
class KickWatch:
    frame: int | None
    step: float = 0.0  # drop in the share of matching ball pixels at the kick
    n_ball_px: int = 0


def kick_from_patches(
    patches: dict[int, tuple[np.ndarray, np.ndarray]],
    window: tuple[int, int] | None = None,
    params: dict | None = None,
    expect: int | None = None,
) -> KickWatch:
    """Kick frame from the top-down flag patches {frame: (patch, valid)} of ONE camera shot
    (see module doc). `window` limits where the kick may be, not which frames are compared.
    `expect` = the kick frame according to the corners index (good to ~2.5 s): peaks near it
    are preferred over later events such as the camera panning away."""
    th = {**KICKWATCH_DEFAULTS, **(params or {})}
    if not patches:
        return KickWatch(None)
    n = next(iter(patches.values()))[0].shape[0]
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    spot = np.hypot(yy - c, xx - c) * th["res_m"] <= th["spot_m"]
    frames = [f for f in sorted(patches) if patches[f][1][spot].mean() >= th["min_valid"]]
    n_pre, n_post = int(th["pre_frames"]), int(th["post_frames"])
    lo_k, hi_k = int(th["min_pre"]), len(frames) - int(th["min_post"])
    if hi_k < lo_k:
        return KickWatch(None)
    X = np.stack([patches[f][0] for f in frames]).astype(np.float32)  # (T, n, n, 3)
    V = np.stack([patches[f][1] for f in frames])[:, spot]  # (T, spot pixels)
    S = X[:, spot]  # (T, spot pixels, 3)

    # typical colour of the pitch around the flag (grass) over the whole shot
    bg = np.median(X[:, ~spot][np.stack([patches[f][1] for f in frames])[:, ~spot]], axis=0)

    def ball_at(k: int) -> tuple[np.ndarray, np.ndarray, float]:
        pre, post = slice(max(0, k - n_pre), k), slice(k + 1, k + 1 + n_post)
        tmpl = np.median(S[pre], axis=0)
        before = (np.linalg.norm(S[pre] - tmpl, axis=2) <= th["match_tol"]).mean(0)
        after = (np.linalg.norm(S[post] - tmpl, axis=2) <= th["match_tol"]).mean(0)
        seen = V[pre].all(0) & V[post].all(0)
        grass = np.linalg.norm(np.median(S[post], axis=0) - bg, axis=1) <= th["bg_tol"]
        gone = (before >= th["pre_match"]) & (after <= th["post_match"])
        ball = seen & gone & grass
        return ball, tmpl, float((before - after)[ball].sum())

    ks = [k for k in range(lo_k, hi_k + 1)
          if k < len(frames) and (window is None or window[0] <= frames[k] <= window[1])]
    if not ks:
        return KickWatch(None)
    hits = [ball_at(k) for k in ks]
    count = np.array([h[0].sum() for h in hits])
    sharp = np.array([h[2] for h in hits])  # neighbours of the kick tie on count, not on this
    if count.max() < th["min_ball_px"]:
        return KickWatch(None, n_ball_px=int(count.max()))
    score = count.astype(float)
    if expect is not None:
        away = (np.array([frames[k] for k in ks]) - expect) / th["prior_frames"]
        score *= np.exp(-0.5 * away**2)
    score[count < th["min_ball_px"]] = 0.0
    first = int(np.flatnonzero(score >= th["peak_frac"] * score.max())[0])
    at = first + int(np.argmax(sharp[first : first + int(th["peak_frames"])]))
    k = ks[at]
    ball, tmpl, _ = hits[at]
    n_ball = int(ball.sum())
    share = (np.linalg.norm(S[:, ball] - tmpl[ball], axis=2) <= th["match_tol"]).mean(1)
    for i in range(k, len(frames)):  # hidden by the taker, then seen again: not kicked yet
        if frames[i] - frames[ks[at]] > th["reseen_frames"]:
            break
        if share[i] >= th["reseen"]:
            k = i + 1
    if k >= len(frames):
        return KickWatch(None, n_ball_px=n_ball)
    post = slice(k + 1, k + 1 + n_post)
    if len(S[post]) == 0:
        return KickWatch(None, n_ball_px=n_ball)
    step = float(share[max(0, k - n_pre) : k].mean() - share[post].mean())
    return KickWatch(int(frames[k]), step, n_ball)


def kick_by_shot(
    patches: dict[int, tuple[np.ndarray, np.ndarray]],
    shots,
    window: tuple[int, int] | None = None,
    params: dict | None = None,
    expect: int | None = None,
) -> KickWatch:
    """`kick_from_patches` on each camera shot separately (`shots[frame]` = shot id); the
    shot with the most vanishing pixels wins. Highlights cut between moments of the match, so a
    template taken from another shot would mean nothing."""
    best = KickWatch(None)
    for sh in sorted({int(shots[f]) for f in patches}):
        kw = kick_from_patches(
            {f: p for f, p in patches.items() if int(shots[f]) == sh}, window, params, expect
        )
        if kw.frame is not None and (best.frame is None or kw.n_ball_px > best.n_ball_px):
            best = kw
    return best
