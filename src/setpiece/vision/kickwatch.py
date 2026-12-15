"""Kick frame from the corner flag itself ("flag watch").

The ball detector often misses the ball at the flag: it is small, next to the flag pole, half
hidden by the taker, and in winter a yellow ball the public models rarely saw. But the ball at
the arc is the one thing near the flag that stands still for seconds and then is gone for good.

Every wide frame is warped to a small top-down patch of the pitch around the flag (the frame's
image -> pitch homography makes the patch independent of camera pans and zooms). Then:

1. template = per-pixel median of the first frames of the search window (ball still there),
2. a pixel "matches" in a frame if it is within `match_tol` of its template value,
3. ball pixels = pixels that match early but rarely match late in the window (the ball, and
   anything the kick changes for good),
4. presence(t) = share of ball pixels that match in frame t, about 1 before the kick and
   about 0 after, with dips where the taker's run-up covers the ball,
5. kick = the frame where a single step from "present" to "gone" fits presence(t) best,
6. if the ball is seen again at its pre-kick level within `reseen_frames` of that step, the
   step was the taker standing over it: the kick moves to just after the last such frame,
7. after a kick the spot shows the pitch again: at least `min_back` of the ball pixels must
   look like the patch's typical (grass) colour late in the window. A player who walks into
   the flag area and stays also "changes for good", but leaves no grass behind.

Brief occlusions barely move the step fit, which is what makes this robust to the run-up.
If the window has no clear step (the shot starts after the kick, the flag is off screen, ...)
the result is None and the pipeline falls back to the ball track.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

KICKWATCH_DEFAULTS = {
    "radius_m": 2.0,  # patch half-size around the flag
    "res_m": 0.05,  # metres per patch pixel
    "spot_m": 1.0,  # only pixels this close to the flag can be ball pixels (ball sits in the 1 m arc)
    "match_tol": 40.0,  # RGB distance for "same as the template"
    "template_frames": 12,  # first frames of the window used as the template
    "late_frames": 12,  # last frames of the window used to find changed pixels
    "late_match_max": 0.25,  # ball pixel: matches in at most this share of the late frames
    "min_ball_px": 60,  # the ball streak covers 120-330 px on real corners; flicker covers ~25
    "min_valid": 0.8,  # share of the spot that must be inside the image
    "min_step": 0.4,  # presence must drop by at least this much at the kick
    "min_side": 5,  # frames needed on each side of the kick
    "reseen_frames": 12,  # ball seen again at full presence this soon after the step: it was hidden
    "reseen_drop": 0.15,  # "full presence" = within this of the pre-kick level
    "bg_tol": 80.0,  # RGB distance to the patch's typical colour that counts as background
    "min_back": 0.3,  # share of ball pixels that must look like background after the kick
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
    step: float = 0.0  # drop in presence at the kick
    n_ball_px: int = 0
    back: float = 0.0  # share of ball pixels that look like background after the kick
    presence: dict[int, float] | None = None
    ball: np.ndarray | None = None  # patch mask of the ball pixels


def kick_from_patches(
    patches: dict[int, tuple[np.ndarray, np.ndarray]],
    window: tuple[int, int] | None = None,
    params: dict | None = None,
) -> KickWatch:
    """Kick frame from top-down flag patches {frame: (patch, valid)} (see module doc)."""
    th = {**KICKWATCH_DEFAULTS, **(params or {})}
    frames = sorted(f for f in patches if window is None or window[0] <= f <= window[1])
    if not frames:
        return KickWatch(None)
    n = patches[frames[0]][0].shape[0]
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    spot = np.hypot(yy - c, xx - c) * th["res_m"] <= th["spot_m"]
    frames = [f for f in frames if patches[f][1][spot].mean() >= th["min_valid"]]
    nt, nl = int(th["template_frames"]), int(th["late_frames"])
    if len(frames) < nt + nl:
        return KickWatch(None)

    P = np.stack([patches[f][0] for f in frames]).astype(np.float32)  # (T, n, n, 3)
    V = np.stack([patches[f][1] for f in frames]) & spot  # (T, n, n)
    template = np.median(P[:nt], axis=0)
    match = (np.linalg.norm(P - template, axis=3) <= th["match_tol"]) & V
    early = match[:nt].sum(0) / np.maximum(V[:nt].sum(0), 1)
    late_v = V[-nl:].sum(0)
    late = match[-nl:].sum(0) / np.maximum(late_v, 1)
    ball = spot & (early >= 0.75) & (late <= th["late_match_max"]) & (late_v >= nl // 2)
    n_ball = int(ball.sum())
    if n_ball < th["min_ball_px"]:
        return KickWatch(None, n_ball_px=n_ball)

    late_ok = V[-nl:]
    bg = np.median(P[-nl:][late_ok], axis=0)  # typical late colour of the patch (grass)
    late_col = np.median(P[-nl:][:, ball], axis=0)  # (n_ball, 3)
    back = float((np.linalg.norm(late_col - bg, axis=1) <= th["bg_tol"]).mean())
    if back < th["min_back"]:
        return KickWatch(None, n_ball_px=n_ball, back=back)

    vis = V[:, ball]
    pres = np.where(
        vis.sum(1) > 0, (match[:, ball] & vis).sum(1) / np.maximum(vis.sum(1), 1), np.nan
    )
    ok = np.isfinite(pres)
    fr = np.asarray(frames)[ok]
    pr = pres[ok]
    m = int(th["min_side"])
    if len(pr) < 2 * m:
        return KickWatch(None, n_ball_px=n_ball)
    # best single step: presence high before k, low from k on (least squares on a step)
    cs, cs2 = np.cumsum(pr), np.cumsum(pr**2)
    tot, tot2, N = cs[-1], cs2[-1], len(pr)
    best, best_k, best_step = np.inf, None, 0.0
    for k in range(m, N - m + 1):
        a_n, b_n = k, N - k
        a_s, b_s = cs[k - 1], tot - cs[k - 1]
        sse = (cs2[k - 1] - a_s**2 / a_n) + ((tot2 - cs2[k - 1]) - b_s**2 / b_n)
        step = a_s / a_n - b_s / b_n
        if step > 0 and sse < best:
            best, best_k, best_step = sse, k, step
    presence = {int(f): float(p) for f, p in zip(fr, pr)}
    if best_k is None or best_step < th["min_step"]:
        return KickWatch(None, best_step, n_ball, back, presence, ball)
    high = pr[:best_k].mean() - th["reseen_drop"]
    k = best_k
    for j in range(best_k, len(pr)):
        if fr[j] - fr[best_k] > th["reseen_frames"]:
            break
        if pr[j] >= high:
            k = j + 1
    if k >= len(pr):
        return KickWatch(None, best_step, n_ball, back, presence, ball)
    return KickWatch(int(fr[k]), float(best_step), n_ball, back, presence, ball)


def kick_by_shot(
    patches: dict[int, tuple[np.ndarray, np.ndarray]],
    shots,
    window: tuple[int, int] | None = None,
    params: dict | None = None,
) -> KickWatch:
    """`kick_from_patches` on each camera shot separately (`shots[frame]` = shot id); the
    shot with the clearest step wins. Highlights cut between moments of the match, so a
    template taken from another shot would mean nothing."""
    best = KickWatch(None)
    for sh in sorted({int(shots[f]) for f in patches}):
        kw = kick_from_patches(
            {f: p for f, p in patches.items() if int(shots[f]) == sh}, window, params
        )
        if kw.frame is not None and (best.frame is None or kw.step > best.step):
            best = kw
    return best
