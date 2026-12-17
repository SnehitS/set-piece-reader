"""The ball in flight: a 3D path fitted to small moving things in the picture.

The ball model misses the ball in the air (a small streak against the crowd). But between the
kick and the first touch the ball obeys physics: it starts at the corner flag at the kick, and
only gravity, drag and spin act on it. So instead of recognising the ball in single frames:

1. `motion_candidates`: small things that moved against the background, per frame (the camera's
   own motion removed). The ball is one of them, with arms, legs, flags and people in the crowd.
2. `fit_flight`: the one 3D path from the flag that passes through a candidate in (nearly) every
   frame, projected with the camera of `calib.camera`. It ends where the candidates leave it.
3. `resolve_contact`: one camera hardly tells "nearer and higher" from "further and lower", so the
   end of the path alone is metres off. But the flight ends because the ball touched something: a
   player in reach, or the goal frame. Each possibility is put in as the end point and the path
   refitted; the one that agrees best with the picture and the physics wins.

The result gives the swing (sideways force) and the landing zone in metres with its height, which
a ground homography cannot (CLAUDE.md, hard problem 4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from setpiece.calib.camera import Camera
from setpiece.pitch import PITCH_WIDTH

G = 9.81
DRAG = 0.0115  # 1/m: 0.5 * rho * Cd * A / m for a football at 15-30 m/s (Cd about 0.22)
BALL_M = 0.22
TYPICAL_SPEED = 21.0  # m/s, mean over a delivered corner; only used for first guesses
GOAL_HALF, BAR = 3.66, 2.44
DT = 0.04

FLIGHT = {
    "max_s": 2.6,  # longest flight looked for
    "min_s": 0.5,  # shorter paths cannot be told from noise (and are short corners)
    "gate_px": 8.0,  # candidate this close to the path (1080p) = the ball
    "coarse_px": 20.0,  # same, for the first guesses
    "speed": (10.0, 45.0),  # m/s at the kick, limits
    "usual_speed": (26.0, 4.0),  # mean and spread; one camera cannot tell a fast far ball from a slow near one
    "max_shift_s": 0.18,  # the kick frame may be off by this much
    "seed_candidates": 12,  # strongest candidates per frame used for first guesses
    "score_candidates": 40,  # and for ranking the guesses (a weak ball is often not in the top 12)
    "refine": 25,  # first guesses that are refined
    "miss": 0.7,  # cost of a frame without a candidate on the path (a hit is +1)
    "min_hits": 10,
    "min_hit_share": 0.6,
}
# Path parameters: launch velocity (3), sideways and upward force / speed^2 (1/m), kick time shift
# (s), drag relative to DRAG. Expected value and spread for a corner, and hard limits.
MEAN = np.array([0, 0, 0, 0, 0, 0, 1.0])
SPREAD = np.array([np.inf, np.inf, np.inf, 0.008, 0.003, 0.08, 0.15])
LIMIT = np.array([45, 45, 30, 0.025, 0.010, 0.25, 1.6])
STEP = np.array([0.01, 0.01, 0.01, 1e-5, 1e-5, 1e-4, 1e-3])
SCALE = np.array([1.0, 1.0, 1.0, 0.005, 0.002, 0.05, 0.15])

CONTACT = {
    "px": 2.0,  # spread of the ball's measured position, 1080p pixels
    "reach_m": 0.5,  # spread of the ball's horizontal distance from the toucher's feet position
    "player_z": (0.1, 2.5),  # the ball is touched between these heights
    "keeper_z": (0.1, 3.0),
    "frames": (-2, 8),  # the touch may be this far from the last sighting on the path
    "miss": 0.6,  # cost of each frame between the last sighting and the touch
    "box_px": 5.0,  # spread of the gap between the ball and the toucher's box in the picture
    "turn_frames": 12,  # the new path after the touch is followed for this long
    "turn_px": 7.0,  # a candidate this close to the new path = the ball
    "turn_min": 6,  # net sightings on it (hits - misses) needed to believe it
    "turn_cost": 3.0,  # cost of each frame between the touch and that turn
    "near_px": 160.0,  # only things this close to the ball in the picture are tried
}


@dataclass
class Flight:
    """Positions are in the camera's world frame (the broadcast pitch frame)."""

    frames: np.ndarray  # every frame from the kick to the end of the flight
    xyz: np.ndarray  # (n, 3) fitted ball position, metres
    uv: np.ndarray  # (n, 2) the same in pixels
    hit: np.ndarray  # (n,) a candidate was on the path in this frame
    params: np.ndarray  # vx, vy, vz, side, lift, t0, drag (see MEAN)
    seen: np.ndarray  # (n_hit, 2) the candidates on the path, pixels
    rms_px: float

    @property
    def speed(self) -> float:
        """At the kick, m/s."""
        return float(np.linalg.norm(self.params[:3]))

    @property
    def spin(self) -> float:
        """Sideways force / speed^2, 1/m; > 0 bends left of travel (seen from above)."""
        return float(self.params[3])

    @property
    def apex(self) -> float:
        return float(self.xyz[:, 2].max())


@dataclass
class Touch:
    """What ended the flight."""

    kind: str  # "player" or "post" or "bar"
    track_id: int | None
    frame: int
    xyz: np.ndarray  # ball at the touch, metres (broadcast pitch frame)
    cost: float
    share: float  # weight of this explanation among all tried, 0-1
    others: list[tuple[str, int | None, float]]  # the other things tried: kind, track id, weight


# ---------- 1. candidates ----------


def motion_candidates(
    prev: np.ndarray,
    cur: np.ndarray,
    nxt: np.ndarray,
    to_cur: tuple[np.ndarray, np.ndarray],
    size_px: float,
    max_n: int = 150,
    min_diff: int = 18,
) -> np.ndarray:
    """(n, 3) array u, v, strength of small things that are in `cur` but not at the same place in
    `prev` and `nxt`. `to_cur` = homographies prev -> cur and nxt -> cur (camera motion);
    `size_px` = expected ball diameter."""
    h, w = cur.shape[:2]
    diff = None
    for other, M in zip((prev, nxt), to_cur):
        warped = cv2.warpPerspective(other, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # tolerate one pixel of misalignment: compare with the local range of the other frame
        lo, hi = cv2.erode(warped, np.ones((3, 3))), cv2.dilate(warped, np.ones((3, 3)))
        d = np.maximum(cv2.subtract(cur, hi), cv2.subtract(lo, cur)).max(axis=2)
        diff = d if diff is None else np.minimum(diff, d)
    k = max(3, int(size_px) // 2 * 2 + 1)
    score = cv2.blur(diff.astype(np.float32), (k, k))
    out = []
    n, lab, stats, cent = cv2.connectedComponentsWithStats((diff >= min_diff).astype(np.uint8), connectivity=8)
    lo_a, hi_a, hi_side = 0.12 * size_px**2, 4.0 * size_px**2, 4.5 * size_px
    for j in range(1, n):
        x, y, bw, bh, area = stats[j]
        if lo_a <= area <= hi_a and max(bw, bh) <= hi_side:
            u, v = cent[j]
            out.append((u, v, float(score[int(round(v)), int(round(u))])))
    out.sort(key=lambda c: -c[2])
    return np.array(out[:max_n], dtype=float).reshape(-1, 3)


# ---------- 2. physics ----------


def simulate(start: np.ndarray, params: np.ndarray, times: np.ndarray, dt: float = DT) -> np.ndarray:
    """Ball positions (m, n_times, 3) for m rows of path parameters: gravity, drag and spin.

    Side spin pushes horizontally, at right angles to the direction of travel; `lift` pushes up
    (back spin) or down (top spin). Both grow with speed squared. `times`: seconds after the kick
    frame; each row's kick comes `t0` before it (the ball rests at the flag until then).
    """
    p = np.atleast_2d(np.asarray(params, dtype=float))
    m, times = len(p), np.asarray(times, dtype=float)
    v = p[:, :3].copy()
    x = np.broadcast_to(np.asarray(start, dtype=float), (m, 3)).copy()
    side, lift, drag = p[:, 3], p[:, 4], (DRAG * p[:, 6])[:, None]
    t = np.clip(times[None] + p[:, 5:6], 0, None) / dt  # m, n
    steps = int(np.ceil(t.max())) + 1
    X = np.empty((steps + 1, m, 3))
    X[0] = x

    def acc(v: np.ndarray) -> np.ndarray:
        speed = np.sqrt((v * v).sum(axis=1))
        a = -drag * speed[:, None] * v
        a[:, 0] -= side * speed * v[:, 1]
        a[:, 1] += side * speed * v[:, 0]
        a[:, 2] += lift * speed**2 - G
        return a

    for i in range(steps):
        vm = v + 0.5 * dt * acc(v)
        x = x + dt * vm
        v = v + dt * acc(vm)
        X[i + 1] = x
    i = np.minimum(t.astype(int), steps - 1)
    w = (t - i)[..., None]
    r = np.arange(m)[:, None]
    return X[i, r] * (1 - w) + X[i + 1, r] * w


def _project_all(cams: Sequence[Camera], xyz: np.ndarray) -> np.ndarray:
    """(m, n, 3) positions, one camera per time -> (m, n, 2) pixels."""
    P = np.stack([c.P for c in cams])  # n, 3, 4
    w = np.einsum("nij,mnj->mni", P[:, :, :3], xyz) + P[None, :, :, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(w[..., 2:] > 0, w[..., :2] / w[..., 2:], np.inf)


def _seeds(
    start: np.ndarray, t: np.ndarray, cams: Sequence[Camera], cands: Sequence[np.ndarray],
    pairs: Sequence[tuple[int, int]], t0: float, spin: float,
) -> np.ndarray:
    """(n, 7) path parameters: the paths through every two candidates in the
    frame pairs (i, j), for a given spin and kick-time shift `t0`.

    Away from drag and spin the projection equations are linear in the velocity: each sighting
    gives two, so two sightings overdetermine the three components. Drag and spin are put in to
    first order, for a ball crossed along the goal line at a typical speed.
    """
    along = 1.0 if start[1] < 34 else -1.0  # the cross travels to +y or -y
    side = np.array([-along * spin * TYPICAL_SPEED**2, 0.0, -G])
    out = []
    for i, j in pairs:
        if not len(cands[i]) or not len(cands[j]):
            continue

        def rows(k: int) -> tuple[np.ndarray, np.ndarray]:
            P, uv, tk = cams[k].P, cands[k][:, :2], t[k] + t0
            A = P[None, :2, :] - uv[:, :, None] * P[None, 2:3, :]  # n, 2, 4
            base = np.append(start + 0.5 * side * tk**2, 1.0)
            slow = tk / (1 + 0.5 * DRAG * TYPICAL_SPEED * tk)
            return A[:, :, :3] * slow, -(A @ base)

        Ai, bi = rows(i)
        Aj, bj = rows(j)
        ni, nj = len(Ai), len(Aj)
        A = np.concatenate([np.repeat(Ai, nj, 0), np.tile(Aj, (ni, 1, 1))], axis=1)
        b = np.concatenate([np.repeat(bi, nj, 0), np.tile(bj, (ni, 1))], axis=1)
        At = np.transpose(A, (0, 2, 1))
        out.append(np.linalg.solve(At @ A + 1e-9 * np.eye(3), At @ b[..., None])[..., 0])
    v = np.concatenate(out) if out else np.zeros((0, 3))
    speed = np.linalg.norm(v, axis=1)
    lo, hi = FLIGHT["speed"]
    # into the box, not away from it or straight out of play
    ok = (speed >= lo) & (speed <= hi) & (v[:, 2] > 0) & (v[:, 1] * along > 0.5 * speed)
    v = v[ok]
    p = np.tile(MEAN, (len(v), 1))
    p[:, :3], p[:, 3], p[:, 5] = v, spin, t0
    return p


def _best_prefix(hit: np.ndarray, miss: float) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the best running score (+1 hit, -miss) over prefixes, and the prefix's last index."""
    run = np.cumsum(np.where(hit, 1.0, -miss), axis=-1)
    end = run.argmax(axis=-1)
    return np.take_along_axis(run, end[..., None], -1)[..., 0], end


def _solid_end(hit: np.ndarray, window: int = 5, share: float = 0.8) -> int:
    """Last index where the path was still being followed: a hit, with `share` of the `window`
    frames up to it hits too. Later single hits are chance (arms, flags)."""
    for e in np.flatnonzero(hit)[::-1]:
        if hit[max(0, e - window + 1) : e + 1].mean() >= share:
            return int(e)
    return 0


def _track(
    cams: Sequence[Camera], start: np.ndarray, params: np.ndarray, t: np.ndarray, fps: float, dt: float = DT
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted pixels (m, n, 2), and the ball's movement in half a frame (m, n, 2).

    Broadcast video is converted between frame rates (50, 59.94, 29.97, our 25), so a frame shows
    a moment up to half a frame away from its nominal time: the ball is anywhere on that stretch
    of its path, up to 10 px either way.
    """
    n = len(t)
    X = simulate(start, params, np.concatenate([t, t + 0.5 / fps]), dt)
    uv = _project_all(cams, X[:, :n])
    return uv, _project_all(cams, X[:, n:]) - uv


def _off_path(delta: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split offsets from the path into (across, along) the direction of movement."""
    size = np.linalg.norm(half, axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(size > 1e-3, half / size, np.array([1.0, 0.0]))  # still ball: any direction
    along = (delta * u).sum(-1)
    across = delta[..., 0] * u[..., 1] - delta[..., 1] * u[..., 0]
    return across, along


def _nearest(uv: np.ndarray, half: np.ndarray, cands: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Distance from, and index of, the candidate nearest the stretch of path uv +- half."""
    m, n = uv.shape[:2]
    d, idx = np.full((m, n), np.inf), np.zeros((m, n), dtype=int)
    for k, c in enumerate(cands):
        if len(c):
            with np.errstate(invalid="ignore"):
                across, along = _off_path(c[None, :, :2] - uv[:, k, None], half[:, k, None])
                slack = np.linalg.norm(half[:, k], axis=-1)[:, None]
                dk = np.hypot(across, np.clip(np.abs(along) - slack, 0, None))
            dk = np.where(np.isfinite(dk), dk, np.inf)
            idx[:, k] = dk.argmin(axis=1)
            d[:, k] = dk[np.arange(m), idx[:, k]]
    return d, idx


def _image_residual(uv: np.ndarray, half: np.ndarray, obs: np.ndarray, px: float) -> np.ndarray:
    """(m, 2n): how far the sightings `obs` are off the path, in standard deviations."""
    across, along = _off_path(obs[None] - uv, half)
    r = np.concatenate([across / px, along / (px + np.linalg.norm(half, axis=-1))], axis=1)
    return np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3)


def _solve(fun, p: np.ndarray, rounds: int = 12) -> tuple[np.ndarray, float]:
    """Robust least squares: `fun` maps (m, 7) parameter rows to (m, k) residuals. Gauss-Newton
    with damping; all derivatives of a step come from one batched simulation."""
    bound = LIMIT * 0.999

    def cost(r: np.ndarray) -> np.ndarray:
        return (2 * (np.sqrt(1 + r**2) - 1)).sum(axis=-1)  # soft L1

    p = np.clip(p, -bound, bound)
    lam, r = 1e-2, fun(p[None])[0]
    c = float(cost(r))
    for _ in range(rounds):
        J = (fun(p + np.diag(STEP)) - r).T / STEP * SCALE
        w = 1 / np.sqrt(1 + r**2)
        A, g = J.T @ (J * w[:, None]), J.T @ (r * w)
        done = False
        for _ in range(4):
            q = p - SCALE * np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), g)
            q = np.clip(q, -bound, bound)
            rq = fun(q[None])[0]
            cq = float(cost(rq))
            if np.isfinite(cq) and cq < c:
                done = c - cq < 1e-3 * c
                p, r, c, lam = q, rq, cq, lam * 0.3
                break
            lam *= 8
        else:
            break
        if done:
            break
    return p, c


def _prior(p: np.ndarray) -> np.ndarray:
    mean, spread = FLIGHT["usual_speed"]
    speed = (np.linalg.norm(p[:, :3], axis=1) - mean) / spread
    return np.column_stack([((p - MEAN) / SPREAD)[:, 3:], speed])


def fit_flight(
    cams: Mapping[int, Camera],
    candidates: Mapping[int, np.ndarray],
    kick_frame: int,
    start_xy: tuple[float, float],
    fps: float = 25.0,
    scale: float = 1.0,
) -> Flight | None:
    """The ball's path from the flag at `start_xy` (broadcast pitch frame), or None.

    `candidates`: frame -> (n, >=2) pixel positions, strongest first. `scale` = image height / 1080.
    """
    th = FLIGHT
    last = kick_frame + round(th["max_s"] * fps)
    frames = np.array([f for f in range(kick_frame + 1, last + 1) if f in cams], dtype=int)
    if len(frames) < th["min_hits"]:
        return None
    cam = [cams[int(f)] for f in frames]
    empty = np.zeros((0, 3))
    cand = [np.asarray(candidates.get(int(f), empty), dtype=float) for f in frames]
    t = (frames - kick_frame) / fps
    start = np.array([*start_xy, BALL_M / 2])
    gate, coarse = th["gate_px"] * scale, th["coarse_px"] * scale

    # two sightings pin down the launch, for a grid of spins and kick times (the kick frame is
    # good to a few frames, and the ball moves ~1 m a frame)
    strong = [c[: th["seed_candidates"]] for c in cand]
    ks = [k for k in range(len(t)) if 0.3 <= t[k] <= 1.2]
    pairs = [(i, j) for i in ks[::4] for j in ks if 0.28 <= t[j] - t[i] <= 0.6][::4]
    grid = [(a, b) for a in np.arange(-th["max_shift_s"], th["max_shift_s"] + 1e-6, 0.06)
            for b in (-0.010, -0.005, 0.0, 0.005, 0.010)]
    seeds = np.concatenate([_seeds(start, t, cam, strong, pairs, a, b) for a, b in grid])
    if len(seeds) == 0:
        return None
    sub = np.arange(0, len(t), 2)
    csub, tsub, strsub = [cam[k] for k in sub], t[sub], [cand[k][: th["score_candidates"]] for k in sub]
    scores = np.empty(len(seeds))
    for a in range(0, len(seeds), 4000):
        d, _ = _nearest(*_track(csub, start, seeds[a : a + 4000], tsub, fps, 0.08), strsub)
        s, _ = _best_prefix(d <= coarse, th["miss"])
        # near misses break ties between guesses with the same number of hits
        scores[a : a + 4000] = s - 0.02 * np.minimum(d, coarse).mean(axis=1) / scale

    def run(p: np.ndarray, k: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        ks = np.arange(len(t)) if k is None else k
        return _track([cam[i] for i in ks], start, p, t[ks], fps)

    best: tuple[float, np.ndarray, np.ndarray, np.ndarray, int] | None = None
    tried: list[np.ndarray] = []
    for h in np.argsort(-scores)[:5000]:
        if len(tried) >= th["refine"]:
            break
        if any((np.abs(seeds[h] - u) / SCALE).max() < 1.0 for u in tried):
            continue
        tried.append(seeds[h])
        p = seeds[h]
        for g in (coarse, 1.6 * gate, gate, gate, gate):
            d, idx = _nearest(*run(p[None]), cand)
            hit = d[0] <= g
            _, end = _best_prefix(hit[None], th["miss"])
            use = np.flatnonzero(hit[: int(end[0]) + 1])
            if len(use) < 5:
                break
            obs = np.array([cand[k][idx[0, k], :2] for k in use])

            def residual(q: np.ndarray, use=use, obs=obs) -> np.ndarray:
                return np.hstack([_image_residual(*run(q, use), obs, CONTACT["px"] * scale), _prior(q)])

            p, _ = _solve(residual, p)
        d, idx = _nearest(*run(p[None]), cand)
        sc, end = _best_prefix(d <= gate, th["miss"])
        if best is None or sc[0] > best[0]:
            best = (float(sc[0]), p, d[0], idx[0], int(end[0]))
    if best is None:
        return None
    _, p, d, idx, end = best
    end = _solid_end(d[: end + 1] <= gate)
    hit = d[: end + 1] <= gate
    lo, hi = th["speed"]
    if (hit.sum() < th["min_hits"] or hit.mean() < th["min_hit_share"]
            or t[end] < th["min_s"] or not lo <= np.linalg.norm(p[:3]) <= hi):
        return None
    return Flight(
        frames=frames[: end + 1],
        xyz=simulate(start, p, t[: end + 1])[0],
        uv=run(p[None])[0][0, : end + 1],
        hit=hit,
        params=p,
        seen=np.array([cand[k][idx[k], :2] for k in np.flatnonzero(hit)]),
        rms_px=float(np.sqrt(np.mean(d[: end + 1][hit] ** 2))),
    )


# ---------- 3. what it touched ----------


def find_turn(
    flight: Flight, cams: Mapping[int, Camera], candidates: Mapping[int, np.ndarray], kick_frame: int,
    start_xy: tuple[float, float], fps: float = 25.0, scale: float = 1.0,
) -> tuple[int, int] | None:
    """When the ball left its path for another one: (frame, net sightings on the new path).

    After a touch the ball flies off another way. Over half a second that is a smooth curve
    (a parabola) in the picture, once the camera's movement is taken out. The best such curve near
    the end of the flight is looked for; the turn is where it meets the flight.
    """
    c = CONTACT
    last = int(flight.frames[-1])
    frames = [f for f in range(last - 4, last + 20) if f in cams]
    start = np.array([*start_xy, BALL_M / 2])
    ref = cams[last]

    def still(f: int, uv: np.ndarray) -> np.ndarray:  # pixels of frame f -> of frame `last`
        M = ref.P[:, :3] @ np.linalg.inv(cams[f].P[:, :3])  # the camera only turns and zooms
        a = np.column_stack([uv, np.ones(len(uv))]) @ M.T
        return a[:, :2] / a[:, 2:]

    pts = {f: still(f, np.asarray(candidates[f], float)[:, :2]) for f in frames if len(candidates.get(f, ()))}
    ahead = np.arange(last - 3, last + c["frames"][1] + 1)
    old = ref.project(simulate(start, flight.params, (ahead - kick_frame) / fps)[0])
    n, gate = c["turn_frames"], c["turn_px"] * scale
    best: tuple[float, int, int] | None = None
    for s in range(last - 2, last + 6):
        fs = np.array([f for f in range(s + 1, s + n + 1) if f in pts])
        if len(fs) < n - 2:
            continue
        for i, j in ((0, 5), (1, 6), (2, 7), (0, 8)):
            A, B = pts[fs[i]][:40], pts[fs[min(j, len(fs) - 1)]][:40]
            gap = fs[min(j, len(fs) - 1)] - fs[i]
            v = (B[None] - A[:, None]) / gap
            step = np.linalg.norm(v, axis=-1)
            for a, b in np.argwhere((step >= 4 * scale) & (step <= 45 * scale)):
                coef = np.array([[0, 0], v[a, b], A[a] - v[a, b] * fs[i]])
                # it has to start from the flight
                if np.linalg.norm(old - (coef[1] * ahead[:, None] + coef[2]), axis=1).min() > 40 * scale:
                    continue
                for g in (3 * gate, 1.5 * gate, gate):
                    on = []
                    for f in fs:
                        d = np.linalg.norm(pts[f] - (coef[0] * f * f + coef[1] * f + coef[2]), axis=1)
                        if d.min() <= g:
                            on.append((f, *pts[f][d.argmin()]))
                    if len(on) < 6:
                        break
                    o = np.array(on)
                    t = o[:, 0] - last
                    q = np.polyfit(t, o[:, 1:], 2)
                    coef = np.array([q[0], q[1] - 2 * q[0] * last, q[0] * last**2 - q[1] * last + q[2]])
                net = 2 * len(on) - len(fs)
                if len(on) < 6 or (best is not None and net <= best[0]):
                    continue
                new = coef[0] * ahead[:, None] ** 2 + coef[1] * ahead[:, None] + coef[2]
                off = np.linalg.norm(old - new, axis=1)
                if off.min() <= 25 * scale:
                    best = (net, int(ahead[off.argmin()]), int(net))
    if best is None or best[0] < c["turn_min"]:
        return None
    return best[1], best[2]


def resolve_contact(
    flight: Flight,
    cams: Mapping[int, Camera],
    players: Mapping[int, Mapping[int, Sequence[float]]],
    kick_frame: int,
    start_xy: tuple[float, float],
    keepers: frozenset[int] | set[int] = frozenset(),
    exclude: frozenset[int] | set[int] = frozenset(),
    fps: float = 25.0,
    scale: float = 1.0,
    turn: int | None = None,
) -> tuple[Flight, Touch] | None:
    """Refit the flight so that it ends at something it can have touched.

    `players`: frame -> {track id: (x, y, x1, y1, x2, y2)}, the position in the broadcast pitch
    frame and the box in pixels. Returns the flight ending at the touch, and the touch, or None if
    nothing in reach explains the end. `turn`: the frame found by `find_turn`.
    """
    from scipy.special import softmax

    c = CONTACT
    start = np.array([*start_xy, BALL_M / 2])
    goal_x = start[0]
    near_y, far_y = PITCH_WIDTH / 2 - GOAL_HALF, PITCH_WIDTH / 2 + GOAL_HALF
    use = flight.frames[flight.hit]
    t_use = (use - kick_frame) / fps
    cam_use = [cams[int(f)] for f in use]
    last = int(use[-1])

    tries = []
    ends = set(range(last + c["frames"][0], last + c["frames"][1] + 1))
    if turn is not None:
        ends |= {turn - 1, turn, turn + 1}
    for e in sorted(ends):
        if e not in cams or e <= kick_frame:
            continue
        te = (e - kick_frame) / fps
        ball = cams[e].project(simulate(start, flight.params, np.array([te]))[0])[0]
        things: list[tuple[str, int | None, np.ndarray]] = [
            ("post", None, np.array([goal_x, near_y])), ("post", None, np.array([goal_x, far_y])),
            ("bar", None, np.array([goal_x, np.nan])),
        ]
        things += [("player", i, np.array(p, float)) for i, p in players.get(e, {}).items() if i not in exclude]
        for kind, tid, at in things:
            if kind != "bar":
                body = cams[e].project(np.array([[at[0], at[1], 1.2]]))[0]
                if not abs(body[0] - ball[0]) <= c["near_px"] * scale:
                    continue
            tries.append((e, te, kind, tid, at))

    out: list[tuple] = []
    for e, te, kind, tid, at in tries:
        keep = use <= e
        tt, cc, obs = t_use[keep], [cams_ for cams_, k in zip(cam_use, keep) if k], flight.seen[keep]

        def residual(q: np.ndarray) -> np.ndarray:
            r = _image_residual(*_track(cc, start, q, tt, fps), obs, c["px"] * scale)
            last_xyz = simulate(start, q, np.array([te]))
            x, y, z = last_xyz[:, 0].T
            if kind == "bar":
                end = [(x - at[0]) / 0.15, (z - BAR) / 0.15,
                       (np.clip(near_y - y, 0, None) + np.clip(y - far_y, 0, None)) / 0.15]
            else:
                s = 0.15 if kind == "post" else c["reach_m"]
                lo, hi = (0.0, BAR) if kind == "post" else c["keeper_z" if tid in keepers else "player_z"]
                end = [(x - at[0]) / s, (y - at[1]) / s,
                       (np.clip(lo - z, 0, None) + np.clip(z - hi, 0, None)) / 0.15]
            if kind == "player":  # and it is at him in the picture
                uv = np.nan_to_num(_project_all([cams[e]], last_xyz)[:, 0], posinf=1e4, neginf=-1e4)
                gap = np.clip(at[2:4] - uv, 0, None) + np.clip(uv - at[4:6], 0, None)
                end.append(np.linalg.norm(gap, axis=1) / (c["box_px"] * scale))
            return np.hstack([r, _prior(q), np.stack(end, axis=1)])

        p, cost = _solve(residual, flight.params)
        # sightings on the path after the touch, and frames before it without any, speak against it
        if turn is None:
            cost += c["miss"] * max(0, e - last) + 2 * c["miss"] * int((~keep).sum())
        else:
            cost += c["turn_cost"] * abs(e - turn)
        out.append((cost, e, te, kind, tid, p))
    if not out:
        return None
    costs = np.array([o[0] for o in out])
    weight = softmax(-costs / 2)
    by_thing: dict[tuple[str, int | None], float] = {}
    for o, w in zip(out, weight):  # one thing may explain the end at several moments
        by_thing[o[3], o[4]] = by_thing.get((o[3], o[4]), 0.0) + float(w)
    kind, tid = max(by_thing, key=lambda k: by_thing[k])
    cost, e, te, _, _, p = min((o for o in out if (o[3], o[4]) == (kind, tid)), key=lambda o: o[0])
    others = sorted(((*k, w) for k, w in by_thing.items() if k != (kind, tid)), key=lambda x: -x[2])
    frames = np.array([f for f in range(kick_frame + 1, e + 1) if f in cams], dtype=int)
    tf = (frames - kick_frame) / fps
    xyz = simulate(start, p, tf)[0]
    uv, half = _track([cams[int(f)] for f in frames], start, p[None], tf, fps)
    hit, seen = np.isin(frames, use), flight.seen[use <= e]
    across, _ = _off_path(seen - uv[0, hit], half[0, hit])
    new = replace(flight, frames=frames, xyz=xyz, uv=uv[0], hit=hit, params=p, seen=seen,
                  rms_px=float(np.sqrt(np.mean(across**2))))
    return new, Touch(kind, tid, e, xyz[-1], float(cost), by_thing[kind, tid], others)
