"""Flag watch: kick frame from the still ball at the flag disappearing."""

import numpy as np

from setpiece.vision.kickwatch import KICKWATCH_DEFAULTS, flag_patch, kick_from_patches

N = int(round(2 * KICKWATCH_DEFAULTS["radius_m"] / KICKWATCH_DEFAULTS["res_m"]))
GRASS = (60, 140, 70)


def _patch(ball: bool, taker: bool = False, rng=None) -> tuple[np.ndarray, np.ndarray]:
    p = np.empty((N, N, 3), np.uint8)
    p[:] = GRASS
    if rng is not None:
        p = np.clip(p + rng.normal(0, 4, p.shape), 0, 255).astype(np.uint8)
    c = N // 2
    p[c - 1 : c + 1, :] = (230, 230, 230)  # a painted line through the flag: static, never changes
    if ball:
        p[c - 12 : c + 2, c + 1 : c + 7] = (40, 220, 230)  # yellow ball (streak: it has height)
    if taker:
        p[c - 12 : c + 6, c - 2 : c + 10] = (40, 40, 200)  # red shirt covering the ball
    return p, np.ones((N, N), bool)


def _seq(kick: int, n: int = 120, occl=(), after_occl=()):
    rng = np.random.default_rng(0)
    return {
        f: _patch(f < kick, taker=f in occl or f in after_occl, rng=rng) for f in range(n)
    }


def test_kick_is_where_the_still_ball_disappears():
    kw = kick_from_patches(_seq(70))
    assert kw.frame == 70
    assert kw.step > 0.8


def test_taker_standing_over_the_ball_does_not_move_the_kick():
    kw = kick_from_patches(_seq(68, occl=set(range(60, 66))))
    assert kw.frame is not None and abs(kw.frame - 68) <= 1


def test_moving_follow_through_does_not_move_the_kick():
    # the taker crosses the spot after the kick. (A body that froze there for ~8 frames and
    # then left would look like a bigger "ball": a known limit of the method.)
    pts = _seq(68)
    c = N // 2
    for n, f in enumerate(range(69, 79)):
        x = c - 14 + 3 * n
        pts[f][0][c - 12 : c + 6, x : x + 4] = (40, 40, 200)
    kw = kick_from_patches(pts)
    assert kw.frame is not None and abs(kw.frame - 68) <= 1


def test_expected_time_beats_a_slightly_bigger_later_event():
    # real later events (camera panning away) reached ~1.5x the ball's pixels (176 vs 120)
    pts = _seq(70, n=160)
    c = N // 2
    for f in range(80, 130):  # stands by the flag, leaves at 130: 14 x 9 px vs the ball's 14 x 6
        pts[f][0][c - 12 : c + 2, c - 12 : c - 3] = (40, 40, 200)
    assert kick_from_patches(pts, expect=75).frame == 70


def test_no_ball_at_the_flag_means_no_kick():
    kw = kick_from_patches(_seq(0))  # shot starts after the kick: nothing ever leaves
    assert kw.frame is None


def test_window_limits_the_search():
    pts = _seq(70)
    assert kick_from_patches(pts, window=(40, 100)).frame == 70
    assert kick_from_patches(pts, window=(75, 119)).frame is None


def test_flag_off_screen_frames_are_skipped():
    pts = _seq(70)
    for f in range(20, 50):
        p, v = pts[f]
        pts[f] = (p, np.zeros_like(v))  # spot outside the image
    assert kick_from_patches(pts).frame == 70


def test_flag_patch_warps_the_pitch_around_the_flag():
    # image = pitch seen straight down at 10 px per metre: image -> pitch H
    s = 10.0
    H = np.array([[1 / s, 0, 0], [0, -1 / s, 69.0], [0, 0, 1]])  # image top = y 69
    img = np.zeros((int(69 * s), int(106 * s), 3), np.uint8)  # to x 106, y 0..69
    u, v = int(104 * s), int((69 - 67) * s)  # a mark at pitch (104, 67)
    img[v - 2 : v + 3, u - 2 : u + 3] = 255
    out = flag_patch(img, H, (105.0, 68.0))
    assert out is not None
    patch, valid = out
    ys, xs = np.nonzero(patch[..., 0] > 128)
    res, r = KICKWATCH_DEFAULTS["res_m"], KICKWATCH_DEFAULTS["radius_m"]
    # patch column = (x - (105 - r)) / res, patch row = ((68 + r) - y) / res
    assert abs(xs.mean() - (104 - 105 + r) / res) < 2
    assert abs(ys.mean() - (68 + r - 67) / res) < 2
    # the image ends at x = 106 (patch column 60) and y = 69 (patch row 20)
    assert valid[25:, :59].all() and not valid[:, 61:].any() and not valid[:18].any()
    assert flag_patch(img, H, (0.0, -30.0)) is None  # flag outside the image



def test_kick_by_shot_ignores_an_unrelated_earlier_shot():
    from setpiece.vision.kickwatch import kick_by_shot

    rng = np.random.default_rng(1)
    pts = {}
    for f in range(40):  # another moment of the match: a player crosses the flag area
        pts[f] = _patch(False, taker=20 <= f < 40, rng=rng)
    for f in range(40, 120):  # the corner shot: ball at the flag until frame 85
        pts[f] = _patch(f < 85, rng=rng)
    shots = np.array([0] * 40 + [1] * 80)
    assert kick_by_shot(pts, shots).frame == 85
