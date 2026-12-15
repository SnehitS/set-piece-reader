"""Hand calibration: landmarks, line refinement, camera following, spare-ball filter."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from setpiece.calib.homography import project_points
from setpiece.calib.lines import line_mask, pitch_polylines, refine_homography
from setpiece.calib.manual import (
    LANDMARKS,
    Anchor,
    ManualCalibration,
    calib_path,
    calibrate_frames,
    fit_anchor,
)
from setpiece.vision.pipeline import select_ball

W, H_IMG = 960, 540
# pitch metres -> image px: a perspective view of the right-hand penalty area
_SRC = np.array([[105, 68], [105, 0], [80, 0], [80, 68]], np.float32)
_DST = np.array([[700, 120], [900, 520], [80, 520], [300, 120]], np.float32)
PITCH_TO_IMG = cv2.getPerspectiveTransform(_SRC, _DST)
IMG_TO_PITCH = np.linalg.inv(PITCH_TO_IMG)


def render(pitch_to_img: np.ndarray = PITCH_TO_IMG, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((H_IMG, W, 3), np.uint8)
    img[:] = (40, 140, 40)  # grass
    img[:100] = rng.integers(0, 255, (100, W, 3), dtype=np.uint8)  # "crowd"
    for line in pitch_polylines():
        p = project_points(pitch_to_img, line)
        cv2.polylines(img, [p.astype(np.int32)], False, (235, 235, 235), 3, cv2.LINE_AA)
    return img


def _err_px(H: np.ndarray, truth: np.ndarray = IMG_TO_PITCH) -> float:
    pts = np.array([[105, 34], [99.5, 24.84], [88.5, 13.84], [94, 34], [88.5, 54.16]])
    a = project_points(np.linalg.inv(H), pts)
    b = project_points(np.linalg.inv(truth), pts)
    return float(np.abs(a - b).max())


def test_landmarks_cover_both_goals_and_match_pitch():
    assert LANDMARKS["R_far_flag"] == (105.0, 68.0)
    assert LANDMARKS["L_near_flag"] == (0.0, 0.0)
    assert LANDMARKS["R_pen_spot"] == (94.0, 34.0)
    assert LANDMARKS["R_near_6yd_corner"] == pytest.approx((99.5, 34 - 9.16))
    # arc ends lie on the box line, 9.15 m from the spot
    x, y = LANDMARKS["R_far_arc_end"]
    assert x == pytest.approx(88.5) and np.hypot(x - 94, y - 34) == pytest.approx(9.15)


def test_line_mask_finds_painted_lines():
    m = line_mask(render())
    assert m.sum() > 1000
    p = project_points(PITCH_TO_IMG, np.array([[88.5, 34.0]]))[0].astype(int)
    assert m[p[1] - 3 : p[1] + 4, p[0] - 3 : p[0] + 4].any()


def test_refine_recovers_from_rough_homography():
    frame = render()
    noisy = PITCH_TO_IMG.copy()
    noisy[0, 2] += 8  # 8 px shift, small rotation-ish skew
    noisy[1, 0] += 0.4
    rough = np.linalg.inv(noisy)
    assert _err_px(rough) > 6
    fit = refine_homography(rough, frame)
    assert _err_px(fit.H) < 1.5
    assert fit.inlier_frac > 0.8


def test_fit_anchor_from_clicks_with_click_noise():
    rng = np.random.default_rng(1)
    names = ["R_far_flag", "R_far_box_goalline", "R_far_box_corner", "R_near_box_corner",
             "R_far_6yd_corner", "R_near_6yd_corner"]
    pts = project_points(PITCH_TO_IMG, np.array([LANDMARKS[n] for n in names]))
    pts = pts + rng.normal(0, 2.0, pts.shape)
    a = Anchor(0, {n: tuple(p) for n, p in zip(names, pts)})
    assert _err_px(fit_anchor(a, render()).H) < 1.5
    with pytest.raises(ValueError):
        fit_anchor(Anchor(0, dict(list(a.points.items())[:3])))
    with pytest.raises(ValueError):
        Anchor(0, {"not_a_landmark": (1.0, 2.0)}).arrays()


def test_calibration_json_roundtrip(tmp_path):
    c = ManualCalibration("clip_01", [Anchor(5, {"R_far_flag": (1.0, 2.0)})])
    p = c.save(calib_path("data/clips/clip_01.mp4", tmp_path))
    assert p.name == "clip_01.calib.json"
    back = ManualCalibration.load(p)
    assert back.clip == "clip_01" and back.anchors[0].frame == 5
    assert back.anchors[0].points["R_far_flag"] == (1.0, 2.0)


def test_calibrate_frames_follows_a_panning_camera():
    n, anchor = 12, 4
    truths, frames = [], []
    for t in range(n):
        T = np.array([[1, 0, -3.0 * (t - anchor)], [0, 1, 0.5 * (t - anchor)], [0, 0, 1]])
        p2i = T @ PITCH_TO_IMG
        truths.append(np.linalg.inv(p2i))
        frames.append(render(p2i, seed=0))
        # crowd texture must move with the camera too
        frames[-1][:100] = cv2.warpPerspective(render(seed=0), T, (W, H_IMG))[:100]
    names = ["R_far_flag", "R_far_box_corner", "R_near_box_corner", "R_near_6yd_corner",
             "R_far_6yd_corner"]
    pts = project_points(np.linalg.inv(truths[anchor]), np.array([LANDMARKS[k] for k in names]))
    calib = ManualCalibration("x", [Anchor(anchor, {k: tuple(p) for k, p in zip(names, pts)})])
    cc = calibrate_frames(frames, calib)
    assert all(H is not None for H in cc.H)
    assert max(_err_px(H, T) for H, T in zip(cc.H, truths)) < 2.0


def test_select_ball_drops_still_spare_ball_off_pitch():
    Hs = [np.eye(3)] * 30  # image px == pitch metres
    cands = []
    for f in range(30):
        cands.append((f, 107.0, 14.0, 0.9))  # spare ball 2 m behind the goal line, never moves
        cands.append((f, 104.5, 0.5, 0.5))  # match ball still at the corner arc (inside)
        if f > 20:
            cands.append((f, 110.0 + 3 * f, 30.0, 0.4))  # in the air, projects off the pitch
    picked = {f: (u, v) for f, u, v, _ in select_ball(cands, Hs)}
    assert picked[5] == (104.5, 0.5)
    assert picked[25] == (104.5, 0.5)  # moving off-pitch ball kept but less confident
    only_air = select_ball([c for c in cands if c[1] != 104.5], Hs)
    assert {f for f, *_ in only_air} == set(range(21, 30))


def test_select_ball_drops_still_false_balls_on_the_pitch_but_not_at_the_flag():
    Hs = [np.eye(3)] * 40
    cands = []
    for f in range(40):
        if f % 2 == 0:
            cands.append((f, 94.0, 34.0, 0.8))  # penalty spot seen as a ball, every other frame
        if f < 20:
            cands.append((f, 104.6, 0.6, 0.3))  # match ball waiting at the arc
        else:
            cands.append((f, 104.6 - 0.9 * (f - 20), 0.6 + 1.6 * (f - 20), 0.3))  # in flight
    picked = {f: (u, v) for f, u, v, _ in select_ball(cands, Hs)}
    assert set(picked) == set(range(40))
    assert all(v != (94.0, 34.0) for v in picked.values())
    assert picked[10] == (104.6, 0.6)


def test_transfer_covers_another_wide_shot_but_not_a_close_up():
    T = np.array([[1, 0, 15.0], [0, 1, -6.0], [0, 0, 1]])  # same camera, panned between shots
    shot_a = [render()] * 6
    close_up = [np.full((H_IMG, W, 3), (40, 160, 120), np.uint8)] * 6  # other grass, no lines
    shot_b = [render(T @ PITCH_TO_IMG)] * 6
    frames = shot_a + close_up + shot_b
    names = ["R_far_flag", "R_far_box_corner", "R_near_box_corner", "R_near_6yd_corner"]
    pts = project_points(PITCH_TO_IMG, np.array([LANDMARKS[k] for k in names]))
    calib = ManualCalibration("x", [Anchor(2, {k: tuple(p) for k, p in zip(names, pts)})])
    cc = calibrate_frames(frames, calib)
    assert len(np.unique(cc.shots)) == 3
    assert all(cc.H[i] is not None for i in range(6))
    assert all(cc.H[i] is None for i in range(7, 12))  # close-up: no lines, no transfer
    truth_b = np.linalg.inv(T @ PITCH_TO_IMG)
    assert all(_err_px(cc.H[i], truth_b) < 1.5 for i in range(12, 18))
    off = calibrate_frames(frames, calib, transfer=False)
    assert all(off.H[i] is None for i in range(12, 18))
