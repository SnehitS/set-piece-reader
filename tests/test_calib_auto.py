"""Automatic calibration: PnLCalib camera -> our pitch homography, seeds, shot following.

The PnLCalib networks are replaced by a stub camera model (the real model is checked on
real clips, which are never committed).
"""

from __future__ import annotations

import numpy as np
import pytest

from setpiece.calib.auto import (
    CameraFit,
    camera_to_homography,
    find_seeds,
)
from setpiece.calib.homography import project_points
from setpiece.calib.manual import calibrate_frames, detect_shots
from tests.test_calib_manual import H_IMG, IMG_TO_PITCH, PITCH_TO_IMG, W, _err_px, render


def _pnl_camera(C: np.ndarray, target: np.ndarray, f: float = 1500.0) -> np.ndarray:
    """3x4 PnLCalib-world projection for a camera at C looking at `target` (Z points down)."""
    fwd = (target - C) / np.linalg.norm(target - C)
    right = np.cross(fwd, [0.0, 0.0, -1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    K = np.array([[f, 0, 960.0], [0, f, 540.0], [0, 0, 1]])
    return K @ R @ np.hstack([np.eye(3), -C[:, None]])


def _project_pnl(P: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    q = P @ np.vstack([X, Y, np.zeros_like(X), np.ones_like(X)])
    return (q[:2] / q[2]).T


PTS = np.array([[105.0, 34.0], [99.5, 24.84], [88.5, 13.84], [94.0, 34.0], [88.5, 54.16]])


def test_camera_behind_near_touchline_maps_to_our_frame():
    C = np.array([0.0, 66.0, -16.0])  # halfway line, 32 m behind OUR near touchline, 16 m up
    P = _pnl_camera(C, np.array([45.0, 0.0, 0.0]))  # looking at the right-hand goal
    H, cam = camera_to_homography(P, C)
    assert cam == pytest.approx([52.5, -32.0])
    # our (x, y) is PnLCalib (x - 52.5, 34 - y)
    expect = _project_pnl(P, PTS[:, 0] - 52.5, 34.0 - PTS[:, 1])
    assert project_points(np.linalg.inv(H), PTS) == pytest.approx(expect, abs=1e-6)


def test_camera_on_far_side_is_rotated_to_the_near_side():
    C = np.array([0.0, -66.0, -16.0])  # PnLCalib put the camera behind the far touchline
    P = _pnl_camera(C, np.array([-45.0, 0.0, 0.0]))
    H, cam = camera_to_homography(P, C)
    assert cam[1] < 0  # always behind our near touchline (y = 0)
    assert cam == pytest.approx([52.5, -32.0])
    # the same image, read the other way round: our (x, y) = rotated PnLCalib point
    expect = _project_pnl(P, (105.0 - PTS[:, 0]) - 52.5, 34.0 - (68.0 - PTS[:, 1]))
    assert project_points(np.linalg.inv(H), PTS) == pytest.approx(expect, abs=1e-6)


class StubModel:
    """Returns a slightly wrong camera for every frame (as a real model would)."""

    def __init__(self, truth_by_id: dict[int, np.ndarray], height: float = 16.0) -> None:
        self.truth_by_id = truth_by_id
        self.height = height
        self.calls = 0

    def camera(self, frame: np.ndarray) -> CameraFit | None:
        self.calls += 1
        truth = self.truth_by_id.get(id(frame))
        if truth is None:  # e.g. a close-up the model gets badly wrong
            truth = IMG_TO_PITCH
        noisy = np.linalg.inv(truth).copy()
        noisy[0, 2] += 6.0
        noisy[1, 0] += 0.3
        return CameraFit(H=np.linalg.inv(noisy), camera_xy=np.array([52.5, -32.0]),
                         camera_height=self.height, n_keypoints=20, n_lines=6)


def _two_shots_and_a_close_up():
    T = np.array([[1, 0, 15.0], [0, 1, -6.0], [0, 0, 1]])
    a, b = render(), render(T @ PITCH_TO_IMG)
    close = np.full((H_IMG, W, 3), (40, 160, 120), np.uint8)
    frames = [a.copy() for _ in range(6)] + [close.copy() for _ in range(6)]
    frames += [b.copy() for _ in range(6)]
    truth = {id(f): IMG_TO_PITCH for f in frames[:6]}
    truth |= {id(f): np.linalg.inv(T @ PITCH_TO_IMG) for f in frames[12:]}
    return frames, truth, np.linalg.inv(T @ PITCH_TO_IMG)


def test_find_seeds_one_per_wide_shot_none_for_close_up():
    frames, truth, truth_b = _two_shots_and_a_close_up()
    shots = detect_shots(frames)
    seeds = find_seeds(frames, shots, StubModel(truth))
    assert sorted(shots[s.frame] for s in seeds) == [0, 2]
    for s in seeds:
        want = IMG_TO_PITCH if s.frame < 6 else truth_b
        assert _err_px(s.fit.H, want) < 1.5
        assert s.fit.inlier_frac >= 0.8


def test_find_seeds_rejects_implausible_camera_and_skips_hand_shots():
    frames, truth, _ = _two_shots_and_a_close_up()
    shots = detect_shots(frames)
    assert find_seeds(frames, shots, StubModel(truth, height=0.5)) == []
    masked = np.where(shots == 0, -1, shots)
    seeds = find_seeds(frames, masked, StubModel(truth))
    assert [shots[s.frame] for s in seeds] == [2]


def test_calibrate_frames_without_clicks():
    frames, truth, truth_b = _two_shots_and_a_close_up()
    cc = calibrate_frames(frames, None, model=StubModel(truth))
    assert all(_err_px(cc.H[i]) < 1.5 for i in range(6))
    assert all(cc.H[i] is None for i in range(6, 12))
    assert all(_err_px(cc.H[i], truth_b) < 1.5 for i in range(12, 18))

