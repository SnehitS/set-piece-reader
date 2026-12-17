"""A main camera and corners struck in front of it, for the ball-flight tests."""

import numpy as np

from setpiece.calib.camera import camera_from_homography
from setpiece.pitch import PITCH_LENGTH
from setpiece.vision.flight import BALL_M, MEAN, simulate

W, H_PX, KICK, FPS = 1920, 1080, 10, 25.0
CENTRE, FOCAL = np.array([52.5, -31.0, 15.5]), 2600.0


def homography(goal_x):
    """Image -> pitch for a camera behind the near touchline looking at that end's goal area."""
    look = np.array([goal_x - np.sign(goal_x - 52.5) * 4, 48.0, 1.0]) - CENTRE
    z = look / np.linalg.norm(look)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H_PX / 2], [0, 0, 1]])
    P = K @ np.column_stack([R, -R @ CENTRE])
    return np.linalg.inv(P[:, [0, 1, 3]])


def launch(side_force, goal_x, flag_y):
    """Parameters of a cross to the middle of the goal mouth."""
    p = MEAN.copy()
    out = -np.sign(goal_x - 52.5)
    p[:3] = out * 4.0, (22.0 if flag_y == 0 else -22.0), 9.5
    p[3] = side_force
    return p


def flight_candidates(params, goal_x, flag_y, end, rng=None, n_false=25, miss=0.05):
    """(cameras, candidates, true xyz per frame) with the ball seen until frame `end`."""
    rng = rng or np.random.default_rng(0)
    cam = camera_from_homography(homography(goal_x), W, H_PX)
    frames = np.arange(KICK + 1, KICK + 70)
    xyz = simulate(np.array([goal_x, flag_y, BALL_M / 2]), params, (frames - KICK) / FPS)[0]
    uv = cam.project(xyz)
    cands = {}
    for k, f in enumerate(frames):
        c = np.column_stack([rng.uniform(0, W, n_false), rng.uniform(0, H_PX, n_false)])
        if f <= end and rng.random() > miss:
            c = np.vstack([uv[k] + rng.normal(0, 1, 2), c])
        cands[int(f)] = np.column_stack([c, np.arange(len(c), 0, -1.0)])
    return {int(f): cam for f in frames}, cands, dict(zip(frames.tolist(), xyz))


assert PITCH_LENGTH == 105
