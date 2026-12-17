"""Full camera from a pitch homography, for things off the ground (the ball in flight).

A homography only maps the ground plane. With square pixels and the optical axis at the image
centre (true for broadcast cameras, up to cropping), it also fixes the focal length, rotation and
position of the camera, so any 3D point can be projected. World frame: the broadcast pitch frame
of `calib.homography` (x along the near touchline, y away from the main camera), z up, metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from setpiece.pitch import PITCH_LENGTH, PITCH_WIDTH


@dataclass(frozen=True)
class Camera:
    P: np.ndarray  # 3x4 projection, world metres -> image pixels, third row = depth (m)
    f: float  # focal length, pixels
    centre: np.ndarray  # camera position, metres

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """(n, 3) world points -> (n, 2) pixels (NaN behind the camera)."""
        X = np.asarray(xyz, dtype=float).reshape(-1, 3)
        w = X @ self.P[:, :3].T + self.P[:, 3]
        depth = np.where(w[:, 2] > 0, w[:, 2], np.nan)
        return w[:, :2] / depth[:, None]

    def depth(self, xyz: np.ndarray) -> np.ndarray:
        X = np.asarray(xyz, dtype=float).reshape(-1, 3)
        return X @ self.P[2, :3] + self.P[2, 3]


def camera_from_homography(H: np.ndarray, width: int, height: int) -> Camera | None:
    """Camera behind `H` (image -> pitch metres). None if no real camera explains it."""
    c = np.array([[1, 0, width / 2], [0, 1, height / 2], [0, 0, 1.0]])
    try:
        G = np.linalg.inv(c) @ np.linalg.inv(np.asarray(H, dtype=float))
    except np.linalg.LinAlgError:
        return None
    a, b = G[:, 0], G[:, 1]
    # the pitch axes are perpendicular and equally long: two equations for 1 / f^2
    num = np.array([-(a[:2] @ b[:2]), b[:2] @ b[:2] - a[:2] @ a[:2]])
    den = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    if den @ den == 0:
        return None
    f2 = float(num @ den / (den @ den))
    if not np.isfinite(f2) or f2 <= 0:
        return None
    f = float(np.sqrt(f2))
    M = np.diag([1 / f, 1 / f, 1.0]) @ G
    M *= 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if M[2] @ np.array([PITCH_LENGTH / 2, PITCH_WIDTH / 2, 1.0]) < 0:
        M = -M  # the pitch is in front of the camera
    U, _, Vt = np.linalg.svd(np.column_stack([M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])]))
    R, t = U @ Vt, M[:, 2]
    centre = -R.T @ t
    if centre[2] <= 0:
        return None
    # keep the homography exact on the ground; only the z column comes from the rotation
    P = c @ np.diag([f, f, 1.0]) @ np.column_stack([M[:, 0], M[:, 1], R[:, 2], t])
    return Camera(P=P, f=f, centre=centre)
