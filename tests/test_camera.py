import numpy as np

from setpiece.calib.camera import camera_from_homography
from tests.flight_scene import CENTRE, FOCAL, H_PX, W, homography


def test_camera_is_recovered_from_the_ground_homography():
    for goal_x in (0.0, 105.0):
        cam = camera_from_homography(homography(goal_x), W, H_PX)
        np.testing.assert_allclose(cam.centre, CENTRE, atol=1e-4)
        assert abs(cam.f - FOCAL) < 1e-2


def test_raised_points_project_above_the_ground():
    H = homography(105.0)
    cam = camera_from_homography(H, W, H_PX)
    ground, bar = cam.project(np.array([[105, 34, 0], [105, 34, 2.44]]))
    back = H @ np.append(ground, 1)
    np.testing.assert_allclose(back[:2] / back[2], [105, 34], atol=1e-6)
    # a vertical metre spans about f / distance pixels
    dist = np.linalg.norm(np.array([105, 34, 1]) - CENTRE)
    assert abs((ground[1] - bar[1]) - 2.44 * FOCAL / dist) < 6


def test_no_camera_from_a_flat_map():
    assert camera_from_homography(np.diag([0.05, 0.05, 1.0]), W, H_PX) is None
