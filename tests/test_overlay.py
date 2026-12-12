import numpy as np
import pandas as pd

from setpiece.calib.homography import project_points
from setpiece.pitch import normalise_direction, to_canonical
from setpiece.vision.detect import tile_offsets
from setpiece.vision.pipeline import load_homographies, save_homographies
from setpiece.viz.overlay import canonical_to_broadcast, draw_frame, pitch_polylines


def test_tile_offsets_cover_image():
    offs = tile_offsets(1920, 1080, (640, 640), (128, 128))
    covered = np.zeros((1080, 1920), bool)
    for x, y in offs:
        covered[y : y + 640, x : x + 640] = True
    assert covered.all()
    assert all(x + 640 <= 1920 and y + 640 <= 1080 for x, y in offs)
    assert tile_offsets(500, 400, (640, 640), (128, 128)) == [(0, 0)]


def test_canonical_to_broadcast_inverts_pipeline_transform():
    pts = np.array([[100.0, 60.0], [10.0, 5.0]])
    for side in ("L", "R"):
        for right in (True, False):
            canon = to_canonical(normalise_direction(pts, right), side)
            assert np.allclose(canonical_to_broadcast(canon, side, right), pts)


def test_homographies_roundtrip(tmp_path):
    Hs = [np.eye(3), None, np.diag([2.0, 2.0, 1.0])]
    save_homographies(tmp_path / "h.npz", Hs)
    back = load_homographies(tmp_path / "h.npz")
    assert back[1] is None and np.allclose(back[0], Hs[0]) and np.allclose(back[2], Hs[2])


def test_draw_frame_puts_lines_on_image():
    # image pixel = 10 * metre (pitch fits in 1050x680); H maps image -> pitch
    H = np.diag([0.1, 0.1, 1.0])
    frame = np.zeros((700, 1100, 3), np.uint8)
    rows = pd.DataFrame(
        {"frame": [0], "track_id": [3], "kind": ["player"], "team": ["att"], "name": [""],
         "x": [50.0], "y": [20.0], "t": [0.0]}
    )
    out = draw_frame(frame, H, rows, side="R", attacking_right=True)
    assert out.sum() > 0 and frame.sum() == 0
    # halfway line (x = 52.5 m) lands at u = 525 px
    half = pitch_polylines()[1]
    assert np.allclose(project_points(np.linalg.inv(H), half)[:, 0], 525)
    assert out[100:600, 525].any()
