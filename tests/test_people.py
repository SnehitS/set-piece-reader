import numpy as np
import pytest
import supervision as sv

from setpiece.vision.detect import KIND_KEY
from setpiece.vision.people import (
    PeopleDetector,
    extend_hidden_feet,
    group_boxes,
    label_kinds,
    merge_boxes,
    on_pitch,
    zoom_windows,
)


def test_on_pitch_keeps_players_and_drops_the_crowd():
    xy = [(100, 30), (106, 10), (107, 34), (108, 2), (108, 15), (60, -4), (np.nan, 3)]
    #      in play   just off   in net     taker     photographer  bench      no position
    assert on_pitch(np.array(xy)).tolist() == [True, True, True, True, False, False, False]


def test_merge_keeps_overlapping_people_but_not_duplicates_or_parts():
    b = np.array([
        [100, 100, 140, 200],  # person
        [102, 101, 141, 201],  # same person again
        [120, 95, 160, 195],  # somebody half behind him
        [105, 160, 135, 198],  # his legs
    ], float)
    assert merge_boxes(b, np.array([0.9, 0.5, 0.8, 0.6])).tolist() == [0, 2]


def test_box_around_two_people_is_dropped():
    b = np.array([[100, 100, 140, 200], [145, 105, 185, 205], [100, 100, 185, 205], [300, 100, 340, 200]], float)
    assert group_boxes(b).tolist() == [False, False, True, False]
    assert not group_boxes(b[[0, 1, 3]]).any()


def crowd(n=10):
    """People whose height grows down the image: top y -> height 60 + 0.1 y."""
    top = np.linspace(100, 500, n)
    x = np.linspace(50, 1500, n)
    return np.column_stack([x, top, x + 40, top + 60 + 0.1 * top])


def test_hidden_feet_are_extended_to_full_height():
    b = crowd()
    full = b[4].copy()
    b[4, 3] -= 40  # legs hidden ...
    front = np.array([[full[0] - 5, full[3] - 45, full[2] + 5, full[3] + 45]])  # ... by him
    out = extend_hidden_feet(np.vstack([b, front]))
    assert out[4, 3] == pytest.approx(full[3], abs=4)
    np.testing.assert_allclose(np.delete(out, 4, 0), np.delete(np.vstack([b, front]), 4, 0))


def test_short_box_with_nobody_in_front_is_left_alone():
    b = crowd()
    b[4, 3] -= 40  # crouching, not hidden
    np.testing.assert_allclose(extend_hidden_feet(b), b)


def test_kinds_come_from_the_soccer_detector():
    b = np.array([[0, 0, 40, 100], [100, 0, 140, 100], [200, 0, 240, 100]], float)
    s = np.array([[2, 0, 41, 99], [100, 60, 140, 100], [200, 0, 240, 100]], float)
    assert label_kinds(b, s, ["referee", "goalkeeper", "ball"]).tolist() == ["referee", "player", "player"]


def test_zoom_windows_cover_the_goal_and_the_visible_flag():
    # 20 px per metre; image x 0..1920 shows pitch x 20..116, image y 0..1080 shows y 68..14
    H = np.array([[0.05, 0, 20], [0, -0.05, 68], [0, 0, 1.0]])
    wins = zoom_windows(H, 1920, 1080)
    goal, flag = (105 - 20) * 20, (68 - 34) * 20
    assert any(x1 < goal < x2 and y1 < flag < y2 for x1, y1, x2, y2 in wins)
    assert any(x1 < goal < x2 and y1 <= 1 < y2 for x1, y1, x2, y2 in wins)  # flag at y = 68
    assert all(0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080 for x1, y1, x2, y2 in wins)


class FakeYolo:
    """Finds one person at a fixed place of the full image, whatever window it is given."""

    def __init__(self, boxes):
        self.boxes, self.calls = boxes, 0

    def predict(self, img, **kw):
        import torch
        from types import SimpleNamespace

        self.calls += 1
        b = self.boxes if self.calls == 1 else np.zeros((0, 4))
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor(b), conf=torch.ones(len(b)) * 0.9))]


def soccer(frame):
    return sv.Detections(
        xyxy=np.array([[1000, 500, 1040, 600], [700, 700, 710, 710]], np.float32),
        confidence=np.array([0.8, 0.7], np.float32),
        class_id=np.array([2, 0]),
        data={KIND_KEY: np.array(["referee", "ball"]), "class_name": np.array(["referee", "ball"])},
    )


def test_detector_joins_people_on_the_pitch_with_the_ball():
    H = np.array([[0.05, 0, 20], [0, -0.05, 68], [0, 0, 1.0]])
    model = FakeYolo(np.array([[1000.0, 500, 1040, 600], [1850, 100, 1890, 200]]))  # 2nd: off the pitch
    det = PeopleDetector(soccer, "unused.pt", device="cpu", model=model)
    out = det(np.zeros((1080, 1920, 3), np.uint8), H)
    assert out.data[KIND_KEY].tolist() == ["referee", "ball"]


def test_without_calibration_it_is_the_soccer_detector():
    det = PeopleDetector(soccer, "unused.pt", device="cpu", model=FakeYolo(np.zeros((0, 4))))
    assert len(det(np.zeros((1080, 1920, 3), np.uint8), None)) == 2
