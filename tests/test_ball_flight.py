import numpy as np
import pandas as pd
import pytest

from setpiece.pitch import from_canonical, normalise_direction
from setpiece.vision import ball_flight
from setpiece.vision.ball_flight import add_flight
from tests.flight_scene import H_PX, KICK, W, flight_candidates, homography, launch

TOWARD_GOAL = 0.010


def scene(monkeypatch, side, right, end=KICK + 42, pull=TOWARD_GOAL):
    """Tracks of a corner whose ball bends toward the goal line, and its true end (canonical)."""
    goal_x, flag_y = normalise_direction(from_canonical(np.array([[105.0, 0.0]]), side), right)[0]
    # left of travel is toward the goal line or away from it, depending on corner and direction
    left_is_goalward = (flag_y > 0) == (goal_x > 0)
    params = launch(pull if left_is_goalward else -pull, goal_x, flag_y)
    _, cands, true = flight_candidates(params, goal_x, flag_y, end)
    frames = {f: np.zeros((H_PX, W, 3), np.uint8) for f in cands}
    monkeypatch.setattr(ball_flight, "_read", lambda *a: frames)
    monkeypatch.setattr(ball_flight, "_candidates", lambda *a: cands)
    at = ball_flight._to_canonical(true[end][None, :2], side, right)[0]
    cam = ball_flight.camera_from_homography(homography(goal_x), W, H_PX)
    (u, v), (_, top) = cam.project(np.array([[*true[end][:2], 0], [*true[end][:2], 1.85]]))
    rows = []
    for f in range(KICK - 5, KICK + 70):
        base = {"frame": f, "t": (f - KICK) / 25, "name": "", "conf": 0.9, "interpolated": False}
        rows.append({**base, "track_id": 7, "kind": "player", "team": "att", "x": at[0], "y": at[1],
                     "box_x1": u - 12, "box_y1": top, "box_x2": u + 12, "box_y2": v})
        rows.append({**base, "track_id": 8, "kind": "player", "team": "def", "x": at[0] - 7, "y": at[1],
                     "box_x1": 0, "box_y1": 0, "box_x2": 20, "box_y2": 90})
        rows.append({**base, "track_id": -1, "kind": "ball", "team": "ball", "x": 60.0, "y": 60.0})  # false ball
    df = pd.DataFrame(rows)
    df.attrs.update(side=side, attacking_right=right, kick_frame=KICK)
    return df, [homography(goal_x)] * (KICK + 70), at


@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("right", [True, False])
def test_flight_lands_in_canonical_metres_from_every_corner(monkeypatch, tmp_path, side, right):
    df, Hs, at = scene(monkeypatch, side, right)
    out = add_flight(df, "clip.mp4", Hs)
    out.to_parquet(tmp_path / "x.parquet")
    out = pd.read_parquet(tmp_path / "x.parquet")  # what later stages see
    flight = out.attrs["flight"]
    assert flight["touched"][0]["track_id"] == 7
    assert np.hypot(flight["x"] - at[0], flight["y"] - at[1]) < 1.5
    ball = out[(out["kind"] == "ball") & out["frame"].between(KICK + 1, flight["touch_frame"])]
    assert ball["frame"].is_unique and ball["z"].max() > 2.5
    assert np.hypot(ball["x"].iloc[0] - 105, ball["y"].iloc[0]) < 2  # leaves the canonical flag
    assert len(out[out["kind"] == "player"]) == len(df[df["kind"] == "player"])


def test_without_a_flight_the_tracks_stay_as_they_are(monkeypatch):
    df, Hs, _ = scene(monkeypatch, "L", True, end=KICK + 1)
    with pytest.warns(UserWarning, match="not found"):
        pd.testing.assert_frame_equal(add_flight(df, "clip.mp4", Hs), df)


def test_without_calibration_the_tracks_stay_as_they_are(monkeypatch):
    df, Hs, _ = scene(monkeypatch, "L", True)
    with pytest.warns(UserWarning, match="not found"):
        pd.testing.assert_frame_equal(add_flight(df, "clip.mp4", [None] * len(Hs)), df)
