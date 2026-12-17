import numpy as np
import pandas as pd
import pytest

from setpiece.features.build import build_corner_record
from setpiece.features.delivery import analyse_delivery


def tracks(touched, bend=3.0, woodwork_y=37.6):
    """A fitted flight from the flag to the far post, bulging `bend` m away from the goal line."""
    end, rows = 40, []
    for f in range(-20, 60):
        base = {"frame": f + 100, "t": f / 25, "name": "", "interpolated": False}
        for tid, team, x, y in ((1, "att", 103.5, 37), (2, "def", 102.5, 37), (3, "att", 103, 39), (9, "att", 105, 0.5)):
            rows.append({**base, "track_id": tid, "kind": "player", "team": team, "x": x, "y": y,
                         "name": "Gabriel" if tid == 1 else ""})
        if 0 < f <= end:
            s = f / end
            rows.append({**base, "track_id": -1, "kind": "ball", "team": "ball",
                         "x": 105 - 1.5 * s - 4 * bend * s * (1 - s), "y": 37.6 * s})
    df = pd.DataFrame(rows)
    df.attrs["flight"] = {"touch_frame": 100 + end, "x": 103.5, "y": woodwork_y, "z": 2.0, "touched": [
        {"kind": k, "track_id": i, "share": w} for k, i, w in touched]}
    return df


def test_clear_toucher_is_named_and_the_path_gives_the_swing():
    r = analyse_delivery(tracks([("player", 1, 0.6), ("player", 2, 0.4)]))
    assert (r.contact.team, r.contact.track_id, r.contact.name) == ("att", 1, "Gabriel")
    assert r.contact.t == pytest.approx(1.6) and r.target_zone is not None
    assert (r.delivery, r.observed_swing) == ("INSWING", "in")
    assert analyse_delivery(tracks([("player", 1, 1.0)], bend=-3.0)).observed_swing == "out"


def test_unclear_toucher_keeps_the_place_and_the_surer_team():
    c = analyse_delivery(tracks([("player", 1, 0.34), ("player", 3, 0.30), ("player", 2, 0.30)])).contact
    assert c.team == "att" and c.track_id is None and c.name == ""
    c = analyse_delivery(tracks([("player", 1, 0.4), ("player", 2, 0.3), ("post", None, 0.3)])).contact
    assert c.team == "unknown" and c.track_id is None and (c.x, c.y) == (103.5, 37.6)


def test_woodwork_is_a_place_without_a_player():
    c = analyse_delivery(tracks([("post", None, 0.7), ("player", 1, 0.3)])).contact
    assert c.woodwork and c.team == "unknown" and c.track_id is None


def test_team_corrected_in_the_labeller_counts():
    df = tracks([("player", 1, 0.9)])
    df.loc[df["track_id"] == 1, "team"] = "def"
    assert analyse_delivery(df).contact.team == "def"


def test_record_is_built_from_a_flight():
    rec = build_corner_record(tracks([("player", 1, 0.9)]), "2025-12-13_ARS_WOL_04", "2025-12-13_ARS_WOL", "L")
    assert rec.delivery == "INSWING" and rec.first_contact.name == "Gabriel"
    assert np.allclose(rec.ball_path[-1], (103.5, 37.6), atol=2)
