import numpy as np
import pandas as pd

from setpiece.vision.evaluate import label_positions, match_people, score_frame

# image px -> pitch metres: 10 px per metre, attack toward the right, corner from y = 0
H = np.diag([0.1, 0.1, 1.0])


def person(x, y, team="att", kind="player", **kw):
    return {"team": team, "kind": kind, "box": [10 * x - 5, 10 * y - 20, 10 * x + 5, 10 * y], **kw}


def tracks(rows):
    df = pd.DataFrame(rows, columns=["x", "y", "kind", "team"])
    df["frame"] = 7
    df.attrs.update(side="R", attacking_right=True)
    return df


def test_feet_land_in_canonical_metres():
    xy = label_positions([person(100, 30)], H, "R", True)
    np.testing.assert_allclose(xy, [[100, 30]])
    np.testing.assert_allclose(label_positions([person(100, 30)], H, "L", True), [[100, 38]])


def test_far_pairs_do_not_steal_near_ones():
    truth = np.array([[100.0, 30.0], [100.0, 31.0]])
    found = np.array([[100.0, 31.1], [60.0, 10.0]])
    assert match_people(truth, found) == [(1, 0)]


def test_score_counts_found_extra_team_and_keeper():
    label = {
        "clip": "c",
        "frame": 7,
        "people": [
            person(105, 1, kind="taker"),
            person(100, 30, number=6),
            person(101, 35, "def"),
            person(104, 34, "def", "goalkeeper"),
        ],
    }
    df = tracks([
        (100.2, 30.0, "player", "att"),
        (101.0, 35.0, "player", "att"),
        (104.0, 34.1, "goalkeeper", "def"),
        (90.0, 10.0, "player", "def"),
    ])
    r = score_frame(label, df, [None] * 7 + [H])
    assert (r["people"], r["found"], r["extra"], r["team_ok"]) == (4, 3, 1, 2)
    assert not r["taker"] and r["gk"]
    assert r["missed"] == ["taker"] and r["wrong_team"] == ["def -> att"]
