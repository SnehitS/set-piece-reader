import numpy as np
import pandas as pd

from setpiece.vision.team import find_officials
from setpiece.vision.track import drop_doubles, torso_visible, track_people

RED, BLUE = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])


def scene(paths, looks, n, pan=0.0):
    """Detections of people walking along `paths` (frame -> x, top y), 40 x 100 px boxes."""
    rows, feats, who = [], [], []
    for f in range(n):
        for k, path in enumerate(paths):
            p = path(f)
            if p is not None:
                x, y = p[0] - pan * f, p[1]
                rows.append((f, x - 20, y, x + 20, y + 100))
                feats.append(looks[k])
                who.append(k)
    r = np.array(rows, float)
    Hs = [np.array([[0.05, 0, 0.05 * pan * f], [0, 0.05, 0], [0, 0, 1.0]]) for f in range(n)]
    ids = track_people(r[:, 0].astype(int), r[:, 1:], np.full(len(r), 0.9), np.array(feats), Hs, np.zeros(n, int))
    return ids, np.array(who)


def test_crossing_players_of_two_teams_keep_their_ids():
    ids, who = scene([lambda f: (300 + 6 * f, 200), lambda f: (540 - 6 * f, 206)], [RED, BLUE], 40)
    assert len(set(ids[who == 0])) == 1 and len(set(ids[who == 1])) == 1
    assert ids[who == 0][0] != ids[who == 1][0]


def test_an_id_does_not_jump_to_the_other_team_when_a_player_vanishes():
    gone = [lambda f: (300, 200) if f < 15 else None, lambda f: (320, 205) if f >= 15 else None]
    ids, who = scene(gone, [RED, BLUE], 30)
    assert not set(ids[who == 0]) & set(ids[who == 1])


def test_player_hidden_for_a_while_is_picked_up_again_in_a_panning_shot():
    ids, who = scene([lambda f: (800 + 2 * f, 200) if not 10 <= f < 20 else None], [RED], 40, pan=12)
    assert set(ids) == {1}


def test_tracks_end_at_a_cut_and_flickers_are_dropped():
    r = np.array([[f, 100, 100, 140, 200] for f in range(20)] + [[3, 500, 100, 540, 200]], float)
    r = r[np.argsort(r[:, 0], kind="stable")]
    shots = (np.arange(20) >= 10).astype(int)
    ids = track_people(r[:, 0].astype(int), r[:, 1:], np.full(21, 0.9), np.tile(RED, (21, 1)), [np.eye(3)] * 20, shots)
    assert len(set(ids[ids > 0])) == 2 and (ids == -1).sum() == 1


def test_torso_visible_only_counts_people_in_front():
    b = np.array([[100, 100, 140, 200], [100, 130, 140, 230], [300, 100, 340, 200]], float)
    v = torso_visible(b)
    assert v[0] < 0.6 and v[1] == 1 and v[2] == 1


def frame_table(rows):
    df = pd.DataFrame(rows, columns=["track_id", "box_x1", "box_y1", "box_x2", "box_y2", "interpolated"])
    df["frame"] = 1
    return df


def test_drop_doubles_removes_the_filled_in_copy_but_keeps_neighbours():
    df = frame_table([
        (1, 100, 100, 140, 200, False),
        (2, 103, 102, 143, 203, True),  # ghost of 1
        (3, 110, 118, 150, 218, False),  # somebody standing in front of 1
    ])
    assert drop_doubles(df)["track_id"].tolist() == [1, 3]


def test_assistant_referee_by_the_flag_is_an_official():
    kits = {0: [0, 0, 1.0, 0], 1: [0, 0, 0, 1.0]}  # team histograms
    black = [1.0, 0, 0, 0]
    ids = np.repeat([1, 2, 3, 4, 5], 6)
    hist = {1: kits[0], 2: kits[1], 3: black, 4: kits[0], 5: kits[1]}
    feats = np.sqrt(np.array([hist[i] for i in ids]))
    # the official is in one of the clusters, as a small part of it
    feats = np.vstack([feats, np.repeat(np.sqrt([kits[0]]), 400, 0)])
    ids = np.r_[ids, np.repeat(6, 400)]
    cluster = {1: 0, 2: 1, 3: 0, 4: 0, 5: 1, 6: 0}
    pos = {1: (100, 30), 2: (101, 31), 3: (104, -1.7), 4: (105.6, 0.5), 5: (90, 40), 6: (95, 30)}
    assert find_officials(feats, ids, cluster, {k: np.array(v, float) for k, v in pos.items()}) == [3]
