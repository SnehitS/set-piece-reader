import numpy as np
import pytest

from setpiece.vision.flight import find_turn, fit_flight, motion_candidates, resolve_contact, simulate
from tests.flight_scene import FPS, KICK, flight_candidates, launch

FLAG = (105.0, 68.0)
END = KICK + 42


@pytest.fixture(scope="module")
def cross():
    cams, cands, true = flight_candidates(launch(0.010, *FLAG), *FLAG, END)
    return cams, cands, true, fit_flight(cams, cands, KICK, FLAG)


def box(cam, xy):
    """Player box in pixels, feet at xy, 1.85 m tall."""
    (u, v), (_, top) = cam.project(np.array([[*xy, 0], [*xy, 1.85]]))
    return u - 12, top, u + 12, v


def test_flight_is_followed_to_its_end(cross):
    cams, _, true, fl = cross
    assert abs(int(fl.frames[-1]) - END) <= 2
    assert fl.hit.mean() > 0.85
    uv = np.array([cams[f].project(true[f])[0] for f in fl.frames.tolist()])
    assert np.median(np.linalg.norm(fl.uv - uv, axis=1)) < 6
    assert fl.spin > 0.003  # same bend as launched


def test_noise_alone_is_not_a_flight():
    cams, cands, _ = flight_candidates(launch(0.0, *FLAG), *FLAG, end=0)
    assert fit_flight(cams, cands, KICK, FLAG) is None


def test_the_player_at_the_ball_is_the_toucher(cross):
    cams, _, true, fl = cross
    at = true[END]
    people = {1: at[:2], 2: at[:2] + [-6.0, 1.0], 3: at[:2] + [-2.0, -5.0]}
    players = {f: {i: (*xy, *box(cams[f], xy)) for i, xy in people.items()} for f in cams}
    ended, touch = resolve_contact(fl, cams, players, KICK, FLAG)
    assert (touch.kind, touch.track_id) == ("player", 1)
    assert np.hypot(*(touch.xyz[:2] - at[:2])) < 1.5
    assert touch.share + sum(w for *_, w in touch.others) == pytest.approx(1)
    assert ended.frames[-1] == touch.frame


def test_turn_is_found_where_the_ball_flies_off_again(cross):
    cams, cands, true, fl = cross
    cands = dict(cands)
    for f in range(END + 1, END + 16):  # headed back out and up
        dt = (f - END) / FPS
        p = true[END] + np.array([-9.0, 5.0, 5.0]) * dt - np.array([0, 0, 4.9]) * dt**2
        cands[f] = np.vstack([np.append(cams[f].project(p)[0], 99.0), cands[f]])
    turn, seen = find_turn(fl, cams, cands, KICK, FLAG)
    assert abs(turn - END) <= 1 and seen >= 8


def test_spin_bends_left_of_travel():
    p = np.vstack([launch(0.01, *FLAG), launch(0.0, *FLAG)])
    bent, straight = simulate(np.array([*FLAG, 0.11]), p, np.array([1.5]))[:, 0]
    assert bent[0] > straight[0] + 2  # travelling toward -y, left is +x


def test_motion_candidates_see_the_ball_but_not_the_background():
    rng = np.random.default_rng(1)
    field = np.repeat(rng.integers(60, 90, (200, 300, 1), np.uint8), 3, axis=2)
    frames = []
    for x in (100, 130, 160):
        f = field.copy()
        f[80:90, x : x + 10] = (40, 230, 230)
        frames.append(f)
    c = motion_candidates(frames[0], frames[1], frames[2], (np.eye(3), np.eye(3)), 11)
    np.testing.assert_allclose(c[0, :2], [134.5, 84.5], atol=1)
