import numpy as np
import pandas as pd
import pytest

from setpiece.features.build import build_corner_record
from setpiece.features.defence import defence_scheme
from setpiece.features.delivery import (
    analyse_delivery,
    classify_delivery,
    curvature,
    detect_first_contact,
)
from setpiece.features.runs import classify_run
from setpiece.features.setup import build_setup, select_setup_frame
from setpiece.features.taker import expected_swing, find_taker
from setpiece.features.zones import Zone
from setpiece.schema import CornerRecord, PlayerPos, Setup
from setpiece.scope import OutOfScopeError
from setpiece.synthetic import FLAVOURS, make_corner

MATCH = "2024-09-15_TOT_ARS"
CID = f"{MATCH}_03"


def build(df, side="L", foot="R", **kw):
    return build_corner_record(df, CID, MATCH, side, taker_foot=foot, **kw)


# --- synthetic generator -----------------------------------------------------------------


def test_synthetic_is_deterministic_and_in_schema():
    a, ta = make_corner("short", noise=0.2, missing_prob=0.1, seed=3)
    b, tb = make_corner("short", noise=0.2, missing_prob=0.1, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert ta == tb
    assert set(a["kind"]) == {"player", "goalkeeper", "referee", "ball"}
    assert a["t"].min() == pytest.approx(-3.0) and a["t"].max() == pytest.approx(3.0)
    ball = a[(a["kind"] == "ball") & (a["t"] <= 0)]
    clean, _ = make_corner("short")
    clean_ball = clean[(clean["kind"] == "ball") & (clean["t"] <= 0)]
    assert np.allclose(clean_ball[["x", "y"]], [105.0, 0.0])
    assert len(ball) == len(clean_ball)


# --- taker / swing -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "side,foot,swing",
    [("L", "R", "in"), ("L", "L", "out"), ("R", "R", "out"), ("R", "L", "in"), ("L", None, None)],
)
def test_expected_swing_table(side, foot, swing):
    assert expected_swing(side, foot) == swing


def test_find_taker():
    df, _ = make_corner(taker_name="Saka", noise=0.2, missing_prob=0.1)
    tid, name = find_taker(df)
    assert name == "Saka" and tid == 1


# --- setup -------------------------------------------------------------------------------


def test_setup_frame_is_pre_kick_and_counts():
    df, truth = make_corner("gk_crowd_far_post")
    frame = select_setup_frame(df)
    assert df.loc[df["frame"] == frame, "t"].iloc[0] < 0
    setup = build_setup(df, taker_id=1)
    c = setup.counts
    assert c["gk_crowd"] == truth["gk_crowd"] == 3
    assert c["att_in_box"] == truth["att_in_box"] == 6
    assert c["att_in_six"] == 3
    assert c["att_edge_box"] == 1
    assert c["att_short"] == 0
    assert setup.gk is not None and setup.gk.is_gk
    assert all(p.team == "def" and not p.is_gk for p in setup.defenders)


def test_short_and_n_box_counts():
    df, _ = make_corner("short")
    assert build_setup(df, 1).counts["att_short"] == 1
    for n in (3, 8):
        df, truth = make_corner("gk_crowd_far_post", n_box=n)
        assert truth["att_in_box"] == n
        assert build_setup(df, 1).counts["att_in_box"] == n


# --- defence -----------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["zonal", "man", "mixed"])
def test_defence_label_from_synthetic(scheme):
    df, truth = make_corner("gk_crowd_far_post", scheme=scheme, noise=0.1)
    d = defence_scheme(build_setup(df, 1), taker_id=1)
    assert d.label == truth["defence"] == scheme
    assert d.post_players == 1


def test_defence_toy_setup():
    att = [PlayerPos(track_id=i, team="att", x=96.0, y=30.0 + 3 * i) for i in range(3)]
    man = [PlayerPos(team="def", x=97.0, y=30.2 + 3 * i) for i in range(3)]  # goal-side, tight
    behind = PlayerPos(team="def", x=95.0, y=30.0)  # tight but NOT goal-side -> zonal
    post = PlayerPos(team="def", x=104.8, y=30.6)
    d = defence_scheme(Setup(attackers=att, defenders=man + [behind, post]))
    assert (d.man_markers, d.zonal, d.post_players, d.label) == (3, 1, 1, "man")


# --- delivery ----------------------------------------------------------------------------


EXPECTED = {
    "gk_crowd_far_post": Zone.FAR_POST,
    "near_post_flick": Zone.NEAR_POST,
    "short": Zone.SHORT,
    "edge_recycle": Zone.EDGE_BOX,
    "outswing_pen_spot": Zone.PEN_SPOT,
}


@pytest.mark.parametrize("flavour", FLAVOURS)
@pytest.mark.parametrize("side,foot", [("L", "R"), ("R", "R")])
def test_flavour_zone_contact_delivery(flavour, side, foot):
    df, truth = make_corner(flavour, side=side, taker_foot=foot, scheme="man")
    rec = build(df, side, foot)
    assert truth["target_zone"] == EXPECTED[flavour]
    assert rec.target_zone == truth["target_zone"]
    assert rec.first_contact is not None
    assert rec.first_contact.name == truth["first_contact"]
    assert rec.first_contact.team == "att"
    assert rec.first_contact.t == pytest.approx(truth["contact_t"], abs=0.081)
    assert rec.delivery == truth["delivery"]
    assert rec.observed_swing == truth["observed_swing"]
    assert rec.expected_swing == expected_swing(side, foot)


@pytest.mark.parametrize(
    "swing,delivery", [("in", "INSWING"), ("out", "OUTSWING"), ("driven", "DRIVEN")]
)
def test_forced_swing(swing, delivery):
    df, truth = make_corner("edge_recycle", swing=swing, noise=0.1, seed=1)
    res = analyse_delivery(df, taker_id=1)
    assert res.delivery == truth["delivery"] == delivery


def test_curvature_sign_convention():
    # canonical flag (105, 0) to the far post; bending toward the goal line (+x) = inswing
    s = np.linspace(0, 1, 30)[:, None]
    p0, p1 = np.array([105.0, 0.0]), np.array([102.0, 39.0])
    chord = p0 * (1 - s) + p1 * s
    bulge = 4 * s * (1 - s)
    inswing = chord + bulge * np.array([-3.0, 0.0])  # bows away from goal, curls back in
    outswing = chord + bulge * np.array([3.0, 0.0])
    assert curvature(inswing) > 0.02
    assert curvature(outswing) < -0.02
    assert abs(curvature(chord)) < 1e-9
    assert classify_delivery(curvature(inswing), 39.1, 20.0, Zone.FAR_POST, "att") == (
        "INSWING",
        "in",
    )
    assert classify_delivery(curvature(outswing), 39.1, 20.0, Zone.FAR_POST, "att") == (
        "OUTSWING",
        "out",
    )
    assert classify_delivery(0.001, 39.1, 28.0, Zone.FAR_POST, "att") == ("DRIVEN", None)
    assert classify_delivery(0.05, 12.0, 11.0, Zone.SHORT, "att") == ("SHORT", None)
    assert classify_delivery(None, 39.0, None, None, None) == ("UNKNOWN", None)


def _bridged(df, lo, hi):
    """Ball rows with lo < t < hi turned into interpolation (as the vision stage bridges gaps)."""
    df = df.copy()
    df["interpolated"] = False
    m = (df["kind"] == "ball") & (df["t"] > lo) & (df["t"] < hi)
    df.loc[m, "interpolated"] = True
    return df


def test_swing_needs_the_ball_seen_in_flight():
    df, truth = make_corner("gk_crowd_far_post", side="L", taker_foot="R", noise=0.0, seed=2)
    assert analyse_delivery(df, taker_id=1).observed_swing == truth["observed_swing"]
    res = analyse_delivery(_bridged(df, 0.05, truth["contact_t"] - 0.1), taker_id=1)
    assert res.observed_swing is None and res.curvature is None
    assert res.delivery == "UNKNOWN"
    assert res.contact is not None  # the ball was still seen at the contact


def test_spare_ball_before_the_kick_does_not_make_a_corner_short():
    df, truth = make_corner("gk_crowd_far_post", side="L", taker_foot="R", noise=0.0, seed=2)
    df = df.copy()
    spare = (df["kind"] == "ball") & (df["t"] < 0)
    df.loc[spare, ["x", "y"]] = [101.0, 33.0]  # a false ball in the box before the kick
    assert analyse_delivery(df, taker_id=1).delivery != "SHORT"


def test_contact_needs_the_ball_seen_near_it():
    df, truth = make_corner("gk_crowd_far_post", side="L", taker_foot="R", noise=0.0, seed=2)
    res = analyse_delivery(_bridged(df, 0.05, truth["contact_t"] + 1.0), taker_id=1)
    assert res.contact is None and res.target_zone is None


def test_contact_ignores_taker():
    df, truth = make_corner("short")
    _, contact = detect_first_contact(df, taker_id=1)
    assert contact.name == truth["first_contact"]


# --- runs --------------------------------------------------------------------------------

GK = (104.0, 33.5)


@pytest.mark.parametrize(
    "start,end,defs,expected",
    [
        ((99.0, 10.0), (100.0, 7.5), [], "SHORT_OPTION"),
        ((103.0, 33.0), (103.1, 33.2), [], "GK_SCREEN"),
        ((86.5, 30.0), (87.0, 31.0), [], "EDGE_RECYCLE"),
        ((97.5, 34.0), (97.6, 34.0), [(99.5, 34.0)], "BLOCKER"),
        ((97.5, 34.0), (97.6, 34.0), [], "DECOY"),
        ((95.5, 33.0), (101.8, 28.5), [], "NEAR_POST_RUN"),
        ((96.5, 31.0), (102.5, 39.0), [], "FAR_POST_RUN"),
        ((98.0, 36.0), (94.0, 41.5), [], "PEEL_OFF"),
        ((90.5, 38.0), (94.5, 34.5), [], "CENTRAL_ATTACK"),
        ((90.0, 40.0), (90.0, 37.0), [], "DECOY"),  # moves, but no meaningful run
    ],
)
def test_classify_run_rules(start, end, defs, expected):
    centroid = (100.0, 34.0)
    assert classify_run(start, end, GK, GK, defs, centroid) == expected


@pytest.mark.parametrize("flavour", FLAVOURS)
@pytest.mark.parametrize("scheme", ["zonal", "man"])
def test_runs_for_key_players(flavour, scheme):
    df, truth = make_corner(flavour, scheme=scheme)
    rec = build(df)
    got = {r.name: r.type for r in rec.runs}
    assert "Rice" not in got  # taker excluded
    for name, run in truth["runs"].items():
        assert got[name] == run, name


# --- robustness --------------------------------------------------------------------------


@pytest.mark.parametrize("flavour", FLAVOURS)
@pytest.mark.parametrize("seed", [0, 1])
def test_noise_and_missing_frames(flavour, seed):
    df, truth = make_corner(flavour, scheme="mixed", noise=0.3, missing_prob=0.1, seed=seed)
    rec = build(df)
    assert rec.target_zone == truth["target_zone"]
    assert rec.first_contact.name == truth["first_contact"]
    assert rec.delivery == truth["delivery"]
    assert rec.defence.label == "mixed"
    assert rec.taker == "Rice"
    got = {r.name: r.type for r in rec.runs}
    assert sum(got.get(n) == r for n, r in truth["runs"].items()) >= len(truth["runs"]) - 1


def test_long_ball_gap_after_kick_does_not_crash():
    df, _ = make_corner("gk_crowd_far_post")
    gap = (df["kind"] == "ball") & (df["t"] > 0.1) & (df["t"] < 1.5)
    df.loc[gap, ["x", "y"]] = np.nan
    rec = build(df)
    assert rec.delivery in ("INSWING", "OUTSWING", "DRIVEN", "SHORT", "UNKNOWN")


def test_no_ball_and_empty_tracks():
    df, _ = make_corner("gk_crowd_far_post")
    rec = build(df[df["kind"] != "ball"])
    assert rec.delivery == "UNKNOWN" and rec.target_zone is None and rec.first_contact is None
    assert rec.taker == "Rice" and rec.setup.counts["gk_crowd"] == 3
    empty = df.iloc[0:0]
    rec = build(empty, taker_name="Saka")
    assert rec.taker == "Saka" and rec.runs == [] and rec.defence.label == "unknown"


def test_record_metadata_and_roundtrip(tmp_path):
    df, _ = make_corner("near_post_flick", side="R", taker_foot="L")
    rec = build(
        df, "R", "L", taker_name="Odegaard", minute=34, score_state=1, outcome={"shot": True}
    )
    assert rec.opponent == "TOT" and rec.season == "2024/25" and rec.jover_era
    assert rec.taker == "Odegaard" and rec.expected_swing == "in" and rec.outcome.shot
    rec.save(tmp_path / "c.json")
    assert CornerRecord.load(tmp_path / "c.json") == rec


def test_out_of_scope_match_rejected():
    df, _ = make_corner()
    with pytest.raises(OutOfScopeError):
        build_corner_record(df, "2019-05-01_ARS_BHA_01", "2019-05-01_ARS_BHA", "L")
    with pytest.raises(OutOfScopeError):
        build_corner_record(df, "2024-09-15_TOT_CHE_01", "2024-09-15_TOT_CHE", "L")
