"""`make_corner(variation=...)`: opt-in per-corner realism for synthetic corners.

variation=0 must reproduce the original fixed-template output exactly; variation=1 must
stay readable by the reading engine while making setups vary within a routine.
"""

from __future__ import annotations

import hashlib
import importlib.util
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from setpiece.features.build import build_corner_record
from setpiece.features.zones import zone_of
from setpiece.playbook.align import setup_distance
from setpiece.playbook.cluster import cluster_corners
from setpiece.schema import BALL_TRACK_ID, TRACK_COLUMNS, validate_tracks
from setpiece.synthetic import FLAVOURS, make_corner

ROOT = Path(__file__).resolve().parents[1]
MATCH = "2024-09-15_TOT_ARS"
CID = f"{MATCH}_03"


def _fingerprint(df: pd.DataFrame) -> str:
    d = df.copy()
    d["x"] = d["x"].round(6)
    d["y"] = d["y"].round(6)
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=True).values.tobytes()).hexdigest()[
        :16
    ]


# Fingerprints of make_corner output recorded BEFORE the `variation` parameter existed.
LEGACY = [
    ({"flavour": "gk_crowd_far_post", "seed": 0}, "5cc162a57b197d63"),
    ({"flavour": "short", "noise": 0.2, "missing_prob": 0.1, "seed": 3}, "7264e320333155e9"),
    (
        {
            "flavour": "near_post_flick",
            "side": "R",
            "taker_foot": "L",
            "scheme": "man",
            "n_box": 4,
            "noise": 0.3,
            "seed": 11,
        },
        "ebac4932d655137f",
    ),
    (
        {"flavour": "outswing_pen_spot", "scheme": "mixed", "n_box": 8, "seed": 5},
        "42a12e5bb0dc7d74",
    ),
    ({"flavour": "edge_recycle", "swing": "driven", "noise": 0.1, "seed": 1}, "4147214117eeabdd"),
]
LEGACY_TRUTH_KEYS = {
    "flavour", "side", "taker", "taker_foot", "expected_swing", "delivery", "observed_swing",
    "target_zone", "first_contact", "first_contact_team", "contact_t", "contact_xy", "runs",
    "defence", "gk_crowd", "att_in_box",
}  # fmt: skip


@pytest.mark.parametrize("kw,fp", LEGACY)
def test_variation_zero_reproduces_legacy_output(kw, fp):
    df, truth = make_corner(**kw)
    df0, truth0 = make_corner(**kw, variation=0.0)
    pd.testing.assert_frame_equal(df, df0)
    assert truth == truth0
    assert _fingerprint(df0) == fp
    assert LEGACY_TRUTH_KEYS <= set(truth0)
    assert truth0["intended_flavour"] == truth0["flavour"] == kw["flavour"]
    assert truth0["intended_target"] == truth0["first_contact"]


def test_variation_is_deterministic_and_validated():
    a, ta = make_corner("near_post_flick", noise=0.2, seed=7, variation=1.0)
    b, tb = make_corner("near_post_flick", noise=0.2, seed=7, variation=1.0)
    pd.testing.assert_frame_equal(a, b)
    assert ta == tb
    with pytest.raises(ValueError):
        make_corner(variation=-0.1)


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_variation_one_tracks_are_schema_valid_and_truth_consistent(flavour):
    for seed in range(6):
        df, truth = make_corner(flavour, scheme=("zonal", "man", "mixed")[seed % 3], seed=seed,
                                variation=1.0)  # fmt: skip
        validate_tracks(df)
        assert list(df.columns) == TRACK_COLUMNS
        assert set(df["kind"]) == {"player", "goalkeeper", "referee", "ball"}
        assert df[["x", "y"]].notna().all().all()
        assert df["t"].min() == pytest.approx(-3.0) and df["t"].max() == pytest.approx(3.0)
        assert df.groupby("track_id").size().nunique() == 1  # whole tracks only
        assert (df.loc[df["track_id"] == 1, "name"] == "Rice").all()
        # ball sits on the flag before the kick and reaches the truth contact point
        ball = df[df["track_id"] == BALL_TRACK_ID].set_index("t")
        assert np.allclose(ball.loc[ball.index < 0, ["x", "y"]], [105.0, 0.0])
        tc = truth["contact_t"]
        assert np.allclose(ball.loc[tc, ["x", "y"]], truth["contact_xy"])
        assert truth["target_zone"] == zone_of(*truth["contact_xy"])
        # the first-contact player is at the ball at contact time
        cp = df[(df["track_id"] == truth["first_contact_track_id"]) & (df["t"] == tc)]
        assert len(cp) == 1
        assert np.hypot(*(cp[["x", "y"]].to_numpy()[0] - truth["contact_xy"])) < 1e-6
        assert cp["team"].iloc[0] == truth["first_contact_team"]
        if truth["first_contact_team"] == "att":
            assert cp["name"].iloc[0] == truth["first_contact"]
            assert truth["delivery_outcome"] in ("intended", "other_attacker")
        else:
            assert truth["delivery_outcome"] == "defender"
            assert truth["first_contact_is_gk"] == (cp["kind"].iloc[0] == "goalkeeper")
        assert truth["intended_flavour"] == flavour
        att = df[(df["team"] == "att") & (df["kind"] == "player")]
        assert att["track_id"].nunique() == truth["n_attackers"]
        assert truth["intended_target"] in set(att["name"]) or truth["off_screen"]
        if flavour == "short":
            assert truth["setup_flavour"] == "short"


def test_variation_produces_all_kinds_of_mess():
    seen = Counter()
    for seed in range(80):
        _, tr = make_corner(FLAVOURS[seed % 4], seed=seed, variation=1.0)  # delivered only
        seen[tr["delivery_outcome"]] += 1
        seen["disguised"] += tr["setup_flavour"] != tr["flavour"]
        seen["zone_missed"] += tr["target_zone"] != tr["intended_zone"]
        seen["off_screen"] += tr["off_screen"] > 0
        seen["disrupted"] += bool(tr["disrupted_runs"])
        seen["gk"] += bool(tr["first_contact_is_gk"])
        seen[("n_att", tr["n_attackers"])] += 1
    for key in ("intended", "defender", "other_attacker", "disguised", "zone_missed",
                "off_screen", "disrupted"):  # fmt: skip
        assert seen[key] >= 3, (key, seen)
    assert seen["intended"] > seen["defender"] > 0
    assert len([k for k in seen if isinstance(k, tuple)]) >= 3  # variable attacker counts


def _read(df, side, foot):
    return build_corner_record(df, CID, MATCH, side, taker_foot=foot, taker_name="Rice")


def test_reading_engine_still_matches_truth_at_variation_one():
    """Reading accuracy on messy corners (zone / first contact as the tracks show them)."""
    rng = np.random.default_rng(0)
    n, zone_ok, fc_ok = 100, 0, 0
    for k in range(n):
        side, foot = "LR"[rng.integers(2)], "LR"[rng.integers(2)]
        scheme = ("zonal", "man", "mixed")[rng.integers(3)]
        df, tr = make_corner(FLAVOURS[k % 5], side=side, taker_foot=foot, scheme=scheme,
                             noise=0.15, seed=k, variation=1.0)  # fmt: skip
        rec = _read(df, side, foot)
        zone_ok += rec.target_zone == tr["target_zone"]
        fc = rec.first_contact
        if fc is None:
            continue
        if tr["first_contact_team"] == "att":
            fc_ok += fc.team == "att" and fc.name == tr["first_contact"]
        else:
            fc_ok += fc.team == "def" and fc.track_id == tr["first_contact_track_id"]
    zone_rate, fc_rate = zone_ok / n, fc_ok / n
    print(f"variation=1 reading: target_zone {zone_rate:.2f}, first_contact {fc_rate:.2f}")
    assert zone_rate >= 0.85
    assert fc_rate >= 0.85


def _mean_pairwise_setup_distance(flavour: str, variation: float, n: int = 8) -> float:
    recs = []
    for seed in range(n):
        df, _ = make_corner(flavour, noise=0.1, seed=seed, variation=variation)
        recs.append(_read(df, "L", "R"))
    return float(np.mean([setup_distance(a, b) for a, b in combinations(recs, 2)]))


@pytest.mark.parametrize("flavour", ["gk_crowd_far_post", "edge_recycle"])
def test_setups_vary_more_within_a_routine(flavour):
    d0 = _mean_pairwise_setup_distance(flavour, 0.0)
    d1 = _mean_pairwise_setup_distance(flavour, 1.0)
    assert d0 < 0.5  # same template, sensor noise only
    assert d1 > 4 * d0 and d1 > 1.0, (d0, d1)


# --- season script ------------------------------------------------------------------------


def _season_module():
    spec = importlib.util.spec_from_file_location(
        "make_synthetic_season", ROOT / "scripts" / "make_synthetic_season.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_season_variation_manifest_and_clustering_gets_harder(tmp_path):
    mod = _season_module()
    recs1, man1 = mod.generate_season(n=60, out_dir=tmp_path, seed=2, variation=1.0)
    recs0, man0 = mod.generate_season(n=60, seed=2)  # variation=0: the original season
    saved = pd.read_csv(tmp_path / "manifest.csv")
    for col in ("intended_flavour", "setup_flavour", "delivery_outcome", "first_contact",
                "first_contact_team", "target_zone", "variation"):  # fmt: skip
        assert col in saved.columns
    assert (saved["variation"] == 1.0).all()
    assert (man1["intended_flavour"] == man1["flavour"]).all()
    assert (man1["setup_flavour"] != man1["intended_flavour"]).any()
    assert (man1["delivery_outcome"] != "intended").any()
    assert (man0["delivery_outcome"] == "intended").all()
    # recorded first contact = the reading engine's in most corners
    read = [r.first_contact.name if r.first_contact and r.first_contact.team == "att" else ""
            for r in recs1]  # fmt: skip
    truth = man1["first_contact"].fillna("").tolist()
    assert np.mean([a == b for a, b in zip(read, truth)]) >= 0.8

    def ari(recs, man):
        y = man.set_index("corner_id").loc[[r.corner_id for r in recs], "intended_flavour"]
        return adjusted_rand_score(y, cluster_corners(recs, k=5).routine_ids)

    a0, a1 = ari(recs0, man0), ari(recs1, man1)
    print(f"playbook ARI vs intended flavour: variation 0 = {a0:.2f}, variation 1 = {a1:.2f}")
    assert a0 > 0.9
    assert 0.15 < a1 < a0


def test_season_cli_variation_default(tmp_path):
    mod = _season_module()
    mod.main(["--n", "4", "--out", str(tmp_path / "v1")])
    mod.main(["--n", "4", "--out", str(tmp_path / "v0"), "--variation", "0"])
    assert (pd.read_csv(tmp_path / "v1" / "manifest.csv")["variation"] == 1.0).all()
    assert (pd.read_csv(tmp_path / "v0" / "manifest.csv")["variation"] == 0.0).all()
