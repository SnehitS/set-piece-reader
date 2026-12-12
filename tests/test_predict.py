"""Prediction stage v1: leakage guard, baselines, grouped CV, model vs baseline, save/load."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from setpiece.features.build import build_corner_record
from setpiece.predict.baselines import BaselinePredictor, GlobalFrequency, TakerFrequency
from setpiece.predict.evaluate import cross_validate, recency_weights, score, split_by_match
from setpiece.predict.features import (
    FEATURES,
    POST_KICK_FIELDS,
    PRE_KICK_FIELDS,
    build_features,
    feature_frame,
    pre_kick_view,
)
from setpiece.predict.models import CornerPredictor, label_frame, target_label
from setpiece.schema import Contact, CornerRecord, Outcome, Run
from setpiece.synthetic import NAMES, make_corner

# --- synthetic season ----------------------------------------------------------------------
# Taker/side -> routine flavour mix, flavour -> usual first-contact player and shot rate.
TAKERS = {"Rice": "R", "Saka": "L", "Odegaard": "L"}
TAKER_BY_SIDE = {"L": {"Rice": 0.7, "Saka": 0.15, "Odegaard": 0.15},
                 "R": {"Saka": 0.6, "Rice": 0.25, "Odegaard": 0.15}}  # fmt: skip
FLAVOUR_MIX = {
    ("Rice", "L"): {"gk_crowd_far_post": 0.6, "near_post_flick": 0.25, "short": 0.15},
    ("Rice", "R"): {"outswing_pen_spot": 0.5, "gk_crowd_far_post": 0.3, "short": 0.2},
    ("Saka", "R"): {"near_post_flick": 0.55, "gk_crowd_far_post": 0.3, "edge_recycle": 0.15},
    ("Saka", "L"): {"outswing_pen_spot": 0.45, "edge_recycle": 0.3, "short": 0.25},
    ("Odegaard", "L"): {"short": 0.5, "edge_recycle": 0.3, "gk_crowd_far_post": 0.2},
    ("Odegaard", "R"): {"short": 0.5, "edge_recycle": 0.3, "near_post_flick": 0.2},
}
TARGET_PLAYER = {
    "gk_crowd_far_post": {"Gabriel": 0.7, "Saliba": 0.3},
    "near_post_flick": {"White": 0.6, "Havertz": 0.4},
    "short": {"Martinelli": 1.0},
    "edge_recycle": {"Merino": 0.7, "Trossard": 0.3},
    "outswing_pen_spot": {"Havertz": 0.6, "Gabriel": 0.4},
}
SHOT_RATE = {"gk_crowd_far_post": 0.45, "near_post_flick": 0.35, "short": 0.15,
             "edge_recycle": 0.3, "outswing_pen_spot": 0.25}  # fmt: skip
OPPONENTS = ["TOT", "CHE", "MCI", "LIV", "MUN", "NEW", "AVL", "BHA", "WHU", "EVE", "FUL", "BOU"]


def _pick(rng, dist: dict[str, float]) -> str:
    keys = list(dist)
    return keys[rng.choice(len(keys), p=np.array(list(dist.values())) / sum(dist.values()))]


def make_season(n_matches: int = 25, per_match: int = 6, seed: int = 0) -> list[CornerRecord]:
    """Arteta-era synthetic corners with signal: flavour depends on taker and side, the
    target player on the flavour. Names are shuffled so the target is identifiable only
    through the setup (who stands where), as in real data."""
    rng = np.random.default_rng(seed)
    records = []
    d0 = date(2020, 9, 12)
    for m in range(n_matches):
        d = d0 + timedelta(days=int(m * 2000 / n_matches))
        opp = OPPONENTS[m % len(OPPONENTS)]
        match_id = f"{d:%Y-%m-%d}_ARS_{opp}" if m % 2 == 0 else f"{d:%Y-%m-%d}_{opp}_ARS"
        for k in range(per_match):
            side = "L" if rng.random() < 0.5 else "R"
            taker = _pick(rng, TAKER_BY_SIDE[side])
            flavour = _pick(rng, FLAVOUR_MIX[(taker, side)])
            tracks, _ = make_corner(
                flavour,
                side=side,
                taker_name=taker,
                taker_foot=TAKERS[taker],
                n_box=[None, 5, 6][int(rng.integers(3))],
                scheme=["zonal", "man", "mixed"][int(rng.integers(3))],
                noise=0.4,
                seed=int(rng.integers(1_000_000)),
            )
            # rename attackers: target track (id 2) gets the flavour's usual target
            target = _pick(rng, TARGET_PLAYER[flavour])
            pool = [n for n in NAMES if n not in (taker, target)]
            rng.shuffle(pool)
            att_ids = sorted(
                i for i in tracks.loc[tracks["team"] == "att", "track_id"].unique() if i != 1
            )
            mapping = {
                2: target,
                **{i: pool[j] for j, i in enumerate(a for a in att_ids if a != 2)},
            }
            att = tracks["team"] == "att"
            tracks.loc[att, "name"] = tracks.loc[att, "track_id"].map(mapping).fillna(taker)
            rec = build_corner_record(
                tracks,
                corner_id=f"{match_id}_{k + 1:02d}",
                match_id=match_id,
                side=side,
                taker_foot=TAKERS[taker],
                taker_name=taker,
                minute=int(rng.integers(1, 95)),
                score_state=int(rng.integers(-2, 3)),
                outcome={"shot": bool(rng.random() < SHOT_RATE[flavour])},
            )
            rec.routine_id = f"R_{flavour}"
            records.append(rec)
    return records


@pytest.fixture(scope="module")
def season() -> list[CornerRecord]:
    return make_season()


@pytest.fixture(scope="module")
def fitted(season) -> CornerPredictor:
    return CornerPredictor(model="lgbm").fit(season)


# --- leakage guard -------------------------------------------------------------------------
def test_leakage_guard_fields_partition_schema():
    fields = set(CornerRecord.model_fields)
    assert PRE_KICK_FIELDS.isdisjoint(POST_KICK_FIELDS)
    assert PRE_KICK_FIELDS | POST_KICK_FIELDS == fields, "classify new schema fields"
    for f in ("runs", "target_zone", "first_contact", "delivery", "outcome", "ball_path"):
        assert f in POST_KICK_FIELDS
    view = pre_kick_view(CornerRecord(corner_id="2024-09-01_ARS_TOT_01",
                                      match_id="2024-09-01_ARS_TOT", side="L"))  # fmt: skip
    assert set(view) <= PRE_KICK_FIELDS


def test_leakage_guard_post_kick_fields_do_not_change_features(season):
    rec = season[0]
    base = build_features(rec)
    tampered = rec.model_copy(deep=True)
    tampered.delivery = "OUTSWING" if rec.delivery != "OUTSWING" else "INSWING"
    tampered.observed_swing = "out" if rec.observed_swing != "out" else "in"
    tampered.target_zone = "EDGE_BOX" if str(rec.target_zone) != "EDGE_BOX" else "SHORT"
    tampered.first_contact = Contact(team="def", is_gk=True, name="Pickford", x=104, y=34)
    tampered.runs = [Run(name="X", type="DECOY", start=(90, 30), end=(91, 31))]
    tampered.ball_path = [(105.0, 0.0), (90.0, 50.0)]
    tampered.outcome = Outcome(shot=not rec.outcome.shot, goal=True, xg=0.9)
    tampered.routine_id = "R_other"
    tampered.quality.wide_frames = 0.01
    assert build_features(tampered) == pytest.approx(base, nan_ok=True)

    # features work from the pre-kick fields alone: nothing else is needed
    only_pre = {k: v for k, v in rec.model_dump().items() if k in PRE_KICK_FIELDS}
    assert build_features(only_pre) == pytest.approx(base, nan_ok=True)
    assert list(base) == FEATURES
    banned = ("run", "delivery", "observed", "contact", "outcome", "ball", "routine", "zone")
    assert not [f for f in FEATURES if any(b in f for b in banned)]


# --- baselines -----------------------------------------------------------------------------
def test_baselines_sum_to_one_and_backoff():
    y = ["A"] * 6 + ["B"] * 3 + ["C"]
    takers = ["Rice"] * 6 + ["Saka"] * 4
    g = GlobalFrequency(alpha=1.0).fit(y)
    assert g.predict_proba(n=3).sum(axis=1) == pytest.approx(np.ones(3))
    assert g.p_ == pytest.approx(np.array([7, 4, 2]) / 13)
    t = TakerFrequency(alpha=1.0, prior_strength=5.0).fit(y, takers)
    p = t.predict_proba(["Rice", "Saka", "Unknown"])
    assert p.sum(axis=1) == pytest.approx(np.ones(3))
    assert p[2] == pytest.approx(g.p_)  # unseen taker -> global
    assert p[0, 0] > g.p_[0]  # Rice always "A"
    assert p[1, 0] < g.p_[0]


def test_baseline_predictor_frame(season):
    X, Y = feature_frame(season), label_frame(season)
    for kind in ("global", "taker"):
        preds = BaselinePredictor(kind).fit_frame(X, Y).predict_proba_frame(X)
        for classes, p in preds.values():
            assert p.shape == (len(X), len(classes))
            assert p.sum(axis=1) == pytest.approx(np.ones(len(X)))


# --- labels, splits, metrics ---------------------------------------------------------------
def test_labels(season):
    rec = season[0]
    assert target_label(rec, "short") in ("SHORT", "DELIVERED")
    assert target_label(rec, "routine").startswith("R_")
    rec2 = rec.model_copy(deep=True)
    rec2.first_contact = Contact(team="def", is_gk=True)
    assert target_label(rec2, "first_contact") == "GK"
    rec2.delivery, rec2.target_zone = "UNKNOWN", None
    assert target_label(rec2, "delivery") is None and target_label(rec2, "short") is None


@pytest.mark.parametrize("n_splits", [5, None])
def test_grouped_splits_never_split_a_match(season, n_splits):
    groups = np.array([r.match_id for r in season])
    seen = []
    for train, test in split_by_match(groups, n_splits):
        assert set(groups[train]).isdisjoint(groups[test])
        seen.extend(set(groups[test]))
    assert sorted(seen) == sorted(set(groups))  # every match tested exactly once


def test_score_and_recency():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    s = score(p, np.array([0, 2]))
    assert s["top1"] == 0.5 and s["top3"] == 1.0
    assert s["log_loss"] == pytest.approx(-(np.log(0.7) + np.log(0.1)) / 2)
    w = recency_weights([5, 4, 3], half_life=1.0)
    assert w == pytest.approx([1.0, 0.5, 0.25])


# --- model vs baseline ---------------------------------------------------------------------
def test_model_beats_global_baseline_on_target_zone(season):
    res = cross_validate(season, methods=("global", "taker", "lgbm"),
                         targets=("target_zone",), n_splits=5)  # fmt: skip
    m = res.metrics.set_index("method")["log_loss"]
    assert m["lgbm"] < m["global"]
    assert m["taker"] < m["global"]  # the synthetic flavour really depends on the taker
    assert set(res.reliability["method"]) == {"global", "taker", "lgbm"}


def test_logreg_and_recency_run(season):
    res = cross_validate(season, methods=("global", "logreg"), targets=("short", "shot"),
                         n_splits=3, recency_half_life=2.0)  # fmt: skip
    assert set(res.metrics["target"]) == {"short", "shot"}
    assert res.metrics[["log_loss", "brier", "top1", "ece"]].notna().all().all()


# --- predictor API -------------------------------------------------------------------------
def test_predict_sorted_and_normalised(fitted, season):
    out = fitted.predict_proba(season[3])
    assert set(out) == {"short", "delivery", "target_zone", "first_contact", "first_contact_role",
                        "routine", "shot"}  # first_contact_role: role target (squad changes)
    for dist in out.values():
        probs = list(dist.values())
        assert sum(probs) == pytest.approx(1.0)
        assert probs == sorted(probs, reverse=True)


def test_save_load_roundtrip(fitted, season, tmp_path):
    path = fitted.save(tmp_path / "predict" / "model.pkl")
    loaded = CornerPredictor.load(path)
    for rec in season[:5]:
        a, b = fitted.predict_proba(rec), loaded.predict_proba(rec)
        assert a.keys() == b.keys()
        for t in a:
            assert a[t] == pytest.approx(b[t])


def test_cli_predict(fitted, season, tmp_path, capsys):
    from setpiece.predict.cli import main

    model_path = fitted.save(tmp_path / "m.pkl")
    rec_path = tmp_path / "rec.json"
    season[0].save(rec_path)
    assert main(["predict", str(model_path), str(rec_path), "--top-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "Target zone: " in out and "%" in out and "First contact: " in out
