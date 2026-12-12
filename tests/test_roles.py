"""Player roles (CLAUDE.md, Known hard problem 6 "Squad changes"): schema, naming,
assignment, leakage guard and the first_contact_role prediction target."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest

from setpiece.playbook.align import (
    EXTRA_ROLE,
    RUN_ROLE,
    TAKER_ROLE,
    ZONE_ROLE,
    fit_roles,
    role_names,
)
from setpiece.playbook.roles import assign_roles, first_contact_role
from setpiece.predict.features import build_features
from setpiece.predict.models import CornerPredictor, label_frame, target_label
from setpiece.schema import Contact, CornerRecord, Run

ROOT = Path(__file__).resolve().parents[1]
FUNCTIONAL = set(RUN_ROLE.values()) | set(ZONE_ROLE.values())


def _season_module():
    spec = importlib.util.spec_from_file_location(
        "make_synthetic_season", ROOT / "scripts" / "make_synthetic_season.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def season() -> list[CornerRecord]:
    recs, _ = _season_module().generate_season(n=60, seed=11, variation=1.0)
    return recs


@pytest.fixture(scope="module")
def alignment(season):
    return fit_roles(season)


def _shuffled(records, seed=0):
    rng = random.Random(seed)
    out = []
    for r in records:
        c = r.model_copy(deep=True)
        rng.shuffle(c.setup.attackers)
        rng.shuffle(c.runs)
        out.append(c)
    return out


def _roles_by_player(records):
    return {(r.corner_id, p.track_id): p.role for r in records for p in r.setup.attackers}


# --- schema ----------------------------------------------------------------------------------
def test_old_json_without_roles_still_loads(season, tmp_path):
    d = json.loads(season[0].model_dump_json())
    for p in d["setup"]["attackers"] + d["setup"]["defenders"]:
        p.pop("role", None)
    for r in d["runs"]:
        r.pop("role", None)
    for obj in (d["first_contact"], d["setup"]["gk"]):
        if obj:
            obj.pop("role", None)
    assert '"role"' not in json.dumps(d)
    path = tmp_path / "old.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    rec = CornerRecord.load(path)
    assert all(p.role is None for p in rec.setup.attackers)
    assert all(r.role is None for r in rec.runs)
    assert rec.first_contact is None or rec.first_contact.role is None
    assert target_label(rec, "first_contact_role") in (None, "DEF", "GK")


def test_roles_roundtrip_json(season, alignment, tmp_path):
    rec = assign_roles(season[:1], alignment)[0]
    rec.save(tmp_path / "r.json")
    back = CornerRecord.load(tmp_path / "r.json")
    assert [p.role for p in back.setup.attackers] == [p.role for p in rec.setup.attackers]


# --- naming ----------------------------------------------------------------------------------
def test_role_names_unique_functional_and_deterministic(season, alignment):
    names = role_names(alignment)
    assert len(names) == alignment.k == len(set(names))
    for n in names:
        base = n.rsplit("_", 1)[0] if n[-1].isdigit() else n
        assert base in FUNCTIONAL, n
    assert role_names(fit_roles(season)) == names  # same input -> same names
    # transform keeps the fit's names even though the new data's run mix differs
    assert role_names(alignment.transform(season[:3])) == names


def test_duplicate_labels_numbered_near_post_first(alignment):
    names = role_names(alignment)
    for base in {n.rsplit("_", 1)[0] for n in names if n[-1].isdigit()}:
        idx = sorted((i for i, n in enumerate(names) if n.rsplit("_", 1)[0] == base),
                     key=lambda i: int(names[i].rsplit("_", 1)[1]))
        ys = [alignment.templates[i, 1] for i in idx]
        assert ys == sorted(ys)


# --- assignment ------------------------------------------------------------------------------
def test_assign_roles_fills_setup_runs_and_contact(season, alignment):
    roled = assign_roles(season, alignment)
    names = set(role_names(alignment))
    assert season[0].setup.attackers[0].role is None  # inputs untouched (copies returned)
    for r in roled:
        roles = [p.role for p in r.setup.attackers]
        assert all(x in names | {TAKER_ROLE, EXTRA_ROLE} for x in roles)
        assert roles.count(TAKER_ROLE) == 1
        assigned = [x for x in roles if x in names]
        assert len(assigned) == len(set(assigned))  # one player per template
        assert all(p.role is None for p in r.setup.defenders)
        by_id = {p.track_id: p.role for p in r.setup.attackers}
        for run in r.runs:
            if run.track_id in by_id:
                assert run.role == by_id[run.track_id]
        fc = r.first_contact
        if fc is not None and fc.team == "att" and fc.track_id in by_id:
            assert fc.role == by_id[fc.track_id] == first_contact_role(r)
        if fc is not None and fc.team == "def":
            assert fc.role is None and first_contact_role(r) in ("DEF", "GK")


def test_roles_stable_under_shuffled_players(season, alignment):
    base = _roles_by_player(assign_roles(season, alignment))
    shuffled = _shuffled(season, seed=1)
    assert _roles_by_player(assign_roles(shuffled, alignment)) == base
    # refitting the templates on the shuffled corners gives the same roles too
    al2 = fit_roles(shuffled)
    assert sorted(role_names(al2)) == sorted(role_names(alignment))
    assert _roles_by_player(assign_roles(shuffled, al2)) == base


def test_setup_roles_ignore_post_kick_information(season, alignment):
    """Default assignment uses setup positions only: changing runs does not move roles."""
    rec = season[0]
    tampered = rec.model_copy(deep=True)
    for run in tampered.runs:
        run.end = (60.0, 60.0)
        run.type = "DECOY"
    a = [p.role for p in assign_roles([rec], alignment)[0].setup.attackers]
    b = [p.role for p in assign_roles([tampered], alignment)[0].setup.attackers]
    assert a == b


def test_existing_roles_are_overwritten(season, alignment):
    rec = season[0].model_copy(deep=True)
    for p in rec.setup.attackers:
        p.role = "STALE"
    out = assign_roles([rec], alignment)[0]
    assert "STALE" not in {p.role for p in out.setup.attackers}


# --- prediction ------------------------------------------------------------------------------
def test_role_features_are_pre_kick(season, alignment):
    rec = assign_roles(season[:1], alignment)[0]
    base = build_features(rec)
    assert any(base[f"near_{k}_role"] != "?" for k in ("near_post", "gk", "far_post"))
    tampered = rec.model_copy(deep=True)
    tampered.first_contact = Contact(team="att", name="X", role="FAR_POST_TARGET")
    tampered.runs = [Run(name="X", type="DECOY", start=(90, 30), end=(91, 31), role="DECOY")]
    assert build_features(tampered) == pytest.approx(base, nan_ok=True)
    # without roles the role features fall back to '?'
    plain = build_features(season[0])
    assert plain["near_gk_role"] == "?" and plain["n_att_extra"] == 0.0


def test_first_contact_role_labels(season, alignment):
    roled = assign_roles(season, alignment)
    Y = label_frame(roled, ("first_contact", "first_contact_role"))
    names = set(role_names(alignment)) | {TAKER_ROLE, EXTRA_ROLE, "DEF", "GK"}
    labs = set(Y["first_contact_role"].dropna())
    assert labs <= names and len(labs) >= 3
    # where the name target says DEF/GK, the role target agrees
    both = Y.dropna()
    d = both["first_contact"].isin(["DEF", "GK"])
    assert (both.loc[d, "first_contact"] == both.loc[d, "first_contact_role"]).all()
    assert Y["first_contact_role"].notna().mean() > 0.8


def test_first_contact_role_predicted(season):
    model = CornerPredictor(model="logreg").fit(season)
    assert model.roles_ is not None and model.roles_.corner_ids == [r.corner_id for r in season]
    out = model.predict_proba(season[5])  # raw record: roles assigned with the fitted templates
    dist = out["first_contact_role"]
    assert sum(dist.values()) == pytest.approx(1.0)
    assert list(dist.values()) == sorted(dist.values(), reverse=True)
    assert set(dist) <= set(role_names(model.roles_)) | {TAKER_ROLE, EXTRA_ROLE, "DEF", "GK"}
    # stored roles in the input are ignored: the predictor re-assigns with its own templates
    stale = season[5].model_copy(deep=True)
    for p in stale.setup.attackers:
        p.role = "STALE"
    out2 = model.predict_proba(stale)["first_contact_role"]
    assert out2 == pytest.approx(dist)


def test_predictor_without_roles_skips_role_target(season):
    model = CornerPredictor(model="logreg", roles=False).fit(season)
    assert model.roles_ is None
    assert "first_contact_role" not in model.predict_proba(season[0])
    assert np.isfinite(list(model.predict_proba(season[0])["first_contact"].values())).all()
