"""No routine / role leakage in cross-validation: role templates and routine clusters are
fitted on the training fold only; held-out corners are mapped onto them."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import setpiece.predict.folds as folds_mod
import setpiece.predict.models as models_mod
from setpiece import dashboard_data as dd
from setpiece.playbook.align import fit_roles
from setpiece.playbook.cluster import PlaybookClusters, cluster_corners
from setpiece.predict.evaluate import cross_validate, split_by_match
from setpiece.predict.folds import fit_fold
from setpiece.schema import CornerRecord

ROOT = Path(__file__).resolve().parents[1]


def _season_module():
    spec = importlib.util.spec_from_file_location(
        "make_synthetic_season", ROOT / "scripts" / "make_synthetic_season.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def season() -> list[CornerRecord]:
    recs, _ = _season_module().generate_season(n=60, seed=5, variation=1.0)
    return recs


@pytest.fixture
def spy(monkeypatch):
    """Record the corner ids every fit_roles / cluster_corners call is fitted on."""
    calls = {"fit_roles": [], "cluster_corners": [], "assign": []}

    def fit_spy(records, *a, **kw):
        calls["fit_roles"].append([r.corner_id for r in records])
        return fit_roles(records, *a, **kw)

    def cluster_spy(records, *a, **kw):
        calls["cluster_corners"].append([r.corner_id for r in records])
        return cluster_corners(records, *a, **kw)

    orig_assign = PlaybookClusters.assign

    def assign_spy(self, records, *a, **kw):
        calls["assign"].append(([r.corner_id for r in records], list(self.corner_ids)))
        return orig_assign(self, records, *a, **kw)

    monkeypatch.setattr(folds_mod, "fit_roles", fit_spy)
    monkeypatch.setattr(folds_mod, "cluster_corners", cluster_spy)
    monkeypatch.setattr(models_mod, "fit_roles", fit_spy)
    monkeypatch.setattr(PlaybookClusters, "assign", assign_spy)
    return calls


def test_per_fold_fits_never_see_held_out_corners(season, spy):
    groups = np.array([r.match_id for r in season])
    ids = np.array([r.corner_id for r in season])
    folds = list(split_by_match(groups, 4))
    res = cross_validate(season, methods=("global", "logreg"),
                         targets=("first_contact_role", "routine"), n_splits=4)
    assert len(spy["fit_roles"]) == len(spy["cluster_corners"]) == len(folds)
    for (train, test), fr, cc, (assigned, clustered) in zip(
            folds, spy["fit_roles"], spy["cluster_corners"], spy["assign"]):
        held_out = set(ids[test])
        assert set(fr) == set(cc) == set(ids[train]) == set(clustered)
        assert held_out.isdisjoint(fr) and held_out.isdisjoint(cc)
        assert set(assigned) == held_out  # held-out corners are only ever assigned
        held_matches = set(groups[test])
        assert not {c.rsplit("_", 1)[0] for c in fr} & held_matches
    assert set(res.metrics["target"]) == {"first_contact_role", "routine"}
    assert res.labels["routine"].notna().all()


def test_stored_routine_source_uses_stored_ids(season, spy):
    tagged = [r.model_copy(update={"routine_id": f"H{i % 3}"}) for i, r in enumerate(season)]
    res = cross_validate(tagged, methods=("global",), targets=("routine",), n_splits=3,
                         routine_source="stored")
    assert spy["cluster_corners"] == []  # no clustering at all
    assert res.labels["routine"].tolist() == [r.routine_id for r in tagged]
    assert res.classes["routine"] == ["H0", "H1", "H2"]


def test_fold_labels_differ_from_all_corner_clustering_only_via_training(season):
    """A fold's routine labels for its training corners come from clustering exactly those
    corners: refitting on the same training set reproduces them."""
    groups = np.array([r.match_id for r in season])
    train, test = next(split_by_match(groups, 3))
    tr = [season[i] for i in train]
    a = fit_fold(tr)
    b = fit_fold(tr)
    assert [r.routine_id for r in a.train_records] == [r.routine_id for r in b.train_records]
    te = a.apply([season[i] for i in test])
    assert all(r.routine_id in a.clusters.routines for r in te)
    assert all(p.role is not None for r in te for p in r.setup.attackers)


def test_assign_maps_training_corner_to_its_own_routine(season):
    cl = cluster_corners(season, k=4)
    # rows for already-clustered corners are reproduced exactly
    assert np.allclose(cl.features_for(season), cl.X)
    assert cl.assign(season, method="nn") == cl.routine_ids
    by_id = {r.corner_id: r for r in season}
    for rid in cl.routines:
        med = by_id[cl.corner_ids[cl.medoid(rid)]]
        assert cl.assign([med]) == [rid]
    agree = np.mean(np.array(cl.assign(season)) == np.array(cl.routine_ids))
    assert agree > 0.85
    with pytest.raises(ValueError):
        cl.assign(season[:1], method="bogus")


def test_cluster_corners_rejects_foreign_alignment(season):
    al = fit_roles(season[:20])
    with pytest.raises(ValueError, match="alignment"):
        cluster_corners(season[:30], alignment=al)


def test_train_excluding_match_never_sees_excluded_match(season, spy):
    state = dd.build_playbook_state(season, k=4, min_cluster_size=2)
    excl = season[0].match_id
    model, n = dd.train_excluding_match(state.tagged, excl, model="logreg")
    assert spy["fit_roles"] and spy["cluster_corners"]
    for ids in spy["fit_roles"] + spy["cluster_corners"]:
        assert all(not c.startswith(excl + "_") for c in ids)
        assert len(ids) == n
    dist = dd.predict_all(model, season[0])
    # fold routines are renamed to the playbook's routine ids, so the UI names still apply
    assert set(dist["routine"]) <= set(state.names)
    assert "first_contact_role" in dist
