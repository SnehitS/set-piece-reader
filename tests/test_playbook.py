"""Playbook stage: role alignment, clustering into routines, routine summaries, report."""

import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from setpiece.features.build import build_corner_record
from setpiece.playbook.align import assign_roles, fit_roles, setup_distance
from setpiece.playbook.cluster import cluster_corners, describe_routine
from setpiece.playbook.dataset import load_dataset, load_records
from setpiece.playbook.report import build_playbook
from setpiece.schema import CornerRecord
from setpiece.synthetic import make_corner

ROOT = Path(__file__).resolve().parents[1]


def _season_module():
    spec = importlib.util.spec_from_file_location(
        "make_synthetic_season", ROOT / "scripts" / "make_synthetic_season.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    d = tmp_path_factory.mktemp("season")
    recs, manifest = _season_module().generate_season(n=120, out_dir=d, seed=1)
    return d, recs, manifest


def _record(flavour="gk_crowd_far_post", seed=0):
    tracks, _ = make_corner(flavour, side="L", taker_name="Rice", taker_foot="R", seed=seed)
    return build_corner_record(tracks, "2024-11-23_ARS_NFO_01", "2024-11-23_ARS_NFO",
                               side="L", taker_foot="R")


# --- alignment ----------------------------------------------------------------------------

def test_setup_distance_permutation_invariant():
    a = _record()
    atts = list(a.setup.attackers)
    b = a.model_copy(deep=True)
    b.setup.attackers = atts[::-1]
    b.runs = list(reversed(b.runs))
    assert setup_distance(a, b) == pytest.approx(0.0, abs=1e-9)
    assert setup_distance(a, b, include_end=True, include_defenders=True) == pytest.approx(0.0)


def test_setup_distance_penalises_count_mismatch_and_differs_between_routines():
    a = _record()
    b = a.model_copy(deep=True)
    keep = [p for p in b.setup.attackers if p.track_id == b.setup.taker_track_id]
    others = [p for p in b.setup.attackers if p.track_id != b.setup.taker_track_id]
    b.setup.attackers = keep + others[:-1]  # one attacker fewer
    d_missing = setup_distance(a, b, absent_cost=8.0)
    assert d_missing == pytest.approx(8.0 / len(others))
    c = _record("short")
    assert setup_distance(a, c) > d_missing


def test_assign_roles_recovers_permutation_and_absent():
    t = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    perm = np.array([2, 0, 1])
    assert assign_roles(t[perm] + 0.1, t, absent_cost=5.0).tolist() == perm.tolist()
    far = np.vstack([t[:2], [[50.0, 50.0]]])  # third player far from every role
    assert assign_roles(far, t, absent_cost=5.0).tolist() == [0, 1, -1]


def test_fit_roles_aligns_permuted_copies_identically():
    recs = [_record(seed=s) for s in range(3)] + [_record("short", seed=s) for s in range(3)]
    shuffled = []
    for i, r in enumerate(recs):
        s = r.model_copy(deep=True, update={"corner_id": f"2024-11-23_ARS_NFO_{i + 10:02d}"})
        s.setup.attackers = list(np.random.default_rng(i).permutation(s.setup.attackers))
        shuffled.append(s)
    al = fit_roles(recs + shuffled, seed=0)
    n = len(recs)
    np.testing.assert_allclose(al.flat()[:n], al.flat()[n:])
    assert al.mask.sum(axis=1).max() <= al.k
    assert len(al.role_labels) == al.k and np.isfinite(al.imputed()).all()


# --- dataset ------------------------------------------------------------------------------

def test_load_dataset_flat_frame(season):
    d, recs, _ = season
    loaded, df = load_dataset(d)
    assert len(loaded) == len(recs) == len(df)
    for col in ("side", "taker", "delivery", "target_zone", "att_in_box", "gk_crowd",
                "defence_label", "run_GK_SCREEN", "season", "jover_era", "shot", "goal"):
        assert col in df.columns
    assert set(df["season"]) == {"2023/24"} and df["jover_era"].all()


def test_load_records_rejects_out_of_scope(tmp_path):
    rec = _record()
    data = json.loads(rec.model_dump_json())
    data["match_id"] = "2019-11-23_ARS_SOU"  # Emery era
    data["corner_id"] = "2019-11-23_ARS_SOU_01"
    (tmp_path / "bad.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="in-scope"):
        load_records(tmp_path)


# --- clustering ---------------------------------------------------------------------------

def test_clustering_recovers_flavours(season):
    _, recs, manifest = season
    truth = manifest.set_index("corner_id").loc[[r.corner_id for r in recs], "flavour"]
    cl = cluster_corners(recs)
    ari = adjusted_rand_score(truth, cl.routine_ids)
    assert ari > 0.7, (cl.k, ari)
    counts = [cl.routine_ids.count(r) for r in cl.routines]
    assert cl.routines[0] == "R01" and counts == sorted(counts, reverse=True)
    gmm = cluster_corners(recs, method="gmm", k=5)
    assert adjusted_rand_score(truth, gmm.routine_ids) > 0.7


def test_describe_routine_fields(season):
    _, recs, _ = season
    cl = cluster_corners(recs, k=5)
    by_id = {r.corner_id: r for r in recs}
    ordered = [by_id[c] for c in cl.corner_ids]
    d = describe_routine(ordered, cl.routine_ids, "R01")
    for key in ("count", "share", "delivery", "target_zone", "first_contact", "run_signature",
                "takers", "sides", "shots_per_corner", "goals_per_corner", "seasons", "name"):
        assert key in d
    assert d["count"] == cl.routine_ids.count("R01")
    assert 0 < d["share"] <= 1 and d["seasons"] == ["2023/24"]
    assert abs(sum(d["delivery"].values()) - 1) < 0.01
    assert d["name"] and " to " in d["name"] or d["name"].startswith("Short corner")
    names = {describe_routine(ordered, cl.routine_ids, r)["name"] for r in cl.routines}
    assert any("far post" in n for n in names) and any(n.startswith("Short corner") for n in names)


# --- report -------------------------------------------------------------------------------

def test_build_playbook_writes_files(season, tmp_path):
    d, recs, _ = season
    before = {p.name: p.read_bytes() for p in d.glob("*.json")}
    out = tmp_path / "playbook"
    pb = build_playbook(d, out, k=5)
    assert pb.index_md.exists() and pb.index_html.exists()
    md = pb.index_md.read_text(encoding="utf-8")
    assert "| R01 |" in md and "img/R01.png" in md
    assert "data:image/png;base64," in pb.index_html.read_text(encoding="utf-8")
    assert len(pb.images) == 5 and all(p.stat().st_size > 10_000 for p in pb.images.values())
    tagged = [CornerRecord.load(p) for p in (out / "records").glob("*.json")]
    assert len(tagged) == len(recs) and all(r.routine_id for r in tagged)
    assert (out / "routines.json").exists() and (out / "assignments.csv").exists()
    # input dir untouched
    assert {p.name: p.read_bytes() for p in d.glob("*.json")} == before
    with pytest.raises(ValueError):
        build_playbook(d, d, k=3)
