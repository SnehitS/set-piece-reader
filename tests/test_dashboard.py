"""Dashboard: pure helpers in `setpiece.dashboard_data` and an AppTest smoke run of the app."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from setpiece import dashboard_data as dd
from setpiece.features.build import build_corner_record
from setpiece.predict.models import TARGETS
from setpiece.schema import CornerRecord
from setpiece.synthetic import FLAVOURS, make_corner

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "apps" / "dashboard.py"
MATCHES = ["2023-08-12_ARS_NFO", "2023-09-03_ARS_MUN", "2023-10-08_ARS_MCI",
           "2023-11-11_ARS_BUR", "2024-01-20_ARS_CRY", "2024-02-24_ARS_NEW",
           "2021-03-14_ARS_TOT", "2024-04-14_ARS_AVL"]  # one pre-Jover match
TAKERS = {"L": ("Rice", "R"), "R": ("Saka", "L")}


@pytest.fixture(scope="module")
def records() -> list[CornerRecord]:
    rng = np.random.default_rng(0)
    recs = []
    for i in range(40):
        match = MATCHES[i % len(MATCHES)]
        flavour = FLAVOURS[i % len(FLAVOURS)]
        side = "L" if (i // 2) % 2 == 0 else "R"
        taker, foot = TAKERS[side]
        tracks, _ = make_corner(flavour, side=side, taker_name=taker, taker_foot=foot,
                                noise=0.1, seed=i)
        shot = bool(rng.random() < 0.3)
        rec = build_corner_record(tracks, f"{match}_{i // len(MATCHES) + 1:02d}", match,
                                  side=side, taker_foot=foot, taker_name=taker,
                                  minute=int(rng.integers(1, 90)), score_state=0,
                                  outcome={"shot": shot, "goal": False, "xg": 0.1 if shot else 0})
        rec.source = "synthetic"
        recs.append(rec)
    return recs


@pytest.fixture(scope="module")
def state(records):
    return dd.build_playbook_state(records, k=4, min_cluster_size=2)


# ----------------------------------------------------------------------------- source

def test_load_source_and_signature(records, tmp_path):
    for r in records[:5]:
        r.save(tmp_path / f"{r.corner_id}.json")
    src = dd.load_source(tmp_path)
    assert src.is_synthetic and len(src.records) == 5
    sig = dd.dataset_signature(tmp_path)
    assert len(sig) == 5 and sig == dd.dataset_signature(tmp_path)
    assert dd.dataset_signature(tmp_path / "missing") == ()
    assert dd.count_corner_files(tmp_path / "missing") == 0


def test_load_source_refuses_real_synthetic_mix(records, tmp_path):
    records[0].save(tmp_path / f"{records[0].corner_id}.json")
    records[1].model_copy(update={"source": "real"}).save(
        tmp_path / f"{records[1].corner_id}.json")
    with pytest.raises(ValueError, match="mix"):
        dd.load_source(tmp_path)


def test_load_source_empty_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dd.load_source(tmp_path)


def test_ensure_demo_season_refuses_real_corners_dir():
    with pytest.raises(ValueError):
        dd.ensure_demo_season(dd.ROOT / dd.DEFAULT_CORNERS_DIR, n=5)


# ----------------------------------------------------------------------------- filters

def test_filters(records):
    opts = dd.filter_options(records)
    assert opts["sides"] == ["L", "R"] and set(opts["takers"]) == {"Rice", "Saka"}
    assert "2020/21" in opts["seasons"] and set(opts["jover"]) == {"jover", "pre"}
    left = dd.filter_records(records, dd.CornerFilter(sides=("L",)))
    assert left and all(r.side == "L" for r in left)
    pre = dd.filter_records(records, dd.CornerFilter(jover=dd.JOVER_BEFORE))
    assert pre and all(not r.jover_era for r in pre)
    jov = dd.filter_records(records, dd.CornerFilter(jover=dd.JOVER_ONLY))
    assert len(pre) + len(jov) == len(records)
    combo = dd.CornerFilter(seasons=("2023/24",), takers=("Saka",))
    assert combo.active and not dd.CornerFilter().active
    assert all(r.season == "2023/24" and r.taker == "Saka"
               for r in dd.filter_records(records, combo))


# ----------------------------------------------------------------------------- playbook

def test_playbook_state_tags_every_corner(records, state):
    assert len(state.tagged) == len(records)
    assert all(r.routine_id in state.names for r in state.tagged)
    assert records[0].routine_id is None  # input records untouched
    rid = state.tagged[0].routine_id
    assert state.label(rid).startswith(f"{rid}: ") and state.label(None) == "-"


def test_routine_summaries_on_subset(state):
    sub = dd.filter_records(state.tagged, dd.CornerFilter(sides=("R",)))
    sums = dd.routine_summaries(state, sub)
    assert sum(d["count"] for d in sums) == len(sub)
    assert sum(d["share"] for d in sums) == pytest.approx(1.0, abs=0.01)
    counts = [d["count"] for d in sums]
    assert counts == sorted(counts, reverse=True)
    assert all(d["name"] == state.names[d["routine_id"]] for d in sums)
    assert dd.routine_summaries(state, []) == []


def test_subset_clusters_slices_consistently(state):
    ids = [r.corner_id for r in state.tagged[::3]]
    sub = dd.subset_clusters(state.clusters, ids)
    assert sub.corner_ids == ids == sub.alignment.corner_ids
    assert len(sub.X) == len(ids) == len(sub.alignment.positions) == len(sub.routine_ids)
    assert sub.routine_ids == [state.routine_of[c] for c in ids]


def test_routine_diagram_png(state):
    sub = dd.filter_records(state.tagged, dd.CornerFilter(sides=("L",)))
    desc = dd.routine_summaries(state, sub)[0]
    png = dd.routine_diagram_png(state, sub, desc)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 10_000


def test_mix_frame_and_signature_text(state):
    d = dd.routine_summaries(state, state.tagged)[0]
    mf = dd.mix_frame(d["target_zone"], "zone")
    assert list(mf.columns) == ["label", "prob"]
    assert mf["prob"].sum() == pytest.approx(1.0, abs=0.01)
    assert isinstance(dd.run_signature_text(d), str)


# ----------------------------------------------------------------------------- predict

def test_distribution_frame_top_k_and_other():
    dist = {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.06, "E": 0.04}
    df = dd.distribution_frame(dist, top_k=3, actual="E")
    assert df["label"].tolist() == ["A", "B", "C", "other (2)"]
    assert df["prob"].sum() == pytest.approx(1.0)
    assert df["is_actual"].tolist() == [False, False, False, True]
    df2 = dd.distribution_frame({"GK_AREA": 0.7, "SHORT": 0.3}, "target_zone", actual="GK_AREA")
    assert df2["label"].tolist() == ["GK area", "Short option"]
    assert df2["is_actual"].tolist() == [True, False] and not df2["is_other"].any()
    r = dd.distribution_frame({"R01": 1.0}, "routine", routine_names={"R01": "Inswing"})
    assert r["label"].iloc[0] == "R01: Inswing"


def test_train_excluding_match_and_predict(state):
    rec = state.tagged[0]
    model, n = dd.train_excluding_match(state.tagged, rec.match_id, model="logreg")
    assert n == sum(r.match_id != rec.match_id for r in state.tagged) < len(state.tagged)
    dists = dd.predict_all(model, rec)
    assert list(dists) == [t for t in TARGETS if t in dists]
    assert {"short", "delivery", "target_zone", "first_contact", "routine", "shot"} <= set(dists)
    for d in dists.values():
        assert sum(d.values()) == pytest.approx(1.0)
        assert list(d.values()) == sorted(d.values(), reverse=True)
    assert "P(shot)" in dd.headline(dists, state.names)
    with pytest.raises(ValueError):
        dd.train_excluding_match(state.tagged[:5], None)


def test_actual_labels_and_setup_only(state):
    rec = state.tagged[0]
    act = dd.actual_labels(rec)
    assert set(act) == set(TARGETS) and act["routine"] == rec.routine_id
    s = dd.setup_only(rec)
    assert s.runs == [] and s.first_contact is None and s.target_zone is None
    assert s.delivery == "UNKNOWN" and s.outcome.shot is None and s.routine_id is None
    assert s.setup == rec.setup and s.taker == rec.taker
    assert all(v is None for v in dd.actual_labels(s).values())


def test_similar_corners(state):
    rec = state.tagged[0]
    sim = dd.similar_corners(rec, state.tagged, k=5, routine_names=state.names)
    assert len(sim) == 5
    assert rec.corner_id not in sim["corner_id"].tolist()
    by_id = {r.corner_id: r for r in state.tagged}
    assert all(by_id[c].match_id != rec.match_id for c in sim["corner_id"])
    assert sim["distance_m"].is_monotonic_increasing
    # an exact copy from another match is the nearest corner, at distance 0
    twin = rec.model_copy(update={"corner_id": "2024-05-19_ARS_EVE_01",
                                  "match_id": "2024-05-19_ARS_EVE"})
    sim2 = dd.similar_corners(rec, [*state.tagged, twin], k=3)
    assert sim2.iloc[0]["corner_id"] == twin.corner_id and sim2.iloc[0]["distance_m"] == 0


def test_parse_uploaded_record(state):
    rec = state.tagged[3]
    assert dd.parse_uploaded_record(rec.model_dump_json(), state.tagged).corner_id == rec.corner_id
    real = rec.model_copy(update={"source": "real"})
    with pytest.raises(ValueError, match="mix"):
        dd.parse_uploaded_record(real.model_dump_json(), state.tagged)
    bad = rec.model_dump_json().replace(rec.match_id, "2018-05-12_ARS_BHA")
    with pytest.raises(ValueError):  # pre-Arteta: scope guard (pydantic ValidationError)
        dd.parse_uploaded_record(bad, state.tagged)


def test_record_fields_and_runs(state):
    rec = state.tagged[1]
    f = dd.record_fields(rec, state.names)
    assert f.set_index("field").loc["Source", "value"] == "SYNTHETIC"
    assert len(dd.runs_frame(rec)) == len(rec.runs)
    assert rec.corner_id in dd.corner_option_label(rec)


# ----------------------------------------------------------------------------- quality

def test_cross_validation_tables(state):
    res = dd.run_cross_validation(state.tagged, n_splits=3, methods=("global", "taker", "logreg"))
    t = dd.metrics_table(res)
    assert {"question", "method", "log_loss", "ll_skill", "best"} <= set(t.columns)
    assert (t.groupby("target")["best"].sum() >= 1).all()
    p = dd.skill_pivot(res)
    assert list(p.columns) == ["global", "taker", "logreg"] and "Target zone" in p.index
    note = dd.sample_size_note(state.tagged, "synthetic")
    assert "40 corners" in note and "SYNTHETIC" in note
    assert "SYNTHETIC" not in dd.sample_size_note(state.tagged, "real")


# ----------------------------------------------------------------------------- app

def test_app_demo_mode_smoke(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SETPIECE_DASHBOARD_ROOT", str(tmp_path))
    monkeypatch.setenv("SETPIECE_DASHBOARD_DEMO_N", "40")
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    assert at.radio(key="mode").value == "Synthetic demo"  # no data/corners -> demo
    demo = tmp_path / dd.DEMO_DIR
    assert dd.count_corner_files(demo) == 40
    assert any("SYNTHETIC" in e.value for e in at.error)
    assert any("[SYNTHETIC]" in t.value for t in at.title)
    assert len(at.tabs) == 4

    at.toggle(key="ex_true_side").set_value(True).run()
    assert not at.exception, at.exception
    at.multiselect(key="f_side").set_value(["L"]).run()
    assert not at.exception, at.exception
    at.radio(key="pr_model").set_value("logreg").run()
    assert not at.exception, at.exception
    at.button(key="mq_run").click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key="mq_target").value is not None
