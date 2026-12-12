"""Labelling store (edits, replay, record rebuild, progress) and the Streamlit app."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from setpiece.ingest.index import INDEX_COLUMNS, load_index
from setpiece.labeling import store
from setpiece.labeling.store import (
    CornerMeta,
    DataPaths,
    EditLog,
    LabelSession,
    Lineup,
    Overrides,
    apply_edit,
    apply_edits,
)
from setpiece.schema import BALL_TRACK_ID, CornerRecord
from setpiece.scope import OutOfScopeError

APP = Path(__file__).resolve().parent.parent / "apps" / "labeler.py"


@pytest.fixture
def demo():
    return store.make_demo_corner(0)


def _ids(df):
    return set(df["track_id"].unique()) - {BALL_TRACK_ID}


# ----------------------------------------------------------------------------- edits


def test_assign_name_whole_track(demo):
    out = apply_edit(demo.tracks, {"op": "assign_name", "track_id": 2, "name": "Gabriel"})
    assert set(out.loc[out["track_id"] == 2, "name"]) == {"Gabriel"}
    assert (out.loc[out["track_id"] != 2, "name"] == "").all()
    assert (demo.tracks["name"] == "").all()  # input untouched


def test_merge_fixes_id_switch(demo):
    keep, drop = demo.truth["id_switch"]
    t = demo.tracks
    out = apply_edit(t, {"op": "merge", "keep": keep, "drop": drop})
    assert drop not in _ids(out)
    merged = out[out["track_id"] == keep]
    assert merged["frame"].is_unique
    assert set(merged["frame"]) == set(t.loc[t["track_id"].isin([keep, drop]), "frame"])
    assert len(out) == len(t)


def test_merge_overlap_keeps_visible_keep_rows():
    rows = []
    for f in range(4):
        rows.append((f, f / 25, 1, "player", "att", "A", 100.0 if f != 2 else float("nan"), 30.0))
        if f >= 2:
            rows.append((f, f / 25, 2, "player", "def", "", 50.0, 10.0))
    t = pd.DataFrame(rows, columns=["frame", "t", "track_id", "kind", "team", "name", "x", "y"])
    out = apply_edit(t, {"op": "merge", "keep": 1, "drop": 2})
    m = out[out["track_id"] == 1].set_index("frame")
    assert list(m.index) == [0, 1, 2, 3]
    assert m.loc[2, "x"] == 50.0  # keep had no position there -> drop's row used
    assert m.loc[3, "x"] == 100.0  # keep visible -> keep wins
    assert set(m["team"]) == {"att"} and set(m["name"]) == {"A"}


def test_swap_set_team_kind_delete(demo):
    t = demo.tracks
    out = apply_edit(t, {"op": "swap_team", "track_id": 2})
    assert set(out.loc[out["track_id"] == 2, "team"]) == {"def"}
    unk = demo.truth["unknown_team"]
    with pytest.raises(ValueError):
        apply_edit(t, {"op": "swap_team", "track_id": unk})
    out = apply_edit(t, {"op": "set_team", "track_id": unk, "team": "def"})
    assert set(out.loc[out["track_id"] == unk, "team"]) == {"def"}
    out = apply_edit(t, {"op": "set_kind", "track_id": unk, "kind": "referee"})
    assert set(out.loc[out["track_id"] == unk, "team"]) == {"ref"}
    out = apply_edit(t, {"op": "delete", "track_id": 3})
    assert 3 not in _ids(out)
    with pytest.raises(KeyError):
        apply_edit(t, {"op": "delete", "track_id": 12345})
    with pytest.raises(ValueError):
        apply_edit(t, {"op": "assign_name", "track_id": BALL_TRACK_ID, "name": "x"})
    with pytest.raises(ValueError):
        apply_edit(t, {"op": "nope"})


def test_set_kick_rezeroes_t(demo):
    out = apply_edit(demo.tracks, {"op": "set_kick", "frame": 80})
    assert out.attrs["kick_frame"] == 80
    assert (out.loc[out["frame"] == 80, "t"] == 0).all()
    assert out.loc[out["frame"] == 105, "t"].iloc[0] == pytest.approx(1.0)
    assert store.kick_frame(out) == 80


def test_edit_log_replay_reproduces_tracks(demo, tmp_path):
    s = LabelSession(demo.meta, demo.tracks)
    keep, drop = demo.truth["id_switch"]
    s.apply("merge", at_frame=80, keep=keep, drop=drop)
    for tid, name in demo.truth["names"].items():
        s.apply("assign_name", at_frame=75, track_id=tid, name=name)
    s.apply("set_team", at_frame=75, track_id=demo.truth["unknown_team"], team="def")
    s.apply("set_kick", frame=76)
    p = s.edit_log().save(tmp_path / "x.edits.json")
    log = EditLog.load(p)
    for remap in (False, True):
        replayed = apply_edits(demo.tracks, log.ops, remap=remap)
        pd.testing.assert_frame_equal(replayed, s.tracks)
        assert replayed.attrs["kick_frame"] == 76


def test_remap_survives_renumbered_tracks(demo):
    s = LabelSession(demo.meta, demo.tracks)
    s.apply("assign_name", at_frame=75, track_id=2, name="Gabriel")
    s.apply("delete", at_frame=75, track_id=3)
    renum = demo.tracks.copy()
    p = renum["track_id"] != BALL_TRACK_ID
    renum.loc[p, "track_id"] += 1000  # vision re-run renumbers every track
    out = apply_edits(renum, s.ops, remap=True)
    assert set(out.loc[out["track_id"] == 1002, "name"]) == {"Gabriel"}
    assert 1003 not in _ids(out)
    lenient = apply_edits(renum, s.ops, remap=False, strict=False)
    assert len(lenient.attrs["skipped_ops"]) == 2


def test_undo_and_reset(demo):
    s = LabelSession(demo.meta, demo.tracks)
    s.apply("assign_name", track_id=2, name="Gabriel")
    s.apply("delete", track_id=3)
    s.undo()
    assert 3 in _ids(s.tracks) and len(s.ops) == 1
    s.reset()
    pd.testing.assert_frame_equal(s.tracks, s.base)


# ----------------------------------------------------------------------------- record


def test_record_rebuild_overrides_save_load(demo, tmp_path):
    paths = DataPaths(tmp_path)
    s = LabelSession(demo.meta, demo.tracks, lineup=store.demo_lineup())
    for tid, name in demo.truth["names"].items():
        s.apply("assign_name", track_id=tid, name=name)
    rec = s.record()
    assert rec.quality.manual_ids is True
    assert rec.target_zone == demo.truth["target_zone"]
    assert rec.first_contact.name == demo.truth["first_contact"]
    assert rec.taker_foot == "L"  # Saka, from the lineup

    s.overrides = Overrides(taker="Rice", taker_foot="R", delivery="DRIVEN",
                            target_zone="NEAR_POST", first_contact_name="Saliba", goal=True,
                            xg=0.3, minute=88, score_state=-1)
    rec = s.record()
    assert (rec.taker, rec.taker_foot, rec.delivery) == ("Rice", "R", "DRIVEN")
    assert rec.expected_swing == "in"  # L side, right foot
    assert rec.target_zone == "NEAR_POST"
    assert rec.first_contact.name == "Saliba" and rec.first_contact.team == "att"
    assert rec.outcome.goal and rec.outcome.shot and rec.outcome.xg == 0.3
    assert (rec.minute, rec.score_state) == (88, -1)

    ep, rp = s.save(paths)
    assert ep == paths.edits(demo.meta.corner_id) and rp == paths.record(demo.meta.corner_id)
    assert CornerRecord.load(rp) == rec
    log = store.load_edit_log(paths, demo.meta.corner_id)
    assert log.overrides == s.overrides and log.ops == s.ops

    # Re-open from disk: same record.
    paths.tracks(demo.meta.corner_id).parent.mkdir(parents=True, exist_ok=True)
    demo.tracks.to_parquet(paths.tracks(demo.meta.corner_id))
    store.write_lineup_template(paths, demo.meta.match_id,
                                ars=[p.model_dump() for p in store.demo_lineup().ARS])
    s2 = LabelSession.open(paths, demo.meta)
    assert s2.record() == rec


def test_scope_rejection_propagates(tmp_path, demo):
    with pytest.raises(OutOfScopeError):
        CornerMeta(corner_id="2019-05-12_ARS_BHA_01", match_id="2019-05-12_ARS_BHA", side="L")
    with pytest.raises(ValueError, match="outside scope"):  # pydantic wraps it
        EditLog(corner_id="2023-01-01_CHE_TOT_01")
    with pytest.raises(OutOfScopeError):
        store.write_lineup_template(DataPaths(tmp_path), "2019-05-12_ARS_BHA")
    bad = DataPaths(tmp_path)
    bad.index.parent.mkdir(parents=True)
    pd.DataFrame([{**{c: "" for c in INDEX_COLUMNS}, "match_id": "2019-05-12_ARS_BHA",
                   "corner_no": 1, "half": 1, "video_time": "10:00", "side": "L"}]
                 ).to_csv(bad.index, index=False)
    with pytest.raises(OutOfScopeError):
        store.progress(bad)


# ----------------------------------------------------------------------------- lineups


def test_lineup_template(tmp_path):
    paths = DataPaths(tmp_path)
    p = store.write_lineup_template(paths, "2025-01-15_ARS_TOT",
                                    ars=[{"name": "Rice", "number": 41, "foot": "R", "pos": "CM"}])
    data = json.loads(p.read_text())
    assert set(data) == {"ARS", "OPP"} and len(data["ARS"]) == 18 and len(data["OPP"]) == 18
    assert data["ARS"][0] == {"name": "Rice", "number": 41, "foot": "R", "pos": "CM"}
    lu = store.load_lineup(paths, "2025-01-15_ARS_TOT")
    assert lu.names("att") == ["Rice"] and lu.names("def") == []
    assert lu.foot_of("Rice") == "R"
    with pytest.raises(FileExistsError):
        store.write_lineup_template(paths, "2025-01-15_ARS_TOT")
    assert store.load_lineup(paths, "2025-02-01_ARS_MCI") is None
    assert isinstance(lu, Lineup)


# ----------------------------------------------------------------------------- progress


def test_progress_summary(tmp_path, demo):
    paths = DataPaths(tmp_path)
    idx = store.write_demo_dataset(paths, n=4)
    ids = idx["corner_id"].tolist()
    paths.tracks(ids[2]).unlink()
    paths.clip(ids[2]).parent.mkdir(parents=True, exist_ok=True)
    paths.clip(ids[2]).write_bytes(b"")  # clip present, tracks missing
    paths.tracks(ids[3]).unlink()  # nothing
    s = LabelSession.open(paths, store.meta_for(idx, ids[0]))
    s.save(paths)
    prog = store.progress(paths)
    st = dict(zip(prog["corner_id"], prog["status"]))
    assert st == {ids[0]: "labelled", ids[1]: "unlabelled", ids[2]: "missing_tracks",
                  ids[3]: "missing_clip"}
    assert store.progress_summary(prog) == {"total": 4, "labelled": 1, "unlabelled": 1,
                                            "missing_tracks": 1, "missing_clip": 1}
    assert len(load_index(paths.index)) == 4


def test_frame_helpers(demo):
    t = demo.tracks
    assert store.kick_frame(t) == 75
    rows = store.rows_at_frame(t, 75)
    assert BALL_TRACK_ID not in set(rows["track_id"])
    assert list(rows.columns) == ["track_id", "kind", "team", "name", "x", "y"]
    summ = store.track_summary(t)
    assert len(summ) == len(_ids(t))
    named = apply_edits(t, [{"op": "assign_name", "track_id": 1, "name": "X"},
                            {"op": "assign_name", "track_id": 2, "name": "X"}])
    assert store.duplicate_names(named) == ["X"]


def test_read_video_frame(tmp_path):
    import cv2
    import numpy as np

    p = tmp_path / "c.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(10):
        w.write(np.full((48, 64, 3), i * 20, np.uint8))
    w.release()
    assert store.clip_frame_count(p) == 10
    img = store.read_video_frame(p, 5)
    assert img.shape == (48, 64, 3) and abs(int(img.mean()) - 100) < 10
    assert store.read_video_frame(tmp_path / "missing.mp4", 0) is None


# ----------------------------------------------------------------------------- app


def test_app_demo_mode_runs_and_saves(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SETPIECE_LABELER_ROOT", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert at.toggle(key="demo").value is True  # no real index -> demo mode
    cid = at.selectbox(key="corner").value
    demo_paths = DataPaths(tmp_path / "data" / "_demo")
    assert demo_paths.tracks(cid).exists()

    at.button(key="assign").click().run()
    assert not at.exception, at.exception
    at.button(key="merge").click().run()
    assert not at.exception, at.exception
    at.button(key="set_kick").click().run()
    assert not at.exception, at.exception
    at.button(key="save").click().run()
    assert not at.exception, at.exception
    log = store.load_edit_log(demo_paths, cid)
    assert [o["op"] for o in log.ops] == ["assign_name", "merge", "set_kick"]
    assert CornerRecord.load(demo_paths.record(cid)).quality.manual_ids
    assert store.progress(demo_paths).set_index("corner_id").loc[cid, "status"] == "labelled"


def test_app_real_mode_rejects_out_of_scope_index(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    paths = DataPaths(tmp_path)
    paths.index.parent.mkdir(parents=True)
    pd.DataFrame([{**{c: "" for c in INDEX_COLUMNS}, "match_id": "2018-05-12_ARS_BHA",
                   "corner_no": 1, "half": 1, "video_time": "10:00", "side": "L"}]
                 ).to_csv(paths.index, index=False)
    monkeypatch.setenv("SETPIECE_LABELER_ROOT", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception
    assert at.toggle(key="demo").value is False
    assert any("outside Arteta-era" in e.value for e in at.error)
