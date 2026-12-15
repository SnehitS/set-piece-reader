"""Batch runner with the heavy steps (ffmpeg, YOLO, video writing) mocked out."""

from pathlib import Path

import numpy as np
import pandas as pd

import setpiece.ingest.clips as clips
import setpiece.vision.pipeline as pipeline
import setpiece.viz.overlay as overlay
from setpiece.batch import run_batch
from setpiece.ingest.index import INDEX_COLUMNS
from setpiece.schema import CornerRecord
from setpiece.synthetic import make_corner


def _index(root: Path) -> Path:
    p = root / "data/meta/corners_index.csv"
    p.parent.mkdir(parents=True)
    rows = [
        ["2024-11-23_ARS_NFO", 1, 1, "14:32", "m.mp4", "L", "Rice", "R", 12, ""],
        ["2024-11-23_ARS_NFO", 2, 1, "31:05", "m.mp4", "R", "Saka", "L", 29, ""],
    ]
    pd.DataFrame(rows, columns=INDEX_COLUMNS).to_csv(p, index=False)
    return p


def test_batch_runs_all_steps_and_skips_done_ones(tmp_path, monkeypatch):
    _index(tmp_path)
    calls = {"cut": 0, "track": 0, "overlay": 0}

    def fake_cut(video, t, out, **kw):
        calls["cut"] += 1
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"x")
        return Path(out)

    def fake_tracks(clip, side, attacking_right, kick_frame, config, Hs, calib=None):
        calls["track"] += 1
        df, _ = make_corner("gk_crowd_far_post", side=side, seed=calls["track"])
        df.attrs.update(side=side, attacking_right=True, kick_frame=75, wide_frames=1.0,
                        mean_reproj_px=2.0, inferred=["attacking_right"])
        Hs.extend([np.eye(3)] * 5)
        return df

    def fake_overlay(clip, df, Hs, side, right, out, still_frame=None, still_path=None):
        calls["overlay"] += 1
        Path(still_path).write_bytes(b"jpg")
        return Path(out)

    monkeypatch.setattr(clips, "cut_corner_clip", fake_cut)
    monkeypatch.setattr(pipeline, "clip_to_tracks", fake_tracks)
    monkeypatch.setattr(overlay, "render_overlay", fake_overlay)

    s = run_batch(root=tmp_path)
    assert list(s["status"]) == ["ok", "ok"], s
    assert calls == {"cut": 2, "track": 2, "overlay": 2}
    rec = CornerRecord.load(tmp_path / "data/corners_auto/2024-11-23_ARS_NFO_01.json")
    assert rec.side == "L" and rec.taker == "Rice" and rec.minute == 12
    assert not (tmp_path / "data/corners").exists()  # drafts never land in verified records

    s2 = run_batch(root=tmp_path)  # second run: everything exists, nothing redone
    assert calls == {"cut": 2, "track": 2, "overlay": 2}
    assert (s2["done"] == "").all()


def test_batch_keeps_going_after_a_failure(tmp_path, monkeypatch):
    _index(tmp_path)

    def boom(*a, **k):
        raise FileNotFoundError("no video")

    monkeypatch.setattr(clips, "cut_corner_clip", boom)
    s = run_batch(root=tmp_path)
    assert list(s["status"]) == ["error", "error"]
    assert s["error"].str.contains("no video").all()
