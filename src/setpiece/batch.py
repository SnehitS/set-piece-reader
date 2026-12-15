"""Batch runner: corners index -> clips -> tracks -> overlay stills -> draft records.

    python -m setpiece.batch [--index data/meta/corners_index.csv] [--only CORNER_ID] [--force]

For every corner in the index (Arteta-era Arsenal only, enforced by `load_index`):
  1. cut `data/clips/{corner_id}.mp4` from `data/raw/{video_file}` (skipped if it exists)
  2. run the vision stage -> `data/tracks/{corner_id}.parquet` + `.homography.npz`
     (attacking direction is inferred; the side comes from the index)
  3. save a calibration overlay still at the kick frame -> `outputs/overlays/{corner_id}.jpg`
  4. build an UNVERIFIED draft record -> `data/corners_auto/{corner_id}.json`
     (verified records are written to `data/corners/` by the labeller, never by this script)

Steps that already have outputs are skipped unless --force. One corner failing never stops
the batch; a summary table is printed and written to `outputs/batch_summary.csv`.
"""

from __future__ import annotations

import argparse
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from setpiece.ingest.index import INDEX_PATH, load_index, score_state_of

RAW_DIR = Path("data/raw")
CLIPS_DIR = Path("data/clips")
TRACKS_DIR = Path("data/tracks")
AUTO_DIR = Path("data/corners_auto")
OVERLAY_DIR = Path("outputs/overlays")


@dataclass
class CornerResult:
    corner_id: str
    steps: list[str] = field(default_factory=list)
    error: str = ""
    notes: list[str] = field(default_factory=list)

    def row(self) -> dict:
        return {
            "corner_id": self.corner_id,
            "done": " ".join(self.steps),
            "status": "error" if self.error else "ok",
            "error": self.error,
            "notes": "; ".join(self.notes),
        }


def process_corner(row: pd.Series, root: Path = Path("."), force: bool = False,
                   config=None) -> CornerResult:
    """Run every missing step for one index row."""
    from setpiece.features.build import build_corner_record
    from setpiece.ingest.clips import cut_corner_clip
    from setpiece.vision.pipeline import (
        clip_to_tracks,
        homography_path,
        load_homographies,
        save_homographies,
    )
    from setpiece.calib.manual import LABELS_DIR, calib_path

    cid = row["corner_id"]
    res = CornerResult(cid)
    clip = root / CLIPS_DIR / f"{cid}.mp4"
    tracks_p = root / TRACKS_DIR / f"{cid}.parquet"
    still = root / OVERLAY_DIR / f"{cid}.jpg"
    draft = root / AUTO_DIR / f"{cid}.json"
    try:
        if force or not clip.exists():
            cut_corner_clip(root / RAW_DIR / row["video_file"], float(row["video_time_s"]), clip)
            res.steps.append("clip")

        hand = calib_path(clip, root / LABELS_DIR)
        recalibrated = (
            hand.exists() and tracks_p.exists() and hand.stat().st_mtime > tracks_p.stat().st_mtime
        )
        if force or not tracks_p.exists() or recalibrated:
            Hs: list = []
            df = clip_to_tracks(
                clip, row["side"], None, None, config, Hs, hand if hand.exists() else False
            )
            tracks_p.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(tracks_p, index=False)
            save_homographies(homography_path(tracks_p), Hs)
            res.steps.append("tracks")
        df = pd.read_parquet(tracks_p)
        a = df.attrs
        # tracks cover only the corner's own camera shot; flag shots too short to read
        usable_s = a.get("wide_frames", 1.0) * a.get("n_frames", 0) / 25.0
        if "n_frames" in a and usable_s < 3.0:
            res.notes.append(f"only {usable_s:.1f}s of usable wide shot")
        if a.get("calibration") == "keypoints":
            res.notes.append("keypoint-model calibration only: check the overlay, or click-calibrate")
        if a.get("mean_reproj_px", 0) > 8:
            res.notes.append(f"high reprojection error {a['mean_reproj_px']:.1f}px")

        if force or not still.exists():
            from setpiece.viz.overlay import render_overlay

            still.parent.mkdir(parents=True, exist_ok=True)
            render_overlay(
                clip, df, load_homographies(homography_path(tracks_p)), a["side"],
                bool(a["attacking_right"]), still.with_suffix(".mp4"),
                still_frame=int(a.get("kick_frame", 0)), still_path=still,
            )
            res.steps.append("overlay")

        if force or not draft.exists():
            foot = row.get("taker_foot") or None
            rec = build_corner_record(
                df, cid, row["match_id"], side=row["side"],
                taker_foot=foot if foot in ("L", "R") else None,
                taker_name=row.get("taker") or None,
                minute=int(row["minute"]) if pd.notna(row.get("minute")) else None,
                score_state=score_state_of(row["match_id"], row.get("score")),
            )
            rec.save(draft)
            res.steps.append("draft")
    except Exception as e:  # noqa: BLE001 - one bad corner must not stop the batch
        res.error = f"{type(e).__name__}: {e}"
        res.notes.append(traceback.format_exc(limit=2).strip().splitlines()[-1])
    return res


def run_batch(index_path: Path = INDEX_PATH, root: Path = Path("."), only: str | None = None,
              force: bool = False, config=None) -> pd.DataFrame:
    index = load_index(root / index_path)
    if only:
        index = index[index["corner_id"] == only]
        if index.empty:
            raise SystemExit(f"{only} not in index")
    rows = []
    for _, row in index.iterrows():
        r = process_corner(row, root, force, config)
        print(f"{r.corner_id}: {r.row()['status']} [{' '.join(r.steps) or 'nothing to do'}]"
              + (f" {r.error}" if r.error else ""), flush=True)
        rows.append(r.row())
    summary = pd.DataFrame(rows, columns=["corner_id", "done", "status", "error", "notes"])
    out = root / "outputs" / "batch_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--index", type=Path, default=INDEX_PATH)
    p.add_argument("--only", default=None, help="process a single corner_id")
    p.add_argument("--force", action="store_true", help="redo steps that already have outputs")
    a = p.parse_args(argv)
    summary = run_batch(a.index, only=a.only, force=a.force)
    n_err = int((summary["status"] == "error").sum())
    print(f"\n{len(summary) - n_err} ok, {n_err} errors -> outputs/batch_summary.csv")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
