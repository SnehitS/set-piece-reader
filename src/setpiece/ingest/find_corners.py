"""Find the corner kicks of a match video automatically (fills corners_index.csv).

    py -m setpiece.ingest.find_corners data/raw/2025-12-13_ARS_WOL_nbc1080.mp4 \\
        --match-id 2025-12-13_ARS_WOL [--candidates data/meta/corners_candidates.csv] [--write]

1. The match feed lists each Arsenal corner with its minute (`scripts/fetch_espn_corners.py`
   writes `corners_candidates.csv`).
2. The scoreboard clock is read once a second (`ingest.clock`), so each minute maps to the
   video intervals that show it (several in a highlights package, or none if the corner was
   not shown).
3. In those intervals, frames are sampled at 5 fps, calibrated automatically (PnLCalib) and
   watched at all four corner flags (`vision.kickwatch`): a kick candidate is where the still
   ball at a flag disappears. Candidates without a crowd in the box and at the goal are open play or free kicks.
4. Corners are matched to kicks in order of play (`match_corners`), so a replay or the
   previous corner's kick is not taken twice. The flag gives the side; the clock the score.

Rows found are printed and, with --write, appended to corners_index.csv (corners already in
the index are skipped). The batch runner then does the rest. Corners not found are listed
so they can be added by hand.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from setpiece.ingest.clock import (
    clock_runs,
    minute_clock_range,
    run_at,
    sample_clock,
    score_at,
    video_windows,
)
from setpiece.pitch import PITCH_LENGTH, PITCH_WIDTH, Side
from setpiece.vision.kickwatch import flag_patch, kick_from_patches

REPO_ROOT = Path(__file__).resolve().parents[3]
INDEX = REPO_ROOT / "data" / "meta" / "corners_index.csv"
CANDIDATES = REPO_ROOT / "data" / "meta" / "corners_candidates.csv"
CLOCK_DIR = REPO_ROOT / "data" / "clock"  # cached scoreboard readings (gitignored)
INDEX_FIELDS = ["match_id", "corner_no", "half", "video_time", "video_file", "side", "taker",
                "taker_foot", "minute", "notes", "score"]
FLAGS = [(0.0, 0.0), (0.0, PITCH_WIDTH), (PITCH_LENGTH, 0.0), (PITCH_LENGTH, PITCH_WIDTH)]

PEN_BOX_DEPTH, PEN_BOX_HALF_WIDTH = 16.5, 20.16
NEAR_GOAL_M = 8.0
MIN_NEAR_GOAL = 5  # within 8 m of the goal line: 8-16 at corners, 1-2 at a free kick
MIN_IN_BOX = 10  # corners on the Wolves package: 12-16 in the box; open play: 0-8
SAMPLE_FPS = 5.0
# flag-watch settings for 5 fps samples (the defaults are for 25 fps)
SPARSE_WATCH = {"pre_frames": 3, "post_frames": 4, "min_pre": 2, "min_post": 3,
                "peak_frames": 2, "reseen_frames": 2}


def flag_side(flag_xy: tuple[float, float]) -> tuple[Side, bool]:
    """(corner side, attacking_right) for a corner taken from `flag_xy` (broadcast frame).
    The attack goes toward the flag's goal line; after normalising to attack toward x = 105,
    a flag at high y is a LEFT corner (pitch.py)."""
    attacking_right = flag_xy[0] > PITCH_LENGTH / 2
    y = flag_xy[1] if attacking_right else PITCH_WIDTH - flag_xy[1]
    return ("L" if y > PITCH_WIDTH / 2 else "R"), attacking_right


def read_window(video: str | Path, t_lo: float, t_hi: float, fps: float = SAMPLE_FPS,
                width: int = 1280) -> tuple[list[np.ndarray], np.ndarray]:
    """Frames sampled at `fps` between t_lo and t_hi (seconds), resized to `width`."""
    cap = cv2.VideoCapture(str(video))
    frames, times = [], []
    for t in np.arange(max(t_lo, 0.0), t_hi, 1.0 / fps):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        if w != width:
            fr = cv2.resize(fr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        frames.append(fr)
        times.append(float(t))
    cap.release()
    return frames, np.asarray(times)


@dataclass
class Located:
    video_s: float
    flag: tuple[float, float]
    side: Side
    attacking_right: bool
    step: float
    in_box: int = -1  # players in the penalty box just before the kick (-1 = not counted)
    clock_s: float | None = None


def box_counts(xy: np.ndarray, goal_x: float) -> tuple[int, int]:
    """(people in the penalty box, people in it within NEAR_GOAL_M of the goal line) for
    pitch positions `xy` and the goal at `goal_x` (0 or 105)."""
    depth = np.abs(xy[:, 0] - goal_x)
    wide = np.abs(xy[:, 1] - PITCH_WIDTH / 2) <= PEN_BOX_HALF_WIDTH
    return int((wide & (depth <= PEN_BOX_DEPTH)).sum()), int((wide & (depth <= NEAR_GOAL_M)).sum())


def looks_like_corner(in_box: int, near_goal: int) -> bool:
    """Crowded box, and the crowd is at the goal: open play has neither, a free kick from
    outside the box has the crowd lined up near the edge of the box."""
    return in_box >= MIN_IN_BOX and near_goal >= MIN_NEAR_GOAL


def player_positions(frame: np.ndarray, H: np.ndarray, detector) -> np.ndarray:
    """Pitch positions (broadcast frame) of the players and goalkeepers detected."""
    from setpiece.calib.homography import feet_points, project_points

    dets = detector(frame)
    keep = np.isin(dets.data.get("kind", np.array([], dtype=str)), ["player", "goalkeeper"])
    return project_points(H, feet_points(dets.xyxy[keep])) if keep.any() else np.zeros((0, 2))


def locate_kicks(frames: list[np.ndarray], times: np.ndarray, model,
                 detector=None) -> list[Located]:
    """Kick candidates in sampled frames: calibrate (PnLCalib seeds + shot following), watch
    all four flags in every camera shot, then keep the candidates with a crowded box just
    before the kick (open play near a flag, with the camera panning past the flag pole, can
    look like a ball leaving it; it never has a dozen players in the box)."""
    from setpiece.calib.manual import calibrate_frames

    if len(frames) < 8:
        return []
    cal = calibrate_frames(frames, None, model=model)
    out = []
    for fl in FLAGS:
        pts = {}
        for i, (fr, H) in enumerate(zip(frames, cal.H)):
            if H is not None:
                p = flag_patch(fr, H, fl)
                if p is not None:
                    pts[i] = p
        for sh in sorted({int(cal.shots[i]) for i in pts}):
            kw = kick_from_patches({i: q for i, q in pts.items() if cal.shots[i] == sh},
                                   None, SPARSE_WATCH)
            if kw.frame is None:
                continue
            side, right = flag_side(fl)
            loc = Located(float(times[kw.frame]), fl, side, right, kw.step)
            if detector is not None:
                before = [i for i in sorted(pts) if i < kw.frame and cal.shots[i] == sh]
                if not before:
                    continue
                k = before[-1]
                loc.in_box, near = box_counts(player_positions(frames[k], cal.H[k], detector), fl[0])
                if not looks_like_corner(loc.in_box, near):
                    continue
            out.append(loc)
    return out


def match_corners(award_s: list[float], window_s: list[tuple[float, float]],
                  kick_clock_s: list[float]) -> list[int | None]:
    """Kick index for each corner (None = not found), keeping the order of play.

    Corners are taken in the order they are awarded, so the assignment never crosses: if
    corner a is awarded before corner b, a's kick comes first. A corner may only take a kick
    whose clock is inside its window. Among assignments with the most corners matched, the
    one with the smallest total award-to-kick delay wins: a kick goes to the corner awarded
    just before it (32' and 33' corners, one kick at 32:53 -> the 33' one), and a replay of a
    kick (same corner, later clock) loses to the live kick.
    Dynamic programming over (corner, kick), both sorted by time.
    """
    m = len(award_s)
    order_c = sorted(range(m), key=lambda i: award_s[i])
    order_k = sorted(range(len(kick_clock_s)), key=lambda j: kick_clock_s[j])
    n = len(order_k)
    # best[i][j] = (matched, -delay) using the first i corners and the first j kicks
    best = [[(0, 0.0)] * (n + 1) for _ in range(m + 1)]
    choice = [[0] * (n + 1) for _ in range(m + 1)]  # 0: skip corner, 1: skip kick, 2: pair
    for i in range(1, m + 1):
        ci = order_c[i - 1]
        for j in range(0, n + 1):
            cands = [(best[i - 1][j], 0)]
            if j > 0:
                cands.append((best[i][j - 1], 1))
                kj = order_k[j - 1]
                lo, hi = window_s[ci]
                if lo <= kick_clock_s[kj] <= hi:
                    b = best[i - 1][j - 1]
                    cands.append(((b[0] + 1, b[1] - (kick_clock_s[kj] - award_s[ci])), 2))
            (val, how) = max(cands, key=lambda c: c[0])
            best[i][j], choice[i][j] = val, how
    out: list[int | None] = [None] * m
    i, j = m, n
    while i > 0:
        how = choice[i][j]
        if how == 2:
            out[order_c[i - 1]] = order_k[j - 1]
            i, j = i - 1, j - 1
        elif how == 1:
            j -= 1
        else:
            i -= 1
    return out


def fmt_time(s: float) -> str:
    m, sec = divmod(s, 60)
    return f"{int(m)}:{sec:04.1f}"


def parse_stoppage(espn_time: str) -> int:
    m = re.search(r"\+\s*(\d+)", str(espn_time or ""))
    return int(m.group(1)) if m else 0


def clock_samples(video: str | Path, ocr, step_s: float = 1.0, cache_dir: Path = CLOCK_DIR,
                  log=print) -> pd.DataFrame:
    """Scoreboard readings for a video, cached in data/clock/{video stem}.csv."""
    cache = cache_dir / f"{Path(video).stem}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    log(f"reading the scoreboard clock every {step_s:g} s ...")
    samples = sample_clock(str(video), ocr, step_s)
    cache.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(cache, index=False)
    return samples


def find_corners(video: str | Path, match_id: str, candidates: pd.DataFrame, ocr, model,
                 detector=None, clock_step_s: float = 1.0, log=print
                 ) -> tuple[list[dict], list[dict]]:
    """(found index rows, candidate rows not found) for one match video."""
    samples = clock_samples(video, ocr, clock_step_s, log=log)
    runs = clock_runs(samples)
    log(f"  {samples['clock_s'].notna().sum()} clock readings, {len(runs)} live stretches")
    cands = [dict(c) for _, c in candidates.iterrows()]
    cands = [c for c in cands if not (pd.isna(c.get("minute")) or c.get("minute") == "")]
    ranges = [minute_clock_range(int(c["minute"]), parse_stoppage(c.get("espn_time", "")))
              for c in cands]
    # every video interval any corner could be in, searched once
    wins = sorted({w for lo, hi in ranges for w in video_windows(runs, lo, hi)})
    kicks: list[Located] = []
    for w0, w1 in wins:
        frames, times = read_window(video, w0, w1)
        for loc in locate_kicks(frames, times, model, detector):
            run = run_at(runs, loc.video_s)
            if run is None or any(abs(k.video_s - loc.video_s) < 1.0 for k in kicks):
                continue
            loc.clock_s = run.clock(loc.video_s)
            kicks.append(loc)
            log(f"  kick at {fmt_time(loc.video_s)} (clock {fmt_time(loc.clock_s)}), "
                f"side {loc.side}, {loc.in_box} in the box")
    match = match_corners([lo for lo, _ in ranges], ranges, [k.clock_s for k in kicks])
    found, missing = [], []
    for c, j in zip(cands, match):
        if j is None:
            missing.append(c)
            continue
        loc = kicks[j]
        score = score_at(samples, loc.video_s)
        found.append({
            "match_id": match_id,
            "corner_no": int(c["corner_no"]),
            "half": c.get("half", ""),
            "video_time": fmt_time(loc.video_s),
            "video_file": Path(video).name,
            "side": loc.side,
            "taker": c.get("taker") if isinstance(c.get("taker"), str) else "",
            "taker_foot": c.get("taker_foot") if isinstance(c.get("taker_foot"), str) else "",
            "minute": int(c["minute"]),
            "notes": f"auto: flag watch step {loc.step:.2f}, {loc.in_box} in the box",
            "score": f"{score[0]}-{score[1]}" if score is not None else "",
        })
    return found, missing


def append_index(rows: list[dict], index: Path = INDEX) -> int:
    """Add rows whose (match_id, corner_no) is not in the index yet; returns how many.
    Columns the index lacks (e.g. `score` in an older file) are added, blank for old rows."""
    old = pd.read_csv(index, dtype=str, keep_default_na=False) if index.exists() else None
    have = set() if old is None else set(zip(old["match_id"], old["corner_no"].astype(int)))
    new = [r for r in rows if (r["match_id"], int(r["corner_no"])) not in have]
    if not new:
        return 0
    df = pd.DataFrame(new).astype(str)
    if old is not None:
        df = pd.concat([old, df], ignore_index=True).fillna("")
    cols = INDEX_FIELDS + [c for c in df.columns if c not in INDEX_FIELDS]
    df.reindex(columns=cols).fillna("").to_csv(index, index=False)
    return len(new)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video")
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--candidates", default=str(CANDIDATES))
    ap.add_argument("--write", action="store_true", help="append found corners to the index")
    args = ap.parse_args(argv)

    from setpiece.calib.auto import default_model
    from setpiece.ingest.clock import ScoreboardReader

    cands = pd.read_csv(args.candidates, dtype={"taker": str, "taker_foot": str})
    cands = cands[cands["match_id"] == args.match_id]
    if cands.empty:
        print(f"no candidates for {args.match_id} in {args.candidates}", file=sys.stderr)
        return 1
    from setpiece.vision.detect import YoloDetector
    from setpiece.vision.pipeline import load_config

    cfg = load_config()
    d = cfg["detector"]
    detector = YoloDetector(cfg["models"]["players"], d["conf"], d["nms_iou"], d["imgsz"],
                            d["class_names"], cfg["device"])
    found, missing = find_corners(args.video, args.match_id, cands, ScoreboardReader(),
                                  default_model(), detector)
    for r in found:
        print(f"  {r['corner_no']:>2} {r['minute']:>3}'  {r['video_time']:>8}  side {r['side']}  {r['notes']}")
    print(f"found {len(found)} of {len(cands)} corners"
          + (f"; not found: {', '.join(str(m['minute']) + chr(39) for m in missing)}" if missing else ""))
    if args.write and found:
        print(f"appended {append_index(found)} rows to {INDEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
