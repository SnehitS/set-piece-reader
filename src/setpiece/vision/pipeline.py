"""Vision stage v0: corner clip -> tracks table (schema.py format, canonical pitch coordinates).

    wide-shot mask -> detect -> track -> team -> pitch keypoints -> homography -> project feet
    -> normalise_direction + to_canonical -> schema.validate_tracks

CLI:
    python -m setpiece.vision.pipeline data/clips/x.mp4 --side L --attacking-right \
        --out data/tracks/x.parquet

`side` is the corner side relative to the attacking team (CLAUDE.md / pitch.py), and
`attacking_right` says whether the attacking team attacks toward the RIGHT of the broadcast
image (main camera on the near touchline).
"""

from __future__ import annotations

import argparse
import copy
import sys
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import supervision as sv
import yaml

from setpiece.calib.homography import (
    carry_forward,
    feet_points,
    homography_from_keypoints,
    project_points,
    smooth_homographies,
)
from setpiece.calib.keypoints import KeypointModel, YoloPitchKeypoints
from setpiece.calib.manual import LABELS_DIR, calib_path, calibrate_clip
from setpiece.ingest.clips import iter_frames, video_info
from setpiece.ingest.shots import ShotBoundaryDetector, green_fraction, is_wide, wide_mask
from setpiece.pitch import PITCH_LENGTH, PITCH_WIDTH, Side, normalise_direction, to_canonical
from setpiece.schema import BALL_TRACK_ID, TRACK_COLUMNS, validate_tracks
from setpiece.vision.ball_flight import BOX_COLUMNS, add_flight
from setpiece.vision.detect import (
    KIND_KEY,
    FrameDetector,
    TiledBallDetector,
    YoloDetector,
)
from setpiece.vision.kickwatch import flag_patch, kick_by_shot
from setpiece.vision.people import PeopleDetector
from setpiece.vision.team import (
    ColourTeamClassifier,
    attacking_cluster,
    classify_crops,
    find_goalkeepers,
    find_officials,
    goalkeeper_team,
    make_team_classifier,
    torso_crop,
    vote_per_track,
)
from setpiece.vision.track import (
    TRACKING,
    PlayerTracker,
    drop_doubles,
    interpolate_tracks,
    stitch_tracks,
    torso_visible,
    track_people,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "vision.yaml"

DEFAULTS: dict[str, Any] = {
    "fps": 25,
    "device": "auto",
    "models": {
        "players": "models/football-player-detection.pt",
        "ball": "models/football-ball-detection.pt",
        "pitch": "models/football-pitch-detection.pt",
        "people": "models/yolo26x.pt",
    },
    "detector": {"conf": 0.3, "nms_iou": 0.5, "imgsz": 1280, "class_names": None},
    # general person detector, zoomed in on the goal mouth and the flags (vision.people)
    "people": {"enabled": True, "conf": 0.2, "imgsz": 1280, "zoom": 2.0, "iou": 0.7},
    "ball": {
        "conf": 0.2,
        "imgsz": 640,
        "tiled": True,
        "slice_wh": [640, 640],
        "overlap_wh": [128, 128],
    },
    "tracker": {
        "track_activation_threshold": 0.25,
        "lost_track_buffer": 50,
        "minimum_matching_threshold": 0.8,
        "max_interp_gap": 10,
    },
    # join fragments of one player (ID switches in the box), same kind and team only
    "stitch": {"max_gap_s": 1.0, "base_m": 1.0, "max_speed": 8.0},
    "keypoints": {"conf": 0.5},
    # automatic calibration (calib.auto, PnLCalib); the keypoint model is only a fallback
    "calibration": {"auto": True, "pnlcalib_dir": "models/pnlcalib"},
    "homography": {
        "min_keypoints": 4,
        "ransac_threshold_m": 1.0,
        "max_reproj_px": 20.0,
        "smoothing_window": 5,
    },
    "shots": {
        "hist_threshold": 0.4,
        "wide_min_keypoints": 6,
        "wide_min_green": 0.25,
        "wide_shot_fraction": 0.5,
    },
    "kick": {
        "arc_radius_m": 3.0,
        "confirm_frames": 3,
        "default_s": 8.0,
        "search_s": 4.0,
        "single_shot": True,
        "max_hidden_s": 1.0,
        "flag_watch": True,
    },
    "flight": {"enabled": True},  # 3D path of the ball from kick to first touch (vision.ball_flight)
    # colour won the broadcast-sample comparison (see configs/vision.yaml); siglip is opt-in
    "team": {"method": "colour", "siglip": {}},
}

KICK_SEARCH_FRAMES = 50  # team decision uses player positions within 2 s of the kick


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """YAML config merged over DEFAULTS; model paths resolved against the repo root."""
    path = Path(path) if path else DEFAULT_CONFIG
    user = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    cfg = _merge(DEFAULTS, user or {})
    root = path.resolve().parent.parent if path.exists() else REPO_ROOT
    cfg["models"] = {
        k: str(p if Path(p).is_absolute() else root / p) for k, p in cfg["models"].items()
    }
    pnl = Path(cfg["calibration"]["pnlcalib_dir"])
    cfg["calibration"]["pnlcalib_dir"] = str(pnl if pnl.is_absolute() else root / pnl)
    return cfg


def corner_flag(side: Side) -> tuple[float, float]:
    """Flag position in the normalised frame (pitch.py: LEFT corner is at high y)."""
    return (PITCH_LENGTH, PITCH_WIDTH) if side == "L" else (PITCH_LENGTH, 0.0)


def estimate_kick_frame(
    ball_xy: np.ndarray, flag_xy: tuple[float, float], radius: float = 3.0, confirm: int = 3,
    window: tuple[int, int] | None = None,
) -> int | None:
    """First frame where the ball leaves the corner-arc area for good.

    `ball_xy` is (n_frames, 2) in the normalised frame, NaN where unseen. The ball must first be
    seen within `radius` of the flag; the kick is the first later observation outside it that is
    followed by `confirm` consecutive outside observations in total. With `window` = (lo, hi),
    only sightings in frames lo..hi count (the kick is known to be near the clip's index time).
    """
    if window is not None:
        ball_xy = np.array(ball_xy, dtype=float)
        ball_xy[: max(0, window[0])] = np.nan
        ball_xy[window[1] + 1 :] = np.nan
    d = np.hypot(ball_xy[:, 0] - flag_xy[0], ball_xy[:, 1] - flag_xy[1])
    near = np.flatnonzero(np.isfinite(d) & (d <= radius))
    if len(near) == 0:
        return None
    first_far, count = None, 0
    for i in range(int(near[0]) + 1, len(d)):
        if not np.isfinite(d[i]):
            continue
        if d[i] > radius:
            first_far = i if count == 0 else first_far
            count += 1
            if count >= confirm:
                return first_far
        else:
            count = 0
    return None


def corner_shot(
    shots: np.ndarray, mask: np.ndarray, kick_frame: int, max_hidden: int
) -> tuple[int, int | None]:
    """(kick frame, shot id) of the camera shot that shows the corner.

    If the kick frame is in a wide shot, that shot. If it falls in a cut or close-up (the
    broadcast often cuts away at the moment of the kick) and a wide shot starts within
    `max_hidden` frames, the kick moves to that shot's second frame, so its first frame stands
    for the setup. Shot None = no wide shot at the kick: keep the whole clip.
    """
    if mask[kick_frame]:
        return kick_frame, int(shots[kick_frame])
    later = np.flatnonzero(mask[kick_frame + 1 : kick_frame + 1 + max_hidden])
    if len(later):
        start = kick_frame + 1 + int(later[0])
        if start + 1 < len(shots) and shots[start + 1] == shots[start]:
            return start + 1, int(shots[start])
    return kick_frame, None


def infer_attacking_right(xy_broadcast: np.ndarray) -> bool:
    """At a corner nearly everyone is near the goal being attacked: if the median projected
    player position is in the right half of the broadcast pitch frame, the attack goes right."""
    x = xy_broadcast[:, 0]
    x = x[np.isfinite(x)]
    if len(x) == 0:
        raise ValueError("cannot infer attacking direction: no projected positions")
    return bool(np.median(x) > PITCH_LENGTH / 2)


def infer_side(
    ball_xy: np.ndarray, player_xy: np.ndarray, radius: float = 6.0
) -> Side:
    """Corner side from where the ball (else the nearest player) sits by a flag, in the
    normalised frame (attack toward x = 105). Flag at high y = LEFT corner."""
    flags = {"L": np.array(corner_flag("L")), "R": np.array(corner_flag("R"))}
    b = ball_xy[np.isfinite(ball_xy).all(axis=1)]
    votes = {"L": 0, "R": 0}
    for s_, f in flags.items():
        if len(b):
            votes[s_] = int((np.hypot(*(b - f).T) <= radius).sum())
    if votes["L"] != votes["R"]:
        return "L" if votes["L"] > votes["R"] else "R"
    p = player_xy[np.isfinite(player_xy).all(axis=1)]
    if len(p) == 0:
        raise ValueError("cannot infer corner side: no ball or player positions")
    dl = np.hypot(*(p - flags["L"]).T).min()
    dr = np.hypot(*(p - flags["R"]).T).min()
    return "L" if dl < dr else "R"


def select_ball(
    cands: list[tuple[int, float, float, float]],
    Hs: list,
    fps: float = 25.0,
    static_m: float = 0.75,
    window_s: float = 1.0,
    min_seen: int = 5,
    min_span: float = 0.6,
    flag_m: float = 2.5,
) -> list[tuple[int, float, float, float]]:
    """One ball per frame from all ball candidates (frame, u, v, conf), most confident first,
    after dropping things that stand still where a match ball never does.

    During a corner the match ball is still only at the corner arc. Anything else seen again
    and again at the same pitch spot across `window_s` (at least `min_seen` sightings within
    `static_m`, spanning `min_span` of the window) is a spare ball (behind the goal, by the
    boards) or a marking the detector mistakes for a ball (the penalty spot). Those are
    dropped unless they are within `flag_m` of a corner flag. Moving balls (in play, in the
    air) are kept.
    """
    if not cands:
        return []
    arr = np.asarray(cands, dtype=float)
    frames = arr[:, 0].astype(int)
    xy = np.full((len(arr), 2), np.nan)
    for k, f in enumerate(frames):
        H = Hs[f] if 0 <= f < len(Hs) else None
        if H is not None:
            xy[k] = project_points(H, arr[k, 1:3])[0]
    flags = np.array([(0, 0), (0, PITCH_WIDTH), (PITCH_LENGTH, 0), (PITCH_LENGTH, PITCH_WIDTH)])
    half = max(1, round(window_s * fps / 2))
    drop = np.zeros(len(arr), dtype=bool)
    for k in np.flatnonzero(np.isfinite(xy).all(axis=1)):
        if np.hypot(*(flags - xy[k]).T).min() <= flag_m:
            continue
        near_f = np.abs(frames - frames[k]) <= half
        with np.errstate(invalid="ignore"):
            same = near_f & (np.hypot(*(xy - xy[k]).T) <= static_m)
        seen = np.unique(frames[same])
        # the window, clipped to the frames that have candidates (clip start / end)
        span = min(frames[k] + half, frames.max()) - max(frames[k] - half, frames.min())
        if len(seen) >= min_seen and seen[-1] - seen[0] >= min_span * span:
            drop[k] = True
    out = []
    keep = ~drop
    for f in np.unique(frames[keep]):
        sel = np.flatnonzero(keep & (frames == f))
        b = sel[np.argmax(arr[sel, 3])]
        out.append((int(f), float(arr[b, 1]), float(arr[b, 2]), float(arr[b, 3])))
    return out


def _kinds(dets: sv.Detections) -> np.ndarray:
    return np.asarray(dets.data.get(KIND_KEY, np.full(len(dets), "", dtype=object))).astype(str)


def frames_to_tracks(
    frames: Iterable[np.ndarray],
    detector: FrameDetector,
    keypoint_model: KeypointModel,
    side: Side | None,
    attacking_right: bool | None,
    kick_frame: int | None = None,
    cfg: dict[str, Any] | None = None,
    ball_detector: FrameDetector | None = None,
    homographies_out: list | None = None,
    homographies_in: list | None = None,
) -> pd.DataFrame:
    """Core pipeline on an iterable of BGR frames (models injected, so it is testable).

    If `homographies_in` is given (per-frame image -> pitch homographies, e.g. from a hand
    calibration, `calib.manual`), the keypoint model is not used: a frame is wide when it has a
    homography and enough grass, and the given homographies are used as they are (no smoothing).

    If `homographies_out` is a list, the per-frame image -> pitch homographies (in the
    broadcast pitch frame, before direction normalising) are appended to it.
    `side` / `attacking_right` may be None: they are then inferred from where the players
    stand (attacking direction) and where the ball waits by a corner flag (side).
    """
    cfg = cfg or load_config()
    fps = float(cfg["fps"])
    kp_conf = cfg["keypoints"]["conf"]
    hcfg, scfg, tcfg = cfg["homography"], cfg["shots"], dict(cfg["tracker"])
    max_gap = int(tcfg.pop("max_interp_gap"))

    shot_det = ShotBoundaryDetector(scfg["hist_threshold"])
    tracker = PlayerTracker(**tcfg, frame_rate=fps)
    shot_ids: list[int] = []
    frame_wide: list[bool] = []
    raw_H: list[np.ndarray | None] = []
    reproj: list[float] = []
    obs: list[dict[str, Any]] = []
    team_clf = make_team_classifier(cfg.get("team"), cfg.get("device", "auto"))
    crops: list[np.ndarray] = []  # one per person observation, for the team classifier
    torsos: list[np.ndarray] = []  # the shirt only, for tracking by colour
    ball_cands: list[tuple[int, float, float, float]] = []  # frame, u, v, conf
    # top-down patches around each corner flag (broadcast frame), for the flag watch
    flags_b = [(0.0, 0.0), (0.0, PITCH_WIDTH), (PITCH_LENGTH, 0.0), (PITCH_LENGTH, PITCH_WIDTH)]
    flag_patches: dict[tuple[float, float], dict[int, tuple]] = {f: {} for f in flags_b}
    watch = bool(cfg["kick"].get("flag_watch", True)) and kick_frame is None

    shot = 0
    for i, frame in enumerate(frames):
        if shot_det.update(frame):
            shot += 1
            tracker.reset()
        shot_ids.append(shot)

        if homographies_in is not None:
            H_in = homographies_in[i] if i < len(homographies_in) else None
            raw_H.append(H_in)
            reproj.append(np.nan)
            wide = H_in is not None and green_fraction(frame) >= scfg["wide_min_green"]
        else:
            kxy, kc = keypoint_model(frame)
            fit = homography_from_keypoints(
                kxy,
                kc,
                kp_conf,
                hcfg["min_keypoints"],
                hcfg["ransac_threshold_m"],
                hcfg["max_reproj_px"],
            )
            raw_H.append(None if fit is None else fit.H)
            reproj.append(np.nan if fit is None else fit.reproj_px)
            wide = is_wide(
                frame, int((kc >= kp_conf).sum()), scfg["wide_min_keypoints"], scfg["wide_min_green"]
            )
        frame_wide.append(wide)
        if not wide:
            continue
        if watch and raw_H[-1] is not None:
            for fl in flags_b:
                pt = flag_patch(frame, raw_H[-1], fl)
                if pt is not None:
                    flag_patches[fl][i] = pt

        if getattr(detector, "needs_homography", False):  # vision.people: zooms in, drops the crowd
            dets = detector(frame, raw_H[-1])
        else:
            dets = detector(frame)
        kinds = _kinds(dets)
        # with a calibration, people are tracked after the loop (track_people); else ByteTrack here
        people = dets[kinds != "ball"]
        if homographies_in is None:
            people = tracker.update(people)
        feet = feet_points(people.xyxy)
        tkinds = _kinds(people)
        conf = people.confidence if people.confidence is not None else np.ones(len(people))
        for j in range(len(people)):
            obs.append(
                {
                    "frame": i,
                    "track_id": 0 if homographies_in is not None else int(people.tracker_id[j]),
                    "kind": tkinds[j],
                    "conf": float(conf[j]),
                    "u": feet[j, 0],
                    "v": feet[j, 1],
                    **dict(zip(BOX_COLUMNS, map(float, people.xyxy[j]))),
                    "crop": len(crops),
                }
            )
            crops.append(team_clf.crop(frame, people.xyxy[j]))
            torsos.append(torso_crop(frame, people.xyxy[j]))

        found = [dets[kinds == "ball"]]
        if ball_detector is not None:
            found.append(ball_detector(frame))
        for balls in found:
            bconf = balls.confidence if balls.confidence is not None else np.ones(len(balls))
            for (x1, y1, x2, y2), c in zip(balls.xyxy, bconf):
                ball_cands.append((i, (x1 + x2) / 2, (y1 + y2) / 2, float(c)))

    n = len(shot_ids)
    if n == 0:
        raise ValueError("clip has no frames")
    shots = np.asarray(shot_ids)
    mask = wide_mask(shots, np.asarray(frame_wide), scfg["wide_shot_fraction"])
    window = 1 if homographies_in is not None else hcfg["smoothing_window"]
    Hs = smooth_homographies([h if mask[f] else None for f, h in enumerate(raw_H)], window, shots)
    Hs = carry_forward(Hs, shots)
    for f in np.flatnonzero(~mask):
        Hs[f] = None

    if homographies_in is not None and obs:
        box = np.array([[o[c] for c in BOX_COLUMNS] for o in obs])
        ids = track_people(
            np.array([o["frame"] for o in obs]), box, np.array([o["conf"] for o in obs]),
            ColourTeamClassifier.features(torsos), Hs, shots, cfg.get("tracking"),
        )
        for o, tid in zip(obs, ids):
            o["track_id"] = int(tid)
        obs = [o for o in obs if o["track_id"] > 0]

    for f, u, v, c in select_ball(ball_cands, Hs, fps):
        obs.append({"frame": f, "track_id": BALL_TRACK_ID, "kind": "ball", "conf": c, "u": u, "v": v})
    df = pd.DataFrame(obs, columns=["frame", "track_id", "kind", "conf", "u", "v", *BOX_COLUMNS, "crop"])
    df["crop"] = df["crop"].fillna(-1).astype(int)
    df["clean"] = 0.0  # share of the shirt in view
    for _, g in df[df["kind"] != "ball"].groupby("frame"):
        df.loc[g.index, "clean"] = torso_visible(g[BOX_COLUMNS].to_numpy(float))
    df = df[mask[df["frame"].to_numpy(dtype=int)]].reset_index(drop=True)

    # image -> pitch (broadcast frame) -> normalised frame
    xy = np.full((len(df), 2), np.nan)
    for f, idx in df.groupby("frame").indices.items():
        if Hs[f] is not None:
            xy[idx] = project_points(Hs[f], df.loc[idx, ["u", "v"]].to_numpy())
    m = float(hcfg.get("max_out_of_bounds_m", 5.0))
    with np.errstate(invalid="ignore"):
        oob = (xy[:, 0] < -m) | (xy[:, 0] > PITCH_LENGTH + m) | (xy[:, 1] < -m) | (xy[:, 1] > PITCH_WIDTH + m)
    xy[oob] = np.nan  # wild projections (bad homography, detections in the stands)
    inferred: dict[str, Any] = {}
    if attacking_right is None:
        players_xy = xy[(df["kind"] != "ball").to_numpy()]
        attacking_right = infer_attacking_right(players_xy)
        inferred["attacking_right"] = attacking_right
    xy_n = normalise_direction(xy, attacking_right)
    df["xn"], df["yn"] = xy_n[:, 0], xy_n[:, 1]

    # one kind per track (majority over its detections)
    df["kind"] = df.groupby("track_id")["kind"].transform(lambda s: s.mode().iloc[0])

    if side is None:
        is_ball = (df["kind"] == "ball").to_numpy()
        early = (df["frame"] <= (kick_frame if kick_frame is not None else n)).to_numpy()
        side = infer_side(xy_n[is_ball & early], xy_n[~is_ball & early])
        inferred["side"] = side
    flag = corner_flag(side)
    kick_source = "given" if kick_frame is not None else None
    expect = round(cfg["kick"]["default_s"] * fps)
    win = round(cfg["kick"].get("search_s", 3.0) * fps)
    if kick_frame is None and watch:
        # the ball standing still at the flag, then gone (vision.kickwatch)
        fb = flag if attacking_right else (PITCH_LENGTH - flag[0], PITCH_WIDTH - flag[1])
        pts = {f: p for f, p in flag_patches[fb].items() if mask[f]}
        near = expect < n  # clip cut around the indexed kick
        best = kick_by_shot(pts, shots, (expect - win, expect + win) if near else None,
                            expect=expect if near else None)
        if best.frame is not None:
            kick_frame, kick_source = best.frame, "flag"
    if kick_frame is None:
        ball_xy = np.full((n, 2), np.nan)
        b = df[df["kind"] == "ball"]
        ball_xy[b["frame"].to_numpy(dtype=int)] = b[["xn", "yn"]].to_numpy()
        # clips are cut around the indexed kick time: ignore ball sightings far from it (a
        # false ball near the flag seconds later must not become the kick). Clips too short to
        # contain the expected time (not cut by cut_corner_clip) are searched whole.
        kick_frame = estimate_kick_frame(
            ball_xy, flag, cfg["kick"]["arc_radius_m"], cfg["kick"]["confirm_frames"],
            window=(expect - win, expect + win) if expect < n else None,
        )
        kick_source = "ball"
        if kick_frame is None:
            kick_source = "default"
            kick_frame = min(n - 1, round(cfg["kick"]["default_s"] * fps))
            warnings.warn(f"kick frame not found from the ball; using default frame {kick_frame}")

    # Keep only the camera shot that shows the corner. Highlights packages jump in time at
    # cuts: the shot before the corner can be a different moment of the match (and the shot
    # after it a replay), whose players must not become the setup or the runs.
    kick_shot = None
    if cfg["kick"].get("single_shot", True):
        kick_frame, kick_shot = corner_shot(
            shots, mask, int(kick_frame), round(cfg["kick"].get("max_hidden_s", 1.0) * fps)
        )
        if kick_shot is None:
            warnings.warn("no wide shot at the kick; keeping every wide shot of the clip")
        else:
            keep = shots == kick_shot
            mask &= keep
            df = df[keep[df["frame"].to_numpy(dtype=int)]].reset_index(drop=True)
            for f in np.flatnonzero(~keep):
                Hs[f] = None

    df["team"] = _assign_teams(df, crops, torsos, kick_frame, flag, team_clf)

    xy_c = to_canonical(df[["xn", "yn"]].to_numpy(), side)
    out = pd.DataFrame(
        {
            "frame": df["frame"].astype(int),
            "track_id": df["track_id"].astype(int),
            "kind": df["kind"].astype(str),
            "team": df["team"].astype(str),
            "name": "",
            "x": xy_c[:, 0],
            "y": xy_c[:, 1],
            "conf": df["conf"].astype(float),
            **{c: df[c].astype(float) for c in BOX_COLUMNS},
        }
    )
    if cfg.get("stitch"):
        out = stitch_tracks(out, fps, **cfg["stitch"])
    out = interpolate_tracks(out, max_gap=max_gap, cols=("x", "y", *BOX_COLUMNS))
    out = drop_doubles(out)
    out = out[mask[out["frame"].to_numpy(dtype=int)]]
    out["track_id"] = out["track_id"].astype(int)
    out["t"] = (out["frame"] - kick_frame) / fps
    out = validate_tracks(out[TRACK_COLUMNS + ["conf", "interpolated", *BOX_COLUMNS]].reset_index(drop=True))
    out.attrs.update(
        kick_frame=int(kick_frame),
        n_frames=n,
        wide_frames=float(mask.mean()),
        mean_reproj_px=float(np.nanmean(reproj)) if np.isfinite(reproj).any() else float("nan"),
        out_of_bounds=int(oob.sum()),
        side=side,
        attacking_right=bool(attacking_right),
        inferred=sorted(inferred),
        corner_shot=-1 if kick_shot is None else int(kick_shot),
        kick_source=kick_source,
    )
    if homographies_out is not None:  # image -> broadcast-pitch H per frame (None = unusable)
        homographies_out.extend(Hs)
    return out


def _assign_teams(
    df: pd.DataFrame,
    crops: list[np.ndarray],
    torsos: list[np.ndarray],
    kick_frame: int,
    flag: tuple[float, float],
    team_clf: Any,
) -> pd.Series:
    team = pd.Series("unknown", index=df.index, dtype=object)
    team[df["kind"] == "referee"] = "ref"
    team[df["kind"] == "ball"] = "ball"
    for tid, g in df[df["kind"] == "goalkeeper"].groupby("track_id"):
        x = g["xn"].median()
        if np.isfinite(x):
            team[g.index] = goalkeeper_team(float(x))

    players = df[(df["kind"] == "player") & (df["crop"] >= 0)]
    # a shirt behind somebody else shows the other one's colours: use clear views where there are any
    clear = players["clean"] >= TRACKING["clean"]
    players = players[clear | ~players["track_id"].isin(players.loc[clear, "track_id"])]
    nth = players.groupby("track_id").cumcount()
    players = players[nth % team_clf.sample_every == 0]
    if team_clf.max_per_track is not None:
        players = players[players.groupby("track_id").cumcount() < team_clf.max_per_track]
    if len(players) < 2:
        return team
    labels = classify_crops(team_clf, [crops[i] for i in players["crop"].to_numpy()])
    track_cluster = vote_per_track(players["track_id"].to_numpy(), labels)

    near = df[(df["kind"] == "player") & np.isfinite(df["xn"])]
    near = near[(near["frame"] - kick_frame).abs() <= KICK_SEARCH_FRAMES]
    positions: dict[int, np.ndarray] = {}
    if len(near):
        near = near.assign(dt=(near["frame"] - kick_frame).abs()).sort_values("dt")
        for tid, g in near.groupby("track_id"):
            positions[int(tid)] = g.iloc[0][["xn", "yn"]].to_numpy(dtype=float)
    att = attacking_cluster(positions, track_cluster, flag)
    if att is None:
        return team
    is_player = df["kind"] == "player"
    cl = df["track_id"].map(track_cluster)
    team[is_player & (cl == att)] = "att"
    team[is_player & cl.notna() & (cl != att)] = "def"

    # the keeper in a crowded goal is usually detected as a "player": find him by his kit
    # (done even if the detector labelled him in a few frames: those are rarely the setup)
    feats = ColourTeamClassifier.features([torsos[i] for i in players["crop"].to_numpy()])
    gk = find_goalkeepers(feats, players["track_id"].to_numpy(), track_cluster, positions)
    rows = df["track_id"].isin(gk)
    df.loc[rows, "kind"] = "goalkeeper"
    team[rows] = "def"
    rows = df["track_id"].isin(find_officials(feats, players["track_id"].to_numpy(), track_cluster, positions))
    df.loc[rows, "kind"] = "referee"
    team[rows] = "ref"
    return team


def build_models(
    cfg: dict[str, Any], keypoints: bool = True
) -> tuple[FrameDetector, YoloPitchKeypoints | None, TiledBallDetector | None]:
    """Load the YOLO models named in the config (raises MissingWeightsError with instructions)."""
    d, b, m = cfg["detector"], cfg["ball"], cfg["models"]
    detector: FrameDetector = YoloDetector(
        m["players"], d["conf"], d["nms_iou"], d["imgsz"], d["class_names"], cfg["device"]
    )
    pcfg = dict(cfg.get("people") or {})
    if pcfg.pop("enabled", False):
        if m.get("people") and Path(m["people"]).exists():
            detector = PeopleDetector(detector, m["people"], **pcfg, device=cfg["device"])
        else:
            warnings.warn("no person model found (models/README.md); crowded boxes will miss people")
    kp = YoloPitchKeypoints(m["pitch"], device=cfg["device"]) if keypoints else None
    ball = None
    if m.get("ball") and Path(m["ball"]).exists():
        ball = TiledBallDetector(
            m["ball"],
            b["conf"],
            b["imgsz"],
            b["slice_wh"],
            b["overlap_wh"],
            b["tiled"],
            d["class_names"],
            cfg["device"],
        )
    else:
        warnings.warn("no ball model found; using the player model's ball class only")
    return detector, kp, ball


_PNL: dict[str, Any] = {}


def _pnlcalib(root: Path, device: str) -> Any:
    """PnLCalib loaded once per process (two ~250 MB HRNets)."""
    from setpiece.calib.auto import PnLCalib

    key = f"{root}|{device}"
    if key not in _PNL:
        from setpiece.vision.detect import resolve_device

        _PNL[key] = PnLCalib(root, device=resolve_device(device))
    return _PNL[key]


def clip_to_tracks(
    clip_path: str | Path,
    side: Side | None,
    attacking_right: bool | None,
    kick_frame: int | None = None,
    config: str | Path | dict[str, Any] | None = None,
    homographies_out: list | None = None,
    calib: str | Path | bool | None = None,
) -> pd.DataFrame:
    """Run the vision stage on a corner clip and return a validated tracks table.

    `calib`: a hand calibration file (`calib.manual`). None = use
    `data/labels/{clip}.calib.json` if it exists; False = no hand calibration.

    With `calibration.auto` in the config (default) and PnLCalib installed (`calib.auto`),
    every camera shot without a hand anchor is calibrated automatically. The 32-keypoint
    model is the last resort, used only when neither gives a homography.
    """
    cfg = config if isinstance(config, dict) else load_config(config)
    fps, _, _ = video_info(clip_path)
    if abs(fps - cfg["fps"]) > 0.5:
        warnings.warn(
            f"{clip_path} is {fps:.2f} fps, expected {cfg['fps']}; re-cut with ingest.clips"
        )
    Hs_in = None
    line_px = float("nan")
    method = "keypoints"
    if calib is None:
        hand = calib_path(clip_path, REPO_ROOT / LABELS_DIR)
        calib = hand if hand.exists() else False
    model = None
    ccfg = cfg.get("calibration", {})
    if ccfg.get("auto", True):
        from setpiece.calib.auto import PnLCalib

        root = Path(ccfg.get("pnlcalib_dir", REPO_ROOT / "models" / "pnlcalib"))
        if PnLCalib.available(root):
            model = _pnlcalib(root, cfg["device"])
        else:
            warnings.warn(f"PnLCalib not installed under {root}; no automatic calibration")
    if calib is not False or model is not None:
        hand_calib = None if calib is False else Path(calib)  # type: ignore[arg-type]
        cc = calibrate_clip(clip_path, hand_calib, model=model) if hand_calib or model else None
        if cc is not None and any(H is not None for H in cc.H):
            Hs_in = cc.H
            method = "+".join(
                m for m, on in (("manual", hand_calib is not None), ("auto", model is not None))
                if on
            )
            if np.isfinite(cc.median_px).any():
                line_px = float(np.nanmean(cc.median_px))
    detector, keypoints, ball = build_models(cfg, keypoints=Hs_in is None)
    Hs: list = []
    df = frames_to_tracks(
        iter_frames(clip_path),
        detector,
        keypoints,  # type: ignore[arg-type]
        side,
        attacking_right,
        kick_frame,
        cfg,
        ball,
        Hs,
        Hs_in,
    )
    if homographies_out is not None:
        homographies_out.extend(Hs)
    if Hs_in is not None and cfg["flight"]["enabled"]:
        df = add_flight(df, clip_path, Hs, float(cfg["fps"]))
    df.attrs["calibration"] = method
    if Hs_in is not None:
        df.attrs["mean_reproj_px"] = line_px  # line-fit distance, px
    return df


def homography_path(tracks_path: str | Path) -> Path:
    """Where the CLI stores per-frame homographies next to a tracks parquet."""
    p = Path(tracks_path)
    return p.with_name(p.stem + ".homography.npz")


def save_homographies(path: str | Path, Hs: list) -> None:
    """Save per-frame homographies as an (n, 3, 3) array; NaN for frames without one."""
    arr = np.full((len(Hs), 3, 3), np.nan)
    for i, H in enumerate(Hs):
        if H is not None:
            arr[i] = H
    np.savez_compressed(path, H=arr)


def load_homographies(path: str | Path) -> list:
    arr = np.load(path)["H"]
    return [None if np.isnan(H).any() else H for H in arr]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Corner clip -> tracks table (canonical pitch metres).")
    p.add_argument("clip", type=Path)
    p.add_argument(
        "--side", choices=["L", "R"], default=None,
        help="corner side for the attacking team (default: inferred from the ball at the flag)",
    )
    direction = p.add_mutually_exclusive_group()
    direction.add_argument(
        "--attacking-right",
        dest="attacking_right",
        action="store_true",
        help="attacking team attacks toward the right of the broadcast image",
    )
    direction.add_argument("--attacking-left", dest="attacking_right", action="store_false")
    p.set_defaults(attacking_right=None)  # None = infer from where the players stand
    p.add_argument("--kick-frame", type=int, default=None)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument(
        "--calib", type=Path, default=None,
        help="hand calibration JSON (default: data/labels/{clip}.calib.json if it exists)",
    )
    p.add_argument("--no-calib", action="store_true", help="ignore hand calibration files")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        Hs: list = []
        calib = False if a.no_calib else a.calib
        df = clip_to_tracks(a.clip, a.side, a.attacking_right, a.kick_frame, a.config, Hs, calib)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    save_homographies(homography_path(a.out), Hs)
    print(
        f"wrote {len(df)} rows, {df['track_id'].nunique()} tracks, kick frame {df.attrs['kick_frame']} ({df.attrs.get('kick_source')}), "
        f"wide {df.attrs['wide_frames']:.0%}, reproj {df.attrs['mean_reproj_px']:.1f}px, "
        f"calib {df.attrs.get('calibration')}, side {df.attrs['side']}, attacking {'right' if df.attrs['attacking_right'] else 'left'}"
        f"{' (inferred: ' + ', '.join(df.attrs['inferred']) + ')' if df.attrs['inferred'] else ''}"
        f" -> {a.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
