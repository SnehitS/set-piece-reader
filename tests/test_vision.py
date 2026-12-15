"""Vision-stage tests that need neither model weights nor real video."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest

sv = pytest.importorskip("supervision")
pytest.importorskip("ultralytics")

from setpiece.calib.homography import (
    PITCH_KEYPOINTS,
    carry_forward,
    estimate_homography,
    feet_points,
    homography_from_keypoints,
    project_points,
    smooth_homographies,
)
from setpiece.ingest.clips import cut_corner_clip, video_info
from setpiece.ingest.shots import is_wide, segment_shots, wide_mask
from setpiece.schema import BALL_TRACK_ID, validate_tracks
from setpiece.vision.detect import MissingWeightsError
from setpiece.vision.pipeline import (
    build_models,
    corner_shot,
    estimate_kick_frame,
    frames_to_tracks,
    load_config,
)
from setpiece.vision.team import attacking_cluster, colour_feature, kmeans, vote_per_track
from setpiece.vision.track import interpolate_tracks

IMG_W, IMG_H = 1280, 720
GREEN = (40, 150, 40)
RED = (30, 30, 200)
BLUE = (200, 60, 30)


def pitch_to_image() -> np.ndarray:
    """A broadcast-like view of the right third of the pitch (near touchline at the bottom)."""
    src = np.float32([[70, 0], [105, 0], [105, 68], [70, 68]])
    dst = np.float32([[40, 700], [1240, 700], [1000, 80], [280, 80]])
    return cv2.getPerspectiveTransform(src, dst)


def visible_keypoints(H_pi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img = project_points(H_pi, PITCH_KEYPOINTS)
    vis = (img[:, 0] >= 0) & (img[:, 0] < IMG_W) & (img[:, 1] >= 0) & (img[:, 1] < IMG_H)
    vis &= PITCH_KEYPOINTS[:, 0] >= 70
    return img, vis


# ---------- pitch keypoints and homography ----------


def test_pitch_keypoint_layout():
    assert np.allclose(PITCH_KEYPOINTS[29], [105, 0])  # right goal line, near touchline
    assert np.allclose(PITCH_KEYPOINTS[24], [105, 68])
    assert np.allclose(PITCH_KEYPOINTS[0], [0, 68])
    assert np.allclose(PITCH_KEYPOINTS[21], [94, 34])  # right penalty spot
    assert np.allclose(PITCH_KEYPOINTS[[30, 31]], [[52.5 - 9.15, 34], [52.5 + 9.15, 34]])


def test_homography_recovery_with_noise_and_outliers():
    rng = np.random.default_rng(0)
    H_pi = pitch_to_image()
    img, vis = visible_keypoints(H_pi)
    image_pts = img[vis] + rng.normal(0, 0.5, size=(vis.sum(), 2))
    outliers = [0, 3, 7]
    image_pts[outliers] += rng.uniform(80, 150, size=(3, 2))
    fit = estimate_homography(image_pts, PITCH_KEYPOINTS[vis], ransac_threshold_m=0.5)
    assert fit is not None
    assert not fit.inliers[outliers].any()
    assert fit.reproj_px < 2.0
    probe = np.array([[99.0, 30.0], [94.0, 34.0], [100.0, 5.0]])
    est = project_points(fit.H, project_points(H_pi, probe))
    assert np.abs(est - probe).max() < 0.3


def test_homography_needs_four_points():
    H_pi = pitch_to_image()
    img, vis = visible_keypoints(H_pi)
    idx = np.flatnonzero(vis)[:3]
    assert estimate_homography(img[idx], PITCH_KEYPOINTS[idx]) is None
    conf = np.zeros(32)
    conf[idx] = 0.9
    assert homography_from_keypoints(img, conf) is None


def test_carry_forward_within_shots_only():
    A, B = np.eye(3), 2 * np.eye(3)
    Hs = [None, A, None, None, B, None]
    seg = np.array([0, 0, 0, 1, 1, 1])
    out = carry_forward(Hs, seg)
    assert out[0] is A and out[2] is A  # back-fill and forward-fill in shot 0
    assert out[3] is B and out[5] is B  # shot 1 never inherits A
    assert carry_forward([None, None]) == [None, None]


def test_smoothing_reduces_jitter():
    rng = np.random.default_rng(1)
    H = np.linalg.inv(pitch_to_image())
    H /= H[2, 2]
    noisy = [H * (1 + rng.normal(0, 0.01, size=(3, 3))) for _ in range(30)]
    noisy[10] = None
    sm = smooth_homographies(noisy, window=7)
    assert sm[10] is None
    probe = project_points(pitch_to_image(), np.array([[100.0, 30.0]]))

    def err(Hs):
        return np.mean(
            [np.abs(project_points(h, probe) - [100, 30]).max() for h in Hs[3:-3] if h is not None]
        )

    assert err(sm) < err(noisy)


def test_feet_projection():
    feet = feet_points(np.array([[100, 50, 120, 110], [0, 0, 10, 20]]))
    assert np.allclose(feet, [[110, 110], [5, 20]])
    H_pi = pitch_to_image()
    target = np.array([[99.0, 30.0]])
    u, v = project_points(H_pi, target)[0]
    box = np.array([[u - 12, v - 60, u + 12, v]])
    assert np.allclose(project_points(np.linalg.inv(H_pi), feet_points(box)), target, atol=1e-6)


# ---------- shots ----------


def test_segment_shots_and_wide_mask():
    green = np.full((90, 160, 3), GREEN, np.uint8)
    crowd = np.full((90, 160, 3), (90, 60, 160), np.uint8)
    frames = [green] * 5 + [crowd] * 4 + [green] * 3
    shots = segment_shots(frames)
    assert shots.tolist() == [0] * 5 + [1] * 4 + [2] * 3
    assert is_wide(green, keypoint_count=8)
    assert not is_wide(green, keypoint_count=2)
    assert not is_wide(crowd, keypoint_count=8)
    per_frame = np.array([True, True, False, True, True] + [False] * 4 + [True] * 3)
    assert wide_mask(shots, per_frame).tolist() == [True] * 5 + [False] * 4 + [True] * 3


# ---------- team ----------


def _crops(colour, n, rng):
    out = []
    for _ in range(n):
        shade = rng.normal(0, 6, 3)  # per-crop lighting
        crop = np.clip(np.array(colour) + shade + rng.normal(0, 12, (30, 14, 3)), 0, 255).astype(
            np.uint8
        )
        crop[:4] = GREEN  # some grass in the crop
        out.append(crop)
    return out


def test_team_kmeans_on_colour_crops():
    rng = np.random.default_rng(2)
    crops = _crops(RED, 15, rng) + _crops(BLUE, 15, rng)
    X = np.stack([colour_feature(c) for c in crops])
    labels = kmeans(X, k=2)
    assert len(set(labels[:15])) == 1 and len(set(labels[15:])) == 1
    assert labels[0] != labels[15]
    assert vote_per_track(np.array([1, 1, 1, 2]), np.array([0, 0, 1, 1])) == {1: 0, 2: 1}


def test_attacking_team_is_nearest_flag():
    positions = {
        1: np.array([104.0, 1.0]),
        2: np.array([100.0, 30.0]),
        3: np.array([np.nan, np.nan]),
    }
    assert attacking_cluster(positions, {1: 1, 2: 0, 3: 0}, (105.0, 0.0)) == 1
    assert attacking_cluster(positions, {1: 1, 2: 0}, (105.0, 68.0)) == 0
    assert attacking_cluster({}, {}, (105.0, 0.0)) is None


# ---------- tracks ----------


def test_track_interpolation():
    df = pd.DataFrame(
        {
            "frame": [0, 3, 20, 0, 1],
            "track_id": [1, 1, 1, 2, 2],
            "kind": "player",
            "x": [0.0, 3.0, 9.0, 5.0, 5.0],
            "y": [0.0, 6.0, 6.0, 1.0, 1.0],
        }
    )
    out = interpolate_tracks(df, max_gap=5)
    t1 = out[out.track_id == 1].set_index("frame")
    assert t1.index.tolist() == [0, 1, 2, 3, 20]  # 16-frame gap left open
    assert np.allclose(t1.loc[[1, 2], ["x", "y"]].to_numpy(), [[1, 2], [2, 4]])
    assert t1.loc[[1, 2], "interpolated"].all() and not t1.loc[0, "interpolated"]
    assert (out[out.track_id == 2]["interpolated"] == False).all()


def test_estimate_kick_frame():
    xy = np.full((20, 2), np.nan)
    xy[:8] = [104.5, 0.5]
    xy[5] = [101.0, 0.5]  # one-frame glitch must not count
    for k in range(8, 20):
        xy[k] = [104.5 - (k - 7), 0.5 + (k - 7)]
    xy[12] = np.nan
    k = estimate_kick_frame(xy, (105.0, 0.0), radius=3.0, confirm=3)
    assert k == 9  # (102.5, 2.5) is the first point outside 3 m
    assert estimate_kick_frame(np.full((5, 2), np.nan), (105.0, 0.0)) is None


def test_estimate_kick_frame_ignores_sightings_outside_window():
    # the kick happens during a camera cut (ball never seen at the flag around frame 200);
    # a false ball by the flag at frames 300+ must not become the kick
    xy = np.full((350, 2), np.nan)
    xy[210:230] = [95.0, 30.0]  # in the air / in the box after the kick
    xy[300:303] = [104.5, 0.5]  # false detection near the flag ...
    xy[303:310] = [90.0, 20.0]  # ... then elsewhere
    assert estimate_kick_frame(xy, (105.0, 0.0)) == 303
    assert estimate_kick_frame(xy, (105.0, 0.0), window=(125, 275)) is None



# ---------- ingest ----------


def test_cut_clip_resamples_to_25fps(tmp_path):
    src = tmp_path / "match.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(30 * 6):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()
    out = cut_corner_clip(src, 3.0, tmp_path / "clip.mp4", before=2, after=1, use_ffmpeg=False)
    fps, n, size = video_info(out)
    assert fps == pytest.approx(25, abs=0.01)
    assert n == 75 and size == (64, 48)


def test_missing_weights_message(tmp_path):
    cfg = load_config()
    cfg["models"] = {k: str(tmp_path / f"{k}.pt") for k in cfg["models"]}
    with pytest.raises(MissingWeightsError, match="models/README.md"):
        build_models(cfg)


# ---------- end to end with mock models ----------


class FakeScene:
    """Synthetic corner: frames, a mock detector and a mock keypoint model sharing one camera.

    Positions are given in the canonical frame (corner from (105, 0)); the attacking team attacks
    to the right, so for a LEFT corner the scene is mirrored onto the (105, 68) flag.
    """

    N = 30
    KICK = 10  # ball starts moving at this frame

    def __init__(self, side: str) -> None:
        self.side = side
        self.H_pi = pitch_to_image()
        att = [(104.0, 1.5), (100.0, 28.0), (98.0, 38.0), (95.0, 44.0)]
        dfd = [(101.5, 33.0), (99.0, 42.0), (96.0, 24.0), (92.0, 33.0)]
        self.people = (
            [("player", RED, p) for p in att]
            + [("player", BLUE, p) for p in dfd]
            + [
                ("goalkeeper", (0, 220, 220), (104.0, 34.0)),
                ("referee", (10, 10, 10), (88.0, 15.0)),
            ]
        )
        self.det_calls = 0

    def canonical(self, j: int, f: int) -> np.ndarray:
        x, y = self.people[j][2]
        return np.array([x, y + 0.03 * f])

    def ball_canonical(self, f: int) -> np.ndarray:
        start, target = np.array([104.8, 0.4]), np.array([99.0, 34.0])
        if f < self.KICK:
            return start
        step = target - start
        return start + min(1.0, (f - self.KICK + 1) / np.linalg.norm(step)) * step

    def _to_broadcast(self, xy: np.ndarray) -> np.ndarray:
        xy = np.array(xy, dtype=float)
        if self.side == "L":
            xy[..., 1] = 68 - xy[..., 1]
        return xy

    def boxes(self, f: int) -> np.ndarray:
        pts = self._to_broadcast(np.array([self.canonical(j, f) for j in range(len(self.people))]))
        feet = project_points(self.H_pi, pts)
        return np.stack([feet[:, 0] - 12, feet[:, 1] - 60, feet[:, 0] + 12, feet[:, 1]], axis=1)

    def frames(self):
        for f in range(self.N):
            img = np.full((IMG_H, IMG_W, 3), GREEN, np.uint8)
            for (_, colour, _), (x1, y1, x2, y2) in zip(self.people, self.boxes(f)):
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colour, -1)
            yield img

    def detector(self, frame: np.ndarray) -> sv.Detections:
        f = self.det_calls
        self.det_calls += 1
        bu, bv = project_points(self.H_pi, self._to_broadcast(self.ball_canonical(f))[None])[0]
        xyxy = np.vstack([self.boxes(f), [[bu - 3, bv - 3, bu + 3, bv + 3]]])
        kinds = [p[0] for p in self.people] + ["ball"]
        return sv.Detections(
            xyxy=xyxy.astype(np.float32),
            confidence=np.full(len(xyxy), 0.9, np.float32),
            class_id=np.arange(len(xyxy)) % 4,
            data={"kind": np.array(kinds)},
        )

    def keypoints(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        img, vis = visible_keypoints(self.H_pi)
        return img, np.where(vis, 0.9, 0.0)


def colour_cfg() -> dict:
    """Config with the colour team classifier (the SigLIP path is tested with a fake embedder
    in test_team_siglip.py, so no model is downloaded here)."""
    cfg = load_config()
    cfg["team"] = {**cfg.get("team", {}), "method": "colour"}
    return cfg


@pytest.mark.parametrize("side", ["R", "L"])
def test_pipeline_end_to_end_with_mock_models(side):
    scene = FakeScene(side)
    df = frames_to_tracks(
        scene.frames(),
        scene.detector,
        scene.keypoints,
        side=side,
        attacking_right=True,
        cfg=colour_cfg(),
    )
    validate_tracks(df)
    assert set(df["kind"]) == {"player", "goalkeeper", "referee", "ball"}
    # flag watch sees the ball leave at KICK; the ball track confirms it ~2 frames later
    assert FakeScene.KICK <= df.attrs["kick_frame"] <= FakeScene.KICK + 3
    assert df.attrs["kick_source"] in ("flag", "ball")
    assert df.attrs["wide_frames"] == 1.0
    assert np.allclose(df["t"], (df["frame"] - df.attrs["kick_frame"]) / 25.0)
    assert df["track_id"].nunique() == len(scene.people) + 1

    f5 = df[(df["frame"] == 5) & (df["kind"] != "ball")]
    for j, (kind, colour, _) in enumerate(scene.people):
        want = scene.canonical(j, 5)
        d = np.hypot(f5["x"] - want[0], f5["y"] - want[1])
        assert d.min() < 0.3
        row = f5.loc[d.idxmin()]
        assert row["kind"] == kind
        expected_team = {"goalkeeper": "def", "referee": "ref"}.get(
            kind, "att" if colour == RED else "def"
        )
        assert row["team"] == expected_team

    ball = df[df["track_id"] == BALL_TRACK_ID]
    assert len(ball) == FakeScene.N and (ball["team"] == "ball").all()
    assert np.hypot(*(ball.iloc[0][["x", "y"]] - np.array([104.8, 0.4]))) < 0.3


@pytest.mark.parametrize("side", ["R", "L"])
def test_pipeline_infers_side_and_direction(side):
    scene = FakeScene(side)
    df = frames_to_tracks(
        scene.frames(), scene.detector, scene.keypoints, side=None, attacking_right=None,
        cfg=colour_cfg(),
    )
    assert df.attrs["side"] == side
    assert df.attrs["attacking_right"] is True
    assert set(df.attrs["inferred"]) == {"side", "attacking_right"}
    ball = df[df["track_id"] == BALL_TRACK_ID]
    assert np.hypot(*(ball.iloc[0][["x", "y"]] - np.array([104.8, 0.4]))) < 0.3


def test_infer_helpers():
    from setpiece.vision.pipeline import infer_attacking_right, infer_side

    assert infer_attacking_right(np.array([[90.0, 30], [99, 40], [10, 5]]))
    assert not infer_attacking_right(np.array([[10.0, 30], [5, 40], [90, 5]]))
    ball = np.array([[104.5, 67.0], [104.0, 66.5], [np.nan, np.nan]])
    assert infer_side(ball, np.empty((0, 2))) == "L"
    players = np.array([[104.5, 1.0], [95, 34]])
    assert infer_side(np.empty((0, 2)), players) == "R"


def test_corner_shot_keeps_the_kick_shot_or_the_one_right_after_a_cut():
    # shots: 0 = earlier play (wide), 1 = close-up at the moment of the kick, 2 = the corner
    shots = np.array([0] * 10 + [1] * 5 + [2] * 10)
    mask = np.array([True] * 10 + [False] * 5 + [True] * 10)
    assert corner_shot(shots, mask, 20, 25) == (20, 2)  # kick visible
    assert corner_shot(shots, mask, 12, 25) == (16, 2)  # hidden by the cut: 2nd frame of shot 2
    assert corner_shot(shots, mask, 12, 2) == (12, None)  # wide shot starts too late
    assert corner_shot(shots, mask, 5, 25) == (5, 0)


def test_find_goalkeepers_is_the_odd_kit_in_the_goal_mouth():
    from setpiece.vision.team import colour_feature, find_goalkeepers

    rng = np.random.default_rng(0)

    def shirts(bgr, n=8):
        crops = np.clip(np.array(bgr) + rng.normal(0, 6, (n, 20, 12, 3)), 0, 255).astype(np.uint8)
        return [colour_feature(c) for c in crops]

    red, teal, black = (40, 30, 200), (190, 210, 110), (35, 30, 30)
    feats, ids, cluster, pos = [], [], {}, {}

    def add(t, bgr, c, xy):
        f = shirts(bgr)
        feats.extend(f)
        ids.extend([t] * len(f))
        cluster[t], pos[t] = c, np.array(xy)

    for t in range(16):
        add(t, red if t < 8 else teal, int(t >= 8), [96.0 + t % 5, 28.0 + t % 12])
    pos[3] = np.array([104.0, 34.0])  # attacker crowding the keeper: in the goal mouth, own kit
    add(99, black, 1, [104.5, 33.5])  # the keeper, put in the defenders' cluster
    add(50, black, 1, [84.0, 34.0])  # the referee: same colour, nowhere near the goal
    got = find_goalkeepers(np.array(feats), np.array(ids), cluster, pos)
    assert got == [99]
    add(98, black, 0, [103.5, 32.0])  # a second fragment of the keeper
    assert find_goalkeepers(np.array(feats), np.array(ids), cluster, pos) == [98, 99]


def test_stitch_tracks_joins_fragments_of_one_player_only():
    from setpiece.vision.track import stitch_tracks

    rows = []

    def add(tid, frames, x0, y0, vx=0.0, team="att", kind="player"):
        for f in frames:
            rows.append(dict(frame=f, track_id=tid, kind=kind, team=team,
                             x=x0 + vx * f / 25, y=y0))

    add(1, range(0, 20), 95.0, 30.0, vx=2.0)  # running attacker, lost in the crowd ...
    add(2, range(30, 60), 95.0 + 2.0 * 30 / 25 + 0.3, 30.0, vx=2.0)  # ... found again as id 2
    add(3, range(0, 60), 99.0, 34.0, team="def")  # defender standing nearby the whole time
    add(4, range(25, 60), 95.0 + 2.0 * 25 / 25, 30.4, team="def")  # defender appears there
    add(5, range(40, 60), 80.0, 20.0)  # attacker far away: a different player
    add(6, range(0, 60), 104.0, 0.5, kind="ball", team="ball")
    out = stitch_tracks(pd.DataFrame(rows))
    ids = out.groupby("track_id")["frame"].agg(["min", "max", "size"])
    assert set(ids.index) == {1, 3, 4, 5, 6}
    assert (ids.loc[1, "min"], ids.loc[1, "max"]) == (0, 59)
    assert not out.duplicated(["frame", "track_id"]).any()
