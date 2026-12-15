"""Click-to-calibrate: hand-placed pitch landmarks on one frame, carried through the shot.

The 32-point keypoint model does not generalise to every broadcast angle (it fails on the high,
steep Premier League corner camera). Automatic calibration (`calib.auto`, PnLCalib) now covers
most clips; clicks are the fallback for shots it cannot calibrate, and win where both exist.
`calibrate_frames` follows the camera from either kind of seed.

1. On one wide frame of the corner, click 4+ named landmarks (`py -m setpiece.calib.click`).
   They are saved to `data/labels/{clip}.calib.json`.
2. `fit_anchor` turns the clicks into a homography and snaps it onto the painted lines
   (`lines.refine_homography`).
3. `calibrate_clip` follows the camera through the rest of that shot: frame-to-frame camera
   motion (optical flow + RANSAC; a broadcast camera pans and zooms about a fixed point, so
   consecutive frames are related by a homography) and a line refinement on every frame.

Landmark names are in the broadcast frame (CLAUDE.md section 4): "near" = the touchline at the
bottom of the image (y = 0), "far" = the top one (y = 68), L/R = the goal at the left/right of
the image.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from setpiece.calib.homography import estimate_homography, project_points
from setpiece.calib.lines import LineFit, grass_mask, line_mask, refine_homography
from setpiece.ingest.shots import ShotBoundaryDetector
from setpiece.pitch import (
    GOAL_HALF_WIDTH,
    HALF_WIDTH,
    PEN_BOX_DEPTH,
    PEN_BOX_HALF_WIDTH,
    PITCH_LENGTH,
    PITCH_WIDTH,
    SIX_YARD_DEPTH,
    SIX_YARD_HALF_WIDTH,
)

LABELS_DIR = Path("data/labels")


def _landmarks() -> dict[str, tuple[float, float]]:
    L, W, c = PITCH_LENGTH, PITCH_WIDTH, HALF_WIDTH
    out: dict[str, tuple[float, float]] = {}
    arc = float(np.sqrt(9.15**2 - (PEN_BOX_DEPTH - 11.0) ** 2))  # arc meets the box line
    for g, gx, s in (("R", L, -1.0), ("L", 0.0, 1.0)):
        for e, sy in (("far", 1.0), ("near", -1.0)):
            out[f"{g}_{e}_flag"] = (gx, c + sy * c)
            out[f"{g}_{e}_box_goalline"] = (gx, c + sy * PEN_BOX_HALF_WIDTH)
            out[f"{g}_{e}_box_corner"] = (gx + s * PEN_BOX_DEPTH, c + sy * PEN_BOX_HALF_WIDTH)
            out[f"{g}_{e}_6yd_goalline"] = (gx, c + sy * SIX_YARD_HALF_WIDTH)
            out[f"{g}_{e}_6yd_corner"] = (gx + s * SIX_YARD_DEPTH, c + sy * SIX_YARD_HALF_WIDTH)
            out[f"{g}_{e}_post"] = (gx, c + sy * GOAL_HALF_WIDTH)
            out[f"{g}_{e}_arc_end"] = (gx + s * PEN_BOX_DEPTH, c + sy * arc)
        out[f"{g}_pen_spot"] = (gx + s * 11.0, c)
        out[f"{g}_arc_top"] = (gx + s * (11.0 + 9.15), c)
    out["halfway_far"] = (L / 2, W)
    out["halfway_near"] = (L / 2, 0.0)
    out["centre_spot"] = (L / 2, c)
    out["centre_circle_far"] = (L / 2, c + 9.15)
    out["centre_circle_near"] = (L / 2, c - 9.15)
    return out


LANDMARKS: dict[str, tuple[float, float]] = _landmarks()

# Click order offered by the click tool for a corner at the right-hand goal (mirror for L).
CORNER_ORDER_R = [
    "R_far_flag", "R_near_flag",
    "R_far_box_goalline", "R_far_box_corner", "R_near_box_corner", "R_near_box_goalline",
    "R_far_6yd_goalline", "R_far_6yd_corner", "R_near_6yd_corner", "R_near_6yd_goalline",
    "R_far_post", "R_near_post", "R_pen_spot", "R_far_arc_end", "R_near_arc_end", "R_arc_top",
]
CORNER_ORDER_L = [n.replace("R_", "L_", 1) for n in CORNER_ORDER_R]


@dataclass
class Anchor:
    frame: int
    points: dict[str, tuple[float, float]]  # landmark name -> image (u, v)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        unknown = set(self.points) - set(LANDMARKS)
        if unknown:
            raise ValueError(f"unknown landmarks: {sorted(unknown)}")
        names = list(self.points)
        img = np.array([self.points[n] for n in names], dtype=float).reshape(-1, 2)
        pitch = np.array([LANDMARKS[n] for n in names], dtype=float).reshape(-1, 2)
        return img, pitch


@dataclass
class ManualCalibration:
    clip: str
    anchors: list[Anchor] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "clip": self.clip,
                "anchors": [
                    {"frame": a.frame, "points": {k: [round(float(u), 1), round(float(v), 1)]
                                                  for k, (u, v) in a.points.items()}}
                    for a in self.anchors
                ],
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> ManualCalibration:
        d = json.loads(text)
        anchors = [
            Anchor(int(a["frame"]), {k: (float(u), float(v)) for k, (u, v) in a["points"].items()})
            for a in d.get("anchors", [])
        ]
        return cls(clip=d["clip"], anchors=anchors)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ManualCalibration:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def calib_path(clip: str | Path, labels_dir: str | Path = LABELS_DIR) -> Path:
    """Where a clip's hand calibration lives: data/labels/{clip stem}.calib.json."""
    return Path(labels_dir) / f"{Path(clip).stem}.calib.json"


def fit_anchor(anchor: Anchor, frame: np.ndarray | None = None) -> LineFit:
    """Homography from the clicked landmarks, snapped to the painted lines if `frame` is given."""
    img, pitch = anchor.arrays()
    if len(img) < 4:
        raise ValueError(f"need at least 4 landmarks, got {len(img)}")
    fit = estimate_homography(img, pitch, ransac_threshold_m=2.0)
    if fit is None:
        raise ValueError("landmarks are degenerate (collinear?); click points spread over the box")
    if frame is None:
        return LineFit(H=fit.H, median_px=float("nan"), inlier_frac=float("nan"), n_visible=0)
    return refine_homography(fit.H, frame, anchors=(img, pitch))


def camera_motion(prev_gray: np.ndarray, gray: np.ndarray, max_corners: int = 800) -> np.ndarray | None:
    """Homography mapping image points of `prev_gray` to `gray` (camera pan/tilt/zoom)."""
    h, w = gray.shape
    mask = np.full((h, w), 255, np.uint8)
    mask[: int(0.17 * h), : int(0.50 * w)] = 0  # score graphic stays fixed on screen
    p0 = cv2.goodFeaturesToTrack(prev_gray, max_corners, 0.01, 12, mask=mask, blockSize=7)
    if p0 is None or len(p0) < 12:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 12:
        return None
    M, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 2.0)
    if M is None or inl.sum() < 10:
        return None
    return M


@dataclass
class ClipCalibration:
    H: list[np.ndarray | None]  # image -> pitch (broadcast frame) per frame
    median_px: np.ndarray  # line-fit median distance per frame (NaN = no homography)
    inlier_frac: np.ndarray
    shots: np.ndarray


def detect_shots(frames: list[np.ndarray], hist_threshold: float = 0.4) -> np.ndarray:
    """Shot number of every frame (a new shot starts at each detected cut)."""
    det = ShotBoundaryDetector(hist_threshold)
    shots = np.zeros(len(frames), dtype=int)
    s = 0
    for i, f in enumerate(frames):
        if det.update(f):
            s += 1
        shots[i] = s
    return shots


def calibrate_frames(
    frames: list[np.ndarray],
    calib: ManualCalibration | None,
    hist_threshold: float = 0.4,
    min_inlier_frac: float = 0.35,
    refine: bool = True,
    transfer: bool = True,
    transfer_min_inlier_frac: float = 0.8,
    transfer_max_median_px: float = 1.5,
    min_green: float = 0.25,
    model: object | None = None,
) -> ClipCalibration:
    """Per-frame homographies for every shot that contains an anchor.

    `calib` holds the hand anchors (None = no clicks). With `model` (`calib.auto.PnLCalib`),
    every shot without a hand anchor also gets an automatic seed when the model's camera,
    snapped to the lines, agrees with the markings (`calib.auto.find_seeds`). Hand anchors
    win over automatic seeds in their shot.

    From each anchor, walk forward and backward through its shot: predict with camera motion,
    then refine on the lines. A refined fit is kept only if enough marking samples agree
    (`min_inlier_frac`); otherwise the motion-only prediction is used.

    With `transfer`, every other mostly-green shot gets a try too: the nearest calibrated
    homography is snapped onto the lines of that shot's middle frame and kept as an automatic
    anchor only if the lines agree closely (`transfer_*`; the same camera a few seconds
    earlier or later passes, a replay angle or close-up does not).
    """
    n = len(frames)
    shots = detect_shots(frames, hist_threshold)
    anchors = [] if calib is None else calib.anchors
    Hs: list[np.ndarray | None] = [None] * n
    med = np.full(n, np.nan)
    frac = np.full(n, np.nan)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    def step(i: int, H_prev: np.ndarray, j: int) -> np.ndarray:
        """H for frame j from H of neighbouring frame i."""
        M = camera_motion(gray[i], gray[j])  # image i -> image j
        H_pred = H_prev if M is None else H_prev @ np.linalg.inv(M)
        H_pred = H_pred / H_pred[2, 2]
        if not refine:
            return H_pred
        fit = refine_homography(H_pred, lines=line_mask(frames[j]), pitch=grass_mask(frames[j]),
                                search_px=12.0, iterations=2)
        if fit.inlier_frac >= min_inlier_frac:
            med[j], frac[j] = fit.median_px, fit.inlier_frac
            return fit.H
        return H_pred

    def spread(seed: int, H_seed: np.ndarray, stops: set[int]) -> None:
        sel = np.flatnonzero(shots == shots[seed])
        lo, hi = sel[0], sel[-1]
        for direction in (1, -1):
            j, H = seed, H_seed
            while lo <= j + direction <= hi and j + direction not in stops:
                H = step(j, H, j + direction)
                Hs[j + direction] = H
                j += direction

    seeds: list[tuple[int, LineFit]] = []
    for a in sorted(anchors, key=lambda a: a.frame):
        if not 0 <= a.frame < n:
            raise ValueError(f"anchor frame {a.frame} outside clip (0..{n - 1})")
        seeds.append((a.frame, fit_anchor(a, frames[a.frame] if refine else None)))
    if model is not None:
        from setpiece.calib.auto import find_seeds

        hand_shots = {int(shots[f]) for f, _ in seeds}
        free = np.array([-1 if int(sh) in hand_shots else sh for sh in shots])
        for sd in find_seeds(frames, free, model, min_green=min_green):
            if free[sd.frame] >= 0:
                seeds.append((sd.frame, sd.fit))

    seed_frames = {f for f, _ in seeds}
    for f, fit in sorted(seeds, key=lambda t: t[0]):
        Hs[f], med[f], frac[f] = fit.H, fit.median_px, fit.inlier_frac
        spread(f, fit.H, seed_frames)

    if transfer and refine and seeds:
        from setpiece.ingest.shots import green_fraction

        done = {int(shots[f]) for f in range(n) if Hs[f] is not None}
        for sh in np.unique(shots):
            if int(sh) in done:
                continue
            sel = np.flatnonzero(shots == sh)
            mid = int(sel[len(sel) // 2])
            if len(sel) < 5 or green_fraction(frames[mid]) < min_green:
                continue
            have = [f for f in range(n) if Hs[f] is not None]
            src = min(have, key=lambda f: abs(f - mid))
            fit = refine_homography(Hs[src], frames[mid], search_px=50.0, iterations=4)
            if fit.inlier_frac >= transfer_min_inlier_frac and fit.median_px <= transfer_max_median_px:
                Hs[mid], med[mid], frac[mid] = fit.H, fit.median_px, fit.inlier_frac
                spread(mid, fit.H, set())
    return ClipCalibration(H=Hs, median_px=med, inlier_frac=frac, shots=shots)


def read_frames(path: str | Path) -> list[np.ndarray]:
    from setpiece.ingest.clips import iter_frames

    return list(iter_frames(path))


def calibrate_clip(clip: str | Path, calib: ManualCalibration | str | Path | None = None,
                   model: object | None = None, **kw: object) -> ClipCalibration:
    """Calibrate a clip from its hand calibration and/or an automatic `model`.

    `calib` None = data/labels/{clip}.calib.json if it exists, else no hand anchors (then
    `model` is needed).
    """
    if calib is None:
        calib = calib_path(clip)
        if not Path(calib).exists():
            calib = None
    if calib is not None and not isinstance(calib, ManualCalibration):
        calib = ManualCalibration.load(calib)
    if calib is None and model is None:
        raise ValueError(f"no hand calibration for {clip} and no automatic model")
    return calibrate_frames(read_frames(clip), calib, model=model, **kw)  # type: ignore[arg-type]


def project_landmarks(H: np.ndarray, names: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Where each landmark should appear in the image under image -> pitch `H`."""
    names = list(LANDMARKS) if names is None else list(names)
    img = project_points(np.linalg.inv(H), np.array([LANDMARKS[n] for n in names]))
    return dict(zip(names, img))
