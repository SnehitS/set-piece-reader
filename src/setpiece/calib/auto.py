"""Automatic pitch calibration: PnLCalib camera models, snapped to the painted lines.

Replaces click-to-calibrate (`calib.manual`) when the PnLCalib weights are installed.
PnLCalib (Gutiérrez-Pérez and Agudo, SoccerNet camera calibration) detects pitch keypoints and
lines with two HRNets and solves for a full camera (position, rotation, focal length). It
works on the high Premier League corner camera where the 32-keypoint Roboflow model fails.

Per clip:
1. Split the clip into camera shots; for every mostly-green shot, run PnLCalib on a few frames.
2. Turn each camera into an image -> pitch homography in our coordinates and snap it onto the
   painted lines (`lines.refine_homography`). The best frame of the shot becomes a seed if the
   lines agree closely (same test as for transferred calibrations).
3. Follow the camera from each seed through its shot (`manual.calibrate_frames`: optical flow
   + per-frame line refinement).

Pitch orientation: painted lines are symmetric, so a line fit cannot tell the near touchline
from the far one. The camera position settles it: the main camera stands behind the near
touchline (y < 0 in our frame, CLAUDE.md section 4), so the solution is rotated 180 degrees
when PnLCalib puts the camera on the other side.

Setup (weights are gitignored; the code is GPL-2.0, the weights CC BY 4.0, so neither is
vendored into this repo):
    models/pnlcalib/PnLCalib-main/   https://github.com/mguti97/PnLCalib (code)
    models/pnlcalib/SV_kp            release v1.0.0 asset
    models/pnlcalib/SV_lines         release v1.0.0 asset
See models/README.md.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from setpiece.calib.lines import LineFit, grass_mask, line_mask, refine_homography
from setpiece.pitch import HALF_WIDTH, PITCH_LENGTH

REPO_ROOT = Path(__file__).resolve().parents[3]
PNL_DIR = REPO_ROOT / "models" / "pnlcalib"

# Our pitch (x, y, 1) -> PnLCalib world (X, Y, 1) on the ground plane: origin at the centre
# spot, Y pointing at the near touchline (the main camera sits at Y > 34).
OURS_TO_PNL = np.array([[1.0, 0.0, -PITCH_LENGTH / 2], [0.0, -1.0, HALF_WIDTH], [0.0, 0.0, 1.0]])
# 180-degree rotation of the pitch about the centre spot (swap ends and touchlines)
ROT180 = np.array([[-1.0, 0.0, PITCH_LENGTH], [0.0, -1.0, 2 * HALF_WIDTH], [0.0, 0.0, 1.0]])


def pnl_to_ours_xy(xyz: np.ndarray) -> np.ndarray:
    """A PnLCalib world point (X, Y, Z) -> our pitch (x, y)."""
    X, Y = float(xyz[0]), float(xyz[1])
    return np.array([X + PITCH_LENGTH / 2, HALF_WIDTH - Y])


def projection_matrix(cam: dict[str, Any]) -> np.ndarray:
    """3x4 world -> image matrix from PnLCalib's `cam_params`."""
    K = np.array(
        [[cam["x_focal_length"], 0.0, cam["principal_point"][0]],
         [0.0, cam["y_focal_length"], cam["principal_point"][1]],
         [0.0, 0.0, 1.0]]
    )
    Rt = np.eye(4)[:3]
    Rt[:, 3] = -np.asarray(cam["position_meters"], float)
    return K @ (np.asarray(cam["rotation_matrix"], float) @ Rt)


def camera_to_homography(P: np.ndarray, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image -> our pitch homography from a PnLCalib camera, and the camera's (x, y) in our
    pitch, oriented so the camera is behind the near touchline (y < 34)."""
    H_pitch_to_img = P[:, [0, 1, 3]] @ OURS_TO_PNL
    cam_xy = pnl_to_ours_xy(position)
    if cam_xy[1] > HALF_WIDTH:  # camera on the far side: rotate the pitch
        H_pitch_to_img = H_pitch_to_img @ ROT180
        cam_xy = ROT180[:2, :2] @ cam_xy + ROT180[:2, 2]
    H = np.linalg.inv(H_pitch_to_img)
    return H / H[2, 2], cam_xy


@dataclass
class CameraFit:
    H: np.ndarray  # image -> pitch (our coordinates, broadcast frame)
    camera_xy: np.ndarray  # camera position on our pitch (m)
    camera_height: float  # m above the grass
    n_keypoints: int
    n_lines: int


class PnLCalib:
    """PnLCalib keypoint + line HRNets and its camera solver (loaded from `root`)."""

    def __init__(
        self,
        root: str | Path = PNL_DIR,
        device: str = "auto",
        kp_threshold: float = 0.3434,  # the defaults of PnLCalib's inference.py
        line_threshold: float = 0.7867,
        refine_lines: bool = True,
    ) -> None:
        import torch
        import yaml

        root = Path(root)
        code = root / "PnLCalib-main"
        if not self.available(root):
            raise FileNotFoundError(f"PnLCalib not installed under {root} (see calib/auto.py)")
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.kp_threshold, self.line_threshold, self.refine_lines = (
            kp_threshold, line_threshold, refine_lines
        )
        cfg = yaml.safe_load((code / "config" / "hrnetv2_w48.yaml").read_text())
        cfg_l = yaml.safe_load((code / "config" / "hrnetv2_w48_l.yaml").read_text())
        self.model = get_cls_net(cfg)
        self.model.load_state_dict(torch.load(root / "SV_kp", map_location=device))
        self.model_l = get_cls_net_l(cfg_l)
        self.model_l.load_state_dict(torch.load(root / "SV_lines", map_location=device))
        self.model.to(device).eval()
        self.model_l.to(device).eval()

    @staticmethod
    def available(root: str | Path = PNL_DIR) -> bool:
        root = Path(root)
        return all(p.exists() for p in (root / "PnLCalib-main" / "model", root / "SV_kp",
                                        root / "SV_lines"))

    def camera(self, frame: np.ndarray) -> CameraFit | None:
        """Camera for one BGR frame, or None when too few keypoints/lines are found."""
        import torch
        import torchvision.transforms.functional as TF
        from utils.utils_calib import FramebyFrameCalib
        from utils.utils_heatmap import (
            complete_keypoints,
            coords_to_dict,
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
        )

        h0, w0 = frame.shape[:2]
        x = TF.to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).float().unsqueeze(0)
        x = TF.resize(x, [540, 960], antialias=True).to(self.device)
        with torch.no_grad():
            hk = self.model(x)
            hl = self.model_l(x)
        kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(hk[:, :-1]),
                            threshold=self.kp_threshold)
        ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(hl[:, :-1]),
                            threshold=self.line_threshold)
        kp, ln = complete_keypoints(kp[0], ln[0], w=960, h=540, normalize=True)
        solver = FramebyFrameCalib(iwidth=w0, iheight=h0, denormalize=True)
        solver.update(kp, ln)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = solver.heuristic_voting(refine_lines=self.refine_lines)
        if out is None:
            return None
        cam = out["cam_params"]
        pos = np.asarray(cam["position_meters"], float)
        H, cam_xy = camera_to_homography(projection_matrix(cam), pos)
        if not np.isfinite(H).all():
            return None
        return CameraFit(H=H, camera_xy=cam_xy, camera_height=float(-pos[2]),
                         n_keypoints=len(kp), n_lines=len(ln))


@dataclass
class Seed:
    frame: int
    fit: LineFit


def find_seeds(
    frames: list[np.ndarray],
    shots: np.ndarray,
    model: Any,
    per_shot: int = 5,
    min_green: float = 0.25,
    min_inlier_frac: float = 0.8,
    max_median_px: float = 1.5,
    min_visible: int = 100,
    min_camera_height: float = 3.0,
) -> list[Seed]:
    """One seed per wide shot: the frame whose PnLCalib camera, snapped to the lines, agrees
    best with the painted markings. Shots where no frame passes the line test get no seed;
    shots numbered < 0 are skipped.

    `model` needs `camera(frame) -> CameraFit | None` (`PnLCalib`, or a stub in tests).
    """
    from setpiece.ingest.shots import green_fraction

    seeds: list[Seed] = []
    for sh in np.unique(shots):
        sel = np.flatnonzero(shots == sh)
        if sh < 0 or len(sel) < 5:  # negative = shot already calibrated by hand
            continue
        picks = sel[np.linspace(0, len(sel) - 1, min(per_shot, len(sel)) + 2)[1:-1].astype(int)]
        best: Seed | None = None
        for f in picks:
            if green_fraction(frames[f]) < min_green:
                continue
            cam = model.camera(frames[f])
            if cam is None or cam.camera_height < min_camera_height:
                continue
            fit = refine_homography(cam.H, lines=line_mask(frames[f]), pitch=grass_mask(frames[f]),
                                    search_px=30.0, iterations=3)
            ok = (fit.inlier_frac >= min_inlier_frac and fit.median_px <= max_median_px
                  and fit.n_visible >= min_visible)
            if ok and (best is None or fit.inlier_frac > best.fit.inlier_frac):
                best = Seed(int(f), fit)
        if best is not None:
            seeds.append(best)
    return seeds


_MODEL: PnLCalib | None = None


def default_model() -> PnLCalib | None:
    """The shared PnLCalib model, or None if it is not installed."""
    global _MODEL
    if _MODEL is None and PnLCalib.available():
        _MODEL = PnLCalib()
    return _MODEL
