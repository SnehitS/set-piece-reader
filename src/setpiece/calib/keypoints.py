"""Pitch keypoint detection with a YOLO-pose model (32 keypoints, see calib.homography)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from setpiece.calib.homography import N_KEYPOINTS
from setpiece.vision.detect import require_weights, resolve_device


class KeypointModel(Protocol):
    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ((32, 2) image xy, (32,) confidence); confidence 0 for undetected points."""
        ...


class YoloPitchKeypoints:
    """Wrapper around an Ultralytics pose model trained on the 32-point pitch layout."""

    def __init__(
        self, weights: str | Path, conf: float = 0.3, imgsz: int = 640, device: str | None = "auto"
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(require_weights(weights, "pitch keypoint")))
        self.conf, self.imgsz = conf, imgsz
        self.device = resolve_device(device)

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        res = self.model.predict(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        xy = np.zeros((N_KEYPOINTS, 2), dtype=float)
        conf = np.zeros(N_KEYPOINTS, dtype=float)
        kp = res.keypoints
        if kp is None or len(kp) == 0 or kp.conf is None:
            return xy, conf
        i = int(res.boxes.conf.argmax()) if res.boxes is not None and len(res.boxes) else 0
        pts = kp.xy[i].cpu().numpy()
        c = kp.conf[i].cpu().numpy()
        n = min(N_KEYPOINTS, len(pts))
        xy[:n], conf[:n] = pts[:n], c[:n]
        conf[(xy[:, 0] <= 0) & (xy[:, 1] <= 0)] = 0.0  # undetected points come back as (0, 0)
        return xy, conf
