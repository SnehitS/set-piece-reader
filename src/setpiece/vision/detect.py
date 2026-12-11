"""Object detection: players, goalkeepers, referees and the ball (CLAUDE.md stage 2).

Thin wrapper around an Ultralytics YOLO model. Every returned `sv.Detections` carries
`data["kind"]`, one of 'player' | 'goalkeeper' | 'referee' | 'ball' (our vocabulary), mapped from
the model's class names via a configurable dict. Classes not in the mapping are dropped.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import numpy as np
import supervision as sv

KIND_KEY = "kind"
DEFAULT_CLASS_NAMES = {
    "player": "player",
    "goalkeeper": "goalkeeper",
    "referee": "referee",
    "ball": "ball",
}


class MissingWeightsError(FileNotFoundError):
    pass


def require_weights(path: str | Path, what: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise MissingWeightsError(
            f"{what} weights not found at {p}. Download the Roboflow `sports` soccer models "
            "(player detection, ball detection, pitch keypoints) into models/ as described in "
            "models/README.md, or point configs/vision.yaml at your own weights."
        )
    return p


def resolve_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


class FrameDetector(Protocol):
    def __call__(self, frame: np.ndarray) -> sv.Detections: ...


def with_kinds(
    dets: sv.Detections, names: Mapping[int, str], class_map: Mapping[str, str]
) -> sv.Detections:
    """Attach data['kind'] from model class ids; drop classes not in `class_map`."""
    kinds = np.array(
        [class_map.get(names.get(int(c), ""), "") for c in dets.class_id], dtype=object
    )
    keep = kinds != ""
    dets = dets[keep]
    dets.data[KIND_KEY] = kinds[keep].astype(str)
    return dets


class YoloDetector:
    """Full-frame YOLO detection returning `sv.Detections` with data['kind']."""

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.3,
        iou: float = 0.5,
        imgsz: int = 1280,
        class_names: Mapping[str, str] | None = None,
        device: str | None = "auto",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(require_weights(weights, "detector")))
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.class_map = dict(class_names or DEFAULT_CLASS_NAMES)
        self.device = resolve_device(device)

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        res = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        return with_kinds(sv.Detections.from_ultralytics(res), res.names, self.class_map)


class TiledBallDetector:
    """High-resolution ball detection with SAHI-style slicing (supervision InferenceSlicer).

    Returns at most one detection: the most confident ball.
    """

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.2,
        imgsz: int = 640,
        slice_wh: tuple[int, int] = (640, 640),
        overlap_wh: tuple[int, int] = (128, 128),
        tiled: bool = True,
        class_names: Mapping[str, str] | None = None,
        device: str | None = "auto",
    ) -> None:
        self.detector = YoloDetector(
            weights, conf=conf, imgsz=imgsz, class_names=class_names, device=device
        )
        self.slicer = (
            sv.InferenceSlicer(
                callback=self.detector, slice_wh=tuple(slice_wh), overlap_wh=tuple(overlap_wh)
            )
            if tiled
            else None
        )

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        dets = self.slicer(frame) if self.slicer is not None else self.detector(frame)
        return best_ball(dets)


def best_ball(dets: sv.Detections) -> sv.Detections:
    """Keep only the single most confident 'ball' detection (or none)."""
    balls = dets[dets.data[KIND_KEY] == "ball"] if len(dets) else dets
    if len(balls) <= 1:
        return balls
    return balls[[int(np.argmax(balls.confidence))]]
