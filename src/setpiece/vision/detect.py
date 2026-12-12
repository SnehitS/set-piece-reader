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

    def predict(self, images: list[np.ndarray]) -> list[sv.Detections]:
        """Batched prediction over several images (e.g. tiles of one frame)."""
        results = self.model.predict(
            images,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        return [
            with_kinds(sv.Detections.from_ultralytics(r), r.names, self.class_map) for r in results
        ]

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        return self.predict([frame])[0]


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
        self.tiled = tiled
        self.slice_wh = (int(slice_wh[0]), int(slice_wh[1]))
        self.overlap_wh = (int(overlap_wh[0]), int(overlap_wh[1]))

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        if not self.tiled:
            return best_ball(self.detector(frame))
        offsets = tile_offsets(frame.shape[1], frame.shape[0], self.slice_wh, self.overlap_wh)
        sw, sh = self.slice_wh
        tiles = [frame[y : y + sh, x : x + sw] for x, y in offsets]
        found = []
        for (x, y), dets in zip(offsets, self.detector.predict(tiles)):
            if len(dets):
                dets.xyxy = dets.xyxy + np.array([x, y, x, y], dtype=dets.xyxy.dtype)
                found.append(dets)
        return best_ball(sv.Detections.merge(found)) if found else sv.Detections.empty()


def tile_offsets(
    width: int, height: int, slice_wh: tuple[int, int], overlap_wh: tuple[int, int]
) -> list[tuple[int, int]]:
    """Top-left corners of overlapping tiles covering the whole image (last tile flush to edge)."""

    def axis(size: int, tile: int, overlap: int) -> list[int]:
        if size <= tile:
            return [0]
        step = max(1, tile - overlap)
        starts = list(range(0, size - tile, step)) + [size - tile]
        return sorted(set(starts))

    return [
        (x, y)
        for y in axis(height, slice_wh[1], overlap_wh[1])
        for x in axis(width, slice_wh[0], overlap_wh[0])
    ]


def best_ball(dets: sv.Detections) -> sv.Detections:
    """Keep only the single most confident 'ball' detection (or none)."""
    balls = dets[dets.data[KIND_KEY] == "ball"] if len(dets) else dets
    if len(balls) <= 1:
        return balls
    return balls[[int(np.argmax(balls.confidence))]]
