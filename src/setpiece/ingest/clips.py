"""Cut corner clips out of match video and read clip frames (CLAUDE.md stage 1).

Clips are always written at 25 fps (CLAUDE.md section 4). ffmpeg is used when it is on PATH
(fast, keeps quality); otherwise OpenCV reads and re-times frames itself.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from setpiece.schema import FPS


def video_info(path: str | Path) -> tuple[float, int, tuple[int, int]]:
    """(fps, frame_count, (width, height))."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()
    return fps, n, size


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    """Yield BGR frames of a video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def cut_corner_clip(
    video_path: str | Path,
    t_seconds: float,
    out_path: str | Path,
    before: float = 8.0,
    after: float = 6.0,
    fps: float = FPS,
    use_ffmpeg: bool | None = None,
) -> Path:
    """Cut [t - before, t + after] seconds of `video_path` to `out_path`, resampled to `fps`.

    `use_ffmpeg=None` uses ffmpeg if available. Audio is dropped. Returns `out_path`.
    """
    video_path, out_path = Path(video_path), Path(out_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start = max(0.0, t_seconds - before)
    duration = t_seconds + after - start
    ffmpeg = shutil.which("ffmpeg")
    if use_ffmpeg is None:
        use_ffmpeg = ffmpeg is not None
    if use_ffmpeg:
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found on PATH")
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{duration:.3f}",
            "-r",
            f"{fps:g}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    else:
        _cut_opencv(video_path, start, duration, out_path, fps)
    return out_path


def _cut_opencv(src: Path, start: float, duration: float, out: Path, fps: float) -> None:
    src_fps, _, size = video_info(src)
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n_out = round(duration * fps)
    k = 0  # next output frame; it shows the source frame nearest in time
    i = 0  # source frame index relative to `start`
    try:
        while k < n_out:
            ok, frame = cap.read()
            if not ok:
                break
            while k < n_out and round(k * src_fps / fps) == i:
                writer.write(frame)
                k += 1
            i += 1
    finally:
        cap.release()
        writer.release()
    if k == 0:
        raise RuntimeError(f"no frames read from {src} at {start:.2f}s")
