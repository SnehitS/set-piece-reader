"""Match clock (and score) from the broadcast scoreboard, and video time <-> match clock.

The scoreboard overlay ("ARS 0 - 0 WOL 32:53") is on screen for nearly all live footage and
hidden during most replays and close-ups. Reading it once a second gives stretches of live
footage where `clock - video_time` is constant ("runs"). A corner listed at minute M by the
match feed (ESPN/Opta: minute M = clock M-1:00 .. M-1:59) is then searched only in the video
intervals whose clock is in that minute. Highlights packages jump in time between stretches,
which the runs handle naturally.

OCR is injected (`ocr(image) -> list[str]`), so the parsing and the mapping are testable
without a model; `rapid_ocr()` builds the default (RapidOCR, ONNX, CPU).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

Ocr = Callable[[np.ndarray], list[str]]

CLOCK_RE = re.compile(r"(?<!\d)(\d{1,3})\s*[:.]\s*(\d{2})(?!\d)")
SCORE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[-–—]\s*(\d{1,2})(?!\d)")
SCOREBOARD_REGION = (0.0, 0.0, 0.6, 0.2)  # x0, y0, x1, y1 as fractions of the frame


def parse_clock(texts: Sequence[str]) -> int | None:
    """Match clock in seconds from OCR text pieces ("32:53" -> 1973), None if absent.
    The first plausible mm:ss wins (minutes 0..130, seconds 0..59)."""
    for t in texts:
        for m in CLOCK_RE.finditer(t):
            mm, ss = int(m.group(1)), int(m.group(2))
            if mm <= 130 and ss < 60:
                return mm * 60 + ss
    return None


def parse_score(texts: Sequence[str]) -> tuple[int, int] | None:
    """(home, away) goals from the scoreboard text: "0 - 0" in one piece, else the first two
    single-digit pieces (OCR often splits the score around a coloured separator)."""
    for t in texts:
        if CLOCK_RE.search(t):
            continue
        m = SCORE_RE.search(t)
        if m:
            return int(m.group(1)), int(m.group(2))
    digits = [t.strip() for t in texts if re.fullmatch(r"\s*\d{1,2}\s*", t)]
    if len(digits) >= 2:
        return int(digits[0]), int(digits[1])
    return None


def crop_scoreboard(frame: np.ndarray, region=SCOREBOARD_REGION) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = region
    return frame[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]


def rapid_ocr() -> Ocr:
    """RapidOCR (ONNX runtime) as `image -> list of text pieces` (detection + recognition,
    ~0.8 s per scoreboard crop on CPU). `ScoreboardReader` is the fast path."""
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()

    def ocr(img: np.ndarray) -> list[str]:
        result, _ = engine(img)
        return [r[1] for r in result] if result else []

    return ocr


class ScoreboardReader:
    """Fast scoreboard OCR: full OCR (detection + recognition) until the clock is found once,
    then recognition only on the clock and score boxes (~20 ms instead of ~800 ms). After
    `relocate_every` failed reads in a row (scoreboard hidden, or another overlay), one full
    OCR is tried again to find the boxes. Called on scoreboard crops, like any `Ocr`."""

    def __init__(self, engine=None, pad: int = 6, relocate_every: int = 15) -> None:
        if engine is None:
            from rapidocr_onnxruntime import RapidOCR

            engine = RapidOCR()
        self.engine, self.pad, self.relocate_every = engine, pad, relocate_every
        self.boxes: list[tuple[int, int, int, int]] | None = None  # score digits..., clock
        self.fails = 0

    @staticmethod
    def _bounds(box, pad: int) -> tuple[int, int, int, int]:
        xs, ys = [q[0] for q in box], [q[1] for q in box]
        return (max(int(min(xs)) - pad, 0), max(int(min(ys)) - pad // 2, 0),
                int(max(xs)) + pad, int(max(ys)) + pad // 2)

    def _locate(self, img: np.ndarray) -> list[str]:
        result, _ = self.engine(img)
        texts = [r[1] for r in result] if result else []
        clock = next((r for r in result or [] if parse_clock([r[1]]) is not None), None)
        if clock is not None:
            cx0, cy0, _, cy1 = self._bounds(clock[0], 0)
            digits = [r for r in result if re.fullmatch(r"\s*\d{1,2}\s*", r[1])
                      and self._bounds(r[0], 0)[2] < cx0
                      and abs((self._bounds(r[0], 0)[1] + self._bounds(r[0], 0)[3]) / 2
                              - (cy0 + cy1) / 2) < (cy1 - cy0)]
            digits = sorted(digits, key=lambda r: self._bounds(r[0], 0)[0])[-2:]
            # the clock may have been found at "6:55": leave room for "45:00" and "102:13"
            x0, y0, x1, y1 = self._bounds(clock[0], self.pad)
            char_w = (x1 - x0 - 2 * self.pad) / max(len(clock[1].strip()), 1)
            x0 = max(int(x0 - max(0, 6 - len(clock[1].strip())) * char_w), 0)
            self.boxes = [self._bounds(r[0], self.pad) for r in digits] + [(x0, y0, x1, y1)]
        return texts

    def __call__(self, img: np.ndarray) -> list[str]:
        if self.boxes is None:
            return self._locate(img)
        texts = []
        for x0, y0, x1, y1 in self.boxes:
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            out, _ = self.engine(crop, use_det=False, use_cls=False, use_rec=True)
            if out:
                texts.append(out[0][0])
        if parse_clock(texts[-1:]) is not None:
            self.fails = 0
            return texts
        self.fails += 1
        if self.fails % self.relocate_every == 0:
            return self._locate(img)
        return texts


def sample_clock(
    video: str, ocr: Ocr, step_s: float = 1.0, region=SCOREBOARD_REGION,
    t0: float = 0.0, t1: float | None = None,
) -> pd.DataFrame:
    """Read the scoreboard every `step_s` seconds: columns video_s, clock_s, home, away
    (NaN where the scoreboard is not on screen)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1e-6)
    t1 = dur if t1 is None else min(t1, dur)
    rows = []
    for t in np.arange(t0, t1, step_s):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        texts = ocr(crop_scoreboard(frame, region))
        clock = parse_clock(texts)
        score = parse_score(texts) if clock is not None else None
        rows.append(
            {
                "video_s": float(t),
                "clock_s": np.nan if clock is None else float(clock),
                "home": np.nan if score is None else score[0],
                "away": np.nan if score is None else score[1],
            }
        )
    cap.release()
    return pd.DataFrame(rows, columns=["video_s", "clock_s", "home", "away"])


@dataclass
class Run:
    """A stretch of live footage: clock = video_s + offset for video_lo <= video_s <= video_hi."""

    video_lo: float
    video_hi: float
    offset: float
    n: int

    def clock(self, video_s: float) -> float:
        return video_s + self.offset


def clock_runs(samples: pd.DataFrame, tol_s: float = 1.5, min_n: int = 3,
               max_gap_s: float = 5.0) -> list[Run]:
    """Group clock readings into runs of constant `clock - video_s` (OCR misreads, which
    break the constant, are dropped by requiring `min_n` agreeing readings)."""
    s = samples.dropna(subset=["clock_s"]).sort_values("video_s")
    runs: list[list[tuple[float, float]]] = []
    for v, c in zip(s["video_s"], s["clock_s"]):
        off = c - v
        if runs:
            last_v, last_off = runs[-1][-1][0], np.median([o for _, o in runs[-1]])
            if abs(off - last_off) <= tol_s and v - last_v <= max_gap_s:
                runs[-1].append((v, off))
                continue
        runs.append([(v, off)])
    out: list[Run] = []
    for r in runs:
        if len(r) < min_n:  # misreads and flickers
            continue
        run = Run(r[0][0], r[-1][0], float(np.median([o for _, o in r])), len(r))
        prev = out[-1] if out else None
        if prev and abs(prev.offset - run.offset) <= tol_s and run.video_lo - prev.video_hi <= max_gap_s:
            out[-1] = Run(prev.video_lo, run.video_hi, prev.offset, prev.n + run.n)  # misread gap
        else:
            out.append(run)
    return out


def run_at(runs: Sequence[Run], video_s: float, tol_s: float = 3.0) -> Run | None:
    """The live stretch showing `video_s`: the one containing it, else the nearest within
    `tol_s` (the scoreboard fades in shortly after a cut)."""
    def gap(r: Run) -> float:
        return max(r.video_lo - video_s, video_s - r.video_hi, 0.0)

    best = min(runs, key=gap, default=None)
    return best if best is not None and gap(best) <= tol_s else None


def minute_clock_range(minute: int, stoppage: int = 0, after_s: float = 90.0) -> tuple[float, float]:
    """Clock seconds in which a corner listed at a match-feed minute is taken.

    Minute 33 is clock 32:00 .. 32:59 (Opta style); 45'+2 is 46:00 .. 46:59 on a clock that
    keeps running in stoppage time. The feed logs the corner when it is *awarded*, and the
    kick follows up to a minute or so later (37' Wolves corner: kicked at 37:10), so the
    range runs `after_s` past the end of the minute.
    """
    m = minute + stoppage
    return (m - 1) * 60.0, m * 60.0 + after_s


def video_windows(runs: Sequence[Run], clock_lo: float, clock_hi: float,
                  pad_s: float = 2.0) -> list[tuple[float, float]]:
    """Video intervals whose clock lies in [clock_lo, clock_hi), padded by `pad_s` (the
    scoreboard may appear a little after a cut)."""
    out = []
    for r in runs:
        lo = max(r.video_lo - pad_s, clock_lo - r.offset)
        hi = min(r.video_hi + pad_s, clock_hi - r.offset)
        if hi > lo:
            out.append((float(lo), float(hi)))
    return out


def score_at(samples: pd.DataFrame, video_s: float) -> tuple[int, int] | None:
    """Last score read at or before `video_s` (the score can only change at goals)."""
    s = samples.dropna(subset=["home", "away"])
    s = s[s["video_s"] <= video_s]
    if s.empty:
        return None
    r = s.iloc[-1]
    return int(r["home"]), int(r["away"])
