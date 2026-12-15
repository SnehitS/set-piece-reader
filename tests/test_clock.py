"""Scoreboard clock parsing and video time <-> match clock mapping."""

import numpy as np
import pandas as pd

from setpiece.ingest.clock import (
    clock_runs,
    minute_clock_range,
    parse_clock,
    parse_score,
    run_at,
    score_at,
    video_windows,
)


def test_parse_clock_and_score_from_ocr_pieces():
    texts = ["PREMIER LEAGUE", "ARS", "0", "0", "WOL", "32:53"]
    assert parse_clock(texts) == 32 * 60 + 53
    assert parse_score(texts) == (0, 0)
    assert parse_score(["ARS 1-0 WOL", "74:35"]) == (1, 0)
    assert parse_clock(["90:09"]) == 90 * 60 + 9
    assert parse_clock(["DRAFTKINGS", "SPORTSBOOK"]) is None
    assert parse_clock(["12:75"]) is None  # not a clock


def _samples(pieces):
    """pieces: (video_lo, video_hi, clock_at_lo or None) at 1 s steps."""
    rows = []
    for lo, hi, c0, score in pieces:
        for v in range(lo, hi):
            rows.append(dict(video_s=float(v), clock_s=np.nan if c0 is None else float(c0 + v - lo),
                             home=score[0] if c0 is not None else np.nan,
                             away=score[1] if c0 is not None else np.nan))
    return pd.DataFrame(rows)


def test_runs_follow_highlight_jumps_and_ignore_misreads():
    s = _samples([(0, 20, 28 * 60, (0, 0)), (20, 26, None, None), (26, 50, 32 * 60 + 40, (0, 0))])
    s.loc[30, "clock_s"] = 9999.0  # one OCR misread
    runs = clock_runs(s)
    assert len(runs) == 2
    assert runs[1].offset == 32 * 60 + 40 - 26
    lo, hi = minute_clock_range(33, after_s=0)
    assert (lo, hi) == (32 * 60, 33 * 60)
    assert minute_clock_range(33) == (32 * 60, 33 * 60 + 90)  # awarded at 33', taken later
    wins = video_windows(runs, lo, hi)
    assert len(wins) == 1
    assert wins[0][0] == 24.0  # run starts at 26 (clock 32:40), padded by 2 s
    assert wins[0][1] == 26 + 20  # clock 33:00 is video 46
    assert video_windows(runs, *minute_clock_range(60)) == []
    assert minute_clock_range(45, stoppage=2, after_s=0) == (46 * 60, 47 * 60)


def test_score_at_takes_the_last_reading_before():
    s = _samples([(0, 10, 0, (0, 0)), (10, 20, 600, (1, 0))])
    assert score_at(s, 5) == (0, 0)
    assert score_at(s, 15) == (1, 0)
    assert score_at(s, -1) is None


def test_run_at_a_cut_prefers_the_stretch_that_contains_the_time():
    s = _samples([(0, 20, 28 * 60, (0, 0)), (21, 40, 32 * 60 + 40, (0, 0))])
    runs = clock_runs(s)
    assert run_at(runs, 21.5).clock(21.5) == 32 * 60 + 40.5  # 1.5 s after the cut, not 28:21
    assert run_at(runs, 60.0) is None
