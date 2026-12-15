"""Corner finder: side from the flag, stoppage parsing, index appending."""

import pandas as pd

from setpiece.ingest.find_corners import (
    append_index,
    flag_side,
    fmt_time,
    match_corners,
    parse_stoppage,
)


def test_flag_side_follows_the_pitch_convention():
    # attacking right (flag on the x = 105 goal line): far flag (high y) = LEFT corner
    assert flag_side((105.0, 68.0)) == ("L", True)
    assert flag_side((105.0, 0.0)) == ("R", True)
    # attacking left: normalising rotates the pitch 180 degrees, so the far flag is RIGHT
    assert flag_side((0.0, 68.0)) == ("R", False)
    assert flag_side((0.0, 0.0)) == ("L", False)


def test_parse_stoppage_and_time_format():
    assert parse_stoppage("45'+2'") == 2
    assert parse_stoppage("33'") == 0
    assert parse_stoppage(None) == 0
    assert fmt_time(136.96) == "2:17.0"
    assert fmt_time(355.7) == "5:55.7"


def test_append_index_skips_corners_already_listed(tmp_path):
    idx = tmp_path / "corners_index.csv"
    idx.write_text("match_id,corner_no,half,video_time,video_file,side,taker,taker_foot,minute,notes\n"
                   "2025-12-13_ARS_WOL,8,2,5:54.9,x.mp4,R,,,69,by hand\n")  # older file: no score
    row = dict(match_id="2025-12-13_ARS_WOL", corner_no=3, half=1, video_time="2:17.0",
               video_file="x.mp4", side="L", taker="Rice", taker_foot="R", minute=33, notes="auto",
               score="0-0")
    assert append_index([row], idx) == 1
    assert append_index([row, {**row, "corner_no": 4, "minute": 37}], idx) == 1
    df = pd.read_csv(idx, dtype=str, keep_default_na=False)
    assert list(df["corner_no"]) == ["8", "3", "4"]
    assert list(df["score"]) == ["", "0-0", "0-0"]
    assert list(df["notes"]) == ["by hand", "auto", "auto"]


def _win(minute):
    from setpiece.ingest.clock import minute_clock_range

    return minute_clock_range(minute)


def test_match_corners_on_the_wolves_package():
    # ESPN corners (award minutes) and the kicks the finder saw (clock seconds), incl. a
    # replay of the 69' corner shown with the live clock 34 s later
    minutes = [6, 32, 33, 37, 53, 54, 66, 69]
    kicks = [32 * 60 + 53, 37 * 60 + 10, 69 * 60 + 13, 69 * 60 + 47]
    wins = [_win(m) for m in minutes]
    got = match_corners([w[0] for w in wins], wins, kicks)
    assert got == [None, None, 0, 1, None, None, None, 2]


def test_match_corners_keeps_the_order_of_play():
    # two corners a minute apart, both kicks inside both windows: first to first
    wins = [_win(53), _win(54)]
    kicks = [53 * 60 + 40, 53 * 60 + 20]  # found out of order
    assert match_corners([w[0] for w in wins], wins, kicks) == [1, 0]


def test_score_state_is_from_arsenals_side():
    import pytest

    from setpiece.ingest.index import score_state_of

    assert score_state_of("2025-12-13_ARS_WOL", "1-0") == 1
    assert score_state_of("2026-01-03_BOU_ARS", "1-0") == -1
    assert score_state_of("2026-01-03_BOU_ARS", "") is None
    assert score_state_of("2026-01-03_BOU_ARS", None) is None
    with pytest.raises(ValueError):
        score_state_of("2025-12-13_ARS_WOL", "one-nil")


def test_free_kick_and_open_play_do_not_look_like_a_corner():
    import numpy as np

    from setpiece.ingest.find_corners import box_counts, looks_like_corner

    ys = np.linspace(26, 42, 12)
    corner = np.column_stack([np.linspace(98, 104, 12), ys])  # packed in the goal area
    free_kick = np.column_stack([np.full(12, 90.5), ys])  # lined up near the edge of the box
    open_play = np.column_stack([np.linspace(60, 100, 12), ys])
    assert looks_like_corner(*box_counts(corner, 105.0))
    assert not looks_like_corner(*box_counts(free_kick, 105.0))
    assert not looks_like_corner(*box_counts(open_play, 105.0))
    assert not looks_like_corner(*box_counts(corner, 0.0))  # the other goal
    mirrored = corner.copy()
    mirrored[:, 0] = 105 - mirrored[:, 0]
    assert looks_like_corner(*box_counts(mirrored, 0.0))
