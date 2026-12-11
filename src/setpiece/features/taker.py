"""Corner taker detection and expected swing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from setpiece.pitch import CANONICAL_FLAG
from setpiece.schema import Foot, Swing

TAKER_WINDOW_S = 0.6  # look at the last 0.6 s before the kick


def expected_swing(side: str | None, foot: Foot | str | None) -> Swing | None:
    """Swing implied by corner side and taker's foot.

    A right-footer from the LEFT corner bends the ball toward goal (inswinger); from the
    RIGHT corner away from it (outswinger). Mirrored for left-footers.

        side  foot  swing
        L     R     in
        L     L     out
        R     R     out
        R     L     in
    """
    if side not in ("L", "R") or foot not in ("L", "R"):
        return None
    return "in" if (side == "L") == (foot == "R") else "out"


def find_taker(tracks: pd.DataFrame) -> tuple[int | None, str]:
    """Attacking player nearest the ball (or the flag) just before the kick.

    Returns (track_id, name); (None, "") if no attacker is visible pre-kick.
    """
    pre = tracks[(tracks["t"] < 0) & (tracks["t"] >= -TAKER_WINDOW_S)]
    ball = pre[pre["kind"] == "ball"].dropna(subset=["x", "y"])
    ref = (float(ball["x"].median()), float(ball["y"].median())) if len(ball) else CANONICAL_FLAG
    att = pre[(pre["kind"] == "player") & (pre["team"] == "att")].dropna(subset=["x", "y"])
    if att.empty:
        return None, ""
    d = np.hypot(att["x"] - ref[0], att["y"] - ref[1])
    mean_d = d.groupby(att["track_id"]).mean()
    tid = int(mean_d.idxmin())
    names = att.loc[att["track_id"] == tid, "name"]
    names = names[names.astype(str) != ""]
    return tid, (str(names.mode().iat[0]) if len(names) else "")
