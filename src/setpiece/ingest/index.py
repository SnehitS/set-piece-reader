"""Corners index: the manual list of Arteta-era Arsenal corners to cut from match video.

File: `data/meta/corners_index.csv`, one row per corner:

    match_id     YYYY-MM-DD_HOME_AWAY (must be an Arsenal match on/after ARTETA_START)
    corner_no    1-based corner number within the match (Arsenal corners)
    half         1 or 2 (3/4 for extra time)
    video_time   mm:ss or hh:mm:ss (fractional seconds allowed) into `video_file`
    video_file   file name of the match video (under data/raw/, never committed)
    side         L / R from Arsenal's attacking perspective (see setpiece.pitch)
    taker        taker name (may be blank if unknown)
    taker_foot   L / R (may be blank)
    minute       match minute (may be blank)
    notes        free text
    score        optional: score at the kick as on the scoreboard, "home-away" (e.g. 1-0);
                 written by `ingest.find_corners` from the broadcast clock

`load_index` adds `corner_id`, `video_time_s`, `season` and `jover_era`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from setpiece.scope import (
    JOVER_START,
    OutOfScopeError,
    parse_match_id,
    require_in_scope,
    season_of,
)

INDEX_PATH = Path("data/meta/corners_index.csv")
EXAMPLE_PATH = Path("data/meta/corners_index.example.csv")

INDEX_COLUMNS = [
    "match_id",
    "corner_no",
    "half",
    "video_time",
    "video_file",
    "side",
    "taker",
    "taker_foot",
    "minute",
    "notes",
]

_SCORE = re.compile(r"^(\d{1,2})-(\d{1,2})$")


def score_state_of(match_id: str, score: str | None, team: str = "ARS") -> int | None:
    """Goal difference for `team` from a "home-away" score: ARS v WOL at 1-0 -> +1,
    BOU v ARS at 1-0 -> -1. None if the score is blank."""
    if score is None or str(score).strip() == "":
        return None
    m = _SCORE.match(str(score).strip())
    if not m:
        raise ValueError(f"bad score {score!r}; expected home-away like 1-0")
    home, away = int(m.group(1)), int(m.group(2))
    _, home_team, _ = parse_match_id(match_id)
    return home - away if home_team == team else away - home


_TIME = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")


def parse_video_time(s: str) -> float:
    """'mm:ss', 'hh:mm:ss' (optionally with fractional seconds) -> seconds."""
    m = _TIME.match(str(s).strip())
    if not m:
        raise ValueError(f"bad video_time {s!r}; expected mm:ss or hh:mm:ss")
    h, mi, sec = m.groups()
    mi_i, sec_f = int(mi), float(sec)
    if sec_f >= 60 or (h is not None and mi_i >= 60):
        raise ValueError(f"bad video_time {s!r}; minutes/seconds must be < 60")
    return int(h or 0) * 3600 + mi_i * 60 + sec_f


def corner_id_of(match_id: str, corner_no: int) -> str:
    return f"{match_id}_{int(corner_no):02d}"


def load_index(path: str | Path = INDEX_PATH) -> pd.DataFrame:
    """Load and validate the corners index.

    Raises `ValueError` for malformed rows and `scope.OutOfScopeError` (listing every
    offending row) if any match is outside the Arteta-era Arsenal scope.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, comment=None)
    missing = [c for c in INDEX_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"corners index {path} missing columns: {missing}")
    df = df.apply(lambda col: col.str.strip())

    # Scope first: never let out-of-scope rows through, even if otherwise malformed.
    out_of_scope = []
    for i, mid in df["match_id"].items():
        try:
            require_in_scope(mid)
        except OutOfScopeError:
            out_of_scope.append(f"row {i + 2}: {mid}")
        except ValueError as e:  # bad match_id format
            raise ValueError(f"row {i + 2}: {e}") from None
    if out_of_scope:
        raise OutOfScopeError(
            "corners index has matches outside Arteta-era Arsenal scope:\n  "
            + "\n  ".join(out_of_scope)
        )

    errors: list[str] = []

    def _int(col: str, required: bool) -> pd.Series:
        vals = []
        for i, v in df[col].items():
            if v == "":
                if required:
                    errors.append(f"row {i + 2}: {col} is required")
                vals.append(pd.NA)
                continue
            try:
                vals.append(int(float(v)))
            except ValueError:
                errors.append(f"row {i + 2}: {col}={v!r} is not an integer")
                vals.append(pd.NA)
        return pd.Series(vals, index=df.index, dtype="Int64")

    df["corner_no"] = _int("corner_no", True)
    df["half"] = _int("half", True)
    df["minute"] = _int("minute", False)

    secs = []
    for i, v in df["video_time"].items():
        try:
            secs.append(parse_video_time(v))
        except ValueError as e:
            errors.append(f"row {i + 2}: {e}")
            secs.append(float("nan"))
    df["video_time_s"] = secs

    for i, row in df.iterrows():
        if row["side"] not in ("L", "R"):
            errors.append(f"row {i + 2}: side={row['side']!r} must be L or R")
        if row["taker_foot"] not in ("", "L", "R"):
            errors.append(f"row {i + 2}: taker_foot={row['taker_foot']!r} must be L, R or blank")
        if not pd.isna(row["half"]) and row["half"] not in (1, 2, 3, 4):
            errors.append(f"row {i + 2}: half={row['half']} must be 1-4")
        if not pd.isna(row["corner_no"]) and row["corner_no"] < 1:
            errors.append(f"row {i + 2}: corner_no must be >= 1")
        if row.get("score", "") not in ("", None) and not _SCORE.match(str(row["score"])):
            errors.append(f"row {i + 2}: score={row['score']!r} must be home-away like 1-0")
    if errors:
        raise ValueError("invalid corners index:\n  " + "\n  ".join(errors))

    df["corner_id"] = [corner_id_of(m, n) for m, n in zip(df["match_id"], df["corner_no"])]
    dup = df["corner_id"][df["corner_id"].duplicated()].tolist()
    if dup:
        raise ValueError(f"duplicate corner_id(s) in index: {sorted(set(dup))}")

    dates = [parse_match_id(m)[0] for m in df["match_id"]]
    df["season"] = [season_of(d) for d in dates]
    df["jover_era"] = [d >= JOVER_START for d in dates]
    df["taker_foot"] = df["taker_foot"].replace("", None)

    front = ["corner_id"] + INDEX_COLUMNS + ["video_time_s", "season", "jover_era"]
    return df[front + [c for c in df.columns if c not in front]].reset_index(drop=True)


def write_template(path: str | Path = INDEX_PATH, overwrite: bool = False) -> Path:
    """Write a header-only corners index CSV. See `corners_index.example.csv` for rows."""
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pass overwrite=True to replace it")
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=INDEX_COLUMNS).to_csv(p, index=False, lineterminator="\n")
    return p
