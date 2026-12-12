"""Data contracts shared by every stage.

Two formats:

1. **Tracks table** (stage 2-4 output, `data/tracks/{corner_id}.parquet`), long format,
   one row per object per frame, CANONICAL pitch coordinates (see `setpiece.pitch`):

   ===========  =====  ===============================================
   column       dtype  meaning
   ===========  =====  ===============================================
   frame        int    frame index at 25 fps
   t            float  seconds relative to the kick (t=0 is the kick)
   track_id     int    tracker id; ball rows use BALL_TRACK_ID
   kind         str    'player' | 'goalkeeper' | 'referee' | 'ball'
   team         str    'att' | 'def' | 'ref' | 'ball' | 'unknown'
   name         str    player name if identified, else ''
   x, y         float  pitch metres, canonical frame; NaN if not visible
   ===========  =====  ===============================================

   Use `TRACK_COLUMNS` and `validate_tracks()`.

2. **CornerRecord** (stage 5 output, `data/corners/{corner_id}.json`).
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from setpiece.features.zones import Zone
from setpiece.scope import JOVER_START, parse_match_id, require_in_scope, season_of

BALL_TRACK_ID = -1
FPS = 25.0
TRACK_COLUMNS = ["frame", "t", "track_id", "kind", "team", "name", "x", "y"]
KINDS = {"player", "goalkeeper", "referee", "ball"}
TEAMS = {"att", "def", "ref", "ball", "unknown"}

Swing = Literal["in", "out"]
Delivery = Literal["SHORT", "INSWING", "OUTSWING", "DRIVEN", "UNKNOWN"]
Foot = Literal["L", "R"]


def validate_tracks(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in TRACK_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"tracks missing columns: {missing}")
    bad_kind = set(df["kind"].unique()) - KINDS
    bad_team = set(df["team"].unique()) - TEAMS
    if bad_kind or bad_team:
        raise ValueError(f"bad kind {bad_kind} / team {bad_team}")
    return df[TRACK_COLUMNS + [c for c in df.columns if c not in TRACK_COLUMNS]]


class PlayerPos(BaseModel):
    track_id: int | None = None
    name: str = ""
    team: Literal["att", "def"]
    is_gk: bool = False
    x: float
    y: float


class Run(BaseModel):
    track_id: int | None = None
    name: str = ""
    type: str
    start: tuple[float, float]
    end: tuple[float, float]


class Contact(BaseModel):
    team: Literal["att", "def", "unknown"]
    is_gk: bool = False
    name: str = ""
    track_id: int | None = None
    x: float | None = None
    y: float | None = None
    t: float | None = None


class DefenceScheme(BaseModel):
    zonal: int = 0
    man_markers: int = 0
    post_players: int = 0
    label: Literal["zonal", "man", "mixed", "unknown"] = "unknown"


class Outcome(BaseModel):
    shot: bool | None = None
    goal: bool | None = None
    xg: float | None = None


class Quality(BaseModel):
    wide_frames: float | None = None
    mean_reproj_px: float | None = None
    manual_ids: bool = False


class Setup(BaseModel):
    """Positions at the last clean frame before the kick (canonical frame).

    `attackers` includes the taker (identified by `taker_track_id`). The defending
    goalkeeper lives only in `gk`, never in `defenders`.
    """

    taker_track_id: int | None = None
    attackers: list[PlayerPos] = Field(default_factory=list)
    defenders: list[PlayerPos] = Field(default_factory=list)
    gk: PlayerPos | None = None
    counts: dict[str, int] = Field(default_factory=dict)


class CornerRecord(BaseModel):
    corner_id: str
    match_id: str
    team: str = "ARS"
    source: Literal["real", "synthetic"] = "real"  # synthetic corners must never mix with real
    opponent: str = ""
    season: str = ""
    jover_era: bool = True
    minute: int | None = None
    score_state: int | None = None  # Arsenal goals minus opponent goals at the kick
    side: Literal["L", "R"]
    taker: str = ""
    taker_foot: Foot | None = None
    expected_swing: Swing | None = None
    observed_swing: Swing | None = None
    delivery: Delivery = "UNKNOWN"
    setup: Setup = Field(default_factory=Setup)
    runs: list[Run] = Field(default_factory=list)
    defence: DefenceScheme = Field(default_factory=DefenceScheme)
    target_zone: Zone | None = None
    first_contact: Contact | None = None
    ball_path: list[tuple[float, float]] | None = None  # kick -> first contact, canonical
    outcome: Outcome = Field(default_factory=Outcome)
    routine_id: str | None = None
    quality: Quality = Field(default_factory=Quality)

    @field_validator("match_id")
    @classmethod
    def _in_scope(cls, v: str) -> str:
        require_in_scope(v)
        return v

    def model_post_init(self, __context) -> None:
        d, _, _ = parse_match_id(self.match_id)
        if not self.season:
            self.season = season_of(d)
        self.jover_era = d >= JOVER_START
        if not self.corner_id.startswith(self.match_id + "_"):
            raise ValueError("corner_id must be '{match_id}_{NN}'")

    def save(self, path) -> None:
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CornerRecord":
        from pathlib import Path

        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def check_sources(records: list[CornerRecord]) -> str:
    """Refuse a mix of real and synthetic corners; return the single source in use."""
    sources = {r.source for r in records}
    if len(sources) > 1:
        n_syn = sum(r.source == "synthetic" for r in records)
        raise ValueError(
            f"refusing to mix real and synthetic corners ({n_syn} synthetic of {len(records)})"
        )
    return sources.pop() if sources else "real"
