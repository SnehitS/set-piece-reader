"""Load a folder of CornerRecord JSONs and flatten them into one row per corner.

Scope (CLAUDE.md, Scope rule) is enforced twice: `CornerRecord` validation rejects any
match outside Arteta's Arsenal, and `load_records` also rejects a record whose `team` is
not ARS. Out-of-scope or malformed files raise; they are never silently skipped.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from setpiece.features.runs import RUN_TYPES
from setpiece.schema import CornerRecord, check_sources
from setpiece.scope import TEAM, OutOfScopeError, require_in_scope

COUNT_KEYS = ("att_in_six", "att_in_box", "att_edge_box", "att_short", "def_in_six",
              "def_in_box", "gk_crowd")


def load_records(corners_dir: str | Path, pattern: str = "*.json") -> list[CornerRecord]:
    """All CornerRecords in `corners_dir` (non-recursive), sorted by corner_id."""
    d = Path(corners_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"no such corners dir: {d}")
    records = []
    for p in sorted(d.glob(pattern)):
        try:
            rec = CornerRecord.load(p)
        except Exception as e:  # pydantic wraps OutOfScopeError in a ValidationError
            raise ValueError(f"{p.name}: not a valid in-scope CornerRecord: {e}") from e
        require_in_scope(rec.match_id)
        if rec.team != TEAM:
            raise OutOfScopeError(f"{p.name}: team {rec.team!r} is not {TEAM}")
        records.append(rec)
    check_sources(records)
    ids = [r.corner_id for r in records]
    dup = [c for c, n in Counter(ids).items() if n > 1]
    if dup:
        raise ValueError(f"duplicate corner_id(s): {dup[:5]}")
    return sorted(records, key=lambda r: r.corner_id)


def first_contact_run(rec: CornerRecord) -> str | None:
    """Run type of the first-contact attacker (matched by track_id, then name)."""
    fc = rec.first_contact
    if fc is None or fc.team != "att":
        return None
    for r in rec.runs:
        if fc.track_id is not None and r.track_id == fc.track_id:
            return r.type
    for r in rec.runs:
        if fc.name and r.name == fc.name:
            return r.type
    return None


def corner_features(rec: CornerRecord) -> dict:
    """Flat per-corner feature row (no positions; those come from `playbook.align`)."""
    fc = rec.first_contact
    taker_id = rec.setup.taker_track_id
    run_counts = Counter(r.type for r in rec.runs)
    row = {
        "corner_id": rec.corner_id,
        "match_id": rec.match_id,
        "opponent": rec.opponent,
        "season": rec.season,
        "jover_era": rec.jover_era,
        "minute": rec.minute,
        "score_state": rec.score_state,
        "side": rec.side,
        "taker": rec.taker,
        "taker_foot": rec.taker_foot,
        "expected_swing": rec.expected_swing,
        "observed_swing": rec.observed_swing,
        "delivery": rec.delivery,
        "target_zone": rec.target_zone.value if rec.target_zone else None,
        "first_contact_team": fc.team if fc else None,
        "first_contact_name": fc.name if fc and fc.name else None,
        "first_contact_is_gk": bool(fc.is_gk) if fc else None,
        "first_contact_run": first_contact_run(rec),
        "n_attackers": sum(p.track_id != taker_id or taker_id is None
                           for p in rec.setup.attackers),
        "n_defenders": len(rec.setup.defenders),
        "defence_label": rec.defence.label,
        "def_zonal": rec.defence.zonal,
        "def_man": rec.defence.man_markers,
        "def_posts": rec.defence.post_players,
        "shot": rec.outcome.shot,
        "goal": rec.outcome.goal,
        "xg": rec.outcome.xg,
        "routine_id": rec.routine_id,
    }
    for k in COUNT_KEYS:
        row[k] = rec.setup.counts.get(k)
    for t in RUN_TYPES:
        row[f"run_{t}"] = run_counts.get(t, 0)
    other = sum(n for t, n in run_counts.items() if t not in RUN_TYPES)
    row["run_OTHER"] = other
    return row


def records_frame(records: list[CornerRecord]) -> pd.DataFrame:
    return pd.DataFrame([corner_features(r) for r in records])


def load_dataset(corners_dir: str | Path) -> tuple[list[CornerRecord], pd.DataFrame]:
    """(records, flat feature DataFrame), row i of the frame is records[i]."""
    recs = load_records(corners_dir)
    return recs, records_frame(recs)


__all__ = ["COUNT_KEYS", "corner_features", "first_contact_run", "load_dataset",
           "load_records", "records_frame"]
