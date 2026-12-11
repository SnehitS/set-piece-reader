"""Scope guard: only Arsenal corners from Mikel Arteta's tenure are allowed.

Tactics change with the coach, so pre-Arteta Arsenal and other teams are never
used for reading, the playbook or prediction (CLAUDE.md, Scope rule).
"""

from __future__ import annotations

import re
from datetime import date

TEAM = "ARS"
ARTETA_START = date(2019, 12, 20)  # appointed; first match 26 Dec 2019 vs Bournemouth
JOVER_START = date(2021, 7, 1)  # set-piece coach Nicolas Jover joins

_MATCH_ID = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_([A-Z]{3})_([A-Z]{3})$")


class OutOfScopeError(ValueError):
    """Raised when data falls outside the Arteta-era Arsenal scope."""


def parse_match_id(match_id: str) -> tuple[date, str, str]:
    """`YYYY-MM-DD_HOME_AWAY` -> (date, home, away)."""
    m = _MATCH_ID.match(match_id)
    if not m:
        raise ValueError(f"bad match_id {match_id!r}; expected YYYY-MM-DD_HOME_AWAY")
    y, mo, d, home, away = m.groups()
    return date(int(y), int(mo), int(d)), home, away


def season_of(d: date) -> str:
    """Season label, e.g. 2024-09-01 -> '2024/25'. Seasons roll over on 1 July."""
    start = d.year if d.month >= 7 else d.year - 1
    return f"{start}/{str(start + 1)[-2:]}"


def is_in_scope(match_id: str) -> bool:
    d, home, away = parse_match_id(match_id)
    return d >= ARTETA_START and TEAM in (home, away)


def require_in_scope(match_id: str) -> None:
    if not is_in_scope(match_id):
        raise OutOfScopeError(
            f"{match_id} is outside scope: only {TEAM} matches on/after {ARTETA_START} (Arteta era)"
        )


def opponent_of(match_id: str) -> str:
    _, home, away = parse_match_id(match_id)
    return away if home == TEAM else home
