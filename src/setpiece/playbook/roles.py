"""Write player roles into CornerRecords (CLAUDE.md, Known hard problem 6 "Squad changes").

`assign_roles(records, alignment)` returns COPIES of the records with `role` filled on:

- setup attackers: Hungarian assignment of the non-taker attackers' SETUP positions to the
  templates' setup positions (`use_end=False`, the default), so a setup role is pre-kick
  information and may be used as a prediction feature. The taker gets `TAKER`; a player
  left unassigned gets `EXTRA`. Defenders and the goalkeeper keep `role=None`.
- runs: the role of the setup attacker with the same track_id (else name).
- first_contact: the same, when the contact is by an attacker (None otherwise).

Existing roles are always overwritten, so roles never mix two alignments. Role vocabulary:
`schema` docstring "Player roles"; template -> label: `align.role_names`.

`use_end=True` assigns with the full (setup, end) vector like the playbook alignment does.
That uses the runs, i.e. post-kick information: only for describing past corners, never
for features.
"""

from __future__ import annotations

import numpy as np

from setpiece.playbook.align import (
    EXTRA_ROLE,
    TAKER_ROLE,
    RoleAlignment,
    _cost_space,
    role_names,
)
from setpiece.playbook.align import assign_roles as hungarian
from setpiece.schema import CornerRecord


def _is_taker(rec: CornerRecord, p) -> bool:
    taker_id = rec.setup.taker_track_id
    if taker_id is not None:
        return p.track_id == taker_id
    return bool(rec.taker) and p.name == rec.taker


def setup_roles(rec: CornerRecord, alignment: RoleAlignment, use_end: bool = False
                ) -> list[str]:
    """Role per entry of `rec.setup.attackers` (same order)."""
    names = role_names(alignment)
    atts = rec.setup.attackers
    idx = [i for i, p in enumerate(atts) if not _is_taker(rec, p)]
    out = [TAKER_ROLE] * len(atts)
    if not idx:
        return out
    if use_end:
        by_id = {r.track_id: r for r in rec.runs if r.track_id is not None}
        by_name = {r.name: r for r in rec.runs if r.name}
        rows = []
        for i in idx:
            p = atts[i]
            run = by_id.get(p.track_id) if p.track_id is not None else None
            if run is None and p.name:
                run = by_name.get(p.name)
            end = run.end if run is not None else (np.nan, np.nan)
            rows.append([p.x, p.y, end[0], end[1]])
        pts = _cost_space(np.asarray(rows, dtype=float), alignment.end_weight)
        tpl = _cost_space(alignment.templates, alignment.end_weight)
    else:
        pts = np.array([[atts[i].x, atts[i].y] for i in idx], dtype=float)
        tpl = alignment.templates[:, :2]
    a = hungarian(pts, tpl, alignment.absent_cost)
    for i, r in zip(idx, a):
        out[i] = names[r] if r >= 0 else EXTRA_ROLE
    return out


def _lookup(rec: CornerRecord, by_id: dict, by_name: dict, track_id, name) -> str | None:
    """Role of the setup attacker matching (track_id, else name); TAKER for the taker."""
    if track_id is not None and track_id in by_id:
        return by_id[track_id]
    if name and name in by_name:
        return by_name[name]
    if name and rec.taker and name == rec.taker:
        return TAKER_ROLE
    return None


def assign_roles(records: list[CornerRecord], alignment: RoleAlignment,
                 use_end: bool = False) -> list[CornerRecord]:
    """Copies of `records` with roles on setup attackers, runs and the first contact."""
    out = []
    for rec in records:
        r = rec.model_copy(deep=True)
        roles = setup_roles(r, alignment, use_end)
        by_id, by_name = {}, {}
        for p, role in zip(r.setup.attackers, roles):
            p.role = role
            if p.track_id is not None:
                by_id[p.track_id] = role
            if p.name:
                by_name.setdefault(p.name, role)
        for run in r.runs:
            run.role = _lookup(r, by_id, by_name, run.track_id, run.name)
        fc = r.first_contact
        if fc is not None:
            fc.role = _lookup(r, by_id, by_name, fc.track_id, fc.name)                 if fc.team == "att" else None
        out.append(r)
    return out


def first_contact_role(rec: CornerRecord) -> str | None:
    """Role label of the first contact: the attacker's role, 'DEF' / 'GK' for a defensive
    contact, None when unknown, when the attacker has no role, or when the record has no
    roles at all (roles never assigned: the target is undefined, not 'always DEF/GK')."""
    c = rec.first_contact
    if c is None or c.team == "unknown":
        return None
    if not any(p.role for p in rec.setup.attackers):
        return None
    if c.team == "def":
        return "GK" if c.is_gk else "DEF"
    return c.role or None


__all__ = ["assign_roles", "first_contact_role", "setup_roles"]
