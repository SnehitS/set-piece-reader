"""Wire the feature modules together: tracks table + metadata -> CornerRecord."""

from __future__ import annotations

import pandas as pd

from setpiece.features.defence import defence_scheme
from setpiece.features.delivery import DELIVERY_THRESHOLDS, analyse_delivery
from setpiece.features.runs import classify_runs
from setpiece.features.setup import build_setup, positions_at
from setpiece.features.taker import expected_swing, find_taker
from setpiece.schema import CornerRecord, Outcome, validate_tracks
from setpiece.scope import opponent_of, require_in_scope


def build_corner_record(
    tracks: pd.DataFrame,
    corner_id: str,
    match_id: str,
    side: str,
    taker_foot: str | None = None,
    taker_name: str | None = None,
    minute: int | None = None,
    score_state: int | None = None,
    outcome: Outcome | dict | None = None,
) -> CornerRecord:
    """Read one corner. Raises OutOfScopeError for non-Arteta-Arsenal matches; missing data
    leaves fields None / UNKNOWN instead of failing."""
    require_in_scope(match_id)
    tracks = validate_tracks(tracks)

    taker_id, detected_name = find_taker(tracks) if len(tracks) else (None, "")
    setup = build_setup(tracks, taker_id) if len(tracks) else None
    dlv = analyse_delivery(tracks, taker_id)

    runs = []
    if setup is not None and setup.attackers:
        t_end = dlv.contact.t if dlv.contact else DELIVERY_THRESHOLDS["no_contact_t"] / 2
        end = positions_at(tracks, t_end)
        end_pos = {int(i): (float(r["x"]), float(r["y"])) for i, r in end.iterrows()}
        gk_end = end_pos.get(setup.gk.track_id) if setup.gk else None
        runs = classify_runs(setup, end_pos, taker_id, gk_end)

    rec = CornerRecord(
        corner_id=corner_id,
        match_id=match_id,
        opponent=opponent_of(match_id),
        minute=minute,
        score_state=score_state,
        side=side,
        taker=taker_name or detected_name,
        taker_foot=taker_foot,
        expected_swing=expected_swing(side, taker_foot),
        observed_swing=dlv.observed_swing,
        delivery=dlv.delivery,
        runs=runs,
        target_zone=dlv.target_zone,
        first_contact=dlv.contact,
        outcome=Outcome.model_validate(outcome) if outcome is not None else Outcome(),
    )
    if setup is not None:
        rec.setup = setup
        rec.defence = defence_scheme(setup, taker_id)
    return rec
