"""Fit the learned label transforms (role templates, routine clusters) on TRAINING corners only.

Roles (`playbook.align.fit_roles`) and routines (`playbook.cluster.cluster_corners`) are
learned from data. If they are fitted on every corner, the held-out match helps decide the
role templates and the routine clusters, which leaks into the `routine` and
`first_contact_role` labels and the role features. `fit_fold` fits both on the training
corners only; `FoldTransform.apply` maps new (held-out) corners with the fixed templates
(`RoleAlignment.transform` via `playbook.roles.assign_roles`) and the nearest routine
(`PlaybookClusters.assign`).

routine_source:
  'fold'    routine ids come from the training-fold clustering (default)
  'stored'  keep the records' own `routine_id` (real data where a human named routines)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from setpiece.playbook.align import RoleAlignment, fit_roles
from setpiece.playbook.cluster import PlaybookClusters, cluster_corners
from setpiece.playbook.roles import assign_roles
from setpiece.schema import CornerRecord

ROUTINE_SOURCES = ("fold", "stored")


@dataclass
class FoldTransform:
    alignment: RoleAlignment | None
    clusters: PlaybookClusters | None
    routine_source: str
    train_records: list[CornerRecord]  # training records with roles / routine ids filled
    routine_map: dict[str, str] | None = None  # fold routine id -> display id
    assign_method: str = "centroid"

    def apply(self, records: list[CornerRecord]) -> list[CornerRecord]:
        """New corners with roles (fixed templates) and routine ids (nearest routine)."""
        out = assign_roles(records, self.alignment) if self.alignment is not None else \
            [r.model_copy(deep=True) for r in records]
        if self.routine_source == "fold" and self.clusters is not None and out:
            rids = self.clusters.assign(out, method=self.assign_method)
            out = [r.model_copy(update={"routine_id": self._map(rid)})
                   for r, rid in zip(out, rids)]
        return out

    def _map(self, rid: str) -> str:
        return self.routine_map.get(rid, rid) if self.routine_map else rid


def _majority_map(fold_ids: list[str], stored: list[str | None]) -> dict[str, str] | None:
    """Fold routine -> most common stored routine id among its corners (display names only).
    None when the records carry no stored ids."""
    if not any(stored):
        return None
    out = {}
    for rid in sorted(set(fold_ids)):
        c = Counter(s for f, s in zip(fold_ids, stored) if f == rid and s)
        out[rid] = min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] if c else rid
    return out


def fit_fold(
    train: list[CornerRecord],
    roles: bool = True,
    routines: bool = True,
    routine_source: str = "fold",
    cluster_kwargs: dict | None = None,
    map_to_stored: bool = False,
    seed: int = 0,
) -> FoldTransform:
    """Fit role templates and (routine_source='fold') routine clusters on `train` only.

    map_to_stored: rename each fold routine to the most common stored `routine_id` of its
    training corners, so a UI can keep its playbook names. The clustering itself still
    never sees corners outside `train`."""
    if routine_source not in ROUTINE_SOURCES:
        raise ValueError(f"routine_source must be one of {ROUTINE_SOURCES}")
    al = None
    if roles or (routines and routine_source == "fold"):
        try:
            al = fit_roles(train, seed=seed)
        except ValueError:  # no attackers in any training corner
            al = None
    recs = assign_roles(train, al) if (roles and al is not None) else list(train)
    clusters, rmap = None, None
    if routines and routine_source == "fold" and len(train) >= 3:
        kw = {"seed": seed, **(cluster_kwargs or {})}
        if al is not None and "n_roles" not in kw:
            kw["alignment"] = al
        clusters = cluster_corners(recs, **kw)
        rmap = _majority_map(clusters.routine_ids, [r.routine_id for r in train]) \
            if map_to_stored else None
        rid = dict(zip(clusters.corner_ids, clusters.routine_ids))
        recs = [r.model_copy(update={"routine_id": rmap.get(rid[r.corner_id], rid[r.corner_id])
                                     if rmap else rid[r.corner_id]}) for r in recs]
    return FoldTransform(al if roles else None, clusters, routine_source, recs, rmap)


__all__ = ["ROUTINE_SOURCES", "FoldTransform", "fit_fold"]
