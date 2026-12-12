"""Cluster corners into routines (Shaw & Gopaladesikan 2020 style playbook).

Feature vector per corner, built from blocks:

  positions   role-aligned setup + end positions (`align.fit_roles`), empty roles imputed
              with the role template, so the vector is permutation-free
  presence    which roles are filled (variable attacker counts)
  runs        run-type count histogram (run vocabulary from `features.runs`)
  delivery    one-hot delivery type
  zone        one-hot target zone
  target_run  one-hot run type of the first-contact attacker

Each block is centred and scaled so its total variance is 1, then multiplied by its
weight (`ClusterWeights`), so the weights say how much each block matters regardless of
how many columns it has. Clustering: agglomerative Ward (default) or a Gaussian mixture;
k is picked by silhouette over a range, among k whose smallest cluster has at least
`min_cluster_size` corners. Routine ids "R01", "R02", ... are ordered by frequency.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import get_args

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from setpiece.features.runs import RUN_TYPES
from setpiece.features.zones import Zone
from setpiece.playbook.align import RoleAlignment, fit_roles
from setpiece.playbook.dataset import first_contact_run
from setpiece.schema import CornerRecord, Delivery

DELIVERIES = list(get_args(Delivery))
ZONES = [z.value for z in Zone]


@dataclass
class ClusterWeights:
    positions: float = 1.0
    presence: float = 0.3
    runs: float = 1.0
    delivery: float = 0.5
    zone: float = 1.0
    target_run: float = 0.7


def _block(m: np.ndarray, w: float) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    if m.size == 0 or w == 0:
        return np.zeros((len(m), 0))
    m = m - m.mean(axis=0)
    tot = float(np.sqrt((m**2).sum(axis=1).mean()))
    return m * (w / tot) if tot > 1e-12 else m * 0.0


def _onehot(values: list, cats: list) -> np.ndarray:
    out = np.zeros((len(values), len(cats)))
    idx = {c: i for i, c in enumerate(cats)}
    for r, v in enumerate(values):
        if v in idx:
            out[r, idx[v]] = 1.0
    return out


def feature_matrix(
    records: list[CornerRecord],
    alignment: RoleAlignment | None = None,
    weights: ClusterWeights | None = None,
) -> tuple[np.ndarray, list[str], RoleAlignment]:
    """(X, column names, alignment). Fits the role alignment if not given."""
    w = weights or ClusterWeights()
    al = alignment or fit_roles(records)
    runs = np.array([[sum(r.type == t for r in rec.runs) for t in RUN_TYPES] for rec in records],
                    dtype=float).reshape(len(records), -1)
    dlv = _onehot([r.delivery for r in records], DELIVERIES)
    zone = _onehot([r.target_zone.value if r.target_zone else None for r in records], ZONES)
    trun = _onehot([first_contact_run(r) for r in records], list(RUN_TYPES))
    blocks = [
        ("pos", _block(al.flat(), w.positions),
         [f"pos_{lab}_{c}" for lab in al.role_labels for c in ("sx", "sy", "ex", "ey")]),
        ("presence", _block(al.mask.astype(float), w.presence),
         [f"has_{lab}" for lab in al.role_labels]),
        ("runs", _block(runs, w.runs), [f"run_{t}" for t in RUN_TYPES]),
        ("delivery", _block(dlv, w.delivery), [f"dlv_{d}" for d in DELIVERIES]),
        ("zone", _block(zone, w.zone), [f"zone_{z}" for z in ZONES]),
        ("target_run", _block(trun, w.target_run), [f"trun_{t}" for t in RUN_TYPES]),
    ]
    mats = [b for _, b, _ in blocks if b.shape[1]]
    names = [n for _, b, ns in blocks if b.shape[1] for n in ns]
    return np.hstack(mats), names, al


@dataclass
class PlaybookClusters:
    corner_ids: list[str]
    routine_ids: list[str]  # per corner, aligned with corner_ids
    k: int
    method: str
    X: np.ndarray
    feature_names: list[str]
    alignment: RoleAlignment
    silhouette_by_k: dict[int, float] = field(default_factory=dict)
    min_size_by_k: dict[int, int] = field(default_factory=dict)
    silhouette: float | None = None
    weights: dict = field(default_factory=dict)

    @property
    def assignments(self) -> pd.DataFrame:
        return pd.DataFrame({"corner_id": self.corner_ids, "routine_id": self.routine_ids})

    @property
    def routines(self) -> list[str]:
        return sorted(set(self.routine_ids))

    def medoid(self, routine_id: str) -> int:
        """Index of the corner closest to the routine's centroid in feature space."""
        idx = np.flatnonzero(np.array(self.routine_ids) == routine_id)
        c = self.X[idx].mean(axis=0)
        return int(idx[np.argmin(((self.X[idx] - c) ** 2).sum(axis=1))])


def _fit_labels(X: np.ndarray, k: int, method: str, seed: int) -> np.ndarray:
    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    if method == "gmm":
        gm = GaussianMixture(n_components=k, covariance_type="spherical", n_init=5,
                             reg_covar=1e-3, random_state=seed)
        return gm.fit_predict(X)
    raise ValueError(f"unknown method {method!r} (ward | gmm)")


def _routine_ids(labels: np.ndarray) -> list[str]:
    """Relabel to R01.. by descending frequency (ties: first appearance)."""
    counts = Counter(labels.tolist())
    first = {lab: i for i, lab in reversed(list(enumerate(labels.tolist())))}
    order = sorted(counts, key=lambda lab: (-counts[lab], first[lab]))
    rid = {lab: f"R{i + 1:02d}" for i, lab in enumerate(order)}
    return [rid[lab] for lab in labels.tolist()]


def cluster_corners(
    records: list[CornerRecord],
    k: int | None = None,
    method: str = "ward",
    weights: ClusterWeights | None = None,
    k_range: tuple[int, int] = (2, 12),
    min_cluster_size: int = 5,
    n_roles: int | None = None,
    seed: int = 0,
) -> PlaybookClusters:
    """Cluster corners into routines. k=None picks k by silhouette within `k_range`
    (inclusive), keeping only k whose smallest cluster has >= min_cluster_size corners
    (falls back to the best silhouette overall if no k qualifies)."""
    if len(records) < 2:
        raise ValueError("need at least 2 corners to cluster")
    w = weights or ClusterWeights()
    al = fit_roles(records, k=n_roles, seed=seed)
    X, names, al = feature_matrix(records, al, w)
    n = len(records)

    sil: dict[int, float] = {}
    min_size: dict[int, int] = {}
    if k is None:
        lo, hi = k_range
        hi = min(hi, n - 1)
        cands = {}
        for kk in range(max(2, lo), hi + 1):
            lab = _fit_labels(X, kk, method, seed)
            if len(set(lab)) < 2:
                continue
            sil[kk] = float(silhouette_score(X, lab))
            min_size[kk] = int(np.bincount(lab).min())
            cands[kk] = lab
        if not cands:
            k = 1
            labels = np.zeros(n, dtype=int)
        else:
            ok = [kk for kk in cands if min_size[kk] >= min_cluster_size] or list(cands)
            k = max(ok, key=lambda kk: sil[kk])
            labels = cands[k]
    else:
        labels = _fit_labels(X, k, method, seed) if k > 1 else np.zeros(n, dtype=int)

    score = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else None
    return PlaybookClusters(
        corner_ids=[r.corner_id for r in records], routine_ids=_routine_ids(np.asarray(labels)),
        k=int(len(set(labels))), method=method, X=X, feature_names=names, alignment=al,
        silhouette_by_k=sil, min_size_by_k=min_size, silhouette=score, weights=asdict(w),
    )


# --- describing routines ------------------------------------------------------------------

DELIVERY_WORD = {"INSWING": "Inswing", "OUTSWING": "Outswing", "DRIVEN": "Driven",
                 "SHORT": "Short", "UNKNOWN": "Unread delivery"}
ZONE_PHRASE = {"NEAR_POST": "near post", "GK_AREA": "GK area", "FAR_POST": "far post",
               "PEN_SPOT": "penalty spot", "EDGE_BOX": "edge of box", "SHORT": "short option",
               "BEYOND_FAR": "beyond far post", "OTHER": "elsewhere"}
RUN_PHRASE = {"NEAR_POST_RUN": "near-post run", "FAR_POST_RUN": "far-post run",
              "GK_SCREEN": "GK screen", "BLOCKER": "blocker", "CENTRAL_ATTACK": "central attack",
              "PEEL_OFF": "peel-off", "EDGE_RECYCLE": "edge recycler",
              "SHORT_OPTION": "short option", "DECOY": "decoy"}

SIGNATURE_PRESENCE = 0.8  # a run type is part of the signature if in >= 80% of corners


def _shares(values, top: int | None = None) -> dict:
    vals = [v for v in values if v is not None and v != ""]
    if not vals:
        return {}
    c = Counter(vals)
    return {k: round(n / len(vals), 3) for k, n in c.most_common(top)}


def _rate(values) -> float | None:
    vals = [bool(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def _run_presence(recs: list[CornerRecord]) -> dict[str, float]:
    return {t: float(np.mean([any(r.type == t for r in rec.runs) for rec in recs]))
            for t in RUN_TYPES} if recs else {}


def routine_name(desc: dict, overall_presence: dict[str, float] | None = None) -> str:
    """Readable name, e.g. 'Inswing to far post via far-post run, GK crowd (3) + blocker'."""
    dlv = next(iter(desc["delivery"].items()), (None, 0.0))
    zone = next(iter(desc["target_zone"].items()), (None, 0.0))
    d_word = DELIVERY_WORD.get(dlv[0], "Mixed") if dlv[1] >= 0.6 else "Mixed delivery"
    z_word = ZONE_PHRASE.get(zone[0], "mixed zones") if zone[1] >= 0.5 else "mixed zones"
    head = "Short corner" if dlv[0] == "SHORT" and dlv[1] >= 0.6 else f"{d_word} to {z_word}"

    trun = next(iter(desc["target_run"].items()), (None, 0.0))
    parts = []
    if trun[0] and trun[1] >= 0.5 and not (trun[0] == "SHORT_OPTION" and head == "Short corner"):
        head += f" via {RUN_PHRASE.get(trun[0], trun[0].lower())}"
    sig = desc["run_signature"]
    if "GK_SCREEN" in sig:
        n = sig["GK_SCREEN"]
        parts.append(f"GK crowd ({n:g})" if n >= 2 else "GK screen")
    presence = desc["run_presence"]
    overall = overall_presence or {}
    extra = sorted(
        (t for t in sig if t not in ("GK_SCREEN", "DECOY") and t != trun[0]),
        key=lambda t: -(presence[t] / max(overall.get(t, presence[t]), 1e-6)),
    )
    for t in extra[:2]:
        if presence[t] / max(overall.get(t, presence[t]), 1e-6) > 1.05 or len(parts) < 2:
            parts.append(RUN_PHRASE.get(t, t.lower()))
    return head + (", " + " + ".join(parts) if parts else "")


def describe_routine(
    records: list[CornerRecord], routine_ids: list[str], routine_id: str
) -> dict:
    """Summary of one routine. `records` and `routine_ids` are aligned (all corners)."""
    if len(records) != len(routine_ids):
        raise ValueError("records and routine_ids must align")
    recs = [r for r, rid in zip(records, routine_ids) if rid == routine_id]
    if not recs:
        raise KeyError(routine_id)
    n = len(recs)
    presence = _run_presence(recs)
    sig = {
        t: float(np.median([sum(r.type == t for r in rec.runs) for rec in recs]))
        for t, p in presence.items() if p >= SIGNATURE_PRESENCE
    }
    fc = [r.first_contact for r in recs]
    shots = [r.outcome.shot for r in recs]
    goals = [r.outcome.goal for r in recs]
    xg = [r.outcome.xg for r in recs if r.outcome.xg is not None]
    desc = {
        "routine_id": routine_id,
        "count": n,
        "share": round(n / len(records), 3),
        "delivery": _shares([r.delivery for r in recs]),
        "target_zone": _shares([r.target_zone.value if r.target_zone else None for r in recs]),
        "first_contact_team": _shares([c.team if c else None for c in fc]),
        "first_contact": _shares([c.name if c and c.team == "att" else None for c in fc], 5),
        "target_run": _shares([first_contact_run(r) for r in recs]),
        "run_presence": {t: round(p, 3) for t, p in presence.items()},
        "run_signature": sig,
        "mean_attackers": round(float(np.mean([len(r.runs) for r in recs])), 2),
        "takers": _shares([r.taker for r in recs], 5),
        "sides": _shares([r.side for r in recs]),
        "taker_side": _shares([f"{r.taker} ({r.side})" if r.taker else None for r in recs], 5),
        "defence": _shares([r.defence.label for r in recs]),
        "shots_per_corner": _rate(shots),
        "goals_per_corner": _rate(goals),
        "xg_per_corner": round(float(np.mean(xg)), 3) if xg else None,
        "n_outcome_known": sum(s is not None for s in shots),
        "seasons": sorted({r.season for r in recs}),
        "jover_era_share": round(float(np.mean([r.jover_era for r in recs])), 3),
        "matches": len({r.match_id for r in recs}),
        "example_corners": [r.corner_id for r in recs[:5]],
    }
    desc["name"] = routine_name(desc, _run_presence(records))
    return desc


def describe_all(records: list[CornerRecord], clusters: PlaybookClusters) -> list[dict]:
    by_id = {r.corner_id: r for r in records}
    recs = [by_id[c] for c in clusters.corner_ids]
    return [describe_routine(recs, clusters.routine_ids, rid) for rid in clusters.routines]


__all__ = ["ClusterWeights", "PlaybookClusters", "cluster_corners", "describe_all",
           "describe_routine", "feature_matrix", "routine_name"]
