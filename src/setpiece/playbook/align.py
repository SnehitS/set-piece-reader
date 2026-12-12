"""Role alignment: solve the player-permutation problem for corner setups.

Attackers in a CornerRecord are an unordered set, so "player 3" means nothing across
corners. Following Bialkowski et al. (role-based alignment, used by TacticAI-style
models and by Shaw & Gopaladesikan's playbook), we learn K **role templates** (canonical
setup + end positions) and assign every corner's attackers to roles with the Hungarian
algorithm, alternating with a k-means-style template update until assignments are stable.

Per player we use a 4-vector (setup x, setup y, end x, end y) in the canonical frame
(corner from the (105, 0) flag). The end is the run end (`Run.end`, position at first
contact); when unknown it is imputed with the setup position for the cost and left NaN in
the output. The taker is excluded (always at the flag).

Variable attacker counts: a corner with fewer attackers than roles leaves roles empty;
a player farther than `absent_cost` metres from every free role can be left unassigned
(cost `absent_cost`^2 in the squared metric). Both are recorded in the mask.

`setup_distance(a, b)` compares two corners directly (no templates): an optimal-transport
style matching of their attacker setups, with unmatched players paying `absent_cost` each,
so a count mismatch is penalised.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from setpiece.features.zones import zone_of
from setpiece.schema import CornerRecord

BIG = 1e9
DEFAULT_ABSENT_COST = 8.0  # metres
DEFAULT_END_WEIGHT = 0.5


@dataclass
class CornerPlayers:
    """Non-taker attackers of one corner."""

    xy: np.ndarray  # (n, 4) setup x, y, end x, end y (end NaN if unknown)
    run_types: list[str | None]
    names: list[str]


def corner_players(rec: CornerRecord) -> CornerPlayers:
    taker_id = rec.setup.taker_track_id
    by_id = {r.track_id: r for r in rec.runs if r.track_id is not None}
    by_name = {r.name: r for r in rec.runs if r.name}
    rows, types, names = [], [], []
    for p in rec.setup.attackers:
        if taker_id is not None and p.track_id == taker_id:
            continue
        if taker_id is None and rec.taker and p.name == rec.taker:
            continue
        run = by_id.get(p.track_id) if p.track_id is not None else None
        if run is None and p.name:
            run = by_name.get(p.name)
        end = run.end if run is not None else (np.nan, np.nan)
        rows.append([p.x, p.y, end[0], end[1]])
        types.append(run.type if run is not None else None)
        names.append(p.name)
    xy = np.asarray(rows, dtype=float).reshape(-1, 4)
    return CornerPlayers(xy, types, names)


def _cost_space(xy: np.ndarray, end_weight: float) -> np.ndarray:
    """(n, 4) -> weighted space; unknown ends imputed by the setup position."""
    z = xy.copy()
    miss = ~np.isfinite(z[:, 2:]).all(axis=1)
    z[miss, 2:] = z[miss, :2]
    z[:, 2:] *= end_weight
    return z


def assign_roles(points: np.ndarray, templates: np.ndarray, absent_cost: float) -> np.ndarray:
    """Hungarian assignment of n points to K templates (both already in cost space).

    Returns role index per point, -1 = left unassigned (pays absent_cost^2).
    """
    n, k = len(points), len(templates)
    if n == 0:
        return np.zeros(0, dtype=int)
    c = ((points[:, None, :] - templates[None, :, :]) ** 2).sum(-1)
    pad = np.full((n, n), BIG)
    np.fill_diagonal(pad, absent_cost**2)
    rows, cols = linear_sum_assignment(np.hstack([c, pad]))
    out = np.full(n, -1, dtype=int)
    for r, cidx in zip(rows, cols):
        if cidx < k:
            out[r] = cidx
    return out


@dataclass
class RoleAlignment:
    templates: np.ndarray  # (K, 4) canonical setup x, y, end x, end y
    corner_ids: list[str]
    positions: np.ndarray  # (N, K, 4); NaN where the role is empty / end unknown
    mask: np.ndarray  # (N, K) bool: role filled
    run_types: np.ndarray  # (N, K) object
    names: np.ndarray  # (N, K) object
    n_dropped: np.ndarray  # (N,) players left unassigned
    end_weight: float = DEFAULT_END_WEIGHT
    absent_cost: float = DEFAULT_ABSENT_COST
    n_iter: int = 0
    role_labels: list[str] = field(default_factory=list)
    functional_names: list[str] = field(default_factory=list)  # role_names(); set by fit

    @property
    def k(self) -> int:
        return len(self.templates)

    @property
    def fill_rate(self) -> np.ndarray:
        return self.mask.mean(axis=0) if len(self.mask) else np.zeros(self.k)

    def imputed(self) -> np.ndarray:
        """(N, K, 4) with empty roles set to the template and unknown ends to the start."""
        x = self.positions.copy()
        for r in range(self.k):
            empty = ~self.mask[:, r]
            x[empty, r, :] = self.templates[r]
        miss = ~np.isfinite(x[..., 2:]).all(axis=-1)
        x[..., 2:][miss] = x[..., :2][miss]
        return x

    def flat(self) -> np.ndarray:
        """(N, K*4) imputed role-ordered vectors."""
        return self.imputed().reshape(len(self.corner_ids), -1)

    def transform(self, records: list[CornerRecord]) -> "RoleAlignment":
        """Align new records to these (fixed) templates."""
        al = _align_to(records, self.templates, self.end_weight, self.absent_cost,
                       self.role_labels, n_iter=0)
        al.functional_names = list(role_names(self))  # names belong to the fit, not the data
        return al


def _align_to(records, templates, end_weight, absent_cost, labels, n_iter) -> RoleAlignment:
    k = len(templates)
    n = len(records)
    pos = np.full((n, k, 4), np.nan)
    mask = np.zeros((n, k), dtype=bool)
    types = np.full((n, k), None, dtype=object)
    names = np.full((n, k), None, dtype=object)
    dropped = np.zeros(n, dtype=int)
    t_cost = _cost_space(templates, end_weight)
    for i, rec in enumerate(records):
        cp = corner_players(rec)
        a = assign_roles(_cost_space(cp.xy, end_weight), t_cost, absent_cost)
        for j, r in enumerate(a):
            if r < 0:
                dropped[i] += 1
                continue
            pos[i, r] = cp.xy[j]
            mask[i, r] = True
            types[i, r] = cp.run_types[j]
            names[i, r] = cp.names[j]
    return RoleAlignment(templates=templates.copy(), corner_ids=[r.corner_id for r in records],
                         positions=pos, mask=mask, run_types=types, names=names,
                         n_dropped=dropped, end_weight=end_weight, absent_cost=absent_cost,
                         n_iter=n_iter, role_labels=list(labels))


def _role_labels(al: RoleAlignment) -> list[str]:
    labels = []
    for r in range(al.k):
        t = al.templates[r]
        zone = zone_of(float(t[0]), float(t[1])).value
        rt = [x for x in al.run_types[:, r] if x]
        top = Counter(rt).most_common(1)[0][0] if rt else "?"
        labels.append(f"P{r + 1} {zone}/{top}")
    return labels


# role run type -> functional label (schema docstring "Player roles")
RUN_ROLE = {
    "NEAR_POST_RUN": "NEAR_POST_FLICK",
    "FAR_POST_RUN": "FAR_POST_TARGET",
    "GK_SCREEN": "GK_SCREEN",
    "BLOCKER": "BLOCKER",
    "CENTRAL_ATTACK": "CENTRAL_TARGET",
    "PEEL_OFF": "PEEL_OFF",
    "EDGE_RECYCLE": "EDGE",
    "SHORT_OPTION": "SHORT",
    "DECOY": "DECOY",
}
ZONE_ROLE = {"SHORT": "SHORT", "NEAR_POST": "NEAR_POST", "GK_AREA": "GK_AREA",
             "FAR_POST": "FAR_POST", "PEN_SPOT": "PEN_SPOT", "EDGE_BOX": "EDGE",
             "BEYOND_FAR": "BEYOND_FAR", "OTHER": "OTHER"}
TAKER_ROLE = "TAKER"
EXTRA_ROLE = "EXTRA"


def role_names(alignment: RoleAlignment) -> list[str]:
    """Human-readable functional label per role template (index-aligned with templates).

    Base label = the template's most common run type among the corners that fill it
    (ties broken alphabetically), mapped by `RUN_ROLE`; a template with no known run is
    named by the zone of its setup position (`ZONE_ROLE`). Labels shared by several
    templates get a suffix _1, _2, ... ordered by setup y (near post first), then x (deepest
    first). Deterministic for a given alignment. A fitted alignment stores the result in
    `functional_names` (and `transform` copies it), so names never depend on new data.
    """
    if alignment.functional_names and len(alignment.functional_names) == alignment.k:
        return list(alignment.functional_names)
    base = []
    for r in range(alignment.k):
        t = alignment.templates[r]
        rt = Counter(x for x in alignment.run_types[:, r] if x) if len(alignment.run_types)             else Counter()
        if rt:
            top = min(rt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            base.append(RUN_ROLE.get(top, str(top)))
        else:
            base.append(ZONE_ROLE.get(zone_of(float(t[0]), float(t[1])).value, "OTHER"))
    names = list(base)
    for lab, n in Counter(base).items():
        if n < 2:
            continue
        idx = sorted((r for r in range(alignment.k) if base[r] == lab),
                     key=lambda r: (round(float(alignment.templates[r, 1]), 6),
                                    -round(float(alignment.templates[r, 0]), 6), r))
        for j, r in enumerate(idx):
            names[r] = f"{lab}_{j + 1}"
    return names


def _corner_init(p: np.ndarray, centres: np.ndarray, rng) -> np.ndarray:
    """k initial templates from one corner's players, padded with the k-means centres
    farthest from them (or a random subset of players if the corner has more than k)."""
    k = len(centres)
    if len(p) >= k:
        return p[rng.choice(len(p), k, replace=False)].copy()
    d = np.sqrt(((centres[:, None, :] - p[None, :, :]) ** 2).sum(-1)).min(axis=1)
    extra = centres[np.argsort(-d)[: k - len(p)]]
    return np.vstack([p, extra])


def _iterate(pts, t_cost, absent_cost, max_iter):
    """Alternate Hungarian assignment and template means until assignments are stable."""
    prev = None
    it = 0
    for it in range(1, max_iter + 1):
        assign = [assign_roles(p, t_cost, absent_cost) for p in pts]
        sums = np.zeros_like(t_cost)
        n_in = np.zeros(len(t_cost))
        for p, a in zip(pts, assign):
            ok = a >= 0
            np.add.at(sums, a[ok], p[ok])
            np.add.at(n_in, a[ok], 1)
        filled = n_in > 0
        t_cost[filled] = sums[filled] / n_in[filled][:, None]
        key = np.concatenate(assign) if assign else np.zeros(0)
        if prev is not None and np.array_equal(key, prev):
            break
        prev = key
    cost = 0.0
    for p in pts:
        a = assign_roles(p, t_cost, absent_cost)
        ok = a >= 0
        cost += float(((p[ok] - t_cost[a[ok]]) ** 2).sum()) + absent_cost**2 * int((~ok).sum())
    return t_cost, cost, it


def fit_roles(
    records: list[CornerRecord],
    k: int | None = None,
    end_weight: float = DEFAULT_END_WEIGHT,
    absent_cost: float = DEFAULT_ABSENT_COST,
    max_iter: int = 50,
    n_init: int = 10,
    seed: int = 0,
) -> RoleAlignment:
    """Learn K role templates and align every corner to them.

    k: number of roles; default = 95th percentile of non-taker attacker counts + 1
       (one spare role so rare extra players are not forced into a wrong role).
    n_init: number of starts (k-means centres + random corners with exactly k players).
    Roles are ordered by fill rate (most used first), ties by depth (x, nearest goal first).
    Players are sorted by setup position inside each corner before fitting, so the result
    does not depend on the order attackers are listed in.
    """
    players = [corner_players(r) for r in records]
    counts = np.array([len(p.xy) for p in players])
    if counts.sum() == 0:
        raise ValueError("no attackers in any record")
    if k is None:
        k = max(1, int(np.ceil(np.percentile(counts, 95))) + 1)
    # canonical player order inside each corner (by setup x, then y), so the fit does not
    # depend on the order attackers are listed in (k-means pooling, multi-start inits)
    pts = [_cost_space(p.xy[np.lexsort((p.xy[:, 1], p.xy[:, 0]))], end_weight) for p in players]
    pooled = np.vstack([p for p in pts if len(p)])
    k = min(k, len(pooled))

    # multi-start: k-means centres of all pooled players, plus real corners that have
    # exactly k players (a corner is a natural "formation"); keep the lowest total cost
    rng = np.random.default_rng(seed)
    centres = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(pooled).cluster_centers_
    inits = [centres]
    # prefer corners whose player count is closest to k; pad / trim with k-means centres
    order = sorted(rng.permutation(len(pts)), key=lambda i: abs(len(pts[i]) - k))
    for i in [i for i in order if len(pts[i])][: max(0, n_init - 1)]:
        inits.append(_corner_init(pts[int(i)], centres, rng))
    best = None
    for init in inits:
        t, cost, it = _iterate(pts, init.copy(), absent_cost, max_iter)
        if best is None or cost < best[1] - 1e-9:
            best = (t, cost, it)
    t_cost, _, it = best

    templates = t_cost.copy()
    templates[:, 2:] /= end_weight
    al = _align_to(records, templates, end_weight, absent_cost, [], it)
    order = sorted(range(k), key=lambda r: (-al.fill_rate[r], -templates[r, 0]))
    al = _align_to(records, templates[order], end_weight, absent_cost, [], it)
    al.role_labels = _role_labels(al)
    al.functional_names = role_names(al)
    return al


def _setup_points(rec: CornerRecord, include_end: bool, end_weight: float,
                  include_defenders: bool) -> list[np.ndarray]:
    cp = corner_players(rec)
    att = _cost_space(cp.xy, end_weight) if include_end else cp.xy[:, :2]
    out = [att]
    if include_defenders:
        d = np.array([[p.x, p.y] for p in rec.setup.defenders], dtype=float).reshape(-1, 2)
        if include_end:  # defenders have no runs: end = start
            d = np.hstack([d, d * end_weight])
        out.append(d)
    return out


def _matching_cost(a: np.ndarray, b: np.ndarray, absent_cost: float) -> tuple[float, int]:
    na, nb = len(a), len(b)
    if na == 0 and nb == 0:
        return 0.0, 0
    c = np.full((na + nb, nb + na), BIG)
    if na and nb:
        c[:na, :nb] = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    if na:
        idx = np.arange(na)
        c[idx, nb + idx] = absent_cost
    if nb:
        idx = np.arange(nb)
        c[na + idx, idx] = absent_cost
    c[na:, nb:] = 0.0
    r, cc = linear_sum_assignment(c)
    return float(c[r, cc].sum()), max(na, nb)


def setup_distance(
    a: CornerRecord,
    b: CornerRecord,
    absent_cost: float = DEFAULT_ABSENT_COST,
    include_end: bool = False,
    end_weight: float = DEFAULT_END_WEIGHT,
    include_defenders: bool = False,
) -> float:
    """Mean per-player transport cost (metres) between two setups.

    Players are matched 1:1 with the Hungarian algorithm on Euclidean distance; any player
    left unmatched (at least |n_a - n_b| of them) costs `absent_cost`. The total is divided
    by max(n_a, n_b). Attackers and (optionally) defenders are matched separately.
    Invariant to player order; 0 for identical setups.
    """
    total, n = 0.0, 0
    for pa, pb in zip(_setup_points(a, include_end, end_weight, include_defenders),
                      _setup_points(b, include_end, end_weight, include_defenders)):
        c, m = _matching_cost(pa, pb, absent_cost)
        total += c
        n += m
    return total / n if n else 0.0


def pairwise_setup_distances(records: list[CornerRecord], **kwargs) -> np.ndarray:
    n = len(records)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = setup_distance(records[i], records[j], **kwargs)
    return d


__all__ = ["EXTRA_ROLE", "TAKER_ROLE", "CornerPlayers", "RoleAlignment", "assign_roles",
           "corner_players", "fit_roles", "pairwise_setup_distances", "role_names",
           "setup_distance"]
