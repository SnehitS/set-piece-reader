"""Pure logic behind `apps/dashboard.py` (no Streamlit here, so it can be unit-tested).

The dashboard answers "what will Arsenal do on this corner?" (CLAUDE.md, Vision table and
Stage 6). This module holds:

- data source detection and loading (real corners folder or a generated SYNTHETIC demo
  season; real and synthetic never mix, `schema.check_sources`)
- sidebar filters (season, side, taker, Jover era)
- playbook state: routines clustered on ALL loaded corners (stable routine ids), and
  per-filter routine summaries / average diagrams
- leave-match-out training: the model shown for a known corner never saw that corner's
  match (not even through the role templates or the routine clustering, which are refitted
  on the training corners), so a demo on a known corner is an honest out-of-sample
  prediction
- ranked distributions -> tidy DataFrames for bar charts
- "most similar past corners" by `playbook.align.setup_distance`
- cross-validation wrappers for the model-quality tab
"""

from __future__ import annotations

import importlib.util
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from setpiece.playbook.align import setup_distance
from setpiece.playbook.cluster import (
    DELIVERY_WORD,
    RUN_PHRASE,
    ZONE_PHRASE,
    PlaybookClusters,
    cluster_corners,
    describe_all,
    describe_routine,
)
from setpiece.playbook.dataset import load_records
from setpiece.predict.evaluate import METHODS, CVResult, cross_validate, recency_weights
from setpiece.predict.features import season_index
from setpiece.predict.folds import fit_fold
from setpiece.predict.models import TARGET_TITLES, TARGETS, CornerPredictor, target_label
from setpiece.schema import CornerRecord, Outcome, check_sources

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORNERS_DIR = Path("data/corners")
DEMO_DIR = Path("data/_demo_dashboard/corners")
DEMO_N = 120
DEMO_SEED = 7
MIN_TRAIN = 10  # corners needed to train a predictor
SYNTHETIC_BANNER = ("SYNTHETIC DATA: these corners are generated, not real Arsenal corners. "
                    "Routines, predictions and scores below say nothing about real tactics.")

# --------------------------------------------------------------------------- data source


@dataclass
class DataSource:
    corners_dir: Path
    records: list[CornerRecord]
    source: str  # "real" | "synthetic"
    is_demo: bool = False

    @property
    def is_synthetic(self) -> bool:
        return self.source == "synthetic"

    @property
    def n_matches(self) -> int:
        return len({r.match_id for r in self.records})


def count_corner_files(corners_dir: str | Path) -> int:
    d = Path(corners_dir)
    return len(list(d.glob("*.json"))) if d.is_dir() else 0


def dataset_signature(corners_dir: str | Path) -> tuple:
    """Cheap cache key: (name, size, mtime) of every JSON in the folder."""
    d = Path(corners_dir)
    if not d.is_dir():
        return ()
    return tuple(sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                        for p in d.glob("*.json")))


def load_source(corners_dir: str | Path, is_demo: bool = False) -> DataSource:
    """Load every CornerRecord in the folder. Raises on out-of-scope records, duplicates or
    a mix of real and synthetic corners (never silently skips)."""
    records = load_records(corners_dir)
    if not records:
        raise FileNotFoundError(f"no corner records in {corners_dir}")
    source = check_sources(records)
    return DataSource(Path(corners_dir), records, source, is_demo)


def _season_module():
    path = ROOT / "scripts" / "make_synthetic_season.py"
    spec = importlib.util.spec_from_file_location("make_synthetic_season", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ensure_demo_season(out_dir: str | Path, n: int = DEMO_N, seed: int = DEMO_SEED) -> Path:
    """Generate a SYNTHETIC season into `out_dir` unless it already holds `n` corners.

    Refuses to write into a real corners folder (`data/corners`)."""
    out = Path(out_dir)
    if out.resolve() == (ROOT / DEFAULT_CORNERS_DIR).resolve():
        raise ValueError("refusing to write synthetic corners into data/corners")
    if count_corner_files(out) == n and (out / "manifest.csv").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    for p in list(out.glob("*.json")) + [out / "manifest.csv"]:
        p.unlink(missing_ok=True)
    _season_module().generate_season(n=n, out_dir=out, seed=seed, variation=1.0)  # realistic mess
    return out


# --------------------------------------------------------------------------- filters

JOVER_ALL, JOVER_ONLY, JOVER_BEFORE = "all", "jover", "pre"


@dataclass(frozen=True)
class CornerFilter:
    """Empty tuple = no restriction."""

    seasons: tuple[str, ...] = ()
    sides: tuple[str, ...] = ()
    takers: tuple[str, ...] = ()
    jover: str = JOVER_ALL  # all | jover | pre

    def keep(self, r: CornerRecord) -> bool:
        if self.seasons and r.season not in self.seasons:
            return False
        if self.sides and r.side not in self.sides:
            return False
        if self.takers and r.taker not in self.takers:
            return False
        if self.jover == JOVER_ONLY and not r.jover_era:
            return False
        return not (self.jover == JOVER_BEFORE and r.jover_era)

    @property
    def active(self) -> bool:
        return bool(self.seasons or self.sides or self.takers or self.jover != JOVER_ALL)


def filter_records(records: list[CornerRecord], f: CornerFilter) -> list[CornerRecord]:
    return [r for r in records if f.keep(r)]


def filter_options(records: list[CornerRecord]) -> dict[str, list[str]]:
    return {
        "seasons": sorted({r.season for r in records if r.season}),
        "sides": sorted({r.side for r in records}),
        "takers": sorted({r.taker for r in records if r.taker}),
        "jover": sorted({"jover" if r.jover_era else "pre" for r in records}),
    }


# --------------------------------------------------------------------------- playbook


@dataclass
class PlaybookState:
    """Routines clustered on all loaded corners."""

    clusters: PlaybookClusters
    routines: list[dict]  # describe_all() on all corners
    tagged: list[CornerRecord]  # records with routine_id filled, same order as input
    routine_of: dict[str, str] = field(default_factory=dict)  # corner_id -> routine_id

    @property
    def names(self) -> dict[str, str]:
        return {d["routine_id"]: d["name"] for d in self.routines}

    def label(self, routine_id: str | None) -> str:
        if not routine_id:
            return "-"
        name = self.names.get(routine_id)
        return f"{routine_id}: {name}" if name else routine_id


def build_playbook_state(
    records: list[CornerRecord], k: int | None = None, min_cluster_size: int = 5,
    seed: int = 0,
) -> PlaybookState:
    clusters = cluster_corners(records, k=k, min_cluster_size=min_cluster_size, seed=seed)
    routines = describe_all(records, clusters)
    rid = dict(zip(clusters.corner_ids, clusters.routine_ids))
    tagged = [r.model_copy(update={"routine_id": rid[r.corner_id]}) for r in records]
    return PlaybookState(clusters, routines, tagged, rid)


def subset_clusters(clusters: PlaybookClusters, corner_ids: list[str]) -> PlaybookClusters:
    """The same clustering restricted to `corner_ids` (rows of X and the alignment sliced),
    so averages and medoids are computed on the subset only."""
    pos = {c: i for i, c in enumerate(clusters.corner_ids)}
    idx = np.array([pos[c] for c in corner_ids], dtype=int)
    al = clusters.alignment
    sub_al = replace(
        al, corner_ids=[al.corner_ids[i] for i in idx], positions=al.positions[idx],
        mask=al.mask[idx], run_types=al.run_types[idx], names=al.names[idx],
        n_dropped=al.n_dropped[idx],
    )
    rids = [clusters.routine_ids[i] for i in idx]
    return replace(clusters, corner_ids=[clusters.corner_ids[i] for i in idx], routine_ids=rids,
                   X=clusters.X[idx], alignment=sub_al, k=len(set(rids)))


def routine_summaries(state: PlaybookState, records: list[CornerRecord]) -> list[dict]:
    """describe_routine() per routine over `records` (e.g. a filtered subset), keeping the
    global routine names. Sorted by count, then routine id."""
    if not records:
        return []
    rids = [state.routine_of[r.corner_id] for r in records]
    names = state.names
    out = []
    for rid in sorted(set(rids)):
        d = describe_routine(records, rids, rid)
        d["name"] = names.get(rid, d["name"])
        out.append(d)
    return sorted(out, key=lambda d: (-d["count"], d["routine_id"]))


def routine_diagram_png(state: PlaybookState, records: list[CornerRecord], desc: dict,
                        dpi: int = 90) -> bytes:
    """Average setup diagram (playbook.report.plot_routine) over `records`, as PNG bytes."""
    from setpiece.playbook.report import plot_routine

    sub = subset_clusters(state.clusters, [r.corner_id for r in records])
    with tempfile.TemporaryDirectory() as tmp:
        p = plot_routine(records, sub, desc, Path(tmp) / "routine.png", dpi=dpi)
        return p.read_bytes()


def mix_frame(shares: dict[str, float], kind: str = "") -> pd.DataFrame:
    """{class: share} -> DataFrame(label, prob) with readable labels."""
    return pd.DataFrame([{"label": pretty_label(kind, k), "prob": float(v)}
                         for k, v in shares.items()], columns=["label", "prob"])


def run_signature_text(desc: dict) -> str:
    sig = desc.get("run_signature") or {}
    return ", ".join(f"{RUN_PHRASE.get(t, t.lower())} x{n:g}" for t, n in sig.items()) or "-"


# --------------------------------------------------------------------------- labels

SHORT_WORD = {"SHORT": "Short", "DELIVERED": "Delivered"}
SHOT_WORD = {"SHOT": "Shot", "NO_SHOT": "No shot"}
CONTACT_WORD = {"DEF": "Defender (cleared)", "GK": "Goalkeeper"}


def pretty_label(kind: str, value, routine_names: dict[str, str] | None = None) -> str:
    v = str(value)
    if kind == "short":
        return SHORT_WORD.get(v, v)
    if kind == "delivery":
        return DELIVERY_WORD.get(v, v)
    if kind in ("target_zone", "zone"):
        z = ZONE_PHRASE.get(v, v)
        return z[:1].upper() + z[1:]
    if kind in ("first_contact", "first_contact_role"):
        return CONTACT_WORD.get(v, v)
    if kind == "shot":
        return SHOT_WORD.get(v, v)
    if kind == "routine" and routine_names:
        return f"{v}: {routine_names[v]}" if v in routine_names else v
    if kind == "run":
        return RUN_PHRASE.get(v, v)
    return v


def distribution_frame(
    dist: dict[str, float], kind: str = "", top_k: int = 6, actual: str | None = None,
    routine_names: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Ranked distribution -> top-k rows plus an 'other' row for the remaining mass.

    Columns: rank, cls (raw class), label (readable), prob, is_actual, is_other."""
    items = sorted(dist.items(), key=lambda kv: -kv[1])
    rows = [{"rank": i + 1, "cls": c, "label": pretty_label(kind, c, routine_names),
             "prob": float(p), "is_actual": actual is not None and c == actual,
             "is_other": False}
            for i, (c, p) in enumerate(items[:top_k])]
    rest = items[top_k:]
    if rest:
        hit = actual is not None and any(c == actual for c, _ in rest)
        rows.append({"rank": top_k + 1, "cls": "__other__",
                     "label": f"other ({len(rest)})", "prob": float(sum(p for _, p in rest)),
                     "is_actual": hit, "is_other": True})
    return pd.DataFrame(rows, columns=["rank", "cls", "label", "prob", "is_actual", "is_other"])


def actual_labels(record: CornerRecord) -> dict[str, str | None]:
    """What actually happened, per prediction target (None = not known)."""
    return {t: target_label(record, t) for t in TARGETS}


# --------------------------------------------------------------------------- prediction


def train_excluding_match(
    records: list[CornerRecord], exclude_match_id: str | None, model: str = "lgbm",
    half_life: float | None = None, routine_source: str = "fold",
) -> tuple[CornerPredictor, int]:
    """Fit a CornerPredictor on every corner NOT from `exclude_match_id` (leave-match-out).

    Role templates and (routine_source='fold', default) routine clusters are fitted on the
    training corners only. When the records carry playbook routine ids
    (PlaybookState.tagged), each training-fold routine is renamed to the most common
    playbook id among its corners so the UI keeps its routine names; the clustering itself
    never sees the excluded match. routine_source='stored' trains on the stored ids as-is.
    Returns (predictor, number of training corners)."""
    train = [r for r in records if r.match_id != exclude_match_id]
    if len(train) < MIN_TRAIN:
        raise ValueError(f"only {len(train)} training corners (need {MIN_TRAIN})")
    w = recency_weights([season_index(r.season) for r in train], half_life)
    stored = {r.routine_id for r in train if r.routine_id}
    kw = {"k": len(stored), "min_cluster_size": 2} if len(stored) >= 2 else None
    ft = fit_fold(train, roles=False, routines=True, routine_source=routine_source,
                  cluster_kwargs=kw, map_to_stored=True)
    # the predictor fits its own role templates on the same training corners
    return CornerPredictor(model=model).fit(ft.train_records, w), len(train)


def predict_all(predictor: CornerPredictor, record: CornerRecord) -> dict[str, dict[str, float]]:
    """target -> ranked {class: prob}, in TARGETS order (targets the model lacks are absent)."""
    dist = predictor.predict_proba(record)
    return {t: dist[t] for t in TARGETS if t in dist}


def headline(dists: dict[str, dict[str, float]], routine_names: dict[str, str] | None = None
             ) -> str:
    """One-line summary of the most likely play."""
    parts = []
    for t in ("short", "delivery", "target_zone", "first_contact", "first_contact_role",
              "routine"):
        if dists.get(t):
            c, p = next(iter(dists[t].items()))
            label = pretty_label(t, c, routine_names)
            parts.append(f"{TARGET_TITLES[t].lower()}: **{label}** ({p:.0%})")
    if "shot" in dists:
        parts.append(f"P(shot) **{dists['shot'].get('SHOT', 0.0):.0%}**")
    return "; ".join(parts)


def setup_only(record: CornerRecord) -> CornerRecord:
    """Copy with every post-kick field cleared: what is known before the kick."""
    return record.model_copy(update={
        "runs": [], "ball_path": None, "first_contact": None, "target_zone": None,
        "delivery": "UNKNOWN", "observed_swing": None, "outcome": Outcome(), "routine_id": None,
    })


def parse_uploaded_record(data: bytes | str, records: list[CornerRecord]) -> CornerRecord:
    """Validate an uploaded CornerRecord JSON (scope guard) and refuse a real/synthetic mix
    with the loaded dataset."""
    rec = CornerRecord.model_validate_json(data)
    check_sources([*records, rec])
    return rec


def similar_corners(
    record: CornerRecord, pool: list[CornerRecord], k: int = 5,
    exclude_same_match: bool = True, routine_names: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Top-k corners in `pool` closest to `record` by setup distance (mean metres per
    attacker, Hungarian matching; `playbook.align.setup_distance`), with what happened."""
    rows = []
    for r in pool:
        if r.corner_id == record.corner_id:
            continue
        if exclude_same_match and r.match_id == record.match_id:
            continue
        fc = r.first_contact
        fc_s = "-"
        if fc is not None and fc.team != "unknown":
            fc_s = (fc.name or "attacker") if fc.team == "att" else ("GK" if fc.is_gk else "defender")
        out = r.outcome
        res = "goal" if out.goal else ("shot" if out.shot else ("no shot" if out.shot is False
                                                                 else "?"))
        rows.append({
            "corner_id": r.corner_id,
            "distance_m": round(setup_distance(record, r), 2),
            "routine": pretty_label("routine", r.routine_id, routine_names) if r.routine_id
            else "-",
            "taker": r.taker or "?",
            "side": r.side,
            "delivery": pretty_label("delivery", r.delivery),
            "zone": pretty_label("zone", r.target_zone.value) if r.target_zone else "?",
            "first_contact": fc_s,
            "result": res,
        })
    cols = ["corner_id", "distance_m", "routine", "taker", "side", "delivery", "zone",
            "first_contact", "result"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["distance_m", "corner_id"]).head(k).reset_index(drop=True)


# --------------------------------------------------------------------------- explorer


def record_fields(record: CornerRecord, routine_names: dict[str, str] | None = None
                  ) -> pd.DataFrame:
    """Field / value table of one record (setup positions and runs shown elsewhere)."""
    fc = record.first_contact
    out = record.outcome
    c = record.setup.counts
    rows = [
        ("Corner", record.corner_id),
        ("Source", record.source.upper()),
        ("Opponent", record.opponent or "?"),
        ("Season", f"{record.season} ({'Jover era' if record.jover_era else 'pre-Jover'})"),
        ("Minute / score", (f"{record.minute if record.minute is not None else '?'}' / "
                            f"{record.score_state if record.score_state is not None else '?'}")),
        ("Side", record.side),
        ("Taker", f"{record.taker or '?'} ({record.taker_foot or '?'}-foot)"),
        ("Swing expected / observed",
         f"{record.expected_swing or '?'} / {record.observed_swing or '?'}"),
        ("Delivery", pretty_label("delivery", record.delivery)),
        ("Target zone", pretty_label("zone", record.target_zone.value)
         if record.target_zone else "?"),
        ("First contact", "?" if fc is None else
         f"{fc.name or '?'} ({fc.team}{', GK' if fc.is_gk else ''})"),
        ("Shot / goal / xG", f"{out.shot} / {out.goal} / {out.xg}"),
        ("Routine", pretty_label("routine", record.routine_id, routine_names)
         if record.routine_id else "-"),
        ("Defence", (f"{record.defence.label} (zonal {record.defence.zonal}, man "
                     f"{record.defence.man_markers}, posts {record.defence.post_players})")),
        ("Box counts", ", ".join(f"{k} {v}" for k, v in c.items()) or "-"),
        ("Quality", (f"wide frames {record.quality.wide_frames}, reproj "
                     f"{record.quality.mean_reproj_px} px, manual ids "
                     f"{record.quality.manual_ids}")),
    ]
    return pd.DataFrame(rows, columns=["field", "value"]).astype(str)


def runs_frame(record: CornerRecord) -> pd.DataFrame:
    rows = [{"player": r.name or f"#{r.track_id}", "run": pretty_label("run", r.type),
             "start": f"({r.start[0]:.1f}, {r.start[1]:.1f})",
             "end": f"({r.end[0]:.1f}, {r.end[1]:.1f})"} for r in record.runs]
    return pd.DataFrame(rows, columns=["player", "run", "start", "end"])


def corner_option_label(r: CornerRecord) -> str:
    opp = f" v {r.opponent}" if r.opponent else ""
    minute = f" {r.minute}'" if r.minute is not None else ""
    return f"{r.corner_id}{opp}{minute} ({r.side}, {r.taker or '?'})"


# --------------------------------------------------------------------------- model quality

METRIC_COLS = ["log_loss", "ll_skill", "brier", "top1", "top3", "ece"]


def run_cross_validation(
    records: list[CornerRecord], n_splits: int | None = 5, methods=METHODS,
    half_life: float | None = None, routine_source: str = "fold",
) -> CVResult:
    return cross_validate(records, methods=tuple(methods), n_splits=n_splits,
                          recency_half_life=half_life, routine_source=routine_source)


def metrics_table(res: CVResult) -> pd.DataFrame:
    """Tidy metrics with readable target names and a `best` flag (lowest log loss)."""
    m = res.metrics.copy()
    if m.empty:
        return m
    m["best"] = m.groupby("target")["log_loss"].transform("min") == m["log_loss"]
    m.insert(0, "question", m["target"].map(lambda t: TARGET_TITLES.get(t, t)))
    return m[["question", "target", "method", "n", "n_classes", *METRIC_COLS, "best"]]


def skill_pivot(res: CVResult, metric: str = "log_loss") -> pd.DataFrame:
    """question x method table of one metric."""
    t = metrics_table(res)
    if t.empty:
        return t
    p = t.pivot(index="question", columns="method", values=metric)
    order = [TARGET_TITLES[x] for x in TARGETS if TARGET_TITLES[x] in p.index]
    cols = [c for c in METHODS if c in p.columns]
    return p.loc[order, cols]


def sample_size_note(records: list[CornerRecord], source: str) -> str:
    n = len(records)
    m = len({r.match_id for r in records})
    s = (f"{n} corners from {m} matches. With this little data every score has wide "
         "uncertainty: a difference of a few hundredths in log loss between methods is "
         "within noise. Splits are by match (corners in one match are correlated). "
         "Routine clusters and player-role templates are refitted on the training "
         "corners of every fold, so held-out corners never shape their own labels.")
    if source == "synthetic":
        s += (" These are SYNTHETIC corners built from fixed routine templates: the setup "
              "gives the routine away, so scores are inflated and mean nothing for real "
              "Arsenal corners.")
    return s


__all__ = [
    "DEFAULT_CORNERS_DIR",
    "DEMO_DIR",
    "SYNTHETIC_BANNER",
    "CornerFilter",
    "DataSource",
    "PlaybookState",
    "actual_labels",
    "build_playbook_state",
    "corner_option_label",
    "count_corner_files",
    "dataset_signature",
    "distribution_frame",
    "ensure_demo_season",
    "filter_options",
    "filter_records",
    "headline",
    "load_source",
    "metrics_table",
    "mix_frame",
    "parse_uploaded_record",
    "predict_all",
    "pretty_label",
    "record_fields",
    "routine_diagram_png",
    "routine_summaries",
    "run_cross_validation",
    "run_signature_text",
    "runs_frame",
    "sample_size_note",
    "setup_only",
    "similar_corners",
    "skill_pivot",
    "subset_clusters",
    "train_excluding_match",
]
