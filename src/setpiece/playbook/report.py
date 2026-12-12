"""Playbook report: one page per routine with an average setup diagram and stats.

`build_playbook(corners_dir, out_dir, k=None)` writes:

    out_dir/index.md          markdown playbook (images linked from img/)
    out_dir/index.html        self-contained HTML (images embedded as base64)
    out_dir/img/R01.png ...   average setup diagram per routine
    out_dir/routines.json     describe_routine() output per routine
    out_dir/assignments.csv   per-corner features + routine_id
    out_dir/records/*.json    copies of the input records with routine_id and player roles
                              (`playbook.roles.assign_roles`, setup-position roles) filled in

The input directory is never modified.

Average diagram: corners in a routine are role-aligned (`align.fit_roles`), so each role
that is filled in at least half of the routine's corners is drawn at its mean setup
position with an arrow to its mean end position, coloured by its most common run type.
Defenders are shown as a faint cloud of all their setup positions, first contacts as small
stars around the mean contact point. The diagram is drawn with `viz.corner_plot.plot_corner`
on a synthetic "mean" CornerRecord (it borrows the medoid corner's ids for validation only).
"""

from __future__ import annotations

import base64
import html
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from setpiece.pitch import CANONICAL_FLAG  # noqa: E402
from setpiece.playbook.align import role_names  # noqa: E402
from setpiece.playbook.cluster import (  # noqa: E402
    ClusterWeights,
    PlaybookClusters,
    cluster_corners,
    describe_all,
)
from setpiece.playbook.dataset import load_records, records_frame  # noqa: E402
from setpiece.playbook.roles import assign_roles  # noqa: E402
from setpiece.schema import (  # noqa: E402
    Contact,
    CornerRecord,
    DefenceScheme,
    PlayerPos,
    Run,
    Setup,
)
from setpiece.viz.corner_plot import DEF_EDGE, plot_corner  # noqa: E402

ROLE_MIN_FILL = 0.5  # draw a role if filled in at least this share of the routine's corners
NAME_MIN_SHARE = 0.5  # label a role with a player name if he fills it this often


def _mode(values, default=None):
    vals = [v for v in values if v is not None and v != ""]
    if not vals:
        return default, 0.0
    v, n = Counter(vals).most_common(1)[0]
    return v, n / len(vals)


def mean_record(
    records: list[CornerRecord], clusters: PlaybookClusters, routine_id: str
) -> CornerRecord:
    """Synthetic 'average corner' of a routine (canonical frame)."""
    by_id = {r.corner_id: r for r in records}
    idx = [i for i, rid in enumerate(clusters.routine_ids) if rid == routine_id]
    recs = [by_id[clusters.corner_ids[i]] for i in idx]
    med = by_id[clusters.corner_ids[clusters.medoid(routine_id)]]
    al = clusters.alignment

    attackers, runs = [], []
    takers = Counter(r.taker for r in recs if r.taker).most_common(2)
    taker_name = takers[0][0] if takers else ""
    if len(takers) == 2 and takers[0][1] < 0.6 * sum(1 for r in recs if r.taker):
        taker_name = f"{takers[0][0]}/{takers[1][0]}"
    taker_pos = []
    for r in recs:
        t = next((p for p in r.setup.attackers if p.track_id == r.setup.taker_track_id), None)
        if t is not None:
            taker_pos.append((t.x, t.y))
    tx, ty = np.mean(taker_pos, axis=0) if taker_pos else CANONICAL_FLAG
    attackers.append(PlayerPos(track_id=0, name=taker_name, team="att", x=float(tx), y=float(ty)))

    pos = al.positions[idx]
    mask = al.mask[idx]
    tid = 1
    used_names = {taker_name}
    for role in range(al.k):
        fill = mask[:, role].mean()
        if fill < ROLE_MIN_FILL:
            continue
        p = pos[mask[:, role], role]
        start = np.nanmean(p[:, :2], axis=0)
        end = np.nanmean(p[:, 2:], axis=0) if np.isfinite(p[:, 2:]).any() else start
        rtype, _ = _mode(list(al.run_types[idx, role][mask[:, role]]), "DECOY")
        name, share = _mode(list(al.names[idx, role][mask[:, role]]), "")
        name = name if share >= NAME_MIN_SHARE and name not in used_names else ""
        used_names.add(name)
        sx, sy = (round(float(v), 2) for v in start)
        ex, ey = (round(float(v), 2) for v in end)
        attackers.append(PlayerPos(track_id=tid, name=name, team="att", x=sx, y=sy))
        runs.append(Run(track_id=tid, name=name, type=rtype, start=(sx, sy), end=(ex, ey)))
        tid += 1

    gks = [(r.setup.gk.x, r.setup.gk.y) for r in recs if r.setup.gk is not None]
    gk = None
    if gks:
        gx, gy = np.mean(gks, axis=0)
        gk = PlayerPos(track_id=200, team="def", is_gk=True, x=float(gx), y=float(gy))

    fcs = [r.first_contact for r in recs
           if r.first_contact and r.first_contact.x is not None and r.first_contact.team == "att"]
    contact = None
    if fcs:
        name, _ = _mode([c.name for c in fcs], "")
        contact = Contact(team="att", name=name,
                          x=float(np.mean([c.x for c in fcs])), y=float(np.mean([c.y for c in fcs])))

    dlv, _ = _mode([r.delivery for r in recs], "UNKNOWN")
    zone, _ = _mode([r.target_zone for r in recs])
    swing, _ = _mode([r.observed_swing or r.expected_swing for r in recs])
    dlabel, _ = _mode([r.defence.label for r in recs], "unknown")
    return CornerRecord(
        corner_id=med.corner_id, match_id=med.match_id, opponent="", side=med.side,
        taker=taker_name, delivery=dlv, observed_swing=swing, target_zone=zone,
        setup=Setup(taker_track_id=0, attackers=attackers, gk=gk),
        runs=runs, first_contact=contact, ball_path=med.ball_path, routine_id=routine_id,
        defence=DefenceScheme(
            zonal=int(round(np.mean([r.defence.zonal for r in recs]))),
            man_markers=int(round(np.mean([r.defence.man_markers for r in recs]))),
            post_players=int(round(np.mean([r.defence.post_players for r in recs]))),
            label=dlabel,
        ),
    )


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _top(d: dict, n: int = 3) -> str:
    return ", ".join(f"{k} {_pct(v)}" for k, v in list(d.items())[:n]) or "-"


def plot_routine(
    records: list[CornerRecord], clusters: PlaybookClusters, desc: dict, path: str | Path,
    dpi: int = 120,
) -> Path:
    rid = desc["routine_id"]
    by_id = {r.corner_id: r for r in records}
    recs = [by_id[c] for c, r in zip(clusters.corner_ids, clusters.routine_ids) if r == rid]
    mrec = mean_record(records, clusters, rid)
    fig = plot_corner(mrec, true_side=False)
    ax = fig.axes[0]
    d = np.array([(p.x, p.y) for r in recs for p in r.setup.defenders]).reshape(-1, 2)
    if len(d):  # VerticalPitch axes data = (pitch y, pitch x)
        ax.scatter(d[:, 1], d[:, 0], s=22, color=DEF_EDGE, alpha=0.12, lw=0, zorder=2.5)
    c = np.array([(r.first_contact.x, r.first_contact.y) for r in recs
                  if r.first_contact and r.first_contact.x is not None]).reshape(-1, 2)
    if len(c):
        ax.scatter(c[:, 1], c[:, 0], s=28, marker="*", color="#FFB000", alpha=0.45, lw=0,
                   zorder=5.2)
    # replace title, subtitle and caption written by plot_corner
    for t in list(fig.texts):
        t.remove()
    fig.suptitle(f"{rid}: {desc['name']}", fontsize=12.5, fontweight="bold", y=0.97)
    sub = (f"{desc['count']} corners ({_pct(desc['share'])})   Delivery: {_top(desc['delivery'], 2)}"
           f"   Zone: {_top(desc['target_zone'], 2)}")
    fig.text(0.5, 0.915, sub, ha="center", fontsize=9)
    cap = (f"First contact: {_top(desc['first_contact'], 2)}   |   shots/corner "
           f"{_pct(desc['shots_per_corner'])}, goals/corner {_pct(desc['goals_per_corner'])}\n"
           "Average role positions and runs (canonical frame). Faint dots: every defender; "
           "small stars: every first contact; ball path from the medoid corner.")
    fig.text(0.5, 0.008, cap, ha="center", va="bottom", fontsize=7.5, color="#333333",
             linespacing=1.4)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


@dataclass
class Playbook:
    out_dir: Path
    clusters: PlaybookClusters
    routines: list[dict]
    index_md: Path
    index_html: Path
    images: dict[str, Path]


def _table_rows(routines: list[dict]) -> list[list[str]]:
    rows = []
    for d in routines:
        rows.append([
            d["routine_id"], d["name"], str(d["count"]), _pct(d["share"]),
            _top(d["delivery"], 2), _top(d["target_zone"], 2), _top(d["first_contact"], 2),
            _pct(d["shots_per_corner"]), _pct(d["goals_per_corner"]), _top(d["taker_side"], 2),
        ])
    return rows


HEADERS = ["Routine", "Name", "Corners", "Share", "Delivery", "Zone", "First contact",
           "Shots/corner", "Goals/corner", "Takers"]


def _details(d: dict) -> list[tuple[str, str]]:
    sig = ", ".join(f"{t.replace('_', ' ').lower()} x{n:g}" for t, n in d["run_signature"].items())
    return [
        ("Corners", f"{d['count']} ({_pct(d['share'])}) across {d['matches']} matches"),
        ("Delivery", _top(d["delivery"], 5)),
        ("Target zone", _top(d["target_zone"], 5)),
        ("First contact (Arsenal)", _top(d["first_contact"], 5)),
        ("First-contact team", _top(d["first_contact_team"], 3)),
        ("Target's run", _top(d["target_run"], 3)),
        ("Run signature (in >= 80% of corners)", sig or "-"),
        ("Takers (side)", _top(d["taker_side"], 5)),
        ("Defence faced", _top(d["defence"], 3)),
        ("Shots / goals per corner", f"{_pct(d['shots_per_corner'])} / {_pct(d['goals_per_corner'])}"
         + (f", xG/corner {d['xg_per_corner']:.3f}" if d["xg_per_corner"] is not None else "")),
        ("Seasons", ", ".join(d["seasons"]) + f" (Jover era {_pct(d['jover_era_share'])})"),
        ("Example corners", ", ".join(d["example_corners"])),
    ]


def _write_md(pb_dir: Path, clusters: PlaybookClusters, routines: list[dict], n: int,
              source: str) -> Path:
    lines = [
        "# Arsenal corner playbook (Arteta era)",
        "",
        f"Generated {date.today().isoformat()} from `{source}`: {n} corners, {clusters.k} "
        f"routines ({clusters.method}, silhouette "
        f"{clusters.silhouette:.3f})." if clusters.silhouette is not None else
        f"Generated {date.today().isoformat()} from `{source}`: {n} corners, {clusters.k} routines.",
        "",
        "Routines are unsupervised clusters. Review and rename them by hand.",
        "",
        "| " + " | ".join(HEADERS) + " |",
        "|" + "---|" * len(HEADERS),
    ]
    lines += ["| " + " | ".join(r) + " |" for r in _table_rows(routines)]
    for d in routines:
        lines += ["", f"## {d['routine_id']}: {d['name']}", "",
                  f"![{d['routine_id']}](img/{d['routine_id']}.png)", ""]
        lines += [f"- **{k}:** {v}" for k, v in _details(d)]
    p = pb_dir / "index.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _write_html(pb_dir: Path, clusters: PlaybookClusters, routines: list[dict], n: int,
                source: str, images: dict[str, Path]) -> Path:
    e = html.escape
    sil = f", silhouette {clusters.silhouette:.3f}" if clusters.silhouette is not None else ""
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Arsenal corner playbook</title><style>",
        "body{font-family:system-ui,Segoe UI,sans-serif;max-width:1100px;margin:2em auto;"
        "padding:0 1em;color:#1b1b1b}table{border-collapse:collapse;font-size:13px;width:100%}"
        "th,td{border-bottom:1px solid #ddd;padding:4px 6px;text-align:left;vertical-align:top}"
        "th{background:#f3f3f3}h2{border-top:3px solid #EF0107;padding-top:.6em;margin-top:2em}"
        "img{max-width:100%;border:1px solid #ddd}dl{display:grid;grid-template-columns:"
        "max-content 1fr;gap:3px 14px;font-size:14px}dt{font-weight:600}dd{margin:0}"
        ".note{color:#555}",
        "</style></head><body>",
        "<h1>Arsenal corner playbook (Arteta era)</h1>",
        f"<p class='note'>Generated {date.today().isoformat()} from <code>{e(source)}</code>: "
        f"{n} corners, {clusters.k} routines ({e(clusters.method)}{sil}). Routines are "
        "unsupervised clusters. Review and rename them by hand.</p>",
        "<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in HEADERS) + "</tr>",
    ]
    for row in _table_rows(routines):
        cells = [f"<a href='#{row[0]}'>{e(row[0])}</a>"] + [e(c) for c in row[1:]]
        parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    parts.append("</table>")
    for d in routines:
        rid = d["routine_id"]
        b64 = base64.b64encode(images[rid].read_bytes()).decode("ascii")
        parts += [f"<h2 id='{rid}'>{e(rid)}: {e(d['name'])}</h2>",
                  f"<img alt='{e(rid)} average setup' src='data:image/png;base64,{b64}'>", "<dl>"]
        parts += [f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in _details(d)]
        parts.append("</dl>")
    parts.append("</body></html>")
    p = pb_dir / "index.html"
    p.write_text("\n".join(parts), encoding="utf-8")
    return p


def build_playbook(
    corners_dir: str | Path,
    out_dir: str | Path,
    k: int | None = None,
    method: str = "ward",
    weights: ClusterWeights | None = None,
    min_cluster_size: int = 5,
    k_range: tuple[int, int] = (2, 12),
    seed: int = 0,
) -> Playbook:
    corners_dir, out_dir = Path(corners_dir), Path(out_dir)
    rec_dir = out_dir / "records"
    if rec_dir.resolve() == corners_dir.resolve() or out_dir.resolve() == corners_dir.resolve():
        raise ValueError("out_dir must differ from corners_dir (inputs are never modified)")
    records = load_records(corners_dir)
    if len(records) < 2:
        raise ValueError(f"need at least 2 corners in {corners_dir}, found {len(records)}")
    clusters = cluster_corners(records, k=k, method=method, weights=weights,
                               min_cluster_size=min_cluster_size, k_range=k_range, seed=seed)
    roled = assign_roles(records, clusters.alignment)
    routines = describe_all(roled, clusters)

    out_dir.mkdir(parents=True, exist_ok=True)
    images = {d["routine_id"]: plot_routine(records, clusters, d,
                                            out_dir / "img" / f"{d['routine_id']}.png")
              for d in routines}

    rid = dict(zip(clusters.corner_ids, clusters.routine_ids))
    rec_dir.mkdir(parents=True, exist_ok=True)
    tagged = []
    for r in roled:
        t = r.model_copy(update={"routine_id": rid[r.corner_id]})
        t.save(rec_dir / f"{r.corner_id}.json")
        tagged.append(t)
    records_frame(tagged).to_csv(out_dir / "assignments.csv", index=False)
    meta = {"n_corners": len(records), "k": clusters.k, "method": clusters.method,
            "silhouette": clusters.silhouette, "silhouette_by_k": clusters.silhouette_by_k,
            "weights": clusters.weights, "role_labels": clusters.alignment.role_labels,
            "role_names": role_names(clusters.alignment),
            "role_fill_rate": [round(float(x), 3) for x in clusters.alignment.fill_rate],
            "routines": routines}
    (out_dir / "routines.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    md = _write_md(out_dir, clusters, routines, len(records), corners_dir.as_posix())
    ht = _write_html(out_dir, clusters, routines, len(records), corners_dir.as_posix(), images)
    return Playbook(out_dir, clusters, routines, md, ht, images)


__all__ = ["Playbook", "build_playbook", "mean_record", "plot_routine"]
