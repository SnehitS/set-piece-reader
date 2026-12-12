"""Generate a synthetic "season" of Arsenal corners for developing the playbook stage.

SYNTHETIC DATA. Not real corners. Each corner comes from `setpiece.synthetic.make_corner`
(one of its routine flavours), is read with the real reading engine
(`features.build.build_corner_record`) and gets a made-up outcome. Records go to
`data/synthetic/corners/` by default (gitignored via `data/*`), never to `data/corners/`,
together with `manifest.csv` holding the ground-truth flavour per corner.

`--variation` (default 1.0) is passed to `make_corner`: at 0 every routine uses its fixed
template (setups give the routine away); at 1 setups are jittered, sometimes disguised as
another routine, deliveries miss, defenders win the ball, players are off screen. The
manifest's `intended_flavour` is the routine that was run, `setup_flavour` the routine the
setup looked like, and `first_contact` / `target_zone` what actually happened.

Match ids follow Arsenal's 2023/24 Premier League fixture list (dates approximate). The
scope guard still applies: every id is an Arteta-era Arsenal match.

    python scripts/make_synthetic_season.py [--n 200] [--out data/synthetic/corners] [--seed 0]
                                             [--variation 1.0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from setpiece.features.build import build_corner_record
from setpiece.pitch import in_penalty_box
from setpiece.schema import CornerRecord
from setpiece.synthetic import NAMES, ROLES, make_corner

# Arsenal 2023/24 Premier League (home first). Dates approximate; synthetic use only.
FIXTURES = [
    "2023-08-12_ARS_NFO", "2023-08-21_CRY_ARS", "2023-08-26_ARS_FUL", "2023-09-03_ARS_MUN",
    "2023-09-17_EVE_ARS", "2023-09-24_ARS_TOT", "2023-09-30_BOU_ARS", "2023-10-08_ARS_MCI",
    "2023-10-21_CHE_ARS", "2023-10-28_ARS_SHU", "2023-11-04_NEW_ARS", "2023-11-11_ARS_BUR",
    "2023-11-25_BRE_ARS", "2023-12-02_ARS_WOL", "2023-12-05_LUT_ARS", "2023-12-09_AVL_ARS",
    "2023-12-17_ARS_BHA", "2023-12-23_LIV_ARS", "2023-12-28_ARS_WHU", "2023-12-31_FUL_ARS",
    "2024-01-20_ARS_CRY", "2024-01-30_NFO_ARS", "2024-02-04_ARS_LIV", "2024-02-11_WHU_ARS",
    "2024-02-17_BUR_ARS", "2024-02-24_ARS_NEW", "2024-03-04_SHU_ARS", "2024-03-09_ARS_BRE",
    "2024-03-31_MCI_ARS", "2024-04-03_ARS_LUT", "2024-04-06_BHA_ARS", "2024-04-14_ARS_AVL",
    "2024-04-20_WOL_ARS", "2024-04-23_ARS_CHE", "2024-04-28_TOT_ARS", "2024-05-04_ARS_BOU",
    "2024-05-12_MUN_ARS", "2024-05-19_ARS_EVE",
]

FLAVOUR_WEIGHTS = {
    "gk_crowd_far_post": 0.35,
    "near_post_flick": 0.20,
    "outswing_pen_spot": 0.18,
    "edge_recycle": 0.15,
    "short": 0.12,
}
# (taker, foot, weight) per side
TAKERS = {
    "L": [("Rice", "R", 0.55), ("Odegaard", "R", 0.25), ("Martinelli", "R", 0.20)],
    "R": [("Saka", "L", 0.60), ("Rice", "R", 0.25), ("Trossard", "R", 0.15)],
}
SCHEME_WEIGHTS = {"zonal": 0.45, "mixed": 0.35, "man": 0.20}
# who usually gets on the end of each routine
TARGETS = {
    "gk_crowd_far_post": [("Gabriel", 0.6), ("Saliba", 0.4)],
    "near_post_flick": [("White", 0.5), ("Havertz", 0.5)],
    "outswing_pen_spot": [("Havertz", 0.5), ("Saliba", 0.3), ("Rice", 0.2)],
    "edge_recycle": [("Odegaard", 0.5), ("Rice", 0.3), ("Partey", 0.2)],
    "short": [("Odegaard", 0.5), ("Saka", 0.3), ("Trossard", 0.2)],
}
P_SHOT = {"gk_crowd_far_post": 0.32, "near_post_flick": 0.27, "outswing_pen_spot": 0.22,
          "edge_recycle": 0.20, "short": 0.12}
P_GOAL_GIVEN_SHOT = 0.18


def _pick(rng: np.random.Generator, items, weights):
    w = np.asarray(weights, dtype=float)
    return items[int(rng.choice(len(items), p=w / w.sum()))]


def _rename(tracks: pd.DataFrame, truth: dict, taker: str, target: str) -> None:
    """Recast the attackers so the routine's usual target is the intended target (the
    first-contact player unless the delivery went elsewhere)."""
    att = tracks[(tracks["team"] == "att") & (tracks["name"] != taker)]
    old_names = list(dict.fromkeys(att.sort_values("track_id")["name"]))
    old_target = truth["intended_target"]
    rest = [n for n in NAMES if n not in (taker, target)]
    mapping = {old_target: target}
    others = [n for n in old_names if n != old_target]
    mapping.update({o: rest[i % len(rest)] for i, o in enumerate(others)})
    tracks["name"] = tracks["name"].map(lambda n: mapping.get(n, n))
    truth["intended_target"] = target
    if truth["first_contact_team"] == "att":
        truth["first_contact"] = mapping.get(truth["first_contact"], truth["first_contact"])


def _jitter_players(
    tracks: pd.DataFrame, rng, sigma: float, keep: set[str], keep_ids: frozenset = frozenset()
) -> None:
    """Constant per-player offset (setup variation between corners of the same routine)."""
    for tid, idx in tracks.groupby("track_id").groups.items():
        row = tracks.loc[idx[0]]
        if row["kind"] not in ("player",) or row["name"] in keep or tid in keep_ids:
            continue
        off = rng.normal(0, sigma, 2)
        tracks.loc[idx, "x"] += off[0]
        tracks.loc[idx, "y"] += off[1]


def generate_season(
    n: int = 200, out_dir: str | Path | None = None, seed: int = 0, noise: float = 0.15,
    jitter: float = 0.7, p_vary_box: float = 0.25, variation: float = 0.0,
) -> tuple[list[CornerRecord], pd.DataFrame]:
    """n synthetic corners spread over the fixture list. Writes JSON + manifest.csv if
    `out_dir` is given. Returns (records, manifest with ground-truth flavour).

    variation: passed to `make_corner` (0 = fixed templates, the old behaviour; the CLI
    defaults to 1.0)."""
    rng = np.random.default_rng(seed)
    flavours = list(FLAVOUR_WEIGHTS)
    per_match = np.bincount(rng.integers(0, len(FIXTURES), n), minlength=len(FIXTURES))
    records, rows = [], []
    for match_id, k in zip(FIXTURES, per_match):
        for c in range(1, k + 1):
            corner_id = f"{match_id}_{c:02d}"
            flavour = _pick(rng, flavours, list(FLAVOUR_WEIGHTS.values()))
            side = "L" if rng.random() < 0.5 else "R"
            taker, foot, _ = _pick(rng, TAKERS[side], [w for *_, w in TAKERS[side]])
            scheme = _pick(rng, list(SCHEME_WEIGHTS), list(SCHEME_WEIGHTS.values()))
            n_box = None
            if rng.random() < p_vary_box:
                base = sum(in_penalty_box(*r.start) for r in ROLES[flavour])
                n_box = int(base + rng.choice([-1, 1]))
            tracks, truth = make_corner(flavour, side=side, taker_name=taker, taker_foot=foot,
                                        n_box=n_box, scheme=scheme, noise=noise,
                                        seed=int(rng.integers(1 << 31)), variation=variation)
            pool = [t for t in TARGETS[flavour] if t[0] != taker]
            target = _pick(rng, [t[0] for t in pool], [t[1] for t in pool])
            _rename(tracks, truth, taker, target)
            keep = {taker, target}
            if truth["first_contact_team"] == "att":
                keep.add(truth["first_contact"])
            keep_ids = frozenset({truth.get("first_contact_track_id")} - {None})
            _jitter_players(tracks, rng, jitter, keep=keep, keep_ids=keep_ids)
            shot = bool(rng.random() < P_SHOT[flavour])
            goal = bool(shot and rng.random() < P_GOAL_GIVEN_SHOT)
            xg = round(float(rng.uniform(0.03, 0.35)), 3) if shot else 0.0
            minute = int(rng.integers(1, 91))
            rec = build_corner_record(
                tracks, corner_id, match_id, side=side, taker_foot=foot, taker_name=taker,
                minute=minute, score_state=int(rng.integers(-1, 3)),
                outcome={"shot": shot, "goal": goal, "xg": xg},
            )
            rec.source = "synthetic"
            records.append(rec)
            rows.append({"corner_id": corner_id, "flavour": flavour, "side": side,
                         "taker": taker, "scheme": scheme, "n_box": n_box,
                         "target": target, "intended_flavour": truth["intended_flavour"],
                         "setup_flavour": truth.get("setup_flavour", flavour),
                         "delivery_outcome": truth.get("delivery_outcome", "intended"),
                         "first_contact": truth["first_contact"],
                         "first_contact_team": truth["first_contact_team"],
                         "target_zone": str(truth["target_zone"]),
                         "variation": variation, "synthetic": True})
            if out_dir is not None:
                rec.save(Path(out_dir) / f"{corner_id}.json")
    manifest = pd.DataFrame(rows)
    if out_dir is not None:
        manifest.to_csv(Path(out_dir) / "manifest.csv", index=False)
    return records, manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/synthetic/corners")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variation", type=float, default=1.0,
                    help="per-corner realism, 0 = fixed routine templates (default 1.0)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.resolve() == Path("data/corners").resolve():
        raise SystemExit("refusing to write synthetic corners into data/corners")
    out.mkdir(parents=True, exist_ok=True)
    recs, man = generate_season(args.n, out, seed=args.seed, variation=args.variation)
    print(f"wrote {len(recs)} synthetic corners to {out}")
    print(man["intended_flavour"].value_counts().to_string())


if __name__ == "__main__":
    main()
