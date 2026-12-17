"""Score the vision stage against hand-labelled frames (`data/labels/kick_frames.json`).

    python -m setpiece.vision.evaluate [--tracks data/tracks] [--labels FILE]

Each labelled frame lists everybody on the pitch just before a kick: team, kind, box in clip
pixels, shirt number where it can be read. The people in the tracks at that frame are matched
to them on the pitch (metres, canonical frame), so the score covers everything between the
pixels and the reading engine: detection, tracking, calibration and team assignment.

The labels come from one match, which the pipeline is also developed on: use the score to
compare versions, not as an estimate of accuracy on new footage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from setpiece.calib.homography import project_points
from setpiece.pitch import normalise_direction, to_canonical

LABELS = Path("data/labels/kick_frames.json")
MATCH_M = 1.5  # a person further than this from every track is missed


def load_labels(path: str | Path = LABELS) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["frames"]


def label_positions(people: list[dict], H: np.ndarray, side: str, attacking_right: bool) -> np.ndarray:
    """Canonical pitch position of each labelled person's feet (bottom centre of the box)."""
    box = np.array([p["box"] for p in people], dtype=float)
    feet = np.column_stack([(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
    return to_canonical(normalise_direction(project_points(H, feet), attacking_right), side)


def match_people(truth_xy: np.ndarray, found_xy: np.ndarray, max_m: float = MATCH_M) -> list[tuple[int, int]]:
    """One-to-one (truth, found) pairs with the smallest total distance, none beyond `max_m`."""
    from scipy.optimize import linear_sum_assignment

    if len(truth_xy) == 0 or len(found_xy) == 0:
        return []
    d = np.linalg.norm(truth_xy[:, None] - found_xy[None], axis=-1)
    d = np.where(np.isfinite(d), d, np.inf)
    cost = np.minimum(d, max_m * 4)  # far pairs all cost the same, so they never pull on near ones
    return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(cost)) if d[i, j] <= max_m]


def score_frame(label: dict[str, Any], tracks: pd.DataFrame, Hs: list) -> dict[str, Any]:
    """Compare the tracks at one labelled frame with the label."""
    people, f = label["people"], int(label["frame"])
    xy = label_positions(people, Hs[f], tracks.attrs["side"], bool(tracks.attrs["attacking_right"]))
    at = tracks[(tracks["frame"] == f) & (tracks["kind"] != "ball")].dropna(subset=["x", "y"])
    found = at[["x", "y"]].to_numpy(float)
    pairs = match_people(xy, found)
    teams, kinds = at["team"].to_numpy(), at["kind"].to_numpy()
    hit = {i for i, _ in pairs}

    def role(p: dict) -> str:
        kind = p["kind"] if p["kind"] != "player" else p["team"]
        return kind + (f" {p['number']}" if "number" in p else "") + (" (hidden)" if p.get("occluded") else "")

    gk = [j for i, j in pairs if people[i]["kind"] == "goalkeeper"]
    return {
        "clip": label["clip"],
        "people": len(people),
        "found": len(pairs),
        "extra": len(at) - len(pairs),
        "team_ok": sum(teams[j] == people[i]["team"] for i, j in pairs),
        "taker": any(people[i]["kind"] == "taker" for i in hit),
        "gk": bool(gk) and kinds[gk[0]] == "goalkeeper",
        "err_m": float(np.median([np.hypot(*(xy[i] - found[j])) for i, j in pairs])) if pairs else np.nan,
        "missed": [role(p) for i, p in enumerate(people) if i not in hit],
        "wrong_team": [f"{role(people[i])} -> {teams[j]}" for i, j in pairs if teams[j] != people[i]["team"]],
    }


def score(tracks_dir: str | Path = "data/tracks", labels: str | Path = LABELS) -> pd.DataFrame:
    from setpiece.vision.pipeline import homography_path, load_homographies

    rows = []
    for lab in load_labels(labels):
        p = Path(tracks_dir) / f"{lab['clip']}.parquet"
        if p.exists():
            rows.append(score_frame(lab, pd.read_parquet(p), load_homographies(homography_path(p))))
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tracks", type=Path, default=Path("data/tracks"))
    p.add_argument("--labels", type=Path, default=LABELS)
    a = p.parse_args(argv)
    df = score(a.tracks, a.labels)
    if df.empty:
        print(f"no tracks in {a.tracks} for the labelled clips")
        return 1
    print(df.drop(columns=["missed", "wrong_team"]).round(2).to_string(index=False))
    n = df[["people", "found", "extra", "team_ok"]].sum()
    print(f"\nfound {n.found}/{n.people}, right team {n.team_ok}/{n.people}, extra {n.extra}")
    for _, r in df.iterrows():
        print(f"{r['clip']}\n  missed: {', '.join(r['missed']) or '-'}\n  wrong team: {', '.join(r['wrong_team']) or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
