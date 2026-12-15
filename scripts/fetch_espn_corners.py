"""Draft corners-index rows and lineups for Arsenal matches from ESPN's public match feed.

    py scripts/fetch_espn_corners.py 740714 740734 ...   # ESPN event ids (Premier League)

Writes:
  data/meta/corners_candidates.csv     one row per Arsenal corner in ESPN's commentary.
                                       video_time / video_file / side are blank: fill them in
                                       while watching, then copy rows to corners_index.csv.
  data/meta/lineups/{match_id}.json    players who appeared (starters + subs used).

ESPN's commentary is Opta-style text. It can miss corners, so treat the list as a starting
point and check it against the footage. The taker is only a hint: it is taken from
"Assisted by X with a cross following a corner" when that line exists.
Only Arteta-era Arsenal matches are kept (scope guard).
"""

from __future__ import annotations

import csv
import json
import re
import sys
import urllib.request
from pathlib import Path

from setpiece.scope import require_in_scope

API = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/summary?event={eid}"
ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "meta"

# Names as the rest of the project writes them (short, unambiguous).
NAME_FIX = {
    "Gabriel Magalhães": "Gabriel",
    "Gabriel Martinelli": "Martinelli",
    "Gabriel Jesus": "Jesus",
    "Martin Ødegaard": "Odegaard",
    "Myles Lewis-Skelly": "Lewis-Skelly",
    "Kepa Arrizabalaga": "Kepa",
    "Viktor Gyökeres": "Gyokeres",
    "Piero Hincapié": "Hincapie",
    "Christian Nørgaard": "Norgaard",
}
# Preferred foot of Arsenal players (public info). Unknown players are left blank.
ARS_FOOT = {
    "Raya": "R", "Kepa": "R", "Saliba": "R", "Gabriel": "L", "Timber": "R", "White": "R",
    "Calafiori": "L", "Hincapie": "L", "Mosquera": "R", "Lewis-Skelly": "L", "Rice": "R",
    "Zubimendi": "R", "Merino": "L", "Odegaard": "L", "Eze": "R", "Saka": "L",
    "Martinelli": "R", "Trossard": "R", "Madueke": "L", "Gyokeres": "R", "Havertz": "L",
    "Jesus": "R", "Nwaneri": "L", "Norgaard": "R", "Dowman": "L",
}
FIELDS = ["match_id", "corner_no", "half", "video_time", "video_file", "side", "taker",
          "taker_foot", "minute", "notes", "espn_time", "conceded_by", "next_event"]


def short_name(athlete: dict) -> str:
    full = athlete.get("displayName", "")
    if full in NAME_FIX:
        return NAME_FIX[full]
    return athlete.get("lastName") or full


def fetch(eid: str, league: str) -> dict:
    req = urllib.request.Request(API.format(league=league, eid=eid),
                                 headers={"User-Agent": "set-piece-reader"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def parse_minute(t: str) -> tuple[int | None, int | None]:
    """"45'+2'" -> (45, half 1); "61'" -> (61, half 2)."""
    m = re.match(r"(\d+)'(?:\+(\d+)')?", t or "")
    if not m:
        return None, None
    base = int(m.group(1))
    if base <= 45:
        half = 1
    elif base <= 90:
        half = 2
    elif base <= 105:
        half = 3
    else:
        half = 4
    return base, half


def process(eid: str, league: str) -> tuple[list[dict], str]:
    s = fetch(eid, league)
    comp = s["header"]["competitions"][0]
    teams = {c["homeAway"]: c["team"]["abbreviation"] for c in comp["competitors"]}
    if "ARS" not in teams.values():
        raise ValueError(f"event {eid}: not an Arsenal match ({teams})")
    match_id = f"{comp['date'][:10]}_{teams['home']}_{teams['away']}"
    require_in_scope(match_id)

    # name lookup: ESPN full name -> project short name
    full_to_short: dict[str, str] = {}
    lineup: dict[str, list[dict]] = {"ARS": [], "OPP": []}
    for r in s.get("rosters", []):
        key = "ARS" if r["team"]["abbreviation"] == "ARS" else "OPP"
        for p in r.get("roster", []):
            a = p["athlete"]
            name = short_name(a)
            full_to_short[a.get("displayName", "")] = name
            if not (p.get("starter") or p.get("subbedIn")):
                continue
            lineup[key].append({
                "name": name,
                "number": int(p["jersey"]) if str(p.get("jersey", "")).isdigit() else None,
                "foot": ARS_FOOT.get(name) if key == "ARS" else None,
                "pos": (p.get("position") or {}).get("abbreviation", ""),
            })
    out = META / "lineups" / f"{match_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lineup, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    comm = s.get("commentary", [])
    for i, c in enumerate(comm):
        if not c.get("text", "").startswith("Corner, Arsenal."):
            continue
        t = (c.get("time") or {}).get("displayValue", "")
        minute, half = parse_minute(t)
        nxt = next((x["text"] for x in comm[i + 1:i + 3] if "following a corner" in x.get("text", "")), "")
        taker = ""
        m = re.search(r"Assisted by (.+?) with a cross following a corner", nxt)
        if m:
            taker = full_to_short.get(m.group(1), m.group(1))
        rows.append({
            "match_id": match_id, "corner_no": len(rows) + 1, "half": half or "",
            "video_time": "", "video_file": "", "side": "", "taker": taker,
            "taker_foot": ARS_FOOT.get(taker, "") if taker else "",
            "minute": minute if minute is not None else "",
            "notes": "taker from ESPN assist line; check" if taker else "",
            "espn_time": t,
            "conceded_by": c["text"].removeprefix("Corner, Arsenal. Conceded by ").rstrip("."),
            "next_event": nxt,
        })
    return rows, match_id


def main(argv: list[str]) -> int:
    league = "eng.1"
    ids = [a for a in argv if not a.startswith("--")]
    if not ids:
        print(__doc__)
        return 2
    all_rows = []
    for eid in ids:
        rows, mid = process(eid, league)
        print(f"{mid}: {len(rows)} Arsenal corners")
        all_rows += rows
    path = META / "corners_candidates.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"{len(all_rows)} corners -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
