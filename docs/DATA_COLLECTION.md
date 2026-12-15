# Collecting Arsenal corners (Arteta era)

How to go from match footage to verified corners. Only Arsenal matches on or after
20 Dec 2019 are accepted. The tools reject anything else.

## 1. Footage

- Use full-match or extended-highlight footage **you have the right to use**. Keep it local in
  `data/raw/`. It is gitignored and must never be committed or redistributed.
- The main wide broadcast camera is what the pipeline reads. Close-ups and replays are dropped
  automatically, but a corner shown only in replay or close-up can't be read.
- Prefer 1080p at 25 or 50 fps. Clips are resampled to 25 fps.
- Name files `YYYY-MM-DD_HOME_AWAY_H1.mp4` / `_H2.mp4`, e.g. `2024-11-23_ARS_NFO_H1.mp4`.

## 2. Find the corners automatically

```bash
py scripts/fetch_espn_corners.py 740714            # ESPN event id: corner minutes + lineups
py -m setpiece.ingest.find_corners data/raw/2025-12-13_ARS_WOL_nbc1080.mp4 \
    --match-id 2025-12-13_ARS_WOL --write          # adds the corners it finds to the index
```

The finder reads the scoreboard clock (and score) once a second, maps each ESPN corner minute
to the video intervals that show it, and finds the kick there by watching the corner flags for
the still ball to leave. It writes `video_time`, `side` and `score`; the taker comes from ESPN
when the commentary names one. Corners it cannot find (not shown, or shown only in close-up)
are listed: add those by hand as below, or skip them. Clock readings are cached in
`data/clock/`.

### 2b. Or log corners by hand in `data/meta/corners_index.csv`

Copy the header from `data/meta/corners_index.example.csv` (or run
`py -m setpiece.cli index-template data/meta/corners_index.csv`). One row per corner:

| column | what to write |
|---|---|
| match_id | `YYYY-MM-DD_HOME_AWAY`, 3-letter codes, e.g. `2024-11-23_ARS_NFO` |
| corner_no | 1, 2, 3... in match order |
| half | 1 or 2 |
| video_time | time **in the video file** when the ball is kicked (`mm:ss` or `hh:mm:ss`) |
| video_file | file name inside `data/raw/` |
| side | `L` or `R` as seen by Arsenal facing the goal they attack (flag on their left = `L`) |
| taker | e.g. `Rice` |
| taker_foot | `R` or `L` |
| minute | match minute |
| notes | anything odd (short-corner re-take, VAR, camera cut...) |
| score | optional: score at the kick as on the scoreboard, home-away (e.g. `1-0`) |

Check it with `py -m setpiece.cli check-index data/meta/corners_index.csv`.

The time only needs to be accurate to about ±2 s. The kick frame is found from the ball, and
you can fix it in the labeller.

## 3. Lineups (optional but saves time)

`data/meta/lineups/{match_id}.json`, created from a template by the labeller's button:
`{"ARS": [{"name": "Saka", "number": 7, "foot": "L", "pos": "RW"}, ...], "OPP": [...]}`.
These names appear in the labeller's drop-downs.

## 4. Process

```bash
py -m setpiece.batch            # clips -> tracks -> overlay stills -> draft records
```

Look at `outputs/overlays/*.jpg`. The magenta pitch lines should sit on the real markings
and the dots should sit on players' feet. `outputs/batch_summary.csv` lists failures and warnings.

### 4b. Click-to-calibrate (only when the lines are off or the overlay says "no homography")

Calibration is automatic when PnLCalib is installed (`models/README.md`): every wide shot is
calibrated from the image alone and snapped to the painted lines. `outputs/batch_summary.csv`
says "keypoint-model calibration only" when it was not available or failed. Only then, or if an
overlay's lines are visibly off, place the landmarks yourself (about 20 s per corner). Clicks win
over the automatic calibration in their shot:

```bash
py -m setpiece.calib.click data/clips/2025-12-13_ARS_WOL_04.mp4   # --goal L for the left goal
```

Pick a wide frame of the setup (A/D step frames). Then click each landmark circled in the mini
pitch, bottom left, and press N to skip any you can't see. After four clicks the fitted lines
are drawn, snapped to the paint. If they sit on the markings, press S. The clicks go to
`data/labels/{corner_id}.calib.json` (small, committed). From that one frame the camera is
followed through the whole shot, and other wide shots of the same camera in the clip are
picked up automatically. Then run `py -m setpiece.batch` again: corners whose calibration
is newer than their tracks are redone.

## 5. Verify in the labeller

```bash
py -m streamlit run apps/labeler.py
```

Name the key players, merge split tracks, check the kick frame, confirm delivery, target zone
and first contact, then save. Verified records go to `data/corners/`, and only those feed the
playbook and prediction stages.

## How many?

- 20–30 corners: enough to check the pipeline and retune the reading rules.
- About 150+ corners (roughly a season): a first meaningful playbook.
- Several seasons: prediction worth trusting. Season and Jover era are stored on every corner.
