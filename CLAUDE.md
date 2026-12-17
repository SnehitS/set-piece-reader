# Set Piece Reader — Project Guide

> Read this file at the start of every session. It is the plan, the conventions, and the research basis for this project.
> Update the **Status** section at the bottom whenever a phase moves forward.

## 1. Vision

Turn broadcast video of corner kicks into a **2D top-down reconstruction** (who stands where, who moves where), build a **team playbook** of corner routines from those reconstructions, and **predict** what a team will do on its next corner based on the setup before the kick.

First team: **Arsenal** (the strongest corner team in the world right now, with a dedicated set-piece coach, Nicolas Jover, and a record-setting number of Premier League corner goals in 2025/26).

### Scope rule: Arteta's Arsenal only
Tactics change with the coach, so **every corner used for reading, the playbook and prediction must come from Arsenal matches under Mikel Arteta** (appointed 20 Dec 2019; first match in charge 26 Dec 2019 vs Bournemouth). Enforced in code by `setpiece.scope` (`ARTETA_START = 2019-12-20`): loaders reject any match before that date or for another team.
- No pre-Arteta Arsenal corners (Emery, Wenger), no other teams' corners as training data for tactics.
- Public/other-team data may only be used for **generic vision models** (detecting players, the ball and pitch markings), never for learning corner tactics.
- Within the Arteta era, store `season` and set-piece-coach era (Jover joined July 2021) on every corner so we can weight recent seasons or split eras if routines shift.
- Also include Arsenal's **defending** corners only from Arteta matches (Phase 6).

The questions the system should answer for any corner:

| Question | Example output |
|---|---|
| Who is taking it? | Rice (L-foot side), Saka (R-foot side) |
| Which side? | Left / right corner (relative to the attacking team) |
| What kind of delivery? | Inswinger / outswinger / driven / short |
| Short or delivered? | P(short) = 0.12 |
| Where is the ball going? | Zone probabilities: near post 0.18, GK area 0.41, far post 0.22, penalty spot 0.09, edge of box 0.05, short 0.05 |
| Who is the target? | P(first contact): Gabriel 0.31, Saliba 0.22, ... |
| What are the runs? | Screen on GK, near-post flick run, far-post peel, decoy, edge-of-box recycler |
| Which routine is this? | "Routine A3: GK crowd + far post Gabriel" (from the learned playbook) |
| What is the defence doing? | Zonal count, man-markers, post players |

This mirrors the NFL project the idea came from: video → positions → playbook → play prediction. The soccer version is harder in one way (no fixed formations, fewer repetitions) and easier in another (corners are a dead-ball restart with a clear start frame and a mostly fixed camera).

---

## 2. Key research this project builds on

Read these before designing each stage. They are the closest prior work.

- **TacticAI** (Google DeepMind and Liverpool FC, *Nature Communications* 2024). Represents each corner as a graph (players = nodes), uses a GNN to predict **who receives the ball** and **whether a shot follows**, and enforces **reflection symmetry** (left and right corners treated as mirror images). This is the blueprint for the prediction model. Note their point: data is scarce (around 10 corners per match).
  - https://www.nature.com/articles/s41467-024-45965-x
  - https://arxiv.org/abs/2310.10553
- **"Routine Inspection: A Playbook for Corner Kicks"** (Shaw and Gopaladesikan, MIT Sloan Sports Analytics 2020). Uses tracking data to classify attacking players' runs into a vocabulary of run types, then clusters run combinations into **routines**, giving a team-specific corner playbook. This is the blueprint for the playbook stage.
- **SoccerNet Game State Reconstruction (GSR)** (CVPRW 2024 plus the 2025 challenge). The benchmark task of turning broadcast video into a 2D minimap with player identities, roles and teams. Its baseline pipeline (detection → tracking → re-ID → team → jersey number → pitch calibration) is the blueprint for the vision stage.
  - https://arxiv.org/abs/2404.11335
  - https://arxiv.org/html/2504.06357v1 (a state-of-the-art GSR pipeline)
- **Roboflow `sports` repository and tutorials.** Practical code for soccer player/ball detection, the 32-keypoint pitch model, homography (`ViewTransformer`), team classification (SigLIP + UMAP + KMeans) and radar rendering. This is the fastest route to a working v0.
  - https://github.com/roboflow/sports
  - https://blog.roboflow.com/camera-calibration-sports-computer-vision/
- **Graph RL for corners** (arXiv 2026). Optimises attacking positions using a GNN shot-probability reward. Useful later, not for v1.

---

## 3. System architecture

```
 ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌─────────────┐   ┌──────────────┐   ┌─────────────┐
 │ 1. Corner   │ → │ 2. Detect &  │ → │ 3. Pitch     │ → │ 4. Identity │ → │ 5. Corner    │ → │ 6. Playbook │
 │ clip ingest │   │ track        │   │ calibration  │   │ & roles     │   │ features     │   │ & prediction│
 └─────────────┘   └──────────────┘   └──────────────┘   └─────────────┘   └──────────────┘   └─────────────┘
   video + event      players, GK,      homography →        team, jersey,      taker, side,       clustering,
   timestamps         ref, ball         pitch metres        player name        swing, runs,       GNN / GBM,
                      (YOLO + tracker)                                         target zone        UI
```

Every stage writes its output to disk as plain files (Parquet/JSON) so later stages can be re-run without redoing vision work.

### Stage 1: Corner clip ingest
- **Input:** match video the user has the right to use (own recordings or licensed footage). **Never commit video to git.**
- **Finding the corners:**
  1. Manual timestamps CSV to start with: `data/meta/corners_index.csv` (columns: match_id, corner_no, half, video_time, video_file, side, taker, taker_foot, minute, notes). See `data/meta/corners_index.example.csv`; validate with `python -m setpiece.cli check-index <path>` (rejects non-Arteta matches).
  2. **Automatic (`ingest/find_corners.py`):** ESPN corner minutes → video intervals via the scoreboard clock (`ingest/clock.py`, OCR) → kick candidates from the flag watch at 5 fps → keep those with a crowd in the box and at the goal (≥ 10 in the box, ≥ 5 within 8 m of the goal line: excludes open play and free kicks) → match corners to kicks in order of play. Writes time, side and score to the index. Feed minutes are when a corner is *awarded*; the kick can be over a minute later. Broadcasts may keep the live clock on during replays.
  3. Later, if needed: the SoccerNet action-spotting model, which has a `Corner` class.
- **Clip window:** from about 8 s before the kick (setup) to about 6 s after (delivery and first contact). Store as `data/clips/{match_id}_{corner_no}.mp4`.
- **Shot filtering:** broadcasts cut to close-ups of the taker and to replays. Keep only the **main wide camera** frames. Use a simple shot-boundary detector (frame-difference histogram, or PySceneDetect), then a classifier for wide versus close-up (enough visible pitch keypoints counts as wide).

### Stage 2: Detection and tracking
- **Detector:** Ultralytics YOLO (v8/v11), fine-tuned on Roboflow's soccer dataset. Classes: `player`, `goalkeeper`, `referee`, `ball`.
- **People at a corner (`vision/people.py`):** the soccer detector misses about a quarter of them (keeper, taker, hidden players). A general person detector (YOLO26x) looks at the whole frame and, zoomed in, at the goal mouth and flags; the calibration drops everybody off the pitch. The soccer detector still names referees and keepers. Hidden feet are placed from head height.
- **Ball:** the hardest object (small, blurred, occluded in the box). Use a separate high-resolution ball model with SAHI-style tiled inference, plus trajectory interpolation. Ball tracking matters most for **delivery type and landing zone**.
- **Tracker:** `vision/track.track_people` (calibrated clips): follows heads, camera motion removed, never joins different shirts. ByteTrack is the fallback without calibration. The box is crowded, so expect ID switches. Use re-ID embeddings and short-gap interpolation.
- **Kick frame (`vision/kickwatch.py`, "flag watch"):** the ball model misses the ball at the flag (small, beside the pole, yellow winter ball), so the kick is read from the pitch itself: top-down patch around the flag per frame, kick = the frame where the most pixels vanish together and leave grass, with peaks near the index time preferred. Runs per camera shot. The ball track is the fallback; `attrs["kick_source"]` says which was used.
- **Ball in flight (`vision/flight.py`, `vision/ball_flight.py`):** a second pass after tracking. Small moving things are the candidates; one 3D path from the flag (gravity, drag, spin) is fitted through them with the full camera (`calib/camera.py`). It ends at the player or goal frame that best explains the end and the turn after it. Ball rows from kick to touch become that path (with height `z`); `attrs["flight"]` holds the touch. One camera gives poor depth: trust the place and swing more than the launch speed or the exact toucher. No flight found = old ball detections.
- **Still false balls** (spare balls, the penalty spot) are dropped everywhere except at the flags. Swing and first contact are only read where the ball was really seen (not interpolated), otherwise left empty.
- **Fragments** of one player (ID switches) are joined after team assignment (`vision/track.stitch_tracks`).
- **Output:** `tracks.parquet`: `schema.TRACK_COLUMNS` plus conf, interpolated, people's boxes (`box_x1`..`box_y2`, clip pixels) and ball height `z`.

### Stage 3: Pitch calibration (image → pitch metres)
- 32-keypoint pitch model (Roboflow) → `cv2.findHomography` with RANSAC per frame → smooth the homography over time.
- Project each player's **bottom-centre of bbox** (feet) to pitch coordinates.
- Corner views usually show the penalty box clearly (good keypoints: 6-yard box, penalty box, penalty spot, goal line). If a frame has fewer than 4 reliable keypoints, carry the last good homography forward.
- Validate with re-projection error, and visually by overlaying projected pitch lines on the frame.
- **Automatic calibration (`calib/auto.py`, default):** PnLCalib (SoccerNet keypoint + line HRNets → full camera) on a few frames of every wide shot → homography snapped to the painted lines → best frame per shot becomes a seed (accepted only if ≥ 80% of line samples agree, median ≤ 1.5 px) → camera followed through the shot as below. The line fit can't tell the pitch's ends apart (markings are symmetric); the camera position decides it (main camera behind the near touchline, y < 0). Weights and GPL code live in `models/pnlcalib/` (gitignored, see `models/README.md`). The 32-keypoint model is only a last resort.
- **Click-to-calibrate (`calib/manual.py`, `calib/lines.py`, `calib/click.py`)**: the Roboflow keypoint model fails on the high Premier League corner camera. Now only a fallback for shots PnLCalib cannot calibrate (hand anchors win in their shot): 4+ named landmarks clicked on one frame (`data/labels/{clip}.calib.json`) → homography snapped to the painted lines (robust fit to the line centrelines) → camera followed through the shot with optical flow + per-frame line refinement → other wide shots of the clip picked up automatically by snapping the nearest calibration onto their lines (accepted only if ≥ 80% of line samples agree). The pipeline uses the calibration file whenever it exists.

### Stage 4: Team, identity and roles
- **Team:** shirt-colour (HSV histogram) KMeans (k=2) is the default; SigLIP crop embeddings → UMAP → KMeans is available (`team.method: siglip` in `configs/vision.yaml`). On the sample clips colour was as good or better and cheaper. Re-compare on Arsenal clips. GKs and referees are separated by detector class; a GK the detector calls a player is found by his kit (`team.find_goalkeepers`: the player in the goal mouth whose shirt is mostly in colours neither team wears).
- **Attacking team:** whichever team has a player at the corner arc at kick time.
- **Jersey number:** hard from broadcast (backs turned, small, blurred). Plan:
  1. v0: **semi-manual tagging tool.** Click a track and assign a player from the match lineup. About 2 min per corner, and it gives labelled data.
  2. v1: jersey OCR (PARSeq or a SoccerNet jersey-number model) with voting across all frames in a track.
  3. Priors: known takers, height and position clusters (e.g. Gabriel and Saliba nearly always attack the GK/far-post area).
- **Lineups:** per-match squad lists in `data/meta/lineups/{match_id}.json`.

### Stage 5: Corner feature extraction (the "reading" part)
Computed from 2D tracks plus metadata. Defined per corner in a canonical frame (see Section 4).

**Pre-kick (setup) features, from the last clean frame before the taker's strike:**
- Taker identity and footedness; corner side (L/R).
- **Expected swing** = f(side, taker's foot): a right-footer from the left corner = inswinger; a right-footer from the right corner = outswinger.
- Position of every attacker and defender (x, y), plus distance to the GK, near post, far post and penalty spot.
- Counts: attackers in the 6-yard box, in the penalty box, at the edge of the box, and short (near the taker).
- **GK crowding:** number of attackers within 2 m of the GK (an Arsenal signature).
- Defensive scheme: count of zonal defenders (static, in a line on the 6-yard box) versus man-markers (tight to an attacker), post players.
- Match context: score, minute, home/away, opponent.

**Post-kick (outcome) features, from tracks after the strike:**
- **Delivery type:**
  - Short: first contact lands in the `SHORT` zone (near side, within 25 m of the flag, outside the box), or the ball travels < 20 m to an attacker. Thresholds live in `features/delivery.py: DELIVERY_THRESHOLDS`.
  - Inswing / outswing: sign of the ball path's curvature relative to goal (pitch-space trajectory). Confirm with the expected swing.
  - Driven / floated: ball speed and apex (rough, from the image-space arc).
- **Target zone:** where the ball is first contacted, or where it lands. Zones (canonical frame):
  `SHORT`, `NEAR_POST`, `GK_AREA` (central 6-yard), `FAR_POST`, `PEN_SPOT`, `EDGE_BOX`, `BEYOND_FAR` (over everyone).
- **First contact:** from the fitted flight if there is one, else the nearest player to the ball at the contact frame (attacker / defender / GK) plus identity. The player is named only if he holds 35% of the weight, the team only at 50%; `woodwork` = it hit the goal frame first.
- **Runs:** each attacker's displacement vector from setup to contact, classified into a run vocabulary:
  `NEAR_POST_RUN`, `FAR_POST_RUN`, `GK_SCREEN` (static blocker on the keeper), `BLOCKER` (screens a marker), `CENTRAL_ATTACK`, `PEEL_OFF` (moves away from the crowd), `EDGE_RECYCLE` (waits at the edge of the box), `SHORT_OPTION`, `DECOY`.
  Start rule-based (direction plus start and end zones), then refine with clustering as in Shaw and Gopaladesikan.
- **Result:** shot (Y/N), goal, xG if available, cleared, second ball won.

**Per-corner record (`data/corners/{corner_id}.json`):**
```json
{
  "corner_id": "2025-11-23_ARS_TOT_03",
  "team": "ARS", "opponent": "TOT", "minute": 34, "score_state": 0,
  "side": "L", "taker": "Rice", "taker_foot": "R",
  "expected_swing": "in", "observed_swing": "in", "delivery": "INSWING",
  "setup": {"attackers": [{"name": "Gabriel", "x": 99.1, "y": 30.2}], "defenders": [], "gk": {"x": 104.0, "y": 34.0}},
  "runs": [{"name": "Gabriel", "type": "FAR_POST_RUN", "start": [99.1, 30.2], "end": [101.5, 37.9]}],
  "target_zone": "GK_AREA",
  "first_contact": {"team": "ARS", "name": "Saliba"},
  "outcome": {"shot": true, "goal": false, "xg": 0.11},
  "routine_id": null,
  "quality": {"wide_frames": 0.82, "mean_reproj_px": 3.1, "manual_ids": true}
}
```

### Stage 6: Playbook and prediction

**Playbook (unsupervised):**
1. Canonicalise (mirror all corners to one side).
2. Solve the **player permutation problem**: players are unordered. Assign attackers to roles with Hungarian matching against role templates (as in Bialkowski et al., role-based alignment), or compare corners with an optimal-transport distance between setups.
3. Feature vector per corner = role-aligned setup positions + run types + delivery zone.
4. Cluster (hierarchical / GMM / HDBSCAN). Each cluster = a **routine**. Review clusters manually and name them.
5. Output a playbook page per routine: average setup diagram (mplsoccer), arrows for the typical runs, frequency, who is the usual target, success rate (shots/goals per corner), and example clips.

**Prediction (supervised, from setup only, before the kick):**
- Targets: `P(short)`, `P(delivery type)`, `P(target zone)`, `P(first-contact player)`, `P(routine)`, `P(shot)`.
- **v1 baseline:** gradient boosting (LightGBM) on the hand-crafted setup features. Interpretable and fine with small data.
- **v2:** TacticAI-style GNN (PyTorch Geometric): nodes = 22 players + ball (features: x, y, team, role, height if known, is_taker), edges fully connected, D2 symmetry augmentation (horizontal reflection). Trained on Arteta-era Arsenal corners only; small-data tricks: mirror augmentation, shared weights across nodes, strong regularisation, and recency weighting across seasons.
- **Data scarcity:** Arsenal earn around 6–7 corners per match, so roughly 250 per Premier League season and more with cups and European games. Plan for **all Arteta seasons (2019/20 onward)**, mirror augmentation, and recency weighting (no other teams, see Scope rule). Always report calibration (reliability plots, Brier score) along with accuracy. With this sample size, honest uncertainty matters more than a high accuracy number.
- **"Predict all the possible plays":** the output is a ranked distribution over routines and zones, not one answer. The UI shows the top-k with probabilities.

---

## 4. Conventions

- **Pitch coordinates:** metres, pitch 105 × 68. Origin at the bottom-left corner. **The attacking team always attacks toward x = 105.** Goal centre = (105, 34).
- **Canonical corner side:** after normalising direction, mirror y (`y → 68 − y`) so **every corner is taken from the y = 0 corner flag**. Keep the original `side` field. This is the reflection symmetry from TacticAI.
- **Zones** are defined in `src/setpiece/features/zones.py` in canonical coordinates, and only there.
- **Frame rate:** resample all clips to 25 fps.
- **IDs:** `match_id = YYYY-MM-DD_HOME_AWAY`, `corner_id = {match_id}_{NN}`.
- **Pitch keypoints:** the 32-point layout in `calib/homography.py` follows the Roboflow `sports` ordering, re-expressed in our metres (105 x 68). The near touchline seen from the main camera is y = 0. The full index table is in that module's docstring.
- **Kick frame** (`t=0`) is the frame where the ball first moves from the corner arc. All times are relative to it.
- Never commit `data/raw`, `data/clips`, model weights or any video. They are covered by `.gitignore`.

---

## 5. Tech stack

- Python 3.12, managed with **uv** (`pyproject.toml`). On this machine uv is not on PATH: run it as `python -m uv` (e.g. `python -m uv sync`, `python -m uv run pytest`).
- Optional dependency groups: `vision`, `ml`, `app` (`python -m uv sync --extra vision`).
- Vision: `ultralytics`, `supervision`, `opencv-python`, `roboflow/sports`, `transformers` (SigLIP), `umap-learn`, `scenedetect`.
- Data: `pandas`, `pyarrow`, `kloppy` (standardises event and tracking formats), `statsbombpy`.
- Viz: `mplsoccer`, `matplotlib`.
- ML: `scikit-learn`, `lightgbm`, `torch`, `torch_geometric`, `hdbscan`.
- App: `streamlit` for the labelling tool and the playbook/prediction UI.
- Hardware: Windows 11, NVIDIA RTX 5070 Laptop GPU (Blackwell). Needs a PyTorch build for CUDA 12.8+ (`cu128` wheels); check `torch.cuda.is_available()` before running detection. CPU will work for clips but is slow.

### Planned layout
```
set-piece-reader/
├── CLAUDE.md
├── pyproject.toml
├── configs/                 # model paths, zone defs, thresholds (YAML)
├── data/                    # gitignored except data/meta
│   ├── raw/                 # full match videos (never committed)
│   ├── clips/               # cut corner clips
│   ├── tracks/              # stage 2–4 outputs per clip (parquet)
│   ├── corners/             # stage 5 per-corner JSON
│   ├── labels/              # labeller edit logs (*.edits.json are committed)
│   ├── synthetic/           # generated test corners (source="synthetic")
│   ├── public/              # downloaded open datasets / sample clips (vision testing only)
│   └── meta/                # lineups, player info (footedness, height), corners_index.csv
├── models/                  # weights (gitignored)
├── src/setpiece/
│   ├── ingest/              # clip cutting, shot-boundary, wide-view filter
│   ├── vision/              # detect, track, ball, team, jersey
│   ├── calib/               # pitch keypoints, homography, smoothing
│   ├── features/            # zones, taker, swing, runs, defence scheme
│   ├── playbook/            # alignment, clustering, routine reports
│   ├── predict/             # baseline GBM, GNN, evaluation
│   └── viz/                 # 2D radar, animated replays, playbook diagrams
├── apps/
│   ├── labeler.py           # streamlit: fix IDs, mark kick frame, verify zones
│   └── dashboard.py         # streamlit: playbook, corner explorer, prediction, model quality
├── scripts/                 # one-off tools (make_synthetic_season.py)
├── outputs/                 # gitignored: overlays, playbook reports, smoke tests
├── notebooks/
└── tests/
```

---

## 6. Data sources

| Source | What it gives | Use |
|---|---|---|
| Match video (own or licensed) | Raw input for the vision pipeline | Arsenal corners |
| **StatsBomb Open Data** (github.com/statsbomb/open-data) | Free event data; **360 freeze frames** (positions of visible players at each event) for some competitions (e.g. recent Euros and World Cups); full-season event data for some older league seasons | Not used for tactics (no Arteta Arsenal 360 data). Format reference only |
| **PFF FC World Cup 2022** (public release) | Full broadcast tracking + events for every WC 2022 match | Not used for tactics. Optional: sanity-test the feature code on true tracking |
| **SkillCorner open data** | Broadcast tracking for a handful of matches | Testing the pipeline against tracking derived from broadcast |
| **Metrica Sports sample data** | Full tracking + events for sample matches | Unit tests and prototyping |
| **SoccerNet** (GSR, calibration, action spotting, jersey) | Labelled broadcast data and models | Training and benchmarking the vision stages; corner timestamps |
| **Roboflow Universe** football datasets | Player, ball and pitch-keypoint labels | Fine-tuning detectors |
| Public analysis (The Analyst, club and league sites) | Takers, tendencies, totals | Sanity-checking our numbers; priors |

Key insight: **the vision pipeline and the analysis pipeline can be built in parallel.** The feature, playbook and prediction code is developed against hand-built/synthetic corners in the canonical schema while the vision stage matures. Vision then becomes "produce data in the same format." All real corner data is Arteta-era Arsenal (see Scope rule).

---

## 7. Roadmap

### Phase 0: Setup
- [x] `uv init`, dependencies, `.gitignore` (data, models, video), basic package skeleton.
- [x] Coordinate and zone conventions coded in `pitch.py` and `features/zones.py` with tests.

### Phase 1: Corner reading engine (no vision yet)
- [x] Per-corner schema + Arteta scope guard.
- [x] Feature extraction (side, swing, zones, first contact, counts, runs, defence scheme) tested on synthetic corners.
- [x] 2D corner viz with mplsoccer.
- [x] Manual-entry path: corners index CSV for Arteta-era matches.
- **Exit:** synthetic and hand-entered corners render as 2D diagrams with correct features.

### Phase 2: Vision v0 on Arsenal clips
- [ ] Collect 20–30 Arsenal corner clips + timestamps.
- [x] Wide-shot filter → YOLO detection → ByteTrack → pitch keypoints → homography → 2D radar video. *(built; validated on synthetic/sample data only)*
- [x] Streamlit labeller to fix IDs, mark the kick frame and confirm delivery zone. *(built; validated on synthetic/sample data only)*
- **Exit:** a clip goes in and a 2D animated replay comes out, with re-projection error < ~1 m in the box for most frames.

### Phase 3: Reading the corner
- [x] Ball tracking + delivery classification (short / in / out). *(built; validated on synthetic/sample data only)*
- [x] Run classification (rule-based v1). *(built; validated on synthetic/sample data only)*
- [x] Defensive scheme estimation. *(built; validated on synthetic/sample data only)*
- **Exit:** auto-generated JSON matches manual labels on ≥ 80% of fields on a held-out set.

### Phase 4: Arsenal playbook
- [ ] Scale to 1–2+ seasons of Arsenal corners.
- [x] Role alignment + clustering → named routines. *(built; validated on synthetic/sample data only)*
- [x] Playbook report (per routine: diagram, frequency, targets, success). *(built; validated on synthetic/sample data only)*

### Phase 5: Prediction
- [x] LightGBM baseline from setup features (leave-one-match-out CV). *(built; validated on synthetic/sample data only)*
- [ ] GNN (TacticAI-style) trained on Arteta-era Arsenal corners only.
- [x] Dashboard: load a setup frame → ranked routines, zones, targets. *(built; validated on synthetic data only)*
- **Exit:** beats simple baselines (taker's historical zone frequency) on log-loss, with good calibration.

### Phase 6: Generalise
- [ ] Opponent-specific predictions; Arsenal's defensive corners (Arteta era only).

---

## 8. Known hard problems (expect these)

1. **Broadcast cuts and replays.** Many corners have only a few seconds of usable wide shot. Detect and use only those frames. Store a quality score per corner.
2. **Occlusion in the box.** 15+ players packed together. Expect ID switches. Use the tagging tool and re-ID, and rely on the setup frame, which is the cleanest moment.
3. **Off-screen players.** The wide shot may not show the edge of the box or the short option. Mark them as `unknown`, never `absent`.
4. **Ball in the air.** Image-to-pitch homography is only valid on the ground. A ball in flight projects to the wrong place. Use **first contact location** (feet/head of the contacting player) as the target zone, and use the image-space trajectory only for swing direction.
5. **Small sample size.** Use mirroring, recency weighting, simple models first, and leave-one-match-out validation (never random splits: corners in the same match are correlated).
6. **Squad changes.** Takers and targets change between seasons. Store player identity, and also store **role** (e.g. "primary aerial target") so models generalise across personnel changes.
7. **Legal.** Use footage the user has rights to, keep it local, and never redistribute clips. Publish only derived 2D data and diagrams.

---

## 8b. Command reference

All commands run from the repo root with the project venv (`.venv/Scripts/python.exe`, shown as `py`).

| Step | Command |
|---|---|
| Install everything | `python -m uv sync --extra vision --extra ml --extra app --group dev` |
| Tests | `py -m pytest -q` |
| Find corners in a video | `py scripts/fetch_espn_corners.py <ESPN event id>` then `py -m setpiece.ingest.find_corners data/raw/X.mp4 --match-id ID --write` (fills the index) |
| Check the corners index | `py -m setpiece.cli check-index data/meta/corners_index.csv` |
| Cut a corner clip | `setpiece.ingest.clips.cut_corner_clip(video, t_seconds, out)` |
| Everything for new corners | `py -m setpiece.batch` (index → clips → tracks → overlay stills → drafts in `data/corners_auto/`). See `docs/DATA_COLLECTION.md` |
| Clip → tracks | `py -m setpiece.vision.pipeline data/clips/X.mp4 --out data/tracks/X.parquet` (side/direction inferred unless given) |
| Click-to-calibrate a clip (only if automatic calibration fails) | `py -m setpiece.calib.click data/clips/X.mp4 [--goal L]` (writes `data/labels/X.calib.json`; pipeline and batch pick it up) |
| Score vision against hand labels | `py -m setpiece.vision.evaluate [--tracks DIR]` (labels: `data/labels/kick_frames.json`) |
| Calibration check | `py -m setpiece.viz.overlay data/clips/X.mp4 data/tracks/X.parquet --side L --attacking-right --out outputs/X_overlay.mp4 --frame 100 --still outputs/X.jpg` |
| Dashboard | `py -m streamlit run apps/dashboard.py` (synthetic demo when `data/corners` is empty) |
| Label / verify | `py -m streamlit run apps/labeler.py` (demo mode works with no data) |
| Draw a corner | `py -m setpiece.cli plot-corner data/corners/X.json out.png --true-side` |
| Animate tracks | `py -m setpiece.cli animate data/tracks/X.parquet out.gif` |
| Synthetic season | `py scripts/make_synthetic_season.py --n 200 --out data/synthetic/corners` |
| Playbook | `py -m setpiece.playbook.cli build data/corners outputs/playbook` |
| Prediction | `py -m setpiece.predict.cli evaluate data/corners [--routine-source fold (default) or stored]` / `train` / `predict model.pkl X.json` (roles and routines are refitted inside every training fold) |

Real and synthetic corners never mix: every record has `source`, and loaders refuse a mix (`schema.check_sources`).

---

## 9. Working rules for Claude in this repo

- Follow the conventions in Section 4. If a change needs a new convention, add it here first.
- Each stage reads and writes files on disk. Don't couple stages in memory.
- Visual sanity checks matter more than metrics early on. When changing vision or calibration code, render an overlay/radar frame and look at it.
- Add a test for every feature-extraction rule (zones, swing, short-corner logic) using hand-built toy setups.
- Keep this file current: tick roadmap boxes and update Status.

---

## 10. Status

- **2026-12-11:** Research done, guide written.
- **2026-12-11:** Phase 0 and Phase 1 done; Phase 2 code written but not yet run on real video.
  - Built: conventions, scope guard, schema, reading engine (`features/`), synthetic corner generator, 2D diagrams and replays, corners index, CLI, vision pipeline (clip → tracks) on CUDA. 124 tests pass.
  - Rule thresholds are tuned **only on synthetic corners**. Expect to retune them on real tracks.
- **2026-12-12:** Every stage's code exists end to end; **no real Arsenal corner has been processed yet.**
  - Weights downloaded to `models/`. The vision pipeline ran on a public Bundesliga sample clip (vision test only): 8 s of 1080p in about 1m44s on the RTX 5070, reprojection error 3.5 px, ball found in every test frame. The overlay shows lines and players landing correctly; penalty-box lines on the far side of the frame drift by a few metres.
  - Built: labeller app (edit logs replay after vision re-runs), playbook (role alignment + clustering + report), prediction (LightGBM/logistic + leave-one-match-out CV + leakage guard), calibration overlay, `source` field that keeps real and synthetic apart. 167 tests pass.
  - Synthetic results are **inflated**: synthetic routines use fixed templates, so setups give the routine away. Don't read anything into those scores.
  - **Next (needs the user):** 20–30 Arteta-era Arsenal corner clips plus `data/meta/corners_index.csv`. Then: cut clips → pipeline → overlay check → label in the app → retune reading thresholds on real tracks → playbook → prediction.
- **2026-12-12 (later):** Added the batch runner (`py -m setpiece.batch`), automatic inference of side and direction, the dashboard (`apps/dashboard.py`) and `docs/DATA_COLLECTION.md`.
  - Synthetic corners now take `variation` (0 = old easy templates; 1.0 = realistic, the default for the season script and the dashboard demo): jittered setups, shuffled roles, 30% disguised setups, defenders winning about 23% of first contacts, mis-hit deliveries, off-screen players.
  - Results on 200 corners at variation 1.0, leave-one-match-out:
    - playbook ARI 0.58
    - target zone top-1 0.43 vs 0.25 baseline
    - routine top-1 0.56 vs 0.36
    - first contact barely above baseline
    - short corners still near-trivial to predict
  - The reading engine stays at about 95% (zone and first contact) on messy synthetic corners.
  - **Next (no user input needed):** fit routine clusters inside each CV fold (removes slight routine-label leakage), player *roles* in the schema so predictions survive squad changes, SigLIP team classifier, jersey OCR, better far-box calibration (SoccerNet camera models), TacticAI-style GNN once real data exists.
- **2026-12-12 (roles + fold-fitted labels):** Player **roles** added (Known hard problem 6). `PlayerPos` / `Run` / `Contact` have an optional `role` (old JSON still loads). Roles come from the role templates (`playbook.align.role_names`: functional names such as `FAR_POST_TARGET`, `GK_SCREEN_2`, `EDGE`, plus `TAKER` / `EXTRA`), written by `playbook.roles.assign_roles` from **setup positions only**, so setup roles are pre-kick features. The playbook report writes roles into `records/*.json`. New prediction target `first_contact_role`, plus role features (`near_*_role`, `n_att_extra`).
  - No more label leakage in CV: `predict.folds.fit_fold` fits the role templates and routine clusters on each training fold only. Held-out corners are mapped with `RoleAlignment.transform` and `PlaybookClusters.assign` (nearest centroid). `routine_source="stored"` keeps human-named routine ids. The dashboard's leave-match-out predictor does the same.
  - Synthetic results, 200 corners, variation 1.0, leave-one-match-out, lgbm vs global baseline: first contact by **name** top-1 0.24 vs 0.23 (log-loss skill 0.04); by **role** top-1 0.38 vs 0.23 (skill 0.18). Routine top-1 0.45 vs 0.24; target zone 0.41 vs 0.25. The role is far more predictable than the name. These are still synthetic numbers.
- **2026-12-13: first real Arsenal corner processed** (Arsenal v Wolves, 13 Dec 2025, 37' corner, from a 1080p NBC highlights package the user supplied; `data/clips/2025-12-13_ARS_WOL_04.mp4`).
  - 360p highlights are unusable: calibration fails and the ball is not found. Use 720p+, ideally 1080p.
  - The Roboflow pitch-keypoint model **fails on this camera angle** (keypoints land in the wrong places, so there is no homography). Built click-to-calibrate (see Stage 3). With 7 clicks on one frame: lines sit on the paint across the whole clip (line-fit median 0.8 px), 78% of frames usable (setup shot plus an earlier shot picked up automatically), players land on their feet, teams split correctly, side L / attacking right inferred correctly.
  - Spare balls: ball boys' balls behind the goal line were being tracked as the match ball. `vision.pipeline.select_ball` now drops still candidates off the pitch.
  - Still weak on this clip: the detector misses the taker against the advertising boards and the GK inside the crowded goal; the ball is missed at the flag (hidden by the taker) and in the air against the crowd, so the kick frame falls back to the clip default (correct here, since the clip is cut around the index time). The labeller fixes these by hand for now.
  - **Next:** process the other wide corners in this video (around 69' and 70'); get 720p+ footage for more matches; try the SoccerNet calibration models to remove the clicking.
- **2026-12-14: automatic calibration; 3 real corners.**
  - `calib/auto.py`: PnLCalib replaces the clicks (see Stage 3). On the hand-calibrated 37' Wolves corner it matches the clicks on every calibrated frame (box points: median 0.5 px apart, 95th percentile 4.8 px) and covers the same frames. The other two corners were calibrated with no clicks at all, with line-fit medians of 0.75–0.87 px.
  - Added the 33' (Rice, wide shot starts just after the kick) and 69' (Johnstone own goal) corners from the same NBC 1080p package. `data/meta/corners_index.csv` now has 3 rows; `py -m setpiece.batch` runs all three with no manual step (~3 min each on the RTX 5070).
  - **Highlights jump in time at cuts:** the shot before a corner can be a different minute (seen: 28' before the 33' corner, 57' before the 69'). The pipeline now keeps only the corner's own camera shot (`vision.pipeline.corner_shot`). If the kick is hidden by a cut, the first frame of the next wide shot (≤ 1 s later) stands for the setup. The kick is only searched within ±3 s of the index time (a false ball by the flag 4 s later had become the kick). `wide_frames` is now the share of the clip in that shot; the batch warns below 3 s of usable shot.
  - The only other 1080p footage is this one NBC package; the other six raw videos are 360p (unusable).
  - Drafts still need the labeller: the GK is missed in all three (crowded goal), the 37' draft has ID switches (16 "defenders"), and the swing read (OUTSWING for Rice's right foot from the left at 33') contradicts the expected inswinger. These are reading-engine thresholds, still tuned only on synthetic corners.
  - **Next:** 720p+ footage of more matches (the main blocker); label the 3 drafts in the labeller; start retuning the reading thresholds on real tracks (GK detection in the crowd, swing sign).
- **2026-12-15: hands-off from video to draft** (video + ESPN event id → corners found → clips → tracks → drafts). Only checked on the one Wolves video, which the thresholds were also tuned on: **not an independent validation**.
  - Corner finder: finds the 33', 37' and 69' corners with the right side, and rejects open play, a free kick (Rice, 65') and the replay of the 69' corner. The other 5 ESPN corners are reported as not found (believed not shown in the highlights).
  - Flag watch rewritten: kick within 0.1 s of the time read by eye on all 3 corners, from both the hand-made and the automatic index (6 clips).
  - Goalkeeper found by kit: in the setup of 4 of those 6 clips (missed in `_04` and `_23`, where he was not detected near the kick). At 33' his track jumps to a defender just after the kick, and an attacker is labelled goalkeeper for 2 frames later on.
  - Delivery is UNKNOWN on all 3: the ball is hardly ever detected in flight, and the reader now says so rather than guessing from false balls. Zone and first contact are therefore unreliable (the two clips of the same corner disagree at 33' and 69').
  - Setup counts are still off (6–12 defenders): players missed in the crowd, some on the wrong team, the taker often missed against the boards.
  - **Next:** ball in flight; people in the crowded goal (tiled / higher-resolution detection); taker and player identity (jersey OCR); looking up the ESPN event id. A second 1080p match is needed to validate any of this.
- **2026-12-17: people in the box and the ball in flight.** Same one Wolves match that everything is tuned on: **not an independent validation**.
  - Hand-labelled everybody at the kick on the 3 corners (`data/labels/kick_frames.json`). Found 47 -> 64 of 66, on the right team 43 -> 62; taker and keeper now right on all three (was none). With the linesman labelled too: 65 and 63 of 67. Feet of hidden players in the labels are themselves estimates.
  - Ball flight: path seen in 94-98% of the frames from kick to touch. All three read INSWING (was UNKNOWN). Touches agree with the video: 33' far post (player left open: Arsenal's 11 and a defender are too close to call), 37' Wolves defender at the near post, 69' onto the far post.
  - Costs about 5-6 min per clip on the RTX 5070 (was ~3).
  - **Still weak:** drafts list too many people (10-13 attackers, 13-15 defenders), because `features/setup.setup_positions` falls back to every track seen in the 2 s before the kick and so counts fragments twice; counts and defence scheme are unreliable until that is fixed. Far-post woodwork falls in zone `GK_AREA` (the zone edge is the post). No player names yet.
  - **Next:** a second 1080p Arteta-era match, ideally a full one; then the setup double counting, then shirt numbers (many are readable in the wide shot).
