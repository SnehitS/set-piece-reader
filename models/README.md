# Model weights

Weights are not committed (only this README is). The vision pipeline
(`python -m setpiece.vision.pipeline`) expects these files, as set in `configs/vision.yaml`:

| File | What | Required |
|---|---|---|
| `models/football-player-detection.pt` | YOLOv8 detector, classes `ball`, `goalkeeper`, `player`, `referee` | yes |
| `models/football-pitch-detection.pt` | YOLOv8-pose pitch model, 32 keypoints (Roboflow `SoccerPitchConfiguration` order) | yes |
| `models/football-ball-detection.pt` | YOLOv8 high-resolution ball detector (used with tiled inference) | optional |

## Where to get them

They are the pretrained models from the Roboflow `sports` repository
(https://github.com/roboflow/sports, `examples/soccer`). Its `setup.sh` downloads them with `gdown`
from Google Drive. From the repo root:

```bash
python -m uv pip install gdown
cd models
# The Google Drive file ids are listed in roboflow/sports examples/soccer/setup.sh; check there
# for the current ids if these stop working.
python -m gdown -O football-ball-detection.pt   "https://drive.google.com/uc?id=1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V"
python -m gdown -O football-player-detection.pt "https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q"
python -m gdown -O football-pitch-detection.pt  "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf"
```

If the ids have changed, open `examples/soccer/setup.sh` in the sports repo and copy the new ones,
or train your own with the Roboflow Universe datasets `football-players-detection`,
`football-ball-detection` and `football-field-detection` (keep the same 32-keypoint order).

The keypoint model must use the 32-point order documented in `src/setpiece/calib/homography.py`.
If your detector uses different class names, map them in `configs/vision.yaml` (`detector.class_names`).
