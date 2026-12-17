# Model weights

Weights are not committed (only this README is). The vision pipeline
(`python -m setpiece.vision.pipeline`) expects these files, as set in `configs/vision.yaml`:

| File | What | Required |
|---|---|---|
| `models/football-player-detection.pt` | YOLOv8 detector, classes `ball`, `goalkeeper`, `player`, `referee` | yes |
| `models/football-pitch-detection.pt` | YOLOv8-pose pitch model, 32 keypoints (Roboflow `SoccerPitchConfiguration` order) | yes |
| `models/football-ball-detection.pt` | YOLOv8 high-resolution ball detector (used with tiled inference) | optional |
| `models/pnlcalib/` | PnLCalib camera calibration (code + `SV_kp` + `SV_lines`), used by `calib/auto.py` | recommended: without it every clip needs click-to-calibrate |
| `models/yolo26x.pt` | Ultralytics YOLO26x, COCO classes (only `person` is used, `vision/people.py`) | recommended: without it the keeper, the taker and hidden players are often missed |

## Where to get them

`yolo26x.pt` is an Ultralytics release asset (AGPL-3.0):
https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt

The football models:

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

## Automatic calibration: PnLCalib

`calib/auto.py` calibrates the camera with PnLCalib (https://github.com/mguti97/PnLCalib,
SoccerNet-trained keypoint and line HRNets). The code is GPL-2.0 and the weights CC BY 4.0, so
neither is vendored: both live under `models/pnlcalib/` (gitignored) and are loaded at runtime.
From the repo root (about 560 MB):

```bash
mkdir -p models/pnlcalib && cd models/pnlcalib
curl -L -o repo.zip https://github.com/mguti97/PnLCalib/archive/refs/heads/main.zip && unzip -q repo.zip
curl -L -o SV_kp    https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp
curl -L -o SV_lines https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines
```

Expected layout: `models/pnlcalib/PnLCalib-main/{model,utils,config}`, `models/pnlcalib/SV_kp`,
`models/pnlcalib/SV_lines`. Its extra Python deps (`shapely`, `lsq-ellipse`) are in the
`vision` extra.
