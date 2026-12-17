"""Team assignment (CLAUDE.md stage 4).

Two interchangeable classifiers with the same fit(crops) / predict(crops) interface:

- `ColourTeamClassifier` (default, and the fallback): torso crop -> HSV colour histogram with
  grass pixels masked out -> KMeans(k=2) (scikit-learn if installed, else numpy).
- `SiglipTeamClassifier` (opt-in, `team.method: siglip`): SigLIP vision embeddings of player
  crops -> UMAP (3 dims) -> KMeans(k=2), as in Roboflow `sports` TeamClassifier. Needs
  `transformers` + `umap-learn`. On two public broadcast samples it matched colour on the easy
  clip and was slightly worse on the other (whole-box crops pick up the ad boards behind a
  player; torso crops are better), at ~4 ms/crop on a laptop RTX 5070, so colour stays default.

Then, for either method:
3. Majority vote per track -> cluster 0/1.
4. Attacking cluster = cluster of the player nearest the corner flag at the kick frame.
Goalkeepers are assigned by class and position, referees by class.
"""

from __future__ import annotations

import importlib.util
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from setpiece.ingest.shots import GRASS_HUE, GRASS_MIN_SAT
from setpiece.pitch import PITCH_LENGTH, PITCH_WIDTH

HIST_BINS = (8, 4, 4)  # H, S, V


def torso_crop(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Shirt region: 15-50% of the box height, central 60% of its width."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    w, h = x2 - x1, y2 - y1
    ya, yb = int(y1 + 0.15 * h), int(y1 + 0.5 * h)
    xa, xb = int(x1 + 0.2 * w), int(x2 - 0.2 * w)
    H, W = frame.shape[:2]
    ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
    if yb <= ya or xb <= xa:
        return frame[0:0, 0:0]
    return frame[ya:yb, xa:xb]


def colour_feature(crop: np.ndarray) -> np.ndarray:
    """L1-normalised HSV histogram of non-grass pixels, square-rooted (Hellinger)."""
    n = int(np.prod(HIST_BINS))
    if crop.size == 0:
        return np.full(n, 1.0 / np.sqrt(n), dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (GRASS_HUE[0], GRASS_MIN_SAT, 0), (GRASS_HUE[1], 255, 255))
    mask = cv2.bitwise_not(grass)
    if cv2.countNonZero(mask) == 0:
        mask = None
    # Hue is circular (red sits at both 0 and 179): shift so the first bin is centred on 0.
    half_bin = 90 // HIST_BINS[0]
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + half_bin) % 180).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(HIST_BINS), [0, 180, 0, 256, 0, 256]).ravel()
    total = hist.sum()
    hist = hist / total if total > 0 else np.full(n, 1.0 / n)
    return np.sqrt(hist).astype(np.float32)


def kmeans(
    X: np.ndarray, k: int = 2, n_init: int = 10, n_iter: int = 100, seed: int = 0
) -> np.ndarray:
    """Cluster labels for rows of X. Uses scikit-learn when available, else numpy Lloyd + k-means++."""
    X = np.asarray(X, dtype=float)
    if len(X) <= k:
        return np.arange(len(X)) % k
    try:
        from sklearn.cluster import KMeans

        return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)
    except ImportError:
        pass
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        centres = [X[rng.integers(len(X))]]
        for _ in range(1, k):  # k-means++ seeding
            d2 = np.min([((X - c) ** 2).sum(1) for c in centres], axis=0)
            p = d2 / d2.sum() if d2.sum() > 0 else None
            centres.append(X[rng.choice(len(X), p=p)])
        C = np.array(centres)
        for _ in range(n_iter):
            labels = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            newC = np.array(
                [X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)]
            )
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels


def vote_per_track(track_ids: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    """Majority cluster label per track id."""
    votes: dict[int, Counter] = {}
    for t, lab in zip(np.asarray(track_ids).tolist(), np.asarray(labels).tolist()):
        votes.setdefault(int(t), Counter())[int(lab)] += 1
    return {t: c.most_common(1)[0][0] for t, c in votes.items()}


def attacking_cluster(
    positions: Mapping[int, np.ndarray],
    track_cluster: Mapping[int, int],
    flag_xy: tuple[float, float],
) -> int | None:
    """Cluster of the outfield player nearest the corner flag (positions at the kick frame)."""
    best, best_d = None, np.inf
    for tid, xy in positions.items():
        if tid not in track_cluster or not np.all(np.isfinite(xy)):
            continue
        d = float(np.hypot(xy[0] - flag_xy[0], xy[1] - flag_xy[1]))
        if d < best_d:
            best, best_d = tid, d
    return None if best is None else track_cluster[best]


def goalkeeper_team(x_normalised: float) -> str:
    """In the normalised frame the defending GK guards the goal at x = 105."""
    return "def" if x_normalised >= PITCH_LENGTH / 2 else "att"


GOAL_MOUTH = {"min_x": 101.5, "y": (28.0, 40.0)}  # normalised frame: in front of the goal at x = 105
GK_FOREIGN = 0.55  # share of shirt pixels in colours neither team wears: keepers 0.65-0.91,
#                    outfield players in the goal mouth up to 0.49 (three Wolves corners)
WORN_SHARE = 0.02  # a colour bin holding this share of a team's shirt pixels is "worn" by it


def find_goalkeepers(
    feats: np.ndarray,
    track_ids: np.ndarray,
    track_cluster: Mapping[int, int],
    positions: Mapping[int, np.ndarray],
    min_foreign: float = GK_FOREIGN,
    min_obs: int = 5,
) -> list[int]:
    """Track ids of the defending goalkeeper among tracks the detector called "player".

    The detector rarely labels the keeper in a crowded goal, so he is split into one of the two
    team colours. But his kit matches neither: for players in the goal mouth (positions in the
    normalised frame, attack toward x = 105) we take the share of shirt pixels whose colour
    neither team wears. `feats` are `colour_feature` rows (square-rooted histograms), one per
    observation, with their `track_ids`. Several ids = fragments of the one keeper.
    """
    foreign = foreign_kit(feats, track_ids, track_cluster)
    out = []
    for t, share in foreign.items():
        xy = positions.get(t)
        if xy is None or not np.all(np.isfinite(xy)) or np.sum(np.asarray(track_ids) == t) < min_obs:
            continue
        in_mouth = xy[0] >= GOAL_MOUTH["min_x"] and GOAL_MOUTH["y"][0] <= xy[1] <= GOAL_MOUTH["y"][1]
        if in_mouth and share >= min_foreign:
            out.append(t)
    return out


def foreign_kit(
    feats: np.ndarray, track_ids: np.ndarray, track_cluster: Mapping[int, int]
) -> dict[int, float]:
    """Per track: the median share of shirt pixels in colours that neither team wears."""
    track_ids = np.asarray(track_ids)
    hist = np.asarray(feats, dtype=float) ** 2
    lab = np.array([track_cluster.get(int(t), -1) for t in track_ids])
    teams = [hist[lab == c].mean(0) for c in sorted(set(lab.tolist()) - {-1})]
    if len(teams) < 2:
        return {}
    worn = np.any([t >= WORN_SHARE for t in teams], axis=0)
    foreign = hist[:, ~worn].sum(1)
    return {int(t): float(np.median(foreign[track_ids == t])) for t in np.unique(track_ids)}


def find_officials(
    feats: np.ndarray,
    track_ids: np.ndarray,
    track_cluster: Mapping[int, int],
    positions: Mapping[int, np.ndarray],
    min_foreign: float = GK_FOREIGN,
) -> list[int]:
    """Track ids of people in neither team's kit standing outside the lines, away from the goal:
    the assistant referee by the corner flag (the detector calls him a player)."""
    out = []
    for t, share in foreign_kit(feats, track_ids, track_cluster).items():
        xy = positions.get(t)
        if xy is None or not np.all(np.isfinite(xy)) or share < min_foreign:
            continue
        outside = not (0 <= xy[0] <= PITCH_LENGTH and 0 <= xy[1] <= PITCH_WIDTH)
        if outside and abs(xy[1] - PITCH_WIDTH / 2) > 8:
            out.append(t)
    return out


# ---------- classifiers with a common fit(crops) / predict(crops) interface ----------

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SIGLIP_MODEL = "google/siglip-base-patch16-224"
DEFAULT_HF_CACHE = REPO_ROOT / "models" / "hf"  # gitignored via models/*


def box_crop(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """The whole detection box (what Roboflow's TeamClassifier embeds)."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    H, W = frame.shape[:2]
    xa, ya = max(int(x1), 0), max(int(y1), 0)
    xb, yb = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
    if yb <= ya or xb <= xa:
        return frame[0:0, 0:0]
    return frame[ya:yb, xa:xb]


def torso_of_box(crop: np.ndarray) -> np.ndarray:
    """Torso region of an already box-cropped player image."""
    h, w = crop.shape[:2]
    return torso_crop(crop, np.array([0, 0, w, h], dtype=float))


class TeamClassifier(Protocol):
    sample_every: int  # keep every n-th observation of a track
    max_per_track: int | None  # cap on stored crops per track (None = no cap)

    def crop(self, frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray: ...
    def fit(self, crops: Sequence[np.ndarray]) -> TeamClassifier: ...
    def predict(self, crops: Sequence[np.ndarray]) -> np.ndarray: ...


class ColourTeamClassifier:
    """HSV torso-histogram + KMeans(2). Stores torso crops, uses every observation."""

    sample_every = 1
    max_per_track = None

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.centres: np.ndarray | None = None

    def crop(self, frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
        return torso_crop(frame, xyxy)

    @staticmethod
    def features(crops: Sequence[np.ndarray]) -> np.ndarray:
        return np.stack([colour_feature(c) for c in crops]) if len(crops) else np.zeros((0, 128))

    def fit(self, crops: Sequence[np.ndarray]) -> ColourTeamClassifier:
        X = self.features(crops)
        labels = kmeans(X, k=2, seed=self.seed)
        self.centres = np.stack(
            [X[labels == j].mean(0) if np.any(labels == j) else X[0] for j in range(2)]
        )
        return self

    def predict(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if self.centres is None:
            raise RuntimeError("fit() first")
        X = self.features(crops)
        return ((X[:, None, :] - self.centres[None]) ** 2).sum(-1).argmin(1)

    def fit_predict(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        return self.fit(crops).predict(crops)


Embedder = Callable[[Sequence[np.ndarray]], np.ndarray]  # BGR crops -> (n, d) embeddings


class SiglipEmbedder:
    """Lazy-loaded SigLIP vision tower; batched, fp16 on CUDA. Input crops are BGR uint8."""

    def __init__(
        self,
        model_id: str = DEFAULT_SIGLIP_MODEL,
        device: str | None = "auto",
        batch_size: int = 64,
        cache_dir: str | Path | None = DEFAULT_HF_CACHE,
    ) -> None:
        self.model_id, self.batch_size = model_id, batch_size
        self.device_arg, self.cache_dir = device, cache_dir
        self._model = self._processor = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        from setpiece.vision.detect import resolve_device

        self.device = resolve_device(self.device_arg)
        cache = str(self.cache_dir) if self.cache_dir else None
        from transformers.utils import logging as hf_logging

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # silence the "unused text tower weights" load report
        try:
            proc = AutoImageProcessor.from_pretrained(self.model_id, cache_dir=cache)
            self._model = (
                SiglipVisionModel.from_pretrained(self.model_id, cache_dir=cache, dtype=dtype)
                .to(self.device)
                .eval()
            )
        finally:
            hf_logging.set_verbosity(verbosity)
        # Preprocess ourselves (cv2 resize + normalise on the GPU): the HF processor's PIL path
        # costs more than the model itself. Same size / mean / std as the processor.
        size = proc.size
        self._hw = (int(size.get("height", 224)), int(size.get("width", 224)))
        self._mean = torch.tensor(proc.image_mean, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(proc.image_std, device=self.device).view(1, 3, 1, 1)
        self._dtype = dtype

    def _pixels(self, crops: Sequence[np.ndarray]):
        import torch

        h, w = self._hw
        arr = np.stack(
            [
                cv2.resize(c, (w, h), interpolation=cv2.INTER_CUBIC)[..., ::-1]  # BGR -> RGB
                if c.size
                else np.zeros((h, w, 3), np.uint8)
                for c in crops
            ]
        )
        x = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device).permute(0, 3, 1, 2)
        x = (x.float() / 255.0 - self._mean) / self._std
        return x.to(self._dtype)

    def __call__(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        self.load()
        out = []
        for i in range(0, len(crops), self.batch_size):
            pix = self._pixels(crops[i : i + self.batch_size])
            with torch.inference_mode():
                emb = self._model(pixel_values=pix).pooler_output
            out.append(emb.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)


class SiglipTeamClassifier:
    """SigLIP crop embeddings -> UMAP(3) -> KMeans(2) (Roboflow `sports` TeamClassifier).

    `embedder` can be injected (tests use a fake one, so no model download). Crops are
    torsos by default (`crop_region="torso"`), or whole boxes (`"box"`, as Roboflow does).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_SIGLIP_MODEL,
        device: str | None = "auto",
        batch_size: int = 64,
        n_components: int = 3,
        crop_region: str = "torso",
        sample_every: int = 5,
        max_per_track: int | None = 20,
        max_fit: int = 1000,
        cache_dir: str | Path | None = DEFAULT_HF_CACHE,
        embedder: Embedder | None = None,
        seed: int = 0,
    ) -> None:
        if crop_region not in ("box", "torso"):
            raise ValueError(f"crop_region must be 'box' or 'torso', not {crop_region!r}")
        self.embedder = embedder or SiglipEmbedder(model_id, device, batch_size, cache_dir)
        self.n_components, self.crop_region, self.seed = n_components, crop_region, seed
        self.sample_every, self.max_per_track, self.max_fit = sample_every, max_per_track, max_fit
        self.reducer: Any = None
        self.kmeans: Any = None

    def crop(self, frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
        return box_crop(frame, xyxy) if self.crop_region == "box" else torso_crop(frame, xyxy)

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        E = np.asarray(self.embedder(list(crops)), dtype=np.float32)
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)

    def fit(self, crops: Sequence[np.ndarray]) -> SiglipTeamClassifier:
        from sklearn.cluster import KMeans

        crops = list(crops)
        if len(crops) > self.max_fit:  # evenly spaced subset keeps every part of the clip
            idx = np.linspace(0, len(crops) - 1, self.max_fit).round().astype(int)
            crops = [crops[i] for i in idx]
        E = self.embed(crops)
        self.reducer = None
        Z = E
        if len(E) > max(10, self.n_components + 2):  # UMAP needs a handful of points
            import umap

            self.reducer = umap.UMAP(
                n_components=self.n_components,
                n_neighbors=min(15, len(E) - 1),
                random_state=self.seed,
                n_jobs=1,
                compatibility_layout=True,  # pin the 0.5.x layout (silences a FutureWarning)
            )
            Z = self.reducer.fit_transform(E)
        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=self.seed).fit(
            np.asarray(Z, dtype=float)
        )
        return self

    def predict(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if self.kmeans is None:
            raise RuntimeError("fit() first")
        if len(crops) == 0:
            return np.zeros(0, dtype=int)
        E = self.embed(crops)
        Z = self.reducer.transform(E) if self.reducer is not None else E
        return self.kmeans.predict(np.asarray(Z, dtype=float))

    def fit_predict(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        crops = list(crops)
        self.fit(crops)
        if len(crops) <= self.max_fit:
            # every crop was in the fit: reuse its labels (UMAP transform() of training points
            # differs slightly from the fitted embedding, and re-embedding costs GPU time)
            return np.asarray(self.kmeans.labels_)
        return self.predict(crops)


def siglip_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("transformers", "umap", "sklearn"))


def make_team_classifier(
    team_cfg: Mapping[str, Any] | None = None, device: str | None = "auto"
) -> SiglipTeamClassifier | ColourTeamClassifier:
    """Classifier from the `team:` config section; falls back to colour (with a warning) when
    SigLIP's dependencies are not installed."""
    cfg = dict(team_cfg or {})
    method = cfg.get("method", "colour")
    if method not in ("siglip", "colour"):
        raise ValueError(f"team.method must be 'siglip' or 'colour', not {method!r}")
    if method == "siglip" and not siglip_available():
        warnings.warn(
            "team.method=siglip but transformers/umap-learn/scikit-learn are not installed; "
            "using the colour classifier (install the `vision` and `ml` extras)"
        )
        method = "colour"
    if method == "colour":
        return ColourTeamClassifier()
    s = dict(cfg.get("siglip") or {})
    cache = s.get("cache_dir", DEFAULT_HF_CACHE)
    if cache and not Path(cache).is_absolute():
        cache = REPO_ROOT / cache
    return SiglipTeamClassifier(
        model_id=s.get("model_id", DEFAULT_SIGLIP_MODEL),
        device=device,
        batch_size=int(s.get("batch_size", 64)),
        n_components=int(s.get("n_components", 3)),
        crop_region=s.get("crop", "torso"),
        sample_every=int(s.get("sample_every", 5)),
        max_per_track=s.get("max_per_track", 20),
        max_fit=int(s.get("max_fit", 1000)),
        cache_dir=cache,
    )


def classify_crops(
    classifier: SiglipTeamClassifier | ColourTeamClassifier, crops: Sequence[np.ndarray]
) -> np.ndarray:
    """fit + predict; if SigLIP fails at run time (e.g. weights cannot be downloaded), warn and
    fall back to colour histograms of the same crops."""
    try:
        return classifier.fit_predict(crops)
    except (OSError, ImportError, RuntimeError) as e:
        if isinstance(classifier, ColourTeamClassifier):
            raise
        warnings.warn(f"SigLIP team classifier failed ({e}); falling back to colour")
        torso = [torso_of_box(c) for c in crops] if classifier.crop_region == "box" else crops
        return ColourTeamClassifier().fit_predict(torso)
