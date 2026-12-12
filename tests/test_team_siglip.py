"""SigLIP team-classifier plumbing, tested with a fake embedder (no model download).

The one test that needs the real SigLIP weights is marked `slow` and deselected by default
(run it with `pytest -m slow`).
"""

from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")

from setpiece.vision import team as team_mod
from setpiece.vision.team import (
    ColourTeamClassifier,
    SiglipTeamClassifier,
    box_crop,
    classify_crops,
    make_team_classifier,
    torso_of_box,
    vote_per_track,
)

RED = (30, 30, 200)
BLUE = (200, 60, 30)
GREEN = (40, 150, 40)
HAS_UMAP = importlib.util.find_spec("umap") is not None


def fake_embedder(dim: int = 32, seed: int = 0):
    """Mean colour -> fixed random projection + noise: two kits give two clusters."""
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(3, dim))
    calls = {"n": 0}

    def embed(crops):
        calls["n"] += 1
        means = np.stack([c.reshape(-1, 3).mean(0) / 255.0 for c in crops])
        return means @ P + rng.normal(0, 0.02, (len(crops), dim))

    embed.calls = calls
    return embed


def crops_of(colour, n, rng, h=40, w=20):
    out = []
    for _ in range(n):
        c = np.clip(np.array(colour) + rng.normal(0, 12, (h, w, 3)), 0, 255).astype(np.uint8)
        c[-6:] = GREEN  # grass at the feet
        out.append(c)
    return out


@pytest.mark.parametrize("n", [4, 40])  # 4: too few crops for UMAP
def test_two_synthetic_clusters_separate(n):
    if n > 10 and not HAS_UMAP:
        pytest.skip("umap-learn not installed")
    rng = np.random.default_rng(0)
    crops = crops_of(RED, n, rng) + crops_of(BLUE, n, rng)
    clf = SiglipTeamClassifier(embedder=fake_embedder())
    labels = clf.fit_predict(crops)
    assert len(set(labels[:n])) == 1 and len(set(labels[n:])) == 1
    assert labels[0] != labels[n]
    assert (clf.reducer is not None) == (2 * n > 10)
    # predict on unseen crops goes through the fitted reducer + KMeans
    new = clf.predict(crops_of(RED, 3, rng) + crops_of(BLUE, 3, rng))
    assert list(new) == [labels[0]] * 3 + [labels[n]] * 3


def test_fit_subsamples_but_predicts_all():
    if not HAS_UMAP:
        pytest.skip("umap-learn not installed")
    rng = np.random.default_rng(1)
    crops = crops_of(RED, 30, rng) + crops_of(BLUE, 30, rng)
    emb = fake_embedder()
    clf = SiglipTeamClassifier(embedder=emb, max_fit=20)
    labels = clf.fit_predict(crops)
    assert len(labels) == 60 and labels[0] != labels[-1]
    assert len(set(labels[:30])) == 1 and len(set(labels[30:])) == 1


def test_per_track_vote_with_siglip_labels():
    rng = np.random.default_rng(2)
    # track 1: red with one blue-ish outlier frame; track 2: blue
    crops = crops_of(RED, 5, rng) + crops_of(BLUE, 1, rng) + crops_of(BLUE, 6, rng)
    tids = np.array([1] * 6 + [2] * 6)
    labels = SiglipTeamClassifier(embedder=fake_embedder()).fit_predict(crops)
    votes = vote_per_track(tids, labels)
    assert votes[1] == labels[0] and votes[2] == labels[-1] and votes[1] != votes[2]


def test_crop_regions():
    frame = np.zeros((100, 200, 3), np.uint8)
    xyxy = np.array([50.0, 10.0, 70.0, 70.0])
    assert box_crop(frame, xyxy).shape == (60, 20, 3)
    assert box_crop(frame, np.array([190.0, 90.0, 230.0, 130.0])).shape == (10, 10, 3)
    assert torso_of_box(box_crop(frame, xyxy)).shape == (21, 12, 3)
    clf = SiglipTeamClassifier(embedder=fake_embedder(), crop_region="torso")
    assert clf.crop(frame, xyxy).shape == (21, 12, 3)
    with pytest.raises(ValueError):
        SiglipTeamClassifier(embedder=fake_embedder(), crop_region="legs")


def test_config_selects_method():
    assert isinstance(make_team_classifier({"method": "colour"}), ColourTeamClassifier)
    with pytest.raises(ValueError):
        make_team_classifier({"method": "jersey"})
    if team_mod.siglip_available():
        clf = make_team_classifier(
            {"method": "siglip", "siglip": {"sample_every": 3, "crop": "torso"}}, device="cpu"
        )
        assert isinstance(clf, SiglipTeamClassifier)
        assert clf.sample_every == 3 and clf.crop_region == "torso"
        assert clf.embedder._model is None  # lazy: nothing loaded until the first embed


def test_falls_back_to_colour_when_transformers_missing(monkeypatch):
    real = importlib.util.find_spec

    def find_spec(name, *a, **k):
        return None if name in ("transformers", "umap") else real(name, *a, **k)

    monkeypatch.setattr(team_mod.importlib.util, "find_spec", find_spec)
    assert not team_mod.siglip_available()
    with pytest.warns(UserWarning, match="colour"):
        clf = make_team_classifier({"method": "siglip"})
    assert isinstance(clf, ColourTeamClassifier)


def test_runtime_failure_falls_back_to_colour():
    def broken(crops):
        raise OSError("cannot download weights")

    rng = np.random.default_rng(3)
    crops = crops_of(RED, 8, rng) + crops_of(BLUE, 8, rng)
    with pytest.warns(UserWarning, match="falling back to colour"):
        labels = classify_crops(SiglipTeamClassifier(embedder=broken), crops)
    assert len(set(labels[:8])) == 1 and labels[0] != labels[8]


def test_colour_classifier_fit_predict():
    rng = np.random.default_rng(4)
    crops = crops_of(RED, 10, rng) + crops_of(BLUE, 10, rng)
    clf = ColourTeamClassifier()
    labels = clf.fit_predict(crops)
    assert len(set(labels[:10])) == 1 and labels[0] != labels[10]
    assert list(clf.predict(crops_of(BLUE, 2, rng))) == [labels[10]] * 2


def test_pipeline_uses_siglip_with_fake_embedder(monkeypatch):
    """The mock end-to-end scene from test_vision.py, run through the SigLIP path."""
    if not HAS_UMAP:
        pytest.skip("umap-learn not installed")
    pytest.importorskip("ultralytics")
    from setpiece.vision.pipeline import frames_to_tracks, load_config
    from tests.test_vision import RED as SCENE_RED
    from tests.test_vision import FakeScene

    emb = fake_embedder()
    monkeypatch.setattr(team_mod, "SiglipEmbedder", lambda *a, **k: emb)
    cfg = load_config()
    cfg["team"] = {"method": "siglip", "siglip": {"sample_every": 2, "max_per_track": 5}}
    scene = FakeScene("R")
    df = frames_to_tracks(
        scene.frames(), scene.detector, scene.keypoints, side="R", attacking_right=True, cfg=cfg
    )
    assert emb.calls["n"] >= 1
    f5 = df[(df["frame"] == 5) & (df["kind"] == "player")]
    for j, (kind, colour, _) in enumerate(scene.people):
        if kind != "player":
            continue
        want = scene.canonical(j, 5)
        row = f5.loc[np.hypot(f5["x"] - want[0], f5["y"] - want[1]).idxmin()]
        assert row["team"] == ("att" if colour == SCENE_RED else "def")


@pytest.mark.slow
def test_real_siglip_separates_kits():
    """Downloads / loads google/siglip-base-patch16-224 (~800 MB) into models/hf."""
    if not team_mod.siglip_available():
        pytest.skip("transformers / umap-learn not installed")
    rng = np.random.default_rng(5)
    crops = crops_of(RED, 20, rng, 96, 48) + crops_of(BLUE, 20, rng, 96, 48)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels = SiglipTeamClassifier().fit_predict(crops)
    assert len(set(labels[:20])) == 1 and labels[0] != labels[20]
