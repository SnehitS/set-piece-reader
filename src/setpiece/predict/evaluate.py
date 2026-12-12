"""Leave-one-match-out evaluation of the prediction models against the baselines.

Corners from the same match are correlated (same opponent, same setups), so splits are
always by `match_id` (CLAUDE.md, Known hard problem 5): `LeaveOneGroupOut` by default,
`GroupKFold(n_splits)` when asked (faster). Never random splits.

Metrics per (target, method), on out-of-fold predictions:
  log_loss, brier (multiclass: sum over classes of squared error, averaged over corners),
  top1 / top3 accuracy, ece (top-label expected calibration error, equal-width bins),
  ll_skill = 1 - log_loss / log_loss(global baseline).
Probabilities are put on the label set of the whole dataset and mixed with EPS of the
uniform distribution, so classes unseen in a training fold get small but finite mass.

Recency weighting: training corners weighted 0.5 ** ((latest training season - season) /
half_life), e.g. half_life=2 halves the weight of a corner two seasons older.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from setpiece.predict.baselines import BaselinePredictor
from setpiece.predict.features import feature_frame
from setpiece.predict.models import TARGETS, CornerPredictor, label_frame
from setpiece.schema import CornerRecord

METHODS = ("global", "taker", "lgbm", "logreg")
EPS = 1e-3
N_BINS = 10


def make_method(name: str, class_weight=None):
    if name in ("global", "taker"):
        return BaselinePredictor(name)
    return CornerPredictor(model=name, class_weight=class_weight)


def split_by_match(
    match_ids, n_splits: int | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) folds that never split a match. None = leave-one-match-out."""
    groups = np.asarray(match_ids)
    n_groups = len(set(groups))
    if n_groups < 2:
        raise ValueError("need corners from at least 2 matches to cross-validate")
    if n_splits is None or n_splits >= n_groups:
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=n_splits)
    X = np.zeros((len(groups), 1))
    yield from splitter.split(X, groups=groups)


def recency_weights(season_idx, half_life: float | None, ref: float | None = None) -> np.ndarray:
    s = np.asarray(season_idx, dtype=float)
    if half_life is None:
        return np.ones(len(s))
    s = np.where(np.isnan(s), np.nanmin(s) if np.isfinite(s).any() else 0.0, s)
    ref = np.max(s) if ref is None else ref
    return 0.5 ** ((ref - s) / float(half_life))


def _onto(classes_all: list[str], classes: list[str], p: np.ndarray) -> np.ndarray:
    full = np.zeros((len(p), len(classes_all)))
    pos = {c: i for i, c in enumerate(classes_all)}
    for j, c in enumerate(classes):
        full[:, pos[c]] = p[:, j]
    k = len(classes_all)
    return (1 - EPS) * full + EPS / k


# --- metrics -------------------------------------------------------------------------------
def reliability_table(p: np.ndarray, y_idx: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y_idx).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append(
                {
                    "bin": b,
                    "bin_lo": b / n_bins,
                    "bin_hi": (b + 1) / n_bins,
                    "confidence": float(conf[m].mean()),
                    "accuracy": float(correct[m].mean()),
                    "n": int(m.sum()),
                }
            )
    return pd.DataFrame(rows, columns=["bin", "bin_lo", "bin_hi", "confidence", "accuracy", "n"])


def expected_calibration_error(p: np.ndarray, y_idx: np.ndarray, n_bins: int = N_BINS) -> float:
    rel = reliability_table(p, y_idx, n_bins)
    if rel.empty:
        return float("nan")
    return float((rel["n"] * (rel["confidence"] - rel["accuracy"]).abs()).sum() / rel["n"].sum())


def score(p: np.ndarray, y_idx: np.ndarray) -> dict[str, float]:
    n, k = p.shape
    onehot = np.zeros_like(p)
    onehot[np.arange(n), y_idx] = 1.0
    order = np.argsort(-p, axis=1)
    return {
        "log_loss": float(-np.mean(np.log(np.clip(p[np.arange(n), y_idx], 1e-15, 1.0)))),
        "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "top1": float(np.mean(order[:, 0] == y_idx)),
        "top3": float(np.mean((order[:, : min(3, k)] == y_idx[:, None]).any(axis=1))),
        "ece": expected_calibration_error(p, y_idx),
    }


# --- cross-validation ----------------------------------------------------------------------
@dataclass
class CVResult:
    metrics: pd.DataFrame  # tidy: one row per (target, method)
    reliability: pd.DataFrame  # target, method, bin, confidence, accuracy, n
    oof: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)  # target->method->p
    classes: dict[str, list[str]] = field(default_factory=dict)
    labels: pd.DataFrame | None = None


def cross_validate(
    records: list[CornerRecord],
    methods=METHODS,
    targets=TARGETS,
    n_splits: int | None = None,
    recency_half_life: float | None = None,
    class_weight: str | None = None,
) -> CVResult:
    """Grouped CV (by match) of every method on every target that has >= 2 classes."""
    X = feature_frame(records)
    Y = label_frame(records, targets)
    groups = np.array([r.match_id for r in records])
    season = X["season_idx"].to_numpy()

    classes = {}
    for t in targets:
        labs = Y[t].dropna()
        if labs.nunique() >= 2:
            classes[t] = sorted(labs.astype(str).unique())
    oof = {t: {m: np.full((len(X), len(c)), np.nan) for m in methods} for t, c in classes.items()}

    for train, test in split_by_match(groups, n_splits):
        w = recency_weights(season[train], recency_half_life)
        for name in methods:
            est = make_method(name, class_weight).fit_frame(X.iloc[train], Y.iloc[train], w)
            preds = est.predict_proba_frame(X.iloc[test])
            for t, cls in classes.items():
                if t in preds:
                    c, p = preds[t]
                    oof[t][name][test] = _onto(cls, c, p)
                else:  # no labels for this target in the training fold
                    oof[t][name][test] = 1.0 / len(cls)

    metric_rows, rel_rows = [], []
    for t, cls in classes.items():
        mask = Y[t].notna().to_numpy()
        y_idx = np.searchsorted(cls, Y[t][mask].astype(str).to_numpy())
        base_ll = None
        for name in methods:
            p = oof[t][name][mask]
            s = score(p, y_idx)
            if name == "global":
                base_ll = s["log_loss"]
            metric_rows.append(
                {"target": t, "method": name, "n": int(mask.sum()), "n_classes": len(cls), **s}
            )
            rel = reliability_table(p, y_idx)
            rel.insert(0, "method", name)
            rel.insert(0, "target", t)
            rel_rows.append(rel)
        if base_ll is not None:
            for row in metric_rows:
                if row["target"] == t:
                    row["ll_skill"] = 1 - row["log_loss"] / base_ll

    metrics = pd.DataFrame(metric_rows)
    if "ll_skill" not in metrics.columns:
        metrics["ll_skill"] = np.nan
    reliability = pd.concat(rel_rows, ignore_index=True) if rel_rows else pd.DataFrame()
    return CVResult(metrics=metrics, reliability=reliability, oof=oof, classes=classes, labels=Y)


def plot_reliability(result: CVResult, target: str, path=None):
    """Reliability curve (top-label confidence vs accuracy) per method for one target."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rel = result.reliability[result.reliability["target"] == target]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect")
    for name, g in rel.groupby("method", sort=False):
        ax.plot(g["confidence"], g["accuracy"], marker="o", lw=1.5, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability of top class")
    ax.set_ylabel("observed frequency")
    ax.set_title(f"Reliability: {target}")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig


__all__ = [
    "METHODS",
    "CVResult",
    "cross_validate",
    "expected_calibration_error",
    "plot_reliability",
    "recency_weights",
    "reliability_table",
    "score",
    "split_by_match",
]
