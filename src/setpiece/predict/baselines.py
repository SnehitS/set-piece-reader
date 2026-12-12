"""Frequency baselines the model must beat (CLAUDE.md Phase 5 exit criterion).

- `GlobalFrequency`: P(class) = smoothed class frequency over all training corners.
- `TakerFrequency`: the taker's own smoothed frequency, shrunk toward the global one:

      P(c | taker) = (n_taker[c] + k * P_global(c)) / (n_taker + k)

  so an unseen taker gets exactly the global distribution (backoff) and a taker with many
  corners gets close to their own history. Global frequencies use Laplace smoothing (alpha).

`BaselinePredictor` wraps either one for every target with the same `fit_frame` /
`predict_proba_frame` interface as `models.CornerPredictor`, so `evaluate` treats both alike.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _weights(n: int, sample_weight) -> np.ndarray:
    return np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)


class GlobalFrequency:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, y: Sequence[str], groups=None, sample_weight=None, classes=None):
        y = np.asarray(y, dtype=object)
        w = _weights(len(y), sample_weight)
        self.classes_ = np.array(sorted(set(y) if classes is None else set(classes)), dtype=object)
        counts = np.array([w[y == c].sum() for c in self.classes_], dtype=float)
        p = counts + self.alpha
        self.p_ = p / p.sum()
        return self

    def predict_proba(self, groups: Sequence | None = None, n: int | None = None) -> np.ndarray:
        n = len(groups) if groups is not None else int(n or 1)
        return np.tile(self.p_, (n, 1))


class TakerFrequency:
    """Per-group (taker) frequency with Bayesian backoff to the global frequency."""

    def __init__(self, alpha: float = 1.0, prior_strength: float = 5.0):
        self.alpha = alpha
        self.prior_strength = prior_strength

    def fit(self, y: Sequence[str], groups: Sequence[str], sample_weight=None, classes=None):
        y = np.asarray(y, dtype=object)
        groups = np.asarray(groups, dtype=object)
        w = _weights(len(y), sample_weight)
        self.global_ = GlobalFrequency(self.alpha).fit(y, sample_weight=w, classes=classes)
        self.classes_ = self.global_.classes_
        k = self.prior_strength
        self.table_: dict[str, np.ndarray] = {}
        for g in set(groups):
            m = groups == g
            counts = np.array([w[m & (y == c)].sum() for c in self.classes_], dtype=float)
            self.table_[g] = (counts + k * self.global_.p_) / (counts.sum() + k)
        return self

    def predict_proba(self, groups: Sequence[str]) -> np.ndarray:
        return np.array([self.table_.get(g, self.global_.p_) for g in groups], dtype=float)


class BaselinePredictor:
    """One frequency baseline per target. kind: 'global' or 'taker'."""

    def __init__(self, kind: str = "global", alpha: float = 1.0, prior_strength: float = 5.0):
        if kind not in ("global", "taker"):
            raise ValueError(f"unknown baseline {kind!r}")
        self.kind = kind
        self.alpha = alpha
        self.prior_strength = prior_strength

    def fit_frame(self, X: pd.DataFrame, Y: pd.DataFrame, sample_weight=None):
        w = _weights(len(X), sample_weight)
        self.models_: dict[str, GlobalFrequency | TakerFrequency] = {}
        for target in Y.columns:
            m = Y[target].notna().to_numpy()
            if not m.any():
                continue
            y = Y[target].to_numpy()[m]
            if self.kind == "global":
                est = GlobalFrequency(self.alpha).fit(y, sample_weight=w[m])
            else:
                est = TakerFrequency(self.alpha, self.prior_strength).fit(
                    y, X["taker"].to_numpy()[m], sample_weight=w[m]
                )
            self.models_[target] = est
        return self

    @property
    def classes_(self) -> dict[str, list[str]]:
        return {t: list(m.classes_) for t, m in self.models_.items()}

    def predict_proba_frame(self, X: pd.DataFrame) -> dict[str, tuple[list[str], np.ndarray]]:
        out = {}
        for target, est in self.models_.items():
            if isinstance(est, TakerFrequency):
                p = est.predict_proba(X["taker"].to_numpy())
            else:
                p = est.predict_proba(n=len(X))
            out[target] = (list(est.classes_), p)
        return out


__all__ = ["BaselinePredictor", "GlobalFrequency", "TakerFrequency"]
