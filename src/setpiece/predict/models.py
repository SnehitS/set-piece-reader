"""Supervised pre-kick prediction models (Stage 6, v1).

`CornerPredictor` fits one classifier per target on the pre-kick features from
`predict.features` and returns ranked class distributions. Two model kinds:

- 'lgbm': LightGBM with small-data settings (shallow trees, large min_data_in_leaf,
  L1/L2 regularisation, row/column subsampling, few slow trees).
- 'logreg': multinomial logistic regression (L2, C < 1) on one-hot + standardised features.

Targets (labels are read from POST-kick fields, but only ever as y, never as X):

  short          SHORT | DELIVERED
  delivery       SHORT | INSWING | OUTSWING | DRIVEN       (UNKNOWN -> missing)
  target_zone    a `features.zones.Zone`
  first_contact  attacker name, or 'DEF' / 'GK' for a defensive first contact
  first_contact_role
                 the contact attacker's ROLE (e.g. FAR_POST_TARGET, GK_SCREEN_2, TAKER),
                 or 'DEF' / 'GK'. Survives squad changes (CLAUDE.md hard problem 6). Roles
                 come from role templates fitted on the TRAINING corners only: `fit`
                 fits them (`roles_`) and re-assigns roles on every record it sees, so
                 roles stored in the input JSON are ignored.
  routine        routine_id (only when the playbook has labelled records)
  shot           SHOT | NO_SHOT

Missing labels drop the row for that target only. A target with a single observed class
gets a constant model; a target with no labels is skipped.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from setpiece.playbook.align import RoleAlignment, fit_roles
from setpiece.playbook.roles import assign_roles, first_contact_role
from setpiece.predict.features import CATEGORICAL, NUMERIC, build_features, feature_frame
from setpiece.schema import CornerRecord

TARGETS = ("short", "delivery", "target_zone", "first_contact", "first_contact_role", "routine",
           "shot")
TARGET_TITLES = {
    "short": "Short or delivered",
    "delivery": "Delivery",
    "target_zone": "Target zone",
    "first_contact": "First contact",
    "first_contact_role": "First-contact role",
    "routine": "Routine",
    "shot": "Shot",
}
DEFAULT_MODEL_PATH = Path("models/predict/model.pkl")

LGBM_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.03,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 8,  # = min_data_in_leaf
    "min_child_weight": 1e-3,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "n_jobs": 1,  # tiny data: threads cost more than they save
    "verbose": -1,
}
LOGREG_PARAMS = {"C": 0.3, "max_iter": 3000}  # C = 1 / L2 strength


def _logreg_kwargs(params: dict) -> dict:
    """scikit-learn >= 1.10 replaces C with alpha = 1 / C; accept C and translate."""
    import inspect

    p = dict(params)
    if "alpha" in inspect.signature(LogisticRegression).parameters and "C" in p:
        p["alpha"] = 1.0 / p.pop("C")
    return p


# --- labels --------------------------------------------------------------------------------
def target_label(record: CornerRecord, target: str) -> str | None:
    """Class label of one record for one target (None = missing)."""
    if target == "short":
        if record.delivery == "SHORT":
            return "SHORT"
        if record.delivery in ("INSWING", "OUTSWING", "DRIVEN"):
            return "DELIVERED"
        if record.target_zone is not None:
            return "SHORT" if str(record.target_zone) == "SHORT" else "DELIVERED"
        return None
    if target == "delivery":
        return None if record.delivery == "UNKNOWN" else str(record.delivery)
    if target == "target_zone":
        return None if record.target_zone is None else str(record.target_zone)
    if target == "first_contact":
        c = record.first_contact
        if c is None or c.team == "unknown":
            return None
        if c.team == "def":
            return "GK" if c.is_gk else "DEF"
        return c.name or None
    if target == "first_contact_role":
        return first_contact_role(record)
    if target == "routine":
        return record.routine_id or None
    if target == "shot":
        s = record.outcome.shot
        return None if s is None else ("SHOT" if s else "NO_SHOT")
    raise ValueError(f"unknown target {target!r}")


def label_frame(records: list[CornerRecord], targets=TARGETS) -> pd.DataFrame:
    idx = pd.Index([r.corner_id for r in records], name="corner_id")
    data = {t: [target_label(r, t) for r in records] for t in targets}
    return pd.DataFrame(data, index=idx, dtype=object)


# --- estimators ----------------------------------------------------------------------------
def make_encoder() -> ColumnTransformer:
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=2, sparse_output=False)
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([("cat", cat, CATEGORICAL), ("num", num, NUMERIC)])


def make_estimator(kind: str, class_weight=None, params: dict | None = None):
    if kind == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(class_weight=class_weight, **{**LGBM_PARAMS, **(params or {})})
    if kind == "logreg":
        kw = _logreg_kwargs({**LOGREG_PARAMS, **(params or {})})
        return LogisticRegression(class_weight=class_weight, **kw)
    raise ValueError(f"unknown model kind {kind!r}")


class _Constant:
    """Single-class target: always predicts that class."""

    def predict_proba(self, X) -> np.ndarray:
        return np.ones((len(X), 1))


def ranked(classes, probs) -> dict[str, float]:
    order = np.argsort(-np.asarray(probs), kind="stable")
    return {str(classes[i]): float(probs[i]) for i in order}


class CornerPredictor:
    """One classifier per target on pre-kick features.

    model: 'lgbm' | 'logreg'. class_weight: None | 'balanced'.
    roles: fit role templates on the training records in `fit` (`roles_`) and assign roles
    (setup positions only) to every record before featurising / labelling.
    """

    def __init__(
        self,
        model: str = "lgbm",
        targets=TARGETS,
        class_weight: str | None = None,
        params: dict | None = None,
        roles: bool = True,
    ):
        self.model = model
        self.targets = tuple(targets)
        self.class_weight = class_weight
        self.params = params
        self.roles = roles

    def fit_roles(self, records: list[CornerRecord]) -> RoleAlignment | None:
        """Fit role templates on these (training) records; None if roles are off or there
        are no attackers."""
        self.roles_ = None
        if getattr(self, "roles", True):
            try:
                self.roles_ = fit_roles(records)
            except ValueError:  # no attackers anywhere
                self.roles_ = None
        return self.roles_

    def with_roles(self, records: list[CornerRecord]) -> list[CornerRecord]:
        """Records with roles from the fitted templates (unchanged if there are none)."""
        al = getattr(self, "roles_", None)
        return assign_roles(records, al) if al is not None else records

    def fit(self, records: list[CornerRecord], sample_weight=None) -> CornerPredictor:
        self.fit_roles(records)
        recs = self.with_roles(records)
        return self.fit_frame(feature_frame(recs), label_frame(recs, self.targets), sample_weight)

    def fit_frame(self, X: pd.DataFrame, Y: pd.DataFrame, sample_weight=None) -> CornerPredictor:
        w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.encoder_ = make_encoder().fit(X)
        Z = self.encoder_.transform(X)
        self.models_: dict = {}
        self.classes_: dict[str, list[str]] = {}
        for target in self.targets:
            if target not in Y.columns:
                continue
            m = Y[target].notna().to_numpy()
            if not m.any():
                continue
            y = Y[target].to_numpy()[m].astype(str)
            classes = sorted(set(y))
            self.classes_[target] = classes
            if len(classes) == 1:
                self.models_[target] = _Constant()
                continue
            y_idx = np.searchsorted(classes, y)
            est = make_estimator(self.model, self.class_weight, self.params)
            est.fit(Z[m], y_idx, sample_weight=w[m])
            self.models_[target] = est
        return self

    def predict_proba_frame(self, X: pd.DataFrame) -> dict[str, tuple[list[str], np.ndarray]]:
        """target -> (classes, probability matrix n x len(classes)); rows sum to 1."""
        Z = self.encoder_.transform(X)
        out = {}
        for target, est in self.models_.items():
            classes = self.classes_[target]
            p = np.asarray(est.predict_proba(Z), dtype=float)
            if p.shape[1] != len(classes):  # an estimator dropped a class (shouldn't happen)
                full = np.zeros((len(Z), len(classes)))
                full[:, np.asarray(est.classes_, dtype=int)] = p
                p = full
            out[target] = (classes, p / p.sum(axis=1, keepdims=True))
        return out

    def predict_proba(self, record: CornerRecord | dict) -> dict[str, dict[str, float]]:
        """target -> {class: prob}, sorted by descending probability."""
        if isinstance(record, CornerRecord):
            record = self.with_roles([record])[0]
        X = pd.DataFrame([build_features(record)])
        X[CATEGORICAL] = X[CATEGORICAL].astype(str)
        X[NUMERIC] = X[NUMERIC].astype(float)
        return {t: ranked(c, p[0]) for t, (c, p) in self.predict_proba_frame(X).items()}

    def save(self, path=DEFAULT_MODEL_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    @classmethod
    def load(cls, path) -> CornerPredictor:
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not hold a CornerPredictor")
        return obj


def format_distribution(dist: dict[str, float], top_k: int = 5) -> str:
    """'GK_AREA 41% | FAR_POST 22% | ...' (already sorted)."""
    items = list(dist.items())
    parts = [f"{c} {p:.0%}" for c, p in items[:top_k]]
    if len(items) > top_k:
        parts.append(f"other {sum(p for _, p in items[top_k:]):.0%}")
    return " | ".join(parts)


__all__ = [
    "DEFAULT_MODEL_PATH",
    "TARGETS",
    "TARGET_TITLES",
    "CornerPredictor",
    "format_distribution",
    "label_frame",
    "make_encoder",
    "make_estimator",
    "ranked",
    "target_label",
]
