from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class FeatureMasker(BaseEstimator, TransformerMixin):
    def __init__(self, mask: np.ndarray):
        self.mask = np.asarray(mask, dtype=bool)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.mask]


def build_lr_pipeline(c_value: float, train_cfg, feature_mask: Optional[np.ndarray] = None) -> Pipeline:
    steps = []
    if feature_mask is not None:
        steps.append(("mask", FeatureMasker(feature_mask)))

    steps.extend(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=float(c_value),
                    max_iter=train_cfg.max_iter,
                    solver="lbfgs",
                    random_state=train_cfg.random_seed,
                ),
            ),
        ]
    )
    return Pipeline(steps)


def build_rf_pipeline(train_cfg, feature_mask: Optional[np.ndarray] = None) -> Pipeline:
    steps = []
    if feature_mask is not None:
        steps.append(("mask", FeatureMasker(feature_mask)))
    steps.append(
        (
            "clf",
            RandomForestClassifier(
                n_estimators=400,
                random_state=train_cfg.random_seed,
                n_jobs=-1,
                class_weight="balanced",
            ),
        )
    )
    return Pipeline(steps)


def evaluate_cv_roc_auc(model: Pipeline, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold) -> float:
    scores = []
    for tr_idx, va_idx in cv.split(X, y):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_va)[:, 1]
        scores.append(roc_auc_score(y_va, proba))
    return float(np.mean(scores))
