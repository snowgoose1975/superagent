"""Small binary native table classifier with an XGBoost leaf-neighbour blend."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import OneHotEncoder

from executor_c.model_registry import MAX_LEAF_COLUMNS, MAX_LEAF_ONEHOT_WIDTH, MAX_LEAF_ROWS


class LeafNeighbourClassifier(ClassifierMixin, BaseEstimator):
    """Freeze the one-hot encoder, anchor and sparse training-leaf index."""

    def __init__(self, random_state=42, cat_features=None):
        self.random_state = random_state
        self.cat_features = cat_features

    def fit(self, X, y):
        from xgboost import XGBClassifier

        if (not 1 <= len(X) <= MAX_LEAF_ROWS or not 1 <= X.shape[1] <= MAX_LEAF_COLUMNS
                or list(X.columns) != list(self.cat_features or ())):
            raise ValueError("leaf neighbours requires a bounded all-categorical native table")
        if sum(X[c].nunique(dropna=False) for c in X.columns) > MAX_LEAF_ONEHOT_WIDTH:
            raise ValueError(f"leaf neighbour one-hot width exceeds {MAX_LEAF_ONEHOT_WIDTH}")
        y = np.asarray(y)
        if y.shape != (len(X),) or not np.array_equal(np.unique(y), (0, 1)):
            raise ValueError("leaf neighbours requires encoded binary labels 0 and 1")
        self.classes_ = np.array([0, 1])
        self.labels_ = y.astype(np.float64, copy=True)
        self.prior_ = float(self.labels_.mean())
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        encoded = self.encoder_.fit_transform(X)
        self.anchor_ = XGBClassifier(
            n_estimators=400, max_depth=7, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, reg_lambda=1, random_state=self.random_state,
            n_jobs=1, tree_method="hist", device="cpu",
        ).fit(encoded, y)
        leaves = self.anchor_.apply(encoded)
        self.leaves_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        self.index_ = self.leaves_.fit_transform(leaves)
        return self

    def predict_proba(self, X):
        n = min(32, self.index_.shape[0])
        probs = np.empty(len(X), dtype=np.float64)
        for start in range(0, len(X), 32):
            encoded = self.encoder_.transform(X.iloc[start:start + 32])
            original = self.anchor_.predict_proba(encoded)[:, 1].astype(np.float64)
            leaves = self.anchor_.apply(encoded)
            sim = (self.leaves_.transform(leaves) @ self.index_.T).toarray() / leaves.shape[1]
            cutoff = np.partition(sim, -n, axis=1)[:, [-n]]
            weights = np.exp(10 * (sim - sim.max(axis=1, keepdims=True))) * (sim >= cutoff)
            neighbours = (
                (weights @ self.labels_ + 3 * self.prior_) / (weights.sum(axis=1) + 3)
            )
            probs[start:start + len(leaves)] = 0.7 * original + 0.3 * neighbours
        return np.column_stack((1.0 - probs, probs))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
