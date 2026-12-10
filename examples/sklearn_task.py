"""A real example: gradient-boosted trees on scikit-learn's bundled diabetes regression data.

Every fifth row is held out as the test set. Thirty development rows are duplicated under new IDs,
sharing a group key with their original, so group-aware folds must keep each pair together.
Each split looks at a random 80% of the features, so the seed changes the score and the noise floor is real
(``max_features`` needs scikit-learn 1.4 or newer).
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hpo_orchestrator import Task

DUP_OFFSET = 10_000


class DiabetesTask(Task):
    def __init__(self, n_duplicates: int = 30, full_max_iter: int = 100):
        X, y = load_diabetes(return_X_y=True)
        rows = np.arange(len(y))
        self.test_rows = rows[rows % 5 == 0]
        dev_rows = rows[rows % 5 != 0]
        self.X, self.y = {}, {}
        for r in dev_rows:
            self.X[int(r)], self.y[int(r)] = X[r], y[r]
        self.group = {int(r): int(r) for r in dev_rows}
        for r in dev_rows[:n_duplicates]:
            self.X[DUP_OFFSET + int(r)], self.y[DUP_OFFSET + int(r)] = X[r], y[r]
            self.group[DUP_OFFSET + int(r)] = int(r)
        self.X_test, self.y_test = X[self.test_rows], y[self.test_rows]
        self.full_max_iter = full_max_iter

    def development_ids(self):
        return list(self.X)

    def groups(self):
        return self.group

    def _model(self, params, seed, max_iter):
        # The scaler sits inside the pipeline, so it is fitted on the training IDs only.
        return make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
            min_samples_leaf=params["min_samples_leaf"], l2_regularization=params["l2_regularization"],
            max_iter=max_iter, max_features=0.8, random_state=seed))

    def _xy(self, ids):
        return np.array([self.X[i] for i in ids]), np.array([self.y[i] for i in ids])

    def evaluate(self, params, train_ids, val_ids, seed, fidelity):
        model = self._model(params, seed, fidelity.get("max_iter", self.full_max_iter))
        model.fit(*self._xy(train_ids))
        Xv, yv = self._xy(val_ids)
        pred = model.predict(Xv)
        return {"score": r2_score(yv, pred), "mae": float(np.mean(np.abs(pred - yv)))}

    def final_evaluate(self, params, seed):
        model = self._model(params, seed, self.full_max_iter)
        model.fit(*self._xy(self.development_ids()))
        return r2_score(self.y_test, model.predict(self.X_test))
