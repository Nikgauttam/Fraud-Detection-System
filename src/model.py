import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd


@dataclass
class IsolationForestModel:
    n_estimators: int = 200
    contamination: float = 0.02
    random_state: int = 42
    _model: object = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "IsolationForestModel":
        from sklearn.ensemble import IsolationForest

        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(X)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        # Negate: higher score = more anomalous = more likely fraud
        return -self._model.decision_function(X)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str) -> "IsolationForestModel":
        obj = cls()
        obj._model = joblib.load(path)
        return obj


@dataclass
class XGBoostModel:
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.05
    scale_pos_weight: float = 49.0
    random_state: int = 42
    _model: object = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostModel":
        from xgboost import XGBClassifier

        self._model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state,
            eval_metric="aucpr",
            n_jobs=-1,
            verbosity=0,
        )
        self._model.fit(X, y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str) -> "XGBoostModel":
        obj = cls()
        obj._model = joblib.load(path)
        return obj
