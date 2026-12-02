"""Isolation Forest anomaly detector."""
import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    def __init__(self, n_estimators: int = 200, contamination: float = 0.05):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
        )

    def fit(self, X: np.ndarray):
        self.model.fit(X)
        return self

    def predict_anomaly(self, X: np.ndarray) -> np.ndarray:
        return (self.model.predict(X) == -1).astype(int)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)   
