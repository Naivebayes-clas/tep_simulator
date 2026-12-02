import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from src.models.baseline import PCABaseline
from src.models.detector import IsolationForestDetector
from src.model_monitoring import compute_psi, sliding_window_monitor


class TestPCABaseline:
    def test_normal_data_low_error(self):
        np.random.seed(42)
        X = np.random.randn(500, 10)
        model = PCABaseline(n_components=8).fit(X)
        preds = model.predict_anomaly(X)
        assert 0.01 <= preds.mean() <= 0.05

    def test_shifted_data_high_error(self):
        np.random.seed(42)
        X = np.random.randn(500, 10)
        model = PCABaseline(n_components=8).fit(X)
        preds = model.predict_anomaly(X + 10)
        assert preds.mean() > 0.5


class TestIsolationForest:
    def test_detects_outliers(self):
        np.random.seed(42)
        X = np.random.randn(500, 10)
        model = IsolationForestDetector(n_estimators=50, contamination=0.05).fit(X)
        preds = model.predict_anomaly(np.random.randn(50, 10) * 5)
        assert preds.mean() > 0.5

    def test_scores_higher_for_anomalies(self):
        np.random.seed(42)
        X = np.random.randn(500, 10)
        model = IsolationForestDetector(n_estimators=50, contamination=0.05).fit(X)
        assert model.scores(np.random.randn(50, 10) * 5).mean() > model.scores(X).mean()


class TestPSI:
    def test_identical_distributions(self):
        np.random.seed(42)
        x = np.random.randn(1000)
        assert compute_psi(x, x) == pytest.approx(0.0, abs=1e-6)

    def test_shifted_distribution(self):
        np.random.seed(42)
        ref = np.random.randn(1000)
        cur = np.random.randn(1000) + 3
        assert compute_psi(ref, cur) > 0.2   
