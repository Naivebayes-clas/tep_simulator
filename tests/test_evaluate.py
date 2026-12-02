import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from src.evaluate import (
    detection_delay, per_fault_metrics, find_onset, cost_based_evaluation
)


class TestDetectionDelay:
    def test_perfect_detection(self):
        y_true = np.array([0] * 100 + [1] * 100)
        y_pred = np.array([0] * 100 + [1] * 100)
        assert detection_delay(y_true, y_pred) == 0.0

    def test_late_detection(self):
        y_true = np.array([0] * 100 + [1] * 100)
        y_pred = np.array([0] * 110 + [1] * 90)
        assert detection_delay(y_true, y_pred) == 10.0

    def test_never_detected(self):
        y_true = np.array([0] * 100 + [1] * 100)
        y_pred = np.zeros(200, dtype=int)
        assert detection_delay(y_true, y_pred) == 0.0

    def test_multiple_faults(self):
        y_true = np.array([0]*50 + [1]*50 + [0]*50 + [1]*50)
        y_pred = np.array([0]*50 + [0]*5 + [1]*45 + [0]*50 + [0]*10 + [1]*40)
        assert detection_delay(y_true, y_pred) == 7.5


class TestFindOnset:
    def test_clear_onset(self):
        scores = np.concatenate([np.zeros(100), np.ones(100) * 5])
        assert find_onset(scores, threshold=1.0, min_segment=10) == 100

    def test_no_onset(self):
        scores = np.zeros(200)
        assert find_onset(scores, threshold=1.0, min_segment=10) == -1

    def test_short_burst_ignored(self):
        scores = np.zeros(200)
        scores[50:55] = 5  # only 5 consecutive, min_segment=10
        assert find_onset(scores, threshold=1.0, min_segment=10) == -1


class TestPerFaultMetrics:
    def test_single_fault_perfect(self):
        y_true = np.array([0]*100 + [1]*100)
        y_pred = np.array([0]*100 + [1]*100)
        labels = np.array([0]*100 + [1]*100)
        df = per_fault_metrics(y_true, y_pred, labels)
        assert len(df) == 1
        assert df.iloc[0]["missed_fault_rate"] == 0.0

    def test_single_fault_all_missed(self):
        y_true = np.array([0]*100 + [1]*100)
        y_pred = np.zeros(200, dtype=int)
        labels = np.array([0]*100 + [1]*100)
        df = per_fault_metrics(y_true, y_pred, labels)
        assert df.iloc[0]["missed_fault_rate"] == 1.0

    def test_multiple_faults(self):
        y_true = np.array([0]*50 + [1]*50 + [0]*50 + [1]*50)
        y_pred = np.array([0]*50 + [1]*50 + [0]*50 + [0]*50)
        labels = np.array([0]*50 + [1]*50 + [0]*50 + [2]*50)
        df = per_fault_metrics(y_true, y_pred, labels)
        assert set(df["fault"]) == {1, 2}
        assert df[df["fault"] == 1].iloc[0]["missed_fault_rate"] == 0.0
        assert df[df["fault"] == 2].iloc[0]["missed_fault_rate"] == 1.0


class TestCostBasedEvaluation:
    def test_known_costs(self):
        result = cost_based_evaluation(
            far=0.01, n_normal=500,
            mean_missed_rate=0.2, n_fault=10080,
            cost_false_alarm=200, cost_missed_fault=5000,
        )
        assert result["false_alarm_cost"] == pytest.approx(0.01 * 500 * 200)
        assert result["missed_fault_cost"] == pytest.approx(0.2 * 10080 * 5000)
        assert result["total_cost"] == pytest.approx(result["false_alarm_cost"] + result["missed_fault_cost"])   
