import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest
from src.features import build_features, get_feature_columns


class TestBuildFeatures:
    def test_column_count(self):
        df = pd.DataFrame({
            **{f"XMEAS_{i}": np.random.randn(100) for i in range(1, 42)},
            **{f"XMV_{i}": np.random.randn(100) for i in range(1, 12)},
            "TIME": np.arange(100) * 3,
            "fault": 0,
        })
        result = build_features(df, window=5)
        assert len(get_feature_columns(result)) == 216

    def test_no_leakage_across_runs(self):
        df = pd.DataFrame({
            "XMEAS_1": np.concatenate([np.ones(50) * 10, np.ones(50) * 50]),
            "fault": np.concatenate([np.full(50, 1), np.full(50, 2)]),
            "TIME": np.concatenate([np.arange(50)*3, np.arange(50)*3]),
        })
        result = build_features(df, window=10)
        first_fault2_mean = result.loc[50, "XMEAS_1_mean_10"]
        assert first_fault2_mean == pytest.approx(50.0)

    def test_lag_first_sample_is_nan(self):
        df = pd.DataFrame({
            "XMEAS_1": np.arange(100, dtype=float),
            "fault": 0,
            "TIME": np.arange(100) * 3,
        })
        result = build_features(df, window=5)
        assert np.isnan(result.loc[0, "XMEAS_1_lag1"])
        assert not np.isnan(result.loc[1, "XMEAS_1_lag1"])

    def test_diff_first_sample_is_nan(self):
        df = pd.DataFrame({
            "XMEAS_1": np.arange(100, dtype=float),
            "fault": 0,
            "TIME": np.arange(100) * 3,
        })
        result = build_features(df, window=5)
        assert np.isnan(result.loc[0, "XMEAS_1_diff1"])
        assert result.loc[1, "XMEAS_1_diff1"] == 1.0


class TestGetFeatureColumns:
    def test_excludes_metadata(self):
        df = pd.DataFrame({
            "XMEAS_1": [1.0], "XMV_1": [2.0],
            "TIME": [3.0], "fault": [0],
        })
        cols = get_feature_columns(df)
        assert "TIME" not in cols
        assert "fault" not in cols
        assert "XMEAS_1" in cols   
