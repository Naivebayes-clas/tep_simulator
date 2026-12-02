"""Time-based features: rolling stats, lags, rate of change per sensor."""
import pandas as pd
import numpy as np

SENSOR_COLS = [f"XMEAS_{i}" for i in range(1, 42)]


def build_features(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Add rolling mean/std, 1-step lag, and 1-step diff per sensor.

    If the DataFrame contains multiple fault runs (concatenated), features
    are computed per-run to prevent leakage across boundaries.
    """
    df = df.copy()
    new_cols = {}

    if "fault" in df.columns and df["fault"].nunique() > 1:
        for col in SENSOR_COLS:
            if col not in df.columns:
                continue
            new_cols[f"{col}_mean_{window}"] = (
                df.groupby("fault")[col].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )
            )
            new_cols[f"{col}_std_{window}"] = (
                df.groupby("fault")[col].transform(
                    lambda x: x.rolling(window, min_periods=1).std()
                )
            )
            new_cols[f"{col}_lag1"] = df.groupby("fault")[col].shift(1)
            new_cols[f"{col}_diff1"] = df.groupby("fault")[col].diff()
    else:
        for col in SENSOR_COLS:
            if col not in df.columns:
                continue
            new_cols[f"{col}_mean_{window}"] = df[col].rolling(window, min_periods=1).mean()
            new_cols[f"{col}_std_{window}"] = df[col].rolling(window, min_periods=1).std()
            new_cols[f"{col}_lag1"] = df[col].shift(1)
            new_cols[f"{col}_diff1"] = df[col].diff()

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """All sensor + engineered columns (exclude metadata)."""
    exclude = {"TIME", "fault"}
    return [c for c in df.columns if c not in exclude]   
