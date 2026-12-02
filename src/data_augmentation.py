"""Inject realistic sensor imperfections into clean TEP data.

Simulates the kinds of degradation seen in real DCS/SCADA systems:
- Gaussian noise (electrical interference, ADC quantization)
- Linear drift (sensor aging, fouling, calibration decay)
- Spikes (EMI, transient glitches)
- Stuck-at-last-value (sensor failure)
- Missing values (network packet loss, sensor offline)
"""
import numpy as np
import pandas as pd


def inject_sensor_imperfections(
    df: pd.DataFrame,
    sensor_cols: list,
    seed: int = 42,
    noise_level: float = 0.02,
    drift_rate: float = 0.001,
    missing_rate: float = 0.01,
    spike_rate: float = 0.005,
    stuck_rate: float = 0.002,
) -> pd.DataFrame:
    """Apply realistic sensor degradation to clean simulation data."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    n = len(df)

    for col in sensor_cols:
        if col not in df.columns:
            continue
        vals = df[col].values.astype(float)
        std = vals.std() if vals.std() > 0 else 1.0

        # 1. Gaussian noise
        vals = vals + rng.normal(0, noise_level * std, n)

        # 2. Slow linear drift
        drift = np.linspace(0, drift_rate * n * std, n)
        vals = vals + drift

        # 3. Spikes
        n_spikes = max(1, int(spike_rate * n))
        spike_idx = rng.choice(n, n_spikes, replace=False)
        vals[spike_idx] += rng.choice([-1, 1], n_spikes) * 5 * std

        # 4. Stuck-at-last-value
        n_stuck = max(1, int(stuck_rate * n))
        for _ in range(n_stuck):
            start = int(rng.integers(0, max(1, n - 15)))
            length = int(rng.integers(3, 15))
            if start + length <= n:
                vals[start:start + length] = vals[start]

        df[col] = vals

    # 5. Missing values
    n_missing = int(missing_rate * n * len(sensor_cols))
    if n_missing > 0:
        valid_cols = [c for c in sensor_cols if c in df.columns]
        miss_row = rng.integers(0, n, n_missing)
        miss_col = rng.choice(valid_cols, n_missing)
        for r, c in zip(miss_row, miss_col):
            df.iloc[r, df.columns.get_loc(c)] = np.nan

    return df   
