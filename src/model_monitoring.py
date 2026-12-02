"""Monitor detector performance over time using PSI and sliding windows.

Detects when input data distribution shifts (data drift) or when the
model's flag rate changes (performance drift) — the core of model
monitoring in an industrial deployment.
"""
import numpy as np
import pandas as pd


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index.

    0.0     = no change
    <0.1    = negligible
    0.1–0.2 = moderate drift
    >0.2    = significant drift (model likely degraded)
    """
    all_min = min(reference.min(), current.min())
    all_max = max(reference.max(), current.max())
    if all_max == all_min:
        return 0.0
    bins = np.linspace(all_min, all_max, n_bins + 1)
    ref_hist, _ = np.histogram(reference, bins=bins)
    cur_hist, _ = np.histogram(current, bins=bins)
    ref_hist = np.clip(ref_hist, 1, None).astype(float)
    cur_hist = np.clip(cur_hist, 1, None).astype(float)
    ref_hist = ref_hist / ref_hist.sum()
    cur_hist = cur_hist / cur_hist.sum()
    return float(np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist)))


def sliding_window_monitor(
    scores: np.ndarray,
    window: int = 100,
    reference: np.ndarray = None,
    threshold: float = None,
) -> pd.DataFrame:
    """Slide a window over the score stream.

    At each position compute:
    - mean_score: average anomaly score
    - psi: data drift vs. reference
    - flag_rate: fraction above threshold (operational FAR)

    Returns one row per window position.
    """
    if reference is None:
        reference = scores[:window]
    if threshold is None:
        threshold = np.percentile(reference, 99)

    rows = []
    for start in range(0, max(1, len(scores) - window), window // 2):
        current = scores[start:start + window]
        if len(current) < window // 2:
            break
        rows.append({
            "window_start": start,
            "mean_score": float(current.mean()),
            "psi": compute_psi(reference, current),
            "flag_rate": float((current > threshold).mean()),
        })
    return pd.DataFrame(rows)


def detect_model_degradation(
    monitor_df: pd.DataFrame,
    psi_threshold: float = 0.2,
    far_threshold: float = 0.10,
) -> list:
    """Return list of (window_start, reason) where monitoring fires."""
    alerts = []
    for _, row in monitor_df.iterrows():
        reasons = []
        if row["psi"] > psi_threshold:
            reasons.append(f"PSI={row['psi']:.3f} > {psi_threshold}")
        if row["flag_rate"] > far_threshold:
            reasons.append(f"flag_rate={row['flag_rate']:.3f} > {far_threshold}")
        if reasons:
            alerts.append((int(row["window_start"]), "; ".join(reasons)))
    return alerts   
