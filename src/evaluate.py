"""Per-fault metrics: missed-fault rate, false alarms, detection delay,
and cost-based evaluation."""
import numpy as np
import pandas as pd


def detection_delay(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean samples between fault onset and first positive prediction."""
    delays = []
    in_fault = False
    detected = False
    onset = 0
    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_fault:
            in_fault = True
            detected = False
            onset = i
        if in_fault and not detected and y_pred[i] == 1:
            detected = True
            delays.append(i - onset)
        if y_true[i] == 0 and in_fault:
            in_fault = False
    return float(np.mean(delays)) if delays else 0.0


def find_onset(scores: np.ndarray, threshold: float, min_segment: int = 20) -> int:
    """Find first sample where scores exceed threshold for min_segment
    consecutive samples. Returns -1 if never detected."""
    above = scores > threshold
    count = 0
    for i in range(len(above)):
        if above[i]:
            count += 1
            if count >= min_segment:
                return i - min_segment + 1
        else:
            count = 0
    return -1


def per_fault_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, fault_labels: np.ndarray
) -> pd.DataFrame:
    """Compute metrics per fault type."""
    rows = []
    for fault in sorted(set(fault_labels)):
        if fault == 0:
            continue
        mask = fault_labels == fault
        yt, yp = y_true[mask], y_pred[mask]
        if len(yt) == 0:
            continue
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        rows.append({
            "fault": int(fault),
            "missed_fault_rate": fn / (tp + fn) if (tp + fn) > 0 else 0.0,
            "false_alarm_rate": fp / len(yt) if len(yt) > 0 else 0.0,
            "detection_delay": detection_delay(yt, yp),
            "n_samples": int(len(yt)),
        })
    return pd.DataFrame(rows)


def cost_based_evaluation(
    far: float,
    n_normal: int,
    mean_missed_rate: float,
    n_fault: int,
    cost_false_alarm: float = 200.0,
    cost_missed_fault: float = 5000.0,
) -> dict:
    """Estimate total cost of operating the detector.

    In a real plant:
    - False alarm: operator investigates, finds nothing. ~$200 (labor).
    - Missed fault: process runs degraded for hours. ~$5,000 (quality loss).
    """
    fa_cost = far * n_normal * cost_false_alarm
    missed_cost = mean_missed_rate * n_fault * cost_missed_fault
    return {
        "false_alarm_cost": fa_cost,
        "missed_fault_cost": missed_cost,
        "total_cost": fa_cost + missed_cost,
    }   
