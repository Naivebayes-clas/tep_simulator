"""End-to-end pipeline: load → features → tune → detect → classify →
monitor → cost → save reports."""
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

from src.features import build_features, get_feature_columns, SENSOR_COLS
from src.models.baseline import PCABaseline
from src.models.detector import IsolationForestDetector
from src.models.classifier import make_classifier
from src.evaluate import (
    per_fault_metrics, detection_delay, find_onset, cost_based_evaluation
)
from src.data_augmentation import inject_sensor_imperfections
from src.model_monitoring import sliding_window_monitor, detect_model_degradation


def post_onset_drift_mfr(y_pred: np.ndarray, y_fault: np.ndarray,
                         drift_faults: list, onset: int = 100) -> float:
    """Missed-fault rate on drift faults, counting only post-onset samples."""
    post_onset = []
    for fault in drift_faults:
        mask = y_fault == fault
        post_onset.append(y_pred[mask][onset:])
    post_onset = np.concatenate(post_onset)
    return 1 - post_onset.mean()


def main():
    # --- Paths ---
    base = Path(__file__).parent.parent
    reports_dir = base / "reports"
    reports_dir.mkdir(exist_ok=True)
    cfg = yaml.safe_load(open(Path(__file__).parent / "config.yml"))

    # --- Load data ---
    normal = pd.read_csv(base / "data" / "tep_normal.csv")
    faulty = pd.read_csv(base / "data" / "tep_faulty.csv")

    # --- Features ---
    n_feat = build_features(normal, window=cfg["feature_window"])
    f_feat = build_features(faulty, window=cfg["feature_window"])
    feat_cols = get_feature_columns(n_feat)

    X_normal = n_feat[feat_cols].fillna(0).values
    X_faulty = f_feat[feat_cols].fillna(0).values
    y_fault = f_feat["fault"].values

    fault_onset = 100
    drift_faults = [3, 4, 5, 9, 15, 21]

    # ================================================================
    # 1. HYPERPARAMETER TUNING (post-onset only)
    # ================================================================
    print("=" * 60)
    print("  HYPERPARAMETER TUNING (post-onset drift-fault MFR)")
    print("=" * 60)

    # PCA: sweep components
    print("\nPCA (sweep n_components):")
    best_pca_comp, best_pca_mfr = 10, 1.0
    pca_results = []
    for n_comp in [5, 8, 10, 12, 15, 20]:
        pca = PCABaseline(n_components=n_comp).fit(X_normal)
        y_pred = pca.predict_anomaly(X_faulty)
        mfr = post_onset_drift_mfr(y_pred, y_fault, drift_faults, fault_onset)
        far = pca.predict_anomaly(X_normal).mean()
        pca_results.append({"n_components": n_comp, "drift_mfr": mfr, "far": far})
        print(f"  k={n_comp:2d}: drift_mfr={mfr:.3f}, FAR={far:.3f}")
        if mfr < best_pca_mfr:
            best_pca_mfr, best_pca_comp = mfr, n_comp
    print(f"  → Best: k={best_pca_comp}")

    # Isolation Forest: sweep contamination
    print("\nIsolation Forest (sweep contamination):")
    best_if_cont, best_if_mfr = 0.05, 1.0
    if_results = []
    for cont in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]:
        iforest = IsolationForestDetector(n_estimators=200, contamination=cont).fit(X_normal)
        y_pred = iforest.predict_anomaly(X_faulty)
        mfr = post_onset_drift_mfr(y_pred, y_fault, drift_faults, fault_onset)
        far = iforest.predict_anomaly(X_normal).mean()
        if_results.append({"contamination": cont, "drift_mfr": mfr, "far": far})
        print(f"  cont={cont:.2f}: drift_mfr={mfr:.3f}, FAR={far:.3f}")
        if mfr < best_if_mfr and far < 0.05:
            best_if_mfr, best_if_cont = mfr, cont   
    print(f"  → Best: contamination={best_if_cont}")

    pd.DataFrame(pca_results).to_csv(reports_dir / "tuning_pca.csv", index=False)
    pd.DataFrame(if_results).to_csv(reports_dir / "tuning_if.csv", index=False)

    # ================================================================
    # 2. ANOMALY DETECTION (best hyperparams)
    # ================================================================
    print("\n" + "=" * 60)
    print("  ANOMALY DETECTION (clean data)")
    print("=" * 60)

    detectors = {
        "PCA": PCABaseline(n_components=best_pca_comp),
        "IsolationForest": IsolationForestDetector(
            n_estimators=cfg["n_estimators"], contamination=best_if_cont
        ),
    }

    for name, det in detectors.items():
        det.fit(X_normal)
        y_pred = det.predict_anomaly(X_faulty)
        y_true = (y_fault != 0).astype(int)

        # Per-fault table (post-onset only)
        rows = []
        for fault in sorted(set(y_fault)):
            if fault == 0:
                continue
            mask = y_fault == fault
            yt = y_true[mask][fault_onset:]
            yp = y_pred[mask][fault_onset:]
            tp = int(((yt == 1) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            rows.append({
                "fault": int(fault),
                "missed_fault_rate": fn / (tp + fn) if (tp + fn) > 0 else 0.0,
                "false_alarm_rate": fp / len(yt) if len(yt) > 0 else 0.0,
                "detection_delay": detection_delay(yt, yp),
            })
        results = pd.DataFrame(rows)
        print(f"\n--- {name} ---")
        print(results.to_string(index=False))
        results.to_csv(reports_dir / f"per_fault_{name.lower()}.csv", index=False)

        # False alarm rate on normal data
        far = det.predict_anomaly(X_normal).mean()
        print(f"  False alarm rate (normal operation): {far:.4f}")

        # Cost-based evaluation
        mean_mfr = results["missed_fault_rate"].mean()
        costs = cost_based_evaluation(
            far=far, n_normal=len(X_normal),
            mean_missed_rate=mean_mfr, n_fault=len(X_faulty),
        )
        print(f"  Estimated cost: ${costs['total_cost']:,.0f} "
              f"(FA: ${costs['false_alarm_cost']:,.0f} + Missed: ${costs['missed_fault_cost']:,.0f})")

        # Unknown onset detection (min_segment=50)
        print(f"\n  Detected onset vs. true onset (sample {fault_onset}):")
        onset_rows = []
        for fault in sorted(set(y_fault)):
            if fault == 0:
                continue
            mask = y_fault == fault
            scores_f = det.scores(X_faulty[mask])
            threshold = (det.threshold
                         if hasattr(det, 'threshold') and det.threshold is not None
                         else np.percentile(det.scores(X_normal), 99))
            detected_onset = find_onset(scores_f, threshold, min_segment=50)
            onset_rows.append({
                "fault": int(fault),
                "true_onset": fault_onset,
                "detected_onset": detected_onset,
                "delay": detected_onset - fault_onset if detected_onset >= 0 else -1,
            })
        onset_df = pd.DataFrame(onset_rows)
        onset_df.to_csv(reports_dir / f"onset_{name.lower()}.csv", index=False)
        print(onset_df.to_string(index=False))

    # ================================================================
    # 3. FAULT CLASSIFICATION (XGBoost, temporal split)
    # ================================================================
    print("\n" + "=" * 60)
    print("  FAULT CLASSIFICATION (XGBoost, temporal 70/30 split)")
    print("=" * 60)

    X_tr_cls, y_tr_cls = [], []
    X_te_cls, y_te_cls = [], []
    for fault in range(1, 22):
        mask = y_fault == fault
        indices = np.where(mask)[0]
        split = int(len(indices) * 0.7)
        X_tr_cls.append(X_faulty[indices[:split]])
        y_tr_cls.append(np.full(split, fault - 1))
        X_te_cls.append(X_faulty[indices[split:]])
        y_te_cls.append(np.full(len(indices) - split, fault - 1))

    X_tr_cls = np.concatenate(X_tr_cls)
    y_tr_cls = np.concatenate(y_tr_cls)
    X_te_cls = np.concatenate(X_te_cls)
    y_te_cls = np.concatenate(y_te_cls)

    clf = make_classifier("xgboost")
    clf.fit(X_tr_cls, y_tr_cls)
    y_pred_cls = clf.predict(X_te_cls)

    from sklearn.metrics import classification_report
    report = classification_report(
        y_te_cls + 1, y_pred_cls + 1,
        labels=list(range(1, 22)),
        target_names=[f"Fault {i}" for i in range(1, 22)],
        digits=3, zero_division=0,
    )
    print(report)

    # Per-fault accuracy
    test_faults = np.concatenate([
        np.full(int(len(y_fault[y_fault == f]) * 0.3), f) for f in range(1, 22)
    ])
    cls_df = pd.DataFrame({
        "fault": test_faults,
        "predicted": y_pred_cls + 1,
        "correct": (test_faults == y_pred_cls + 1).astype(int),
    })
    per_fault_acc = cls_df.groupby("fault")["correct"].mean().reset_index()
    per_fault_acc.columns = ["fault", "classification_accuracy"]
    per_fault_acc.to_csv(reports_dir / "per_fault_classification.csv", index=False)
    print(f"\nSaved to reports/per_fault_classification.csv")

    # ================================================================
    # 4. AUGMENTED DATA (realistic sensor imperfections)
    # ================================================================
    print("\n" + "=" * 60)
    print("  AUGMENTED DATA (sensor imperfections injected)")
    print("=" * 60)

    aug_params = {
        "noise_level": cfg.get("noise_level", 0.005),
        "drift_rate": cfg.get("drift_rate", 0.0001),
        "missing_rate": cfg.get("missing_rate", 0.005),
        "spike_rate": cfg.get("spike_rate", 0.002),
        "stuck_rate": cfg.get("stuck_rate", 0.001),
    }
    print(f"  Parameters: {aug_params}")

    normal_aug = inject_sensor_imperfections(normal, SENSOR_COLS, seed=42, **aug_params)
    faulty_aug = inject_sensor_imperfections(faulty, SENSOR_COLS, seed=42, **aug_params)

    n_aug_feat = build_features(normal_aug, window=cfg["feature_window"])
    f_aug_feat = build_features(faulty_aug, window=cfg["feature_window"])

    # Imputation: forward-fill within each run (simulates DCS last-valid-value),
    # then median as last resort for leading NaNs from lag/diff features.
    if "fault" in f_aug_feat.columns and f_aug_feat["fault"].nunique() > 1:
        n_aug_feat[feat_cols] = n_aug_feat[feat_cols].ffill().bfill()
        f_aug_feat[feat_cols] = f_aug_feat.groupby("fault")[feat_cols].ffill().bfill()
    else:
        n_aug_feat[feat_cols] = n_aug_feat[feat_cols].ffill().bfill()
        f_aug_feat[feat_cols] = f_aug_feat[feat_cols].ffill().bfill()

    X_normal_aug = n_aug_feat[feat_cols].fillna(
        n_aug_feat[feat_cols].median()
    ).values
    X_faulty_aug = f_aug_feat[feat_cols].fillna(
        f_aug_feat[feat_cols].median()
    ).values
    y_fault_aug = f_aug_feat["fault"].values

    aug_rows = []
    for name, det in [
        ("PCA", PCABaseline(n_components=best_pca_comp)),
        ("IsolationForest", IsolationForestDetector(n_estimators=200, contamination=best_if_cont)),
    ]:
        det.fit(X_normal_aug)
        y_pred_aug = det.predict_anomaly(X_faulty_aug)
        y_true_aug = (y_fault_aug != 0).astype(int)

        for fault in sorted(set(y_fault_aug)):
            if fault == 0:
                continue
            mask = y_fault_aug == fault
            yt = y_true_aug[mask][fault_onset:]
            yp = y_pred_aug[mask][fault_onset:]
            fn = int(((yt == 1) & (yp == 0)).sum())
            tp_fn = int((yt == 1).sum())
            mfr = fn / tp_fn if tp_fn > 0 else 0.0
            aug_rows.append({"method": name, "fault": int(fault), "missed_fault_rate": mfr})

        far_aug = det.predict_anomaly(X_normal_aug).mean()
        aug_rows.append({"method": name, "fault": "FAR", "missed_fault_rate": far_aug})

    aug_df = pd.DataFrame(aug_rows)
    aug_df.to_csv(reports_dir / "augmented_comparison.csv", index=False)

    # Before/after summary
    print("\n  Method          Clean MFR  Aug MFR   Clean FAR  Aug FAR")
    print("  " + "-" * 56)
    for method in ["PCA", "IsolationForest"]:
        clean_df = pd.read_csv(reports_dir / f"per_fault_{method.lower()}.csv")
        clean_mfr = clean_df[clean_df["fault"].isin(drift_faults)]["missed_fault_rate"].mean()

        aug_subset = aug_df[aug_df["method"] == method]
        aug_mfr = aug_subset[aug_subset["fault"].isin(drift_faults)]["missed_fault_rate"].mean()
        aug_far = aug_subset[aug_subset["fault"] == "FAR"]["missed_fault_rate"].values[0]

        # Clean FAR from Section 2 (recompute quickly)
        if method == "PCA":
            clean_det = PCABaseline(n_components=best_pca_comp).fit(X_normal)
        else:
            clean_det = IsolationForestDetector(n_estimators=200, contamination=best_if_cont).fit(X_normal)
        clean_far = clean_det.predict_anomaly(X_normal).mean()

        print(f"  {method:15s}  {clean_mfr:.3f}     {aug_mfr:.3f}     {clean_far:.3f}     {aug_far:.3f}")

    print("\n  ⚠ If Aug FAR >> Clean FAR, the 'improved' MFR is an artifact")
    print("    of a lowered threshold, not genuine fault discrimination.")   

    # ================================================================
    # 5. MODEL MONITORING (PSI + sliding window)
    # ================================================================
    print("\n" + "=" * 60)
    print("  MODEL MONITORING (sliding window PSI)")
    print("=" * 60)

    pca = PCABaseline(n_components=best_pca_comp).fit(X_normal)
    scores_normal = pca.scores(X_normal)
    scores_faulty = pca.scores(X_faulty)

    # Monitor: normal (500) + first 2 faults (960) = 1460 samples.
    # Simulates: "process running normally, then fault 1 starts,
    # then fault 2 starts. When does monitoring catch the shift?"
    monitor_stream = np.concatenate([scores_normal, scores_faulty[:960]])
    reference = scores_normal

    monitor_df = sliding_window_monitor(
        monitor_stream, window=100,
        reference=reference,
        threshold=pca.threshold,
    )
    alerts = detect_model_degradation(monitor_df)
    print(f"  Stream length: {len(monitor_stream)} samples "
          f"(500 normal + 960 faulty)")
    print(f"  Windows monitored: {len(monitor_df)}")
    print(f"  Alerts fired: {len(alerts)}")
    for start, reason in alerts[:10]:
        print(f"    Window at sample {start:4d}: {reason}")
    if len(alerts) > 10:
        print(f"    ... and {len(alerts) - 10} more")

    monitor_df.to_csv(reports_dir / "model_monitoring.csv", index=False)
    print(f"\n  Saved to reports/model_monitoring.csv")

    # ================================================================
    # DONE
    # ================================================================
    print("\n" + "=" * 60)
    print("  ALL DONE. Reports saved to reports/")
    print("=" * 60)


if __name__ == "__main__":
    main()   
