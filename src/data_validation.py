"""Validate TEP sensor data: ranges, missing values, sampling consistency."""
import pandas as pd
import numpy as np
from pathlib import Path

EXPECTED_RANGES = {
    "XMEAS_21": (0, 100),
    "XMEAS_22": (0, 100),
    "XMEAS_23": (0, 100),
    "XMEAS_24": (0, 100),
    "XMEAS_25": (0, 100),
    "XMEAS_26": (0, 100),
    "XMEAS_31": (0, 100),
    "XMEAS_32": (0, 100),
    "XMEAS_41": (0, 100),
}


def validate(df: pd.DataFrame, name: str) -> dict:
    report = {"file": name, "rows": len(df), "cols": len(df.columns)}
    missing = df.isnull().sum()
    report["missing_total"] = int(missing.sum())
    if missing.sum() > 0:
        report["missing_by_col"] = missing[missing > 0].to_dict()

    out_of_range = {}
    for col, (lo, hi) in EXPECTED_RANGES.items():
        if col in df.columns:
            n_bad = int(((df[col] < lo) | (df[col] > hi)).sum())
            if n_bad > 0:
                out_of_range[col] = n_bad
    report["out_of_range"] = out_of_range

    if "TIME" in df.columns:
        diffs = df["TIME"].diff().dropna()
        report["sampling_interval_mean"] = float(diffs.mean())
        report["sampling_interval_std"] = float(diffs.std())

    if "fault" in df.columns:
        counts = df["fault"].value_counts().sort_index()
        report["fault_counts"] = counts.to_dict()

    return report


def main():
    base = Path(__file__).parent.parent
    normal = pd.read_csv(base / "data" / "tep_normal.csv")
    faulty = pd.read_csv(base / "data" / "tep_faulty.csv")

    for name, df in [("normal", normal), ("faulty", faulty)]:
        r = validate(df, name)
        print(f"\n{'=' * 50}")
        print(f"  {name.upper()}")
        print(f"{'=' * 50}")
        for k, v in r.items():
            if k == "fault_counts":
                print(f"  {k}:")
                for fault, n in v.items():
                    print(f"    fault {fault:2d}: {n} samples")
            else:
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()   
