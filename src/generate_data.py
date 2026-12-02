"""Load pre-generated TEP data from the jkitchin repo's data/ directory."""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path.home() / "github_docker" / "tep-simulator" / "data"
OUT = Path(__file__).parent.parent / "data"
OUT.mkdir(exist_ok=True)

COLS = [f"XMEAS_{i}" for i in range(1, 42)] + [f"XMV_{i}" for i in range(1, 12)]


def load_dat(name: str) -> pd.DataFrame:
    data = np.loadtxt(DATA_DIR / name)
    if data.shape[0] == 52:
        data = data.T
    df = pd.DataFrame(data, columns=COLS)
    df["TIME"] = np.arange(len(df)) * 3
    return df


def main():
    normal = load_dat("d00.dat")
    normal["fault"] = 0
    normal.to_csv(OUT / "tep_normal.csv", index=False)
    print(f"Normal: {len(normal)} rows × {normal.shape[1]} cols")

    fault_frames = []
    for i in range(1, 22):
        f = load_dat(f"d{i:02d}.dat")
        f["fault"] = i
        fault_frames.append(f)

    faulty = pd.concat(fault_frames, ignore_index=True)
    faulty.to_csv(OUT / "tep_faulty.csv", index=False)
    print(f"Faulty: {len(faulty)} rows × {faulty.shape[1]} cols "
          f"({faulty['fault'].nunique()} fault types)")


if __name__ == "__main__":
    main()   
