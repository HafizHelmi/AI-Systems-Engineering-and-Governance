"""Turn the original file into the dataset used in the lab.

Source: Statlog (Vehicle Silhouettes), Turing Institute, Glasgow (P. Mowforth and
B. Shepherd), UCI Machine Learning Repository, doi.org/10.24432/C5HG6N.
data/vehicle_raw.csv is the 846-row version from the R package mlbench.
"""

import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = {
    "Comp": "Compactness",
    "Circ": "Circularity",
    "D.Circ": "Distance circularity",
    "Rad.Ra": "Radius ratio",
    "Pr.Axis.Ra": "Axis aspect ratio",
    "Max.L.Ra": "Max length aspect ratio",
    "Scat.Ra": "Scatter ratio",
    "Elong": "Elongatedness",
    "Pr.Axis.Rect": "Axis rectangularity",
    "Max.L.Rect": "Max length rectangularity",
    "Sc.Var.Maxis": "Variance major axis",
    "Sc.Var.maxis": "Variance minor axis",
    "Ra.Gyr": "Radius of gyration",
    "Skew.Maxis": "Skewness major axis",
    "Skew.maxis": "Skewness minor axis",
    "Kurt.maxis": "Kurtosis minor axis",
    "Kurt.Maxis": "Kurtosis major axis",
    "Holl.Ra": "Hollows ratio",
    "Class": "Vehicle",
}
ODD_LIMIT = 40  # Max length aspect ratio: 838 rows are at most 25, the other 8 are 43 to 55


def load_raw():
    return pd.read_csv(DATA / "vehicle_raw.csv").rename(columns=NAMES)


def main():
    raw = load_raw()
    odd = raw["Max length aspect ratio"] >= ODD_LIMIT
    clean = raw[~odd].reset_index(drop=True)
    clean.to_csv(DATA / "vehicle.csv", index=False)
    print(f"{len(raw)} rows read, {odd.sum()} odd rows removed, {len(clean)} rows saved")

    row = {k: int(v) for k, v in clean.iloc[0].drop("Vehicle").items()}
    valid = {"features": row}
    invalid = {"features": {**row, "Elongatedness": "long"}}
    (DATA / "request_valid.json").write_text(json.dumps(valid, indent=2) + "\n")
    (DATA / "request_invalid.json").write_text(json.dumps(invalid, indent=2) + "\n")


if __name__ == "__main__":
    main()
