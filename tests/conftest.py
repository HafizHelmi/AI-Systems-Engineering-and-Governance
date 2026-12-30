from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def vehicles():
    return pd.read_csv(ROOT / "data" / "vehicle.csv")


@pytest.fixture(scope="session")
def inputs(vehicles):
    return [c for c in vehicles if c != "Vehicle"]
