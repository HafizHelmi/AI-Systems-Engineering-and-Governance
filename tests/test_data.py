import io

import pandas as pd
import pytest

from mlops_lab.data import DataError, load_table, split_xy, usable_features


def as_csv(df):
    return io.StringIO(df.to_csv(index=False))


def test_dataset_is_clean(vehicles):
    assert vehicles.shape == (838, 19)
    assert vehicles.isna().sum().sum() == 0
    assert vehicles["Max length aspect ratio"].max() < 40


def test_small_file_is_rejected(vehicles):
    with pytest.raises(DataError, match="At least 100"):
        load_table(as_csv(vehicles.head(99)), "small.csv")


def test_other_file_types_are_rejected():
    with pytest.raises(DataError, match="CSV or Excel"):
        load_table(io.StringIO("a"), "notes.txt")


def test_excel_file_can_be_read(vehicles, tmp_path):
    path = tmp_path / "vehicles.xlsx"
    vehicles.to_excel(path, index=False)
    pd.testing.assert_frame_equal(load_table(path), vehicles, check_dtype=False)


def test_target_and_constant_columns_are_not_inputs(vehicles):
    df = vehicles.assign(same=1)
    features = usable_features(df, "Vehicle")
    assert len(features) == 18
    assert "same" not in features and "Vehicle" not in features


def test_text_target_is_rejected_for_regression(vehicles, inputs):
    with pytest.raises(DataError, match="must be a number"):
        split_xy(vehicles, "Vehicle", inputs, "regression")
