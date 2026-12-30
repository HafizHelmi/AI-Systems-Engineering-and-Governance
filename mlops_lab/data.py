"""Load a dataset and check that it can be used."""

from pathlib import Path

import pandas as pd

MIN_ROWS = 100


class DataError(ValueError):
    """The dataset cannot be used. The message is written for the user."""


def load_table(source, name=None):
    """Read a CSV or Excel file from a path or an uploaded file."""
    suffix = Path(name or getattr(source, "name", str(source))).suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(source)
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(source)
        else:
            raise DataError("Use a CSV or Excel (.xlsx) file.")
    except (ValueError, pd.errors.ParserError) as err:
        if isinstance(err, DataError):
            raise
        raise DataError(f"The file could not be read: {err}") from err
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) < MIN_ROWS:
        raise DataError(f"The file has {len(df)} rows. At least {MIN_ROWS} are needed.")
    return df


def summarise(df):
    """One row per column: type, missing cells and distinct values."""
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Type": ["number" if pd.api.types.is_numeric_dtype(df[c]) else "text" for c in df],
            "Missing": df.isna().sum().to_numpy(),
            "Distinct": df.nunique().to_numpy(),
        }
    )


def usable_features(df, target=None):
    """Numeric columns, plus text columns with few enough categories to encode."""
    return [
        c
        for c in df.columns
        if c != target
        and df[c].nunique() > 1
        and (pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 20)
    ]


def split_xy(df, target, features, task):
    """Return the inputs and the target, after removing rows without a target."""
    missing = [c for c in [target, *features] if c not in df.columns]
    if missing:
        raise DataError(f"Column not found: {', '.join(missing)}")
    if not features:
        raise DataError("Choose at least one input column.")
    df = df.dropna(subset=[target])
    y = df[target]
    if task == "regression":
        if not pd.api.types.is_numeric_dtype(y):
            raise DataError("A regression target must be a number.")
        y = y.to_numpy(dtype=float)
    else:
        if y.nunique() < 2:
            raise DataError("A classification target needs at least two classes.")
        if y.value_counts().min() < 10:
            raise DataError("Every class needs at least 10 rows.")
        y = y.astype(str).to_numpy(dtype=object)
    return df[features].reset_index(drop=True), y
