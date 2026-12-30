"""Build, evaluate and save models. Used by the web app and by train_custom."""

import hashlib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from .data import split_xy

SEED = 42
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS = {
    "regression": ("ridge", "random_forest", "svm"),
    "classification": ("logistic", "random_forest", "svm"),
    "clustering": ("kmeans",),
}
# The score used to compare runs, and whether a higher value is better.
SELECT_BY = {
    "regression": ("cv_mae", False),
    "classification": ("cv_accuracy", True),
    "clustering": ("silhouette", True),
}


@dataclass(frozen=True)
class Settings:
    """Everything that can be changed between two runs."""

    model: str
    C: float = 1.0  # used by svm, logistic and ridge
    k: int = 3  # used by kmeans
    scale: bool = True
    test_size: float = 0.2


def make_preprocessor(X, scale=True):
    numeric = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
    text = [c for c in X if c not in numeric]
    steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    return ColumnTransformer(
        [
            ("num", make_pipeline(*steps), numeric),
            (
                "text",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                text,
            ),
        ]
    )


def make_estimator(task, s):
    if s.model not in MODELS[task]:
        raise ValueError(f"{s.model} is not a {task} model. Choose from {MODELS[task]}.")
    if task == "classification":
        if s.model == "logistic":
            return LogisticRegression(C=s.C, max_iter=5000)
        if s.model == "random_forest":
            return RandomForestClassifier(300, random_state=SEED)
        # One SVM per class, with its margin turned into a probability.
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
        return CalibratedClassifierCV(OneVsRestClassifier(SVC(C=s.C)), cv=folds, ensemble=False)
    if task == "regression":
        if s.model == "ridge":
            return Ridge(alpha=1 / s.C)
        if s.model == "random_forest":
            return RandomForestRegressor(300, random_state=SEED)
        return SVR(C=s.C)
    return KMeans(s.k, n_init=10, random_state=SEED)


def score(task, y, pred):
    if task == "classification":
        return {
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
        }
    return {
        "mae": mean_absolute_error(y, pred),
        "rmse": root_mean_squared_error(y, pred),
        "r2": r2_score(y, pred),
    }


def novelty_reference(pipeline, X, limit=5000):
    """How far apart known rows normally are, so that unfamiliar input can be flagged."""
    Z = np.asarray(pipeline[:-1].transform(X), dtype=float)
    if len(Z) > limit:
        Z = Z[np.random.default_rng(SEED).choice(len(Z), limit, replace=False)]
    # Column 0 is each row's distance to itself, so column 1 is its nearest neighbour.
    gaps = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)[0][:, 1]
    return {"points": Z, "limit": float(np.quantile(gaps, 0.95))}


def describe_features(X):
    """The type, range and typical value of each input. The API checks requests with this."""
    out = {}
    for c in X:
        if pd.api.types.is_numeric_dtype(X[c]):
            out[c] = {
                "type": "number",
                "min": float(X[c].min()),
                "max": float(X[c].max()),
                "default": float(X[c].median()),
            }
        else:
            values = sorted(X[c].dropna().astype(str).unique())
            out[c] = {"type": "text", "options": values, "default": str(X[c].mode()[0])}
    return out


def train(df, task, settings, target=None, features=None, dataset="dataset"):
    """Train one model. Returns the bundle to save and the details shown in the app."""
    features = list(features or [])
    if task == "clustering":
        X = df[features].dropna().reset_index(drop=True)
        X_train, details = X, {}
        pipe = make_pipeline(make_preprocessor(X, settings.scale), make_estimator(task, settings))
        labels = pipe.fit_predict(X)
        Z = pipe[:-1].transform(X)
        metrics = {
            "silhouette": silhouette_score(Z, labels),
            "inertia": float(pipe[-1].inertia_),
            "smallest_cluster": int(np.bincount(labels).min()),
        }
        details["labels"] = labels
        details["profile"] = X.assign(cluster=labels).groupby("cluster").mean(numeric_only=True)
    else:
        X, y = split_xy(df, target, features, task)
        is_class = task == "classification"
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=settings.test_size, stratify=y if is_class else None, random_state=SEED
        )
        pipe = make_pipeline(make_preprocessor(X, settings.scale), make_estimator(task, settings))
        folds = (StratifiedKFold if is_class else KFold)(5, shuffle=True, random_state=SEED)
        name, scoring, sign = (
            ("cv_accuracy", "accuracy", 1)
            if is_class
            else ("cv_mae", "neg_mean_absolute_error", -1)
        )
        cv = sign * cross_val_score(pipe, X_train, y_train, cv=folds, scoring=scoring)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        dummy = (DummyClassifier() if is_class else DummyRegressor()).fit(X_train, y_train)
        metrics = {
            **score(task, y_test, pred),
            name: float(cv.mean()),
            "cv_std": float(cv.std()),
            **{f"baseline_{k}": v for k, v in score(task, y_test, dummy.predict(X_test)).items()},
        }
        details = {"y_test": y_test, "pred": pred, "X_test": X_test}

    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    bundle = {
        "task": task,
        "target": target,
        "model_name": settings.model,
        "settings": asdict(settings),
        "pipeline": pipe,
        "features": describe_features(X_train),
        "novelty": novelty_reference(pipe, X_train),
        "metrics": metrics,
        "dataset": dataset,
        "data_sha256": hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:12],
        "train_rows": len(X_train),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn": sklearn.__version__,
    }
    return bundle, details


def model_path(task, folder=None):
    return Path(folder or MODEL_DIR) / f"custom_{task}.joblib"


def save_bundle(bundle, folder=None):
    path = model_path(bundle["task"], folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(task, folder=None):
    path = model_path(task, folder)
    if not path.exists():
        raise FileNotFoundError(f"No {task} model has been saved yet.")
    return joblib.load(path)
