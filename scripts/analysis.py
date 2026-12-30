"""Produce the numbers and figures behind the data analysis in the report.

Run after scripts/prepare_data.py. Writes reports/*.png, reports/analysis.json
and data/examples.json.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prepare_data import ODD_LIMIT, load_raw
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)

from mlops_lab.gate import CONFIDENCE_LIMIT, GROUPS, decide
from mlops_lab.predict import predict_one
from mlops_lab.training import (
    SEED,
    Settings,
    describe_features,
    make_estimator,
    make_preprocessor,
    novelty_reference,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports"
ORDER = ["bus", "van", "opel", "saab"]
LABEL = {"bus": "Bus", "van": "Van", "opel": "Opel", "saab": "Saab"}
COLOUR = {"bus": "#b45309", "van": "#0f766e", "opel": "#6d28d9", "saab": "#a78bfa"}
FINAL = Settings("svm", C=100.0)
OVERLAP = ["Scatter ratio", "Axis rectangularity", "Elongatedness"]


def pipe(X, s=FINAL):
    from sklearn.pipeline import make_pipeline

    return make_pipeline(make_preprocessor(X, s.scale), make_estimator("classification", s))


def grouped(labels):
    return np.array([GROUPS[v] for v in labels], dtype=object)


def group_table(probabilities, classes):
    table = pd.DataFrame(probabilities, columns=classes)
    return table.T.groupby(GROUPS).sum().T


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    res = {}
    raw = load_raw()
    odd = raw["Max length aspect ratio"] >= ODD_LIMIT
    df = raw[~odd].reset_index(drop=True)
    X, y = df.drop(columns="Vehicle"), df["Vehicle"].to_numpy(dtype=object)

    # Finding 1: eight odd rows
    a = "Max length aspect ratio"
    res["odd"] = {
        "rows": int(odd.sum()),
        "by_vehicle": raw[odd]["Vehicle"].value_counts().to_dict(),
        "odd_range": [raw[odd][a].min(), raw[odd][a].max()],
        "normal_max": raw[~odd][a].max(),
        "missing": int(raw.isna().sum().sum()),
        "duplicates": int(raw.duplicated().sum()),
        "std_with": raw[a].std(),
        "std_without": df[a].std(),
    }
    res["class_counts"] = df["Vehicle"].value_counts().to_dict()

    # Finding 2: elongatedness separates vans; the two cars overlap
    res["elongatedness"] = {
        v: {q: float(df.loc[df.Vehicle == v, "Elongatedness"].quantile(p))
            for q, p in (("q1", 0.25), ("median", 0.5), ("q3", 0.75))}
        for v in ORDER
    }  # fmt: skip
    car = df[df.Vehicle.isin(["opel", "saab"])]
    gap = {}
    for c in X:
        o, s = car.loc[car.Vehicle == "opel", c], car.loc[car.Vehicle == "saab", c]
        gap[c] = abs(o.mean() - s.mean()) / np.sqrt((o.var() + s.var()) / 2)
    res["largest_car_gap"] = max(gap.items(), key=lambda t: t[1])
    van, rest = X[y == "van"]["Elongatedness"], X[y != "van"]["Elongatedness"]
    res["van_gap_elongatedness"] = abs(van.mean() - rest.mean()) / np.sqrt(
        (van.var() + rest.var()) / 2
    )

    fig, (p1, p2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    p1.scatter(df[a], df["Axis aspect ratio"], s=12, color="#9ca3af", label="838 normal rows")
    p1.scatter(
        raw[odd][a], raw[odd]["Axis aspect ratio"], s=34, color="#b91c1c", label="8 odd rows"
    )
    p1.set(xlabel=a, ylabel="Axis aspect ratio", title="Eight rows sit far from the rest")
    p1.legend(frameon=False, loc="lower right")
    boxes = p2.boxplot(
        [df.loc[df.Vehicle == v, "Elongatedness"] for v in ORDER],
        tick_labels=[LABEL[v] for v in ORDER], patch_artist=True, widths=0.55,
        medianprops={"color": "black"}, flierprops={"markersize": 3},
    )  # fmt: skip
    for patch, v in zip(boxes["boxes"], ORDER, strict=True):
        patch.set_facecolor(COLOUR[v])
        patch.set_alpha(0.65)
    p2.set(ylabel="Elongatedness", title="Vans stand out; the two cars look alike")
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=200)

    # Finding 3: overlapping measurements
    corr = X.corr()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
    res["strongest_pairs"] = {
        f"{i} / {j}": v for (i, j), v in pairs[pairs.abs() > 0.95].sort_values().items()
    }

    # Model comparison: 5 folds repeated 10 times on the training part only
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    res["split"] = [len(X_tr), len(X_te)]
    many = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    options = {
        "logistic": Settings("logistic"),
        "random_forest": Settings("random_forest"),
        "svm C=1": Settings("svm", C=1),
        "svm C=10": Settings("svm", C=10),
        "svm C=100": FINAL,
        "svm C=1000": Settings("svm", C=1000),
    }
    res["comparison"] = {}
    for name, s in options.items():
        cv = cross_val_score(pipe(X_tr, s), X_tr, y_tr, cv=many, n_jobs=-1)
        pred = pipe(X_tr, s).fit(X_tr, y_tr).predict(X_te)
        res["comparison"][name] = {
            "repeated_cv": cv.mean(), "sd": cv.std(), "test": accuracy_score(y_te, pred),
            "test_grouped": accuracy_score(grouped(y_te), grouped(pred)),
        }  # fmt: skip
    raw_cv = cross_val_score(
        pipe(raw.drop(columns="Vehicle")), raw.drop(columns="Vehicle"),
        raw["Vehicle"].to_numpy(dtype=object), cv=many, n_jobs=-1,
    )  # fmt: skip
    res["all_rows_cv"] = {
        "with_odd": raw_cv.mean(),
        "without_odd": cross_val_score(pipe(X), X, y, cv=many, n_jobs=-1).mean(),
    }

    # Final model on the test set
    model = pipe(X_tr).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    grid = confusion_matrix(y_te, pred, labels=ORDER)
    res["confusion"] = grid.tolist()
    res["report"] = classification_report(y_te, pred, output_dict=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.5))
    ax.imshow(grid, cmap="BuGn", vmin=0, vmax=60)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, grid[i, j], ha="center", va="center", fontsize=12)
    names = [LABEL[v] for v in ORDER]
    ax.set(xticks=range(4), yticks=range(4), xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="Actual")  # fmt: skip
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "confusion.png", dpi=200)

    # Confidence limit, chosen on training data only
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe(X_tr), X_tr, y_tr, cv=folds, method="predict_proba")
    res["limits"] = {}
    sets = (("train_oof", oof, y_tr), ("test", model.predict_proba(X_te), y_te))
    for name, chances, truth in sets:
        g = group_table(chances, model.classes_)
        wrong = g.idxmax(axis=1).to_numpy(dtype=object) != grouped(truth)
        sure = g.max(axis=1).to_numpy()
        counts = {
            f"{t:.2f}": {
                "referred": int((sure < t).sum()),
                "wrong_accepted": int((wrong & (sure >= t)).sum()),
            }
            for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)
        }
        res["limits"][name] = counts | {"rows": len(truth)}

    # The gate rule on the test set, on the odd rows and on a type it has never seen
    def outcome(fitted, base, rows, truth=None):
        bundle = {
            "task": "classification", "target": "Vehicle", "model_name": "svm",
            "pipeline": fitted, "features": describe_features(base),
            "novelty": novelty_reference(fitted, base),
        }  # fmt: skip
        d = [decide(predict_one(bundle, r)) for r in rows.to_dict("records")]
        ok = np.array([not x["reasons"] for x in d])
        out = {
            "rows": len(rows),
            "accepted_confidence_only": int(sum(x["confidence"] >= CONFIDENCE_LIMIT for x in d)),
            "accepted_full_rule": int(ok.sum()),
            "answers": pd.Series([x["group"] for x in d]).value_counts().to_dict(),
        }
        if truth is not None:
            wrong = np.array([x["group"] for x in d], dtype=object) != grouped(truth)
            out |= {"wrong": int(wrong.sum()), "wrong_accepted": int((wrong & ok).sum())}
        return out, d

    res["gate_test"], decisions = outcome(model, X_tr, X_te, y_te)
    res["gate_odd_rows"], _ = outcome(model, X_tr, raw[odd].drop(columns="Vehicle"))
    res["unseen"] = {}
    for v in ("van", "bus"):
        keep = y_tr != v
        fitted = pipe(X_tr).fit(X_tr[keep], y_tr[keep])
        res["unseen"][v], _ = outcome(fitted, X_tr[keep], X[y == v])

    # Examples for the home page: clear test rows, one doubtful row and one odd row
    examples = {}
    sure = np.array([d["confidence"] if not d["reasons"] else 0 for d in decisions])
    for v, title in (
        ("van", "Van"),
        ("bus", "Bus"),
        ("saab", "Car (Saab)"),
        ("opel", "Car (Opel)"),
    ):
        rows = np.where((y_te == v) & (pred == v))[0]
        examples[title] = X_te.iloc[rows[np.argmax(sure[rows])]].to_dict()
    low = np.argmin([d["confidence"] for d in decisions])
    examples["Doubtful outline"] = X_te.iloc[low].to_dict()
    res["doubtful_actual"] = y_te[low]
    examples["Odd outline (one of the 8 removed rows)"] = (
        raw[odd].drop(columns="Vehicle").iloc[0].to_dict()
    )
    (ROOT / "data" / "examples.json").write_text(json.dumps(examples, indent=1) + "\n")
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "report"}, default=float, indent=1))


if __name__ == "__main__":
    main()
