"""Check one input row and predict it. The web app and the API share this code."""

import math

import numpy as np
import pandas as pd


class FeatureError(ValueError):
    """One or more inputs were rejected. `problems` lists each field and the reason."""

    def __init__(self, problems):
        super().__init__("; ".join(f"{p['field']}: {p['msg']}" for p in problems))
        self.problems = problems


def check_features(spec, values):
    """Reject missing, unknown and wrongly typed inputs before they reach the model."""
    problems = [
        {"field": name, "msg": "unknown field", "input": values[name]}
        for name in values
        if name not in spec
    ]
    for name, rule in spec.items():
        value = values.get(name)
        if value is None:
            problems.append({"field": name, "msg": "field required", "input": None})
        elif rule["type"] == "number":
            # bool is a kind of int in Python, so it has to be excluded by name.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append({"field": name, "msg": "must be a number", "input": value})
            elif not math.isfinite(value):
                problems.append({"field": name, "msg": "must be finite", "input": str(value)})
        elif value not in rule["options"]:
            msg = f"must be one of: {', '.join(rule['options'])}"
            problems.append({"field": name, "msg": msg, "input": value})
    if problems:
        raise FeatureError(problems)


def predict_one(bundle, values):
    """Return the prediction with everything needed to decide whether to trust it."""
    spec = bundle["features"]
    check_features(spec, values)
    row = pd.DataFrame([{name: values[name] for name in spec}])
    pipe = bundle["pipeline"]
    raw = pipe.predict(row)[0]

    result = {
        "task": bundle["task"],
        "target": bundle["target"],
        "model": bundle["model_name"],
        "prediction": str(raw) if bundle["task"] == "classification" else float(raw),
        "probabilities": None,
    }
    if bundle["task"] == "clustering":
        result["prediction"] = int(raw)
    if bundle["task"] == "classification":
        chances = pipe.predict_proba(row)[0]
        result["probabilities"] = {
            str(c): round(float(p), 4) for c, p in zip(pipe.classes_, chances, strict=True)
        }

    known = bundle["novelty"]
    z = np.asarray(pipe[:-1].transform(row), dtype=float)
    distance = float(np.sqrt(((known["points"] - z) ** 2).sum(axis=1)).min())
    result["unfamiliar"] = distance > known["limit"]
    result["outside_range"] = [
        name
        for name, rule in spec.items()
        if rule["type"] == "number" and not rule["min"] <= values[name] <= rule["max"]
    ]
    return result


def model_info(bundle):
    """The parts of a bundle that are safe and useful to show."""
    keys = ("task", "target", "model_name", "settings", "features", "metrics")
    more = ("dataset", "data_sha256", "train_rows", "trained_at", "sklearn")
    info = {k: bundle[k] for k in keys + more}
    info["classes"] = (
        [str(c) for c in bundle["pipeline"].classes_]
        if bundle["task"] == "classification"
        else None
    )
    return info
