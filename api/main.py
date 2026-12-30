"""Prediction service. Interactive documentation: http://localhost:8000/docs"""

from enum import Enum
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from mlops_lab.predict import FeatureError, model_info, predict_one
from mlops_lab.training import load_bundle, model_path

app = FastAPI(title="BSD3513 Lab 6 - Vehicle type API", version="1.0.0")
_cache = {}

EXAMPLE = {
    "Compactness": 95, "Circularity": 48, "Distance circularity": 83, "Radius ratio": 178,
    "Axis aspect ratio": 72, "Max length aspect ratio": 10, "Scatter ratio": 162,
    "Elongatedness": 42, "Axis rectangularity": 20, "Max length rectangularity": 159,
    "Variance major axis": 176, "Variance minor axis": 379, "Radius of gyration": 184,
    "Skewness major axis": 70, "Skewness minor axis": 6, "Kurtosis minor axis": 16,
    "Kurtosis major axis": 187, "Hollows ratio": 197,
}  # fmt: skip


class Task(str, Enum):
    regression = "regression"
    classification = "classification"
    clustering = "clustering"


class PredictRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"features": EXAMPLE}})
    features: dict[str, Any]


def get_bundle(task):
    """Load a model once, and again only if its file changes."""
    path = model_path(task)
    if not path.exists():
        raise HTTPException(404, f"No {task} model has been saved yet.")
    stamp = path.stat().st_mtime_ns
    if _cache.get(task, (None,))[0] != stamp:
        _cache[task] = (stamp, load_bundle(task))
    return _cache[task][1]


@app.exception_handler(FeatureError)
def reject_features(_, err):
    detail = [
        {
            "type": "feature_error",
            "loc": ["body", "features", p["field"]],
            "msg": p["msg"],
            "input": p["input"],
        }
        for p in err.problems
    ]
    return JSONResponse({"detail": detail}, status_code=422)


@app.get("/health")
def health():
    return {"status": "ok", "models": [t.value for t in Task if model_path(t.value).exists()]}


@app.get("/models/{task}")
def read_model(task: Task):
    return model_info(get_bundle(task.value))


@app.post("/predict/custom/{task}")
def predict_custom(task: Task, request: PredictRequest):
    return predict_one(get_bundle(task.value), request.features)
