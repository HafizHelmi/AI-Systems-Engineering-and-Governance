"""Get predictions from the API when API_URL is set, otherwise from the saved file."""

import os

import requests

from .predict import FeatureError, model_info, predict_one
from .training import load_bundle

TIMEOUT = 10


def api_url():
    return os.environ.get("API_URL", "").rstrip("/")


def get_model_info(task):
    if not api_url():
        return model_info(load_bundle(task))
    reply = requests.get(f"{api_url()}/models/{task}", timeout=TIMEOUT)
    if reply.status_code == 404:
        raise FileNotFoundError(reply.json()["detail"])
    reply.raise_for_status()
    return reply.json()


def get_prediction(task, values):
    if not api_url():
        return predict_one(load_bundle(task), values)
    url = f"{api_url()}/predict/custom/{task}"
    reply = requests.post(url, json={"features": values}, timeout=TIMEOUT)
    if reply.status_code == 422:
        raise FeatureError(
            [
                {"field": str(e["loc"][-1]), "msg": e["msg"], "input": e.get("input")}
                for e in reply.json()["detail"]
            ]
        )
    reply.raise_for_status()
    return reply.json()
