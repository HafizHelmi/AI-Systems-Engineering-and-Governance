"""Record a run in MLflow."""

import os

URI = "sqlite:///mlflow.db"


def log_run(bundle, uri=URI):
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow  # imported here because the public web app does not need MLflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(f"custom-{bundle['task']}")
    s = bundle["settings"]
    detail = f"k={s['k']}" if bundle["task"] == "clustering" else f"C={s['C']:g}"
    name = "random_forest" if s["model"] == "random_forest" else f"{s['model']} {detail}"
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(
            {
                **bundle["settings"],
                "target": bundle["target"],
                "n_features": len(bundle["features"]),
                "dataset": bundle["dataset"],
                "data_sha256": bundle["data_sha256"],
            }
        )
        mlflow.log_metrics(bundle["metrics"])
        return run.info.run_id
