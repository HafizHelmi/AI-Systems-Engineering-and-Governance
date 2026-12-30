import pytest

from mlops_lab.predict import FeatureError, predict_one
from mlops_lab.train_custom import main
from mlops_lab.training import Settings, load_bundle, save_bundle, train


@pytest.fixture(scope="module")
def classifier(vehicles, inputs):
    return train(vehicles, "classification", Settings("svm", C=100), "Vehicle", inputs)[0]


def test_classifier_beats_the_baseline(classifier):
    m = classifier["metrics"]
    assert m["accuracy"] > 0.80 > m["baseline_accuracy"]


def test_regression_beats_the_baseline(vehicles, inputs):
    features = [c for c in inputs if c != "Elongatedness"]
    m = train(vehicles, "regression", Settings("ridge"), "Elongatedness", features)[0]["metrics"]
    assert m["mae"] < m["baseline_mae"] / 2


def test_clustering_gives_the_requested_number_of_groups(vehicles, inputs):
    bundle, details = train(vehicles, "clustering", Settings("kmeans", k=3), features=inputs)
    assert len(details["profile"]) == 3
    assert -1 <= bundle["metrics"]["silhouette"] <= 1


def test_same_settings_give_the_same_result(vehicles, inputs, classifier):
    again = train(vehicles, "classification", Settings("svm", C=100), "Vehicle", inputs)[0]
    assert again["metrics"] == classifier["metrics"]


def test_saved_model_predicts_the_same(classifier, vehicles, inputs, tmp_path):
    row = vehicles[inputs].iloc[0].to_dict()
    save_bundle(classifier, tmp_path)
    assert predict_one(load_bundle("classification", tmp_path), row) == predict_one(classifier, row)


def test_text_inputs_are_encoded_and_checked(vehicles):
    df = vehicles.assign(size=["big" if v == "bus" else "small" for v in vehicles["Vehicle"]])
    features = ["size", "Compactness"]
    bundle = train(df, "classification", Settings("logistic"), "Vehicle", features)[0]
    assert predict_one(bundle, {"size": "big", "Compactness": 90})["prediction"] == "bus"
    with pytest.raises(FeatureError, match="must be one of"):
        predict_one(bundle, {"size": "huge", "Compactness": 90})


@pytest.mark.parametrize("value", ["long", "42", True, None, float("nan"), float("inf")])
def test_bad_values_are_rejected(classifier, vehicles, inputs, value):
    row = vehicles[inputs].iloc[0].to_dict() | {"Elongatedness": value}
    with pytest.raises(FeatureError, match="Elongatedness"):
        predict_one(classifier, row)


def test_terminal_training_saves_a_model_and_records_the_run(tmp_path, capsys):
    import mlflow

    uri = f"sqlite:///{tmp_path / 'test.db'}"
    command = ["classification", "data/vehicle.csv", "--target", "Vehicle", "--model", "logistic"]
    assert main([*command, "--tracking-uri", uri, "--model-dir", str(tmp_path)]) == 0
    assert (tmp_path / "custom_classification.joblib").exists()
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["custom-classification"])
    assert len(runs) == 1 and runs.loc[0, "metrics.accuracy"] > 0.75


def test_terminal_training_reports_a_wrong_column(capsys):
    assert main(["classification", "data/vehicle.csv", "--target", "Colour"]) == 1
    assert "Column not found: Colour" in capsys.readouterr().err
