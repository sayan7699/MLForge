import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api.routes import training


client = TestClient(app)


@pytest.fixture
def mock_dataset(monkeypatch):

    rng = np.random.default_rng(42)

    x1 = rng.uniform(1, 10, 100)
    x2 = rng.uniform(10, 50, 100)

    y = 5 * x1 + 2 * x2 + 10 + rng.normal(0, 0.5, 100)

    dataset = pd.DataFrame({
        "Feature_1": x1,
        "Feature_2": x2,
        "Target": y
    })

    def mock_load_dataset(dataset_id):
        if dataset_id == "missing-dataset":
            raise FileNotFoundError("Dataset not found.")

        return dataset.copy(), {}

    monkeypatch.setattr(
        training.training_service.dataset_service,
        "load_dataset",
        mock_load_dataset
    )


@pytest.fixture
def valid_payload():

    return {
        "dataset_id": "test-dataset",
        "algorithm_id": "linear_regression",
        "target_column": "Target",
        "features": ["Feature_1", "Feature_2"],
        "hyperparameters": {
            "learning_rate": 0.01,
            "n_iterations": 2000
        },
        "test_size": 0.2,
        "random_state": 42
    }


def test_training_endpoint_success(mock_dataset, valid_payload):

    response = client.post(
        "/api/v1/training/train",
        json=valid_payload
    )

    assert response.status_code == 200

    result = response.json()

    assert result["algorithm_id"] == "linear_regression"
    assert result["training_samples"] == 80
    assert result["testing_samples"] == 20

    assert len(result["predictions"]) == 20
    assert len(result["actual_values"]) == 20

    assert "MSE" in result["metrics"]
    assert "RMSE" in result["metrics"]
    assert "MAE" in result["metrics"]
    assert "R2 Score" in result["metrics"]

    assert result["experiment_id"]


def test_training_endpoint_invalid_algorithm(
    mock_dataset,
    valid_payload
):

    valid_payload["algorithm_id"] = "random_forest"

    response = client.post(
        "/api/v1/training/train",
        json=valid_payload
    )

    assert response.status_code == 400


def test_training_endpoint_missing_dataset(
    mock_dataset,
    valid_payload
):

    valid_payload["dataset_id"] = "missing-dataset"

    response = client.post(
        "/api/v1/training/train",
        json=valid_payload
    )

    assert response.status_code == 400


def test_training_endpoint_missing_feature(
    mock_dataset,
    valid_payload
):

    valid_payload["features"] = ["Unknown_Feature"]

    response = client.post(
        "/api/v1/training/train",
        json=valid_payload
    )

    assert response.status_code == 400


def test_training_endpoint_invalid_hyperparameter(
    mock_dataset,
    valid_payload
):

    valid_payload["hyperparameters"]["learning_rate"] = -0.1

    response = client.post(
        "/api/v1/training/train",
        json=valid_payload
    )

    assert response.status_code == 400


def test_training_endpoint_invalid_request(valid_payload):

    del valid_payload["dataset_id"]

    response = client.post(
        "/api/v1/training/train",
        json=valid_payload
    )

    assert response.status_code == 422


def test_training_endpoint_duplicate_features(valid_payload):

    valid_payload["features"] = ["Feature_1", "Feature_1"]

    response = client.post(
        "/api/v1/training/train",
        json=valid_payload
    )

    assert response.status_code == 422