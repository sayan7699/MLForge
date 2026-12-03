import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.feature_selection_service import FeatureSelectionService


client = TestClient(app)


@pytest.fixture
def valid_request():
    return {
        "dataset_id": "sample123",
        "method": "variance",
        "feature_columns": [
            "feature_1",
            "feature_2",
            "feature_3"
        ],
        "threshold": 0.0
    }


@pytest.fixture
def mock_feature_selection(monkeypatch):
    def mock_apply(request):
        return {
            "experiment_id": "experiment123",
            "source_dataset": {
                "dataset_id": "sample123",
                "filename": "sample.csv"
            },
            "selected_dataset": {
                "dataset_id": "processed123",
                "filename": "selected_sample.csv",
                "rows": 100,
                "columns": 3
            },
            "method": request.method,
            "original_features": 3,
            "considered_features": 3,
            "selected_features": ["feature_1", "feature_3"],
            "removed_features": ["feature_2"],
            "total_selected": 2,
            "total_removed": 1,
            "feature_scores": [
                {"feature": "feature_1", "score": 10.0},
                {"feature": "feature_3", "score": 5.0}
            ],
            "parameters": {},
            "original_shape": [100, 4],
            "selected_shape": [100, 3]
        }

    monkeypatch.setattr(
        FeatureSelectionService,
        "apply_feature_selection",
        staticmethod(mock_apply)
    )


def test_feature_selection_success(valid_request, mock_feature_selection):
    response = client.post(
        "/api/v1/feature-selection/apply",
        json=valid_request
    )

    assert response.status_code == 200

    data = response.json()

    assert data["method"] == "variance"
    assert data["total_selected"] == 2
    assert data["total_removed"] == 1
    assert data["selected_dataset"]["dataset_id"] == "processed123"


def test_feature_selection_correlation(valid_request, mock_feature_selection):
    valid_request["method"] = "correlation"

    response = client.post(
        "/api/v1/feature-selection/apply",
        json=valid_request
    )

    assert response.status_code == 200
    assert response.json()["method"] == "correlation"


def test_feature_selection_select_k_best(valid_request, mock_feature_selection):
    valid_request.update({
        "method": "select_k_best",
        "target_column": "target",
        "k": 2,
        "score_function": "f_classif"
    })

    response = client.post(
        "/api/v1/feature-selection/apply",
        json=valid_request
    )

    assert response.status_code == 200
    assert response.json()["method"] == "select_k_best"


def test_feature_selection_invalid_dataset(valid_request, monkeypatch):
    def mock_apply(request):
        raise ValueError("Invalid dataset.")

    monkeypatch.setattr(
        FeatureSelectionService,
        "apply_feature_selection",
        staticmethod(mock_apply)
    )

    response = client.post(
        "/api/v1/feature-selection/apply",
        json=valid_request
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid dataset."


def test_feature_selection_dataset_not_found(valid_request, monkeypatch):
    def mock_apply(request):
        raise FileNotFoundError("Dataset not found.")

    monkeypatch.setattr(
        FeatureSelectionService,
        "apply_feature_selection",
        staticmethod(mock_apply)
    )

    response = client.post(
        "/api/v1/feature-selection/apply",
        json=valid_request
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Dataset not found."


def test_feature_selection_missing_required_fields():
    response = client.post(
        "/api/v1/feature-selection/apply",
        json={
            "dataset_id": "sample123",
            "method": "variance"
        }
    )

    assert response.status_code == 422


def test_feature_selection_invalid_method(valid_request):
    valid_request["method"] = "invalid_method"

    response = client.post(
        "/api/v1/feature-selection/apply",
        json=valid_request
    )

    assert response.status_code == 422


def test_select_k_best_requires_target():
    response = client.post(
        "/api/v1/feature-selection/apply",
        json={
            "dataset_id": "sample123",
            "method": "select_k_best",
            "feature_columns": ["feature_1", "feature_2"]
        }
    )

    assert response.status_code == 422


def test_target_column_cannot_be_a_feature():
    response = client.post(
        "/api/v1/feature-selection/apply",
        json={
            "dataset_id": "sample123",
            "method": "variance",
            "feature_columns": ["feature_1", "target"],
            "target_column": "target"
        }
    )

    assert response.status_code == 422