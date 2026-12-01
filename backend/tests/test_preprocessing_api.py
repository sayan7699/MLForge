import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.dataset_service import DatasetService


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


@pytest.fixture
def sample_dataset():
    csv_content = b"""Name,Age,Salary,Experience
Alice,25,30000,2
Bob,30,50000,5
Charlie,35,70000,8
David,40,90000,10
Eve,28,45000,4
"""

    metadata = DatasetService.save_dataset(
        csv_content,
        "api_test_dataset.csv"
    )

    return metadata["dataset_id"]


def test_preprocessing_preview(client, sample_dataset):

    response = client.get(
        f"/api/v1/preprocessing/preview/{sample_dataset}"
    )

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data, dict)
    assert len(data) > 0


def test_apply_preprocessing(client, sample_dataset):

    payload = {
        "dataset_id": sample_dataset,
        "scaling_method": "standard",
        "scaling_columns": ["Salary"]
    }

    response = client.post(
        "/api/v1/preprocessing/apply",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "Preprocessing completed successfully."
    assert "processed_dataset" in data
    assert data["source_dataset_id"] == sample_dataset


def test_preprocessing_history(client, sample_dataset):

    payload = {
        "dataset_id": sample_dataset,
        "scaling_method": "minmax",
        "scaling_columns": ["Salary"]
    }

    apply_response = client.post(
        "/api/v1/preprocessing/apply",
        json=payload
    )

    assert apply_response.status_code == 200

    processed_id = apply_response.json()[
        "processed_dataset"
    ]["dataset_id"]

    history_response = client.get(
        f"/api/v1/preprocessing/history/{processed_id}"
    )

    assert history_response.status_code == 200

    response_data = history_response.json()
    history = response_data["history"]

    assert history["source_dataset_id"] == sample_dataset
    assert history["processed_dataset_id"] == processed_id
    assert "operations" in history


def test_invalid_dataset(client):

    response = client.get(
        "/api/v1/preprocessing/preview/invalid_dataset_id"
    )

    assert response.status_code in (400, 404)


def test_invalid_column(client, sample_dataset):

    payload = {
        "dataset_id": sample_dataset,
        "scaling_method": "standard",
        "scaling_columns": ["InvalidColumn"]
    }

    response = client.post(
        "/api/v1/preprocessing/apply",
        json=payload
    )

    assert response.status_code == 400
