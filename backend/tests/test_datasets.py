import io
import uuid

import pytest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services import dataset_service


@pytest.fixture
def client(tmp_path, monkeypatch):

    monkeypatch.setattr(
        dataset_service,
        "UPLOAD_DIR",
        tmp_path
    )

    return TestClient(app)


@pytest.fixture
def sample_csv():

    return (
        "Age,Salary,Department\n"
        "22,25000,IT\n"
        "25,30000,HR\n"
        "28,,IT\n"
        "30,40000,Finance\n"
        "30,40000,Finance\n"
    )


@pytest.fixture
def uploaded_dataset(client, sample_csv):

    response = client.post(
        "/api/v1/datasets/upload",
        files={
            "file": (
                "employees.csv",
                io.BytesIO(sample_csv.encode()),
                "text/csv"
            )
        }
    )

    assert response.status_code == 200

    return response.json()["dataset_id"]


def test_upload_dataset(client, sample_csv):

    response = client.post(
        "/api/v1/datasets/upload",
        files={
            "file": (
                "employees.csv",
                sample_csv.encode(),
                "text/csv"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "employees.csv"
    assert data["rows"] == 5
    assert data["columns"] == 3


def test_invalid_file_type(client):

    response = client.post(
        "/api/v1/datasets/upload",
        files={
            "file": (
                "data.txt",
                b"hello world",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_empty_csv(client):

    response = client.post(
        "/api/v1/datasets/upload",
        files={
            "file": (
                "empty.csv",
                b"",
                "text/csv"
            )
        }
    )

    assert response.status_code == 400


def test_preview_dataset(client, uploaded_dataset):

    response = client.get(
        f"/api/v1/datasets/{uploaded_dataset}/preview"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rows"] == 5
    assert len(data["preview"]) == 5


def test_preview_limit(client, uploaded_dataset):

    response = client.get(
        f"/api/v1/datasets/{uploaded_dataset}/preview?limit=2"
    )

    assert response.status_code == 200
    assert len(response.json()["preview"]) == 2


def test_dataset_information(client, uploaded_dataset):

    response = client.get(
        f"/api/v1/datasets/{uploaded_dataset}/info"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_rows"] == 5
    assert data["total_columns"] == 3

    assert "Age" in data["numerical_columns"]
    assert "Department" in data["categorical_columns"]


def test_dataset_analysis(client, uploaded_dataset):

    response = client.get(
        f"/api/v1/datasets/{uploaded_dataset}/analysis"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_missing_values"] == 1
    assert data["duplicate_rows"] == 1


def test_list_datasets(client, uploaded_dataset):

    response = client.get("/api/v1/datasets/")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["datasets"][0]["dataset_id"] == uploaded_dataset


def test_invalid_dataset_id(client):

    response = client.get(
        f"/api/v1/datasets/{uuid.uuid4().hex}/info"
    )

    assert response.status_code == 404


def test_invalid_preview_limit(client, uploaded_dataset):

    response = client.get(
        f"/api/v1/datasets/{uploaded_dataset}/preview?limit=1001"
    )

    assert response.status_code == 422