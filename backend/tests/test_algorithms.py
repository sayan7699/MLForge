from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_get_all_algorithms():

    response = client.get("/api/v1/algorithms/")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 15
    assert len(data["algorithms"]) == 15


def test_algorithm_categories():

    response = client.get("/api/v1/algorithms/")

    categories = response.json()["categories"]

    assert "Supervised Learning" in categories
    assert "Ensemble Learning" in categories
    assert "Unsupervised Learning" in categories


def test_get_single_algorithm():

    response = client.get(
        "/api/v1/algorithms/linear_regression"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == "linear_regression"
    assert data["task_type"] == "regression"


def test_get_algorithm_by_category():

    response = client.get(
        "/api/v1/algorithms/?category=Supervised%20Learning"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 7


def test_invalid_algorithm():

    response = client.get(
        "/api/v1/algorithms/unknown_algorithm"
    )

    assert response.status_code == 404


def test_invalid_category():

    response = client.get(
        "/api/v1/algorithms/?category=Unknown"
    )

    assert response.status_code == 404