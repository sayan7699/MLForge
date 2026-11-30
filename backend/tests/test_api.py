import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "MLForge"


def test_health_endpoint(client):
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_health_version(client):
    response = client.get("/api/v1/health")

    assert response.json()["version"] == "1.0.0"


def test_health_environment(client):
    response = client.get("/api/v1/health")

    assert response.json()["environment"] == "development"


def test_api_documentation(client):
    response = client.get("/docs")

    assert response.status_code == 200


def test_openapi_schema(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/api/v1/health" in response.json()["paths"]


def test_unknown_endpoint(client):
    response = client.get("/unknown")

    assert response.status_code == 404


def test_health_post_method(client):
    response = client.post("/api/v1/health")

    assert response.status_code == 405