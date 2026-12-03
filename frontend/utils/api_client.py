import os
import httpx
import requests


API_BASE_URL = os.getenv(
    "MLFORGE_API_URL",
    "http://127.0.0.1:8000"
)


def check_backend_health():
    """
    Check whether the MLForge backend is running.
    """

    try:
        response = httpx.get(
            f"{API_BASE_URL}/api/v1/health",
            timeout=3.0
        )

        response.raise_for_status()

        return {
            "connected": True,
            "data": response.json(),
            "error": None
        }

    except httpx.HTTPError as exc:
        return {
            "connected": False,
            "data": None,
            "error": str(exc)
        }


def get_backend_root():
    """
    Retrieve the backend root endpoint.
    """

    try:
        response = httpx.get(
            f"{API_BASE_URL}/",
            timeout=3.0
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPError:
        return None

def upload_dataset(file_name, file_content):

    try:
        response = httpx.post(
            f"{API_BASE_URL}/api/v1/datasets/upload",
            files={
                "file": (
                    file_name,
                    file_content,
                    "text/csv"
                )
            },
            timeout=60.0
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPError as exc:

        return {
            "error": str(exc)
        }


def get_dataset_preview(dataset_id, offset=0, limit=25):
    """
    Fetch a paginated dataset preview from FastAPI.
    """

    try:
        response = requests.get(
            f"{API_BASE_URL}/api/v1/datasets/{dataset_id}/preview",
            params={
                "offset": offset,
                "limit": limit
            },
            timeout=30
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as error:
        return {
            "error": str(error)
        }


def get_dataset_info(dataset_id):

    try:
        response = httpx.get(
            f"{API_BASE_URL}/api/v1/datasets/{dataset_id}/info",
            timeout=20.0
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPError as exc:

        return {"error": str(exc)}


def get_dataset_analysis(dataset_id):

    try:
        response = httpx.get(
            f"{API_BASE_URL}/api/v1/datasets/{dataset_id}/analysis",
            timeout=20.0
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPError as exc:

        return {"error": str(exc)}


def get_all_datasets():

    try:
        response = httpx.get(
            f"{API_BASE_URL}/api/v1/datasets/",
            timeout=20.0
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPError as exc:

        return {"error": str(exc)}

def get_all_algorithms(category=None):
    """
    Retrieve registered algorithms from FastAPI.
    Optionally filter by category.
    """

    try:
        params = {}

        if category:
            params["category"] = category

        response = httpx.get(
            f"{API_BASE_URL}/api/v1/algorithms/",
            params=params,
            timeout=20.0
        )

        response.raise_for_status()
        return response.json()

    except httpx.HTTPError as exc:
        return {"error": str(exc)}


def get_algorithm_details(algorithm_id):
    """
    Retrieve details of an individual algorithm.
    """

    try:
        response = httpx.get(
            f"{API_BASE_URL}/api/v1/algorithms/{algorithm_id}",
            timeout=20.0
        )

        response.raise_for_status()
        return response.json()

    except httpx.HTTPError as exc:
        return {"error": str(exc)}
    

def train_model(training_config):
    """
    Submit a model training request to the FastAPI backend.

    Parameters:
        training_config: Dictionary containing dataset,
        algorithm, features, target and hyperparameters.

    Returns:
        Training results or an error dictionary.
    """

    try:
        response = httpx.post(
            f"{API_BASE_URL}/api/v1/training/train",
            json=training_config,
            timeout=180.0
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPStatusError as exc:
        try:
            error_detail = exc.response.json().get(
                "detail",
                exc.response.text
            )
        except ValueError:
            error_detail = exc.response.text

        return {
            "error": error_detail,
            "status_code": exc.response.status_code
        }

    except httpx.HTTPError as exc:
        return {
            "error": str(exc)
        }

def get_preprocessing_preview(dataset_id):
    try:
        response = httpx.get(
            f"{API_BASE_URL}/api/v1/preprocessing/preview/{dataset_id}",
            timeout=30
        )
        response.raise_for_status()
        return response.json()

    except httpx.HTTPError as error:
        return {"error": str(error)}


def apply_preprocessing(config):
    try:
        response = httpx.post(
            f"{API_BASE_URL}/api/v1/preprocessing/apply",
            json=config,
            timeout=180
        )
        response.raise_for_status()
        return response.json()

    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json().get("detail", str(error))
        except ValueError:
            detail = str(error)

        return {"error": detail}

    except httpx.HTTPError as error:
        return {"error": str(error)}


def get_preprocessing_history(dataset_id):
    try:
        response = httpx.get(
            f"{API_BASE_URL}/api/v1/preprocessing/history/{dataset_id}",
            timeout=30
        )
        response.raise_for_status()
        return response.json()

    except httpx.HTTPError as error:
        return {"error": str(error)}

def apply_feature_selection(selection_config):
    """Submit a feature-selection request to the FastAPI backend."""
    try:
        response = httpx.post(
            f"{API_BASE_URL}/api/v1/feature-selection/apply",
            json=selection_config,
            timeout=180.0,
        )
        response.raise_for_status()
        return response.json()

    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get(
                "detail", "Feature selection failed."
            )
        except ValueError:
            detail = exc.response.text or "Feature selection failed."

        return {
            "error": detail,
            "status_code": exc.response.status_code,
        }

    except httpx.HTTPError as exc:
        return {
            "error": f"Could not connect to MLForge backend: {exc}"
        }
