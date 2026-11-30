import os
import httpx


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