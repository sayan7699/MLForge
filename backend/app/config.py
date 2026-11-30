import os


class Settings:
    PROJECT_NAME = "MLForge"
    PROJECT_DESCRIPTION = (
        "Machine Learning Playground and Experimentation Platform"
    )
    VERSION = "1.0.0"
    API_PREFIX = "/api/v1"

    ENVIRONMENT = os.getenv("MLFORGE_ENV", "development")

    ALLOWED_ORIGINS = [
        origin.strip()
        for origin in os.getenv(
            "MLFORGE_ALLOWED_ORIGINS",
            "http://localhost:8501"
        ).split(",")
        if origin.strip()
    ]


settings = Settings()