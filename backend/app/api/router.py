
from fastapi import APIRouter

from backend.app.api.routes import health
from backend.app.api.routes import datasets
from backend.app.api.routes import algorithms
from backend.app.api.routes import training
from backend.app.api.routes import preprocessing
from backend.app.api.routes import feature_selection

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(datasets.router)
api_router.include_router(algorithms.router)
api_router.include_router(training.router)
api_router.include_router(preprocessing.router)
api_router.include_router(feature_selection.router)