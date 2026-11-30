from fastapi import APIRouter

from backend.app.api.routes import health
from backend.app.api.routes import datasets
from .routes import algorithms


api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(datasets.router)
api_router.include_router(algorithms.router)