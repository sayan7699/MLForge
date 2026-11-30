from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import settings
from backend.app.api.router import api_router
from backend.app.schemas.health import RootResponse


def create_app():

    app = FastAPI(
        title=settings.PROJECT_NAME,
        description=settings.PROJECT_DESCRIPTION,
        version=settings.VERSION,
        docs_url="/docs",
        redoc_url="/redoc"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"]
    )

    app.include_router(
        api_router,
        prefix=settings.API_PREFIX
    )

    @app.get("/", response_model=RootResponse, tags=["General"])
    async def root():

        return RootResponse(
            message="Welcome to MLForge API",
            application=settings.PROJECT_NAME,
            documentation="/docs",
            health_endpoint=f"{settings.API_PREFIX}/health"
        )

    return app


app = create_app()