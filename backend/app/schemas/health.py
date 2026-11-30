from pydantic import BaseModel
from typing import Literal


class HealthResponse(BaseModel):
    status: Literal["healthy"]
    application: str
    version: str
    environment: str


class RootResponse(BaseModel):
    message: str
    application: str
    documentation: str
    health_endpoint: str