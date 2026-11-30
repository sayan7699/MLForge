from typing import Any
from pydantic import BaseModel


class AlgorithmParameter(BaseModel):
    name: str
    type: str
    default: Any
    description: str
    options: list[Any] | None = None


class AlgorithmInfo(BaseModel):
    id: str
    name: str
    category: str
    task_type: str
    description: str
    parameters: list[AlgorithmParameter]


class AlgorithmListResponse(BaseModel):
    total: int
    algorithms: list[AlgorithmInfo]
    categories: list[str]