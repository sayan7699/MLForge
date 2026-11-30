from fastapi import APIRouter, HTTPException, Query


from backend.app.services.algorithm_registry import AlgorithmRegistry
from backend.app.schemas.algorithm import (
    AlgorithmInfo,
    AlgorithmListResponse
)

router = APIRouter(
    prefix="/algorithms",
    tags=["Algorithms"]
)


@router.get("/", response_model=AlgorithmListResponse)
async def get_algorithms(
    category: str | None = Query(default=None)
):
    if category:
        algorithms = AlgorithmRegistry.get_by_category(category)

        if not algorithms:
            raise HTTPException(
                status_code=404,
                detail="No algorithms found for this category."
            )
    else:
        algorithms = AlgorithmRegistry.get_all_algorithms()

    return {
        "total": len(algorithms),
        "algorithms": algorithms,
        "categories": AlgorithmRegistry.get_categories()
    }


@router.get("/{algorithm_id}", response_model=AlgorithmInfo)
async def get_algorithm(algorithm_id: str):

    algorithm = AlgorithmRegistry.get_algorithm(algorithm_id)

    if algorithm is None:
        raise HTTPException(
            status_code=404,
            detail="Algorithm not found."
        )

    return algorithm