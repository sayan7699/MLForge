from fastapi import APIRouter, HTTPException

from backend.app.schemas.training import (
    TrainingRequest,
    TrainingResponse
)
from backend.app.services.training_service import TrainingService


router = APIRouter(
    prefix="/training",
    tags=["Model Training"]
)

training_service = TrainingService()


@router.post("/train", response_model=TrainingResponse)
def train_model(request: TrainingRequest):
    """
    Train and evaluate a machine learning model.
    """

    try:
        result = training_service.train_model(request)

        return TrainingResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during model training."
        ) from exc