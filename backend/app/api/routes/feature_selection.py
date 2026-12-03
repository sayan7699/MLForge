from fastapi import APIRouter, HTTPException

from backend.app.schemas.feature_selection import (
    FeatureSelectionRequest
)

from backend.app.services.feature_selection_service import (
    FeatureSelectionService
)


router = APIRouter(
    prefix="/feature-selection",
    tags=["Feature Selection"]
)


@router.post("/apply")
def apply_feature_selection(
    request: FeatureSelectionRequest
):

    try:

        result = (
            FeatureSelectionService.apply_feature_selection(
                request
            )
        )

        return result

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Feature selection failed: {str(exc)}"
        )