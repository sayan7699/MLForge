from fastapi import APIRouter, UploadFile, File, HTTPException, Query

from backend.app.services.dataset_service import DatasetService
from backend.app.schemas.dataset import DatasetUploadResponse


router = APIRouter(
    prefix="/datasets",
    tags=["Dataset Management"]
)


@router.post(
    "/upload",
    response_model=DatasetUploadResponse
)
async def upload_dataset(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    try:
        content = await file.read()

        metadata = DatasetService.save_dataset(
            content,
            file.filename
        )

        return {
            "message": "Dataset uploaded successfully.",
            **metadata
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    finally:
        await file.close()


@router.get("/")
async def list_datasets():

    datasets = DatasetService.list_datasets()

    return {
        "datasets": datasets,
        "total": len(datasets)
    }


@router.get("/{dataset_id}/preview")
async def dataset_preview(
    dataset_id: str,
    offset: int = Query(
        default=0,
        ge=0,
        description="Number of rows to skip"
    ),
    limit: int = Query(
        default=25,
        ge=1,
        le=1000,
        description="Number of rows to return"
    )
):

    try:
        return DatasetService.get_preview(
            dataset_id=dataset_id,
            offset=offset,
            limit=limit
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )


@router.get("/{dataset_id}/info")
async def dataset_information(dataset_id: str):

    try:
        return DatasetService.get_information(dataset_id)

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

@router.get("/{dataset_id}/analysis")
async def dataset_analysis(dataset_id: str):

    try:
        return DatasetService.get_analysis(dataset_id)

    except (ValueError, FileNotFoundError) as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )