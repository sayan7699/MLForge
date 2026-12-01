from fastapi import APIRouter, HTTPException

from backend.app.schemas.preprocessing import PreprocessingRequest
from backend.app.services.preprocessing_service import PreprocessingService
from backend.app.services.dataset_service import DatasetService


router = APIRouter(
    prefix="/preprocessing",
    tags=["Preprocessing Studio"]
)


@router.get("/preview/{dataset_id}")
async def preprocessing_preview(dataset_id: str):

    try:
        dataframe, metadata = DatasetService.load_dataset(dataset_id)

        return {
            "dataset_id": dataset_id,
            "filename": metadata["filename"],
            "rows": len(dataframe),
            "columns": len(dataframe.columns),
            "column_names": dataframe.columns.tolist(),
            "preview": DatasetService._safe_json(
                dataframe.head(10).to_dict(orient="records")
            ),
            "missing_values": {
                column: int(count)
                for column, count in dataframe.isna().sum().items()
            },
            "duplicate_rows": int(dataframe.duplicated().sum())
        }

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/apply")
async def apply_preprocessing(request: PreprocessingRequest):

    try:
        return PreprocessingService.apply_preprocessing(request)

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/history/{dataset_id}")
async def preprocessing_history(dataset_id: str):

    try:
        _, metadata = DatasetService.load_dataset(dataset_id)

        history_path = (
            DatasetService._get_paths(dataset_id)[1]
            .with_name(f"{dataset_id}_preprocessing.json")
        )

        if not history_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Preprocessing history not found."
            )

        import json

        with history_path.open("r", encoding="utf-8") as file:
            history = json.load(file)

        return {
            "dataset_id": dataset_id,
            "filename": metadata["filename"],
            "history": history
        }

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))