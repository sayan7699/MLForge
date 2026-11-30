from pydantic import BaseModel


class DatasetUploadResponse(BaseModel):

    message: str
    dataset_id: str
    filename: str
    rows: int
    columns: int


class DatasetListResponse(BaseModel):

    datasets: list[dict]
    total: int