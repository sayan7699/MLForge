import json
import uuid

from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "datasets" / "uploads"

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


class DatasetService:

    @staticmethod
    def initialize_storage():
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_json(value):
        """Convert Pandas and NumPy values into JSON-safe values."""

        if isinstance(value, dict):
            return {
                str(k): DatasetService._safe_json(v)
                for k, v in value.items()
            }

        if isinstance(value, list):
            return [
                DatasetService._safe_json(v)
                for v in value
            ]

        if isinstance(value, tuple):
            return [
                DatasetService._safe_json(v)
                for v in value
            ]

        if isinstance(value, np.ndarray):
            return DatasetService._safe_json(value.tolist())

        if isinstance(value, np.generic):
            value = value.item()

        if pd.isna(value):
            return None

        if isinstance(value, float) and not np.isfinite(value):
            return None

        return value

    @staticmethod
    def save_dataset(file_content, original_filename):

        DatasetService.initialize_storage()

        if not original_filename.lower().endswith(".csv"):
            raise ValueError("Only CSV files are supported.")

        if len(file_content) == 0:
            raise ValueError("Uploaded file is empty.")

        if len(file_content) > MAX_FILE_SIZE:
            raise ValueError("Maximum upload size is 50 MB.")

        try:
            dataframe = pd.read_csv(BytesIO(file_content))
        except Exception as exc:
            raise ValueError(
                f"Unable to read CSV file: {exc}"
            ) from exc

        if dataframe.empty:
            raise ValueError("CSV dataset contains no records.")

        if len(dataframe.columns) == 0:
            raise ValueError("CSV dataset contains no columns.")

        dataset_id = uuid.uuid4().hex

        csv_path = UPLOAD_DIR / f"{dataset_id}.csv"
        metadata_path = UPLOAD_DIR / f"{dataset_id}.json"

        dataframe.to_csv(csv_path, index=False)

        metadata = {
            "dataset_id": dataset_id,
            "filename": Path(original_filename).name,
            "rows": len(dataframe),
            "columns": len(dataframe.columns)
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8"
        )

        return metadata

    @staticmethod
    def _get_paths(dataset_id):

        try:
            uuid.UUID(hex=dataset_id)
        except (ValueError, TypeError, AttributeError):
            raise ValueError("Invalid dataset ID.")

        csv_path = UPLOAD_DIR / f"{dataset_id}.csv"
        metadata_path = UPLOAD_DIR / f"{dataset_id}.json"

        if not csv_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("Dataset not found.")

        return csv_path, metadata_path

    @staticmethod
    def load_dataset(dataset_id):

        csv_path, metadata_path = DatasetService._get_paths(
            dataset_id
        )

        dataframe = pd.read_csv(csv_path)

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        return dataframe, metadata

    @staticmethod
    def get_preview(dataset_id, offset=0, limit=25):

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        if limit < 1 or limit > 1000:
            raise ValueError("Limit must be between 1 and 1000.")

        csv_path, metadata_path = DatasetService._get_paths(
            dataset_id
        )

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        total_rows = metadata["rows"]

        # Read only the requested rows from the CSV
        dataframe = pd.read_csv(
            csv_path,
            skiprows=range(1, offset + 1),
            nrows=limit
        )

        return {
            "dataset_id": dataset_id,
            "filename": metadata["filename"],
            "rows": total_rows,
            "columns": metadata["columns"],
            "offset": offset,
            "limit": limit,
            "returned_rows": len(dataframe),
            "preview": DatasetService._safe_json(
                dataframe.to_dict(orient="records")
            )
        }

    @staticmethod
    def get_information(dataset_id):

        dataframe, metadata = DatasetService.load_dataset(
            dataset_id
        )

        numeric_columns = dataframe.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = dataframe.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns.tolist()

        return {
            "dataset_id": dataset_id,
            "filename": metadata["filename"],
            "total_rows": len(dataframe),
            "total_columns": len(dataframe.columns),
            "memory_usage_bytes": int(
                dataframe.memory_usage(deep=True).sum()
            ),
            "columns": dataframe.columns.tolist(),
            "data_types": {
                col: str(dtype)
                for col, dtype in dataframe.dtypes.items()
            },
            "numerical_columns": numeric_columns,
            "categorical_columns": categorical_columns
        }

    @staticmethod
    def get_analysis(dataset_id):

        dataframe, metadata = DatasetService.load_dataset(
            dataset_id
        )

        missing_values = dataframe.isna().sum()

        missing_percentage = (
            missing_values / len(dataframe) * 100
        )

        numeric_columns = dataframe.select_dtypes(
            include=np.number
        )

        summary = dataframe.describe(
            include="all"
        ).to_dict()

        return {
            "dataset_id": dataset_id,
            "filename": metadata["filename"],

            "missing_values": {
                col: int(value)
                for col, value in missing_values.items()
            },

            "missing_percentage": {
                col: round(float(value), 2)
                for col, value in missing_percentage.items()
            },

            "total_missing_values": int(
                missing_values.sum()
            ),

            "duplicate_rows": int(
                dataframe.duplicated().sum()
            ),

            "unique_values": {
                col: int(dataframe[col].nunique())
                for col in dataframe.columns
            },

            "statistical_summary": DatasetService._safe_json(
                summary
            ),

            "correlation": DatasetService._safe_json(
                numeric_columns.corr().to_dict()
            )
        }

    @staticmethod
    def list_datasets():

        DatasetService.initialize_storage()

        datasets = []

        required_fields = {
            "dataset_id",
            "filename",
            "rows",
            "columns"
        }

        for metadata_path in UPLOAD_DIR.glob("*.json"):

            # Skip preprocessing history files
            if metadata_path.stem.endswith("_preprocessing"):
                continue

            try:
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )

                # Include only valid dataset metadata
                if (
                    isinstance(metadata, dict)
                    and required_fields.issubset(metadata.keys())
                ):
                    datasets.append(metadata)

            except (OSError, json.JSONDecodeError):
                continue

        return datasets