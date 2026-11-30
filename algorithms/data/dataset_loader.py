from pathlib import Path

import numpy as np
import pandas as pd


class DatasetLoader:
    """
    Load, inspect and extract data from CSV datasets.

    Features:
        - CSV loading
        - Dataset preview
        - Dataset statistics
        - Missing value detection
        - Duplicate detection
        - Feature and target extraction
        - NumPy conversion
    """

    def __init__(self):

        self.data = None
        self.file_path = None

        self.is_loaded = False

    # --------------------------------------------------
    # LOAD CSV
    # --------------------------------------------------

    def load_csv(self, file_path, **kwargs):
        """
        Load a CSV file into a Pandas DataFrame.

        Parameters
        ----------
        file_path : str or Path
            Path to the CSV file.

        kwargs:
            Additional pandas.read_csv arguments.
        """

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                "Provided path is not a file."
            )

        if path.suffix.lower() != ".csv":
            raise ValueError(
                "Only CSV files are supported."
            )

        try:

            dataframe = pd.read_csv(path, **kwargs)

        except pd.errors.EmptyDataError as error:

            raise ValueError(
                "CSV file is empty."
            ) from error

        except pd.errors.ParserError as error:

            raise ValueError(
                f"Unable to parse CSV file: {error}"
            ) from error

        if dataframe.empty:
            raise ValueError(
                "Dataset contains no data rows."
            )

        if len(dataframe.columns) == 0:
            raise ValueError(
                "Dataset contains no columns."
            )

        self.data = dataframe
        self.file_path = path
        self.is_loaded = True

        return self.data

    # --------------------------------------------------
    # CHECK DATASET
    # --------------------------------------------------

    def _check_loaded(self):

        if not self.is_loaded:
            raise RuntimeError(
                "Load a dataset before performing this operation."
            )

    # --------------------------------------------------
    # PREVIEW DATASET
    # --------------------------------------------------

    def preview(self, n=5):

        self._check_loaded()

        if not isinstance(n, (int, np.integer)) or isinstance(
            n, (bool, np.bool_)
        ) or n < 0:
            raise ValueError(
                "n must be a non-negative integer."
            )

        return self.data.head(n)

    # --------------------------------------------------
    # GET COLUMN NAMES
    # --------------------------------------------------

    def get_columns(self):

        self._check_loaded()

        return self.data.columns.tolist()

    # --------------------------------------------------
    # GET DATASET SHAPE
    # --------------------------------------------------

    def get_shape(self):

        self._check_loaded()

        return self.data.shape

    # --------------------------------------------------
    # GET DATA TYPES
    # --------------------------------------------------

    def get_dtypes(self):

        self._check_loaded()

        return self.data.dtypes.astype(str).to_dict()

    # --------------------------------------------------
    # GET NUMERICAL COLUMNS
    # --------------------------------------------------

    def get_numeric_columns(self):

        self._check_loaded()

        return self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

    # --------------------------------------------------
    # GET CATEGORICAL COLUMNS
    # --------------------------------------------------

    def get_categorical_columns(self):

        self._check_loaded()

        return self.data.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

    # --------------------------------------------------
    # MISSING VALUE STATISTICS
    # --------------------------------------------------

    def get_missing_values(self):

        self._check_loaded()

        return self.data.isnull().sum().to_dict()

    # --------------------------------------------------
    # DUPLICATE RECORDS
    # --------------------------------------------------

    def get_duplicate_count(self):

        self._check_loaded()

        return int(self.data.duplicated().sum())

    # --------------------------------------------------
    # DATASET SUMMARY
    # --------------------------------------------------

    def get_summary(self):

        self._check_loaded()

        return {
            "file_name": self.file_path.name,
            "shape": self.data.shape,
            "rows": self.data.shape[0],
            "columns": self.data.shape[1],
            "column_names": self.get_columns(),
            "data_types": self.get_dtypes(),
            "numeric_columns": self.get_numeric_columns(),
            "categorical_columns": self.get_categorical_columns(),
            "missing_values": self.get_missing_values(),
            "total_missing_values": int(
                self.data.isnull().sum().sum()
            ),
            "duplicate_rows": self.get_duplicate_count(),
            "memory_usage_bytes": int(
                self.data.memory_usage(deep=True).sum()
            )
        }

    # --------------------------------------------------
    # FEATURE AND TARGET EXTRACTION
    # --------------------------------------------------

    def get_features_target(self, target_column):

        self._check_loaded()

        if target_column not in self.data.columns:
            raise ValueError(
                f"Target column '{target_column}' does not exist."
            )

        X = self.data.drop(
            columns=[target_column]
        ).to_numpy()

        y = self.data[target_column].to_numpy()

        return X, y

    # --------------------------------------------------
    # GET DATAFRAME
    # --------------------------------------------------

    def get_dataframe(self):

        self._check_loaded()

        return self.data.copy()

    # --------------------------------------------------
    # GET PARAMETERS
    # --------------------------------------------------

    def get_params(self):

        return {
            "is_loaded": self.is_loaded,
            "file_path": (
                str(self.file_path)
                if self.file_path is not None
                else None
            )
        }