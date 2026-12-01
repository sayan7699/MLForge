import json
import uuid

from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.services.dataset_service import DatasetService

from algorithms.preprocessing.simple_imputer import SimpleImputer
from algorithms.preprocessing.label_encoder import LabelEncoder
from algorithms.preprocessing.onehot_encoder import OneHotEncoder
from algorithms.preprocessing.standard_scaler import StandardScaler
from algorithms.preprocessing.minmax_scaler import MinMaxScaler

from algorithms.feature_selection.feature_selection import (
    VarianceThreshold,
    CorrelationSelector,
    SelectKBest
)


class PreprocessingService:

    @staticmethod
    def _validate_columns(dataframe, columns):

        missing_columns = [
            column
            for column in columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column selections are not allowed.")

    @staticmethod
    def _get_numeric_columns(dataframe, columns):

        PreprocessingService._validate_columns(
            dataframe,
            columns
        )

        invalid_columns = [
            column
            for column in columns
            if not pd.api.types.is_numeric_dtype(dataframe[column])
            or pd.api.types.is_bool_dtype(dataframe[column])
        ]

        if invalid_columns:
            raise ValueError(
                f"Scaling and variance selection require numeric columns: "
                f"{invalid_columns}"
            )

        return columns

    @staticmethod
    def _clean_infinity(dataframe):

        dataframe = dataframe.copy()

        numeric_columns = dataframe.select_dtypes(
            include=np.number
        ).columns

        dataframe[numeric_columns] = dataframe[
            numeric_columns
        ].replace(
            [np.inf, -np.inf],
            np.nan
        )

        return dataframe

    @staticmethod
    def _impute(dataframe, strategy, fill_value):

        if strategy == "none":
            return dataframe

        if strategy not in SimpleImputer.VALID_STRATEGIES:
            raise ValueError("Unsupported imputation strategy.")

        dataframe = dataframe.copy()

        for column in dataframe.columns:

            if not dataframe[column].isna().any():
                continue

            values = dataframe[[column]].to_numpy(dtype=object)

            imputer = SimpleImputer(
                strategy=strategy,
                fill_value=fill_value
            )

            transformed = imputer.fit_transform(values)

            dataframe[column] = transformed[:, 0]

        return dataframe

    @staticmethod
    def _encode(dataframe, method, columns):

        if method == "none":
            return dataframe

        PreprocessingService._validate_columns(
            dataframe,
            columns
        )

        dataframe = dataframe.copy()

        for column in columns:

            values = dataframe[column]

            if values.isna().any():
                raise ValueError(
                    f"Column '{column}' contains missing values. "
                    "Impute them before encoding."
                )

            if method == "label":

                encoder = LabelEncoder()

                encoded = encoder.fit_transform(
                    values.to_numpy()
                )

                dataframe[column] = encoded

            elif method == "onehot":

                encoder = OneHotEncoder(
                    handle_unknown="ignore"
                )

                encoded = encoder.fit_transform(
                    values.to_numpy(dtype=object).reshape(-1, 1)
                )

                new_columns = [
                    f"{column}_{category}"
                    for category in encoder.categories_[0]
                ]

                encoded_dataframe = pd.DataFrame(
                    encoded,
                    columns=new_columns,
                    index=dataframe.index
                )

                dataframe = dataframe.drop(
                    columns=[column]
                )

                dataframe = pd.concat(
                    [dataframe, encoded_dataframe],
                    axis=1
                )

            else:
                raise ValueError("Unsupported encoding method.")

        return dataframe

    @staticmethod
    def _scale(dataframe, method, columns):

        if method == "none":
            return dataframe

        PreprocessingService._get_numeric_columns(
            dataframe,
            columns
        )

        if not columns:
            raise ValueError(
                "Select at least one column for scaling."
            )

        dataframe = dataframe.copy()

        values = dataframe[columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "Selected scaling columns contain missing or infinite values."
            )

        if method == "standard":
            scaler = StandardScaler()

        elif method == "minmax":
            scaler = MinMaxScaler()

        else:
            raise ValueError("Unsupported scaling method.")

        # Apply scaling
        transformed = scaler.fit_transform(values)

        # Store transformed values
        for index, column in enumerate(columns):
            dataframe[column] = transformed[:, index].astype(float)

        return dataframe

    @staticmethod
    def _select_features(
        dataframe,
        method,
        columns,
        target_column,
        threshold,
        correlation_threshold,
        k,
        score_function
    ):

        if method == "none":
            return dataframe

        if not columns:
            raise ValueError(
                "Select features before applying feature selection."
            )

        PreprocessingService._get_numeric_columns(
            dataframe,
            columns
        )

        if target_column:

            if target_column not in dataframe.columns:
                raise ValueError("Target column not found.")

            if target_column in columns:
                raise ValueError(
                    "Target column cannot be selected as an input feature."
                )

        X = dataframe[columns].to_numpy(dtype=float)

        if not np.isfinite(X).all():
            raise ValueError(
                "Feature selection columns contain missing or infinite values."
            )

        if method == "variance":

            selector = VarianceThreshold(
                threshold=threshold
            )

            selector.fit(X)

        elif method == "correlation":

            selector = CorrelationSelector(
                threshold=correlation_threshold
            )

            selector.fit(X)

        elif method == "select_k_best":

            if target_column is None:
                raise ValueError(
                    "Target column is required for SelectKBest."
                )

            if k > len(columns):
                raise ValueError(
                    "k cannot exceed the selected feature count."
                )

            y = dataframe[target_column].to_numpy()

            if pd.isna(y).any():
                raise ValueError(
                    "Target column contains missing values."
                )

            selector = SelectKBest(
                k=k,
                score_func=score_function
            )

            selector.fit(X, y)

        else:

            raise ValueError(
                "Unsupported feature selection method."
            )

        support = selector.get_support()

        selected_columns = [
            column
            for column, keep in zip(columns, support)
            if keep
        ]

        removed_columns = [
            column
            for column, keep in zip(columns, support)
            if not keep
        ]

        if not selected_columns:
            raise ValueError(
                "Feature selection removed all selected features."
            )

        result = dataframe.drop(
            columns=removed_columns
        )

        return result

    @staticmethod
    def apply_preprocessing(request):

        dataframe, original_metadata = DatasetService.load_dataset(
            request.dataset_id
        )

        original_shape = dataframe.shape
        original_columns = dataframe.columns.tolist()

        original_missing_values = int(
            dataframe.isna().sum().sum()
        )

        # Validate all requested column names.
        PreprocessingService._validate_columns(
            dataframe,
            request.encoding_columns
        )

        PreprocessingService._validate_columns(
            dataframe,
            request.scaling_columns
        )

        PreprocessingService._validate_columns(
            dataframe,
            request.selection_columns
        )

        # Target protection.
        protected_columns = {
            request.target_column
        } if request.target_column else set()

        if protected_columns.intersection(
            request.encoding_columns
            + request.scaling_columns
            + request.selection_columns
        ):
            raise ValueError(
                "Target column cannot be transformed as an input feature."
            )

        # 1. Remove duplicate rows.
        if request.remove_duplicates:

            dataframe = dataframe.drop_duplicates().reset_index(
                drop=True
            )

        # 2. Handle infinite values.
        if request.replace_infinity:

            dataframe = PreprocessingService._clean_infinity(
                dataframe
            )

        # 3. Missing value imputation.
        dataframe = PreprocessingService._impute(
            dataframe,
            request.imputation_strategy,
            request.fill_value
        )

        # 4. Categorical encoding.
        dataframe = PreprocessingService._encode(
            dataframe,
            request.encoding_method,
            request.encoding_columns
        )

        # 5. Feature scaling.
        dataframe = PreprocessingService._scale(
            dataframe,
            request.scaling_method,
            request.scaling_columns
        )

        # 6. Feature selection.
        dataframe = PreprocessingService._select_features(
            dataframe=dataframe,
            method=request.feature_selection_method,
            columns=request.selection_columns,
            target_column=request.target_column,
            threshold=request.selection_threshold,
            correlation_threshold=request.correlation_threshold,
            k=request.k,
            score_function=request.score_function
        )

        if dataframe.empty:
            raise ValueError(
                "Preprocessing produced an empty dataset."
            )

        # Validate final output.
        if dataframe.columns.duplicated().any():
            raise ValueError(
                "Preprocessing generated duplicate column names."
            )

        # Save processed dataset under a new ID.
        processed_filename = (
            f"processed_{Path(original_metadata['filename']).stem}.csv"
        )

        csv_content = dataframe.to_csv(
            index=False
        ).encode("utf-8")

        processed_metadata = DatasetService.save_dataset(
            csv_content,
            processed_filename
        )

        # Store transformation history separately.
        history = {
            "experiment_id": uuid.uuid4().hex,
            "source_dataset_id": request.dataset_id,
            "processed_dataset_id": processed_metadata["dataset_id"],
            "operations": request.model_dump(),
            "original_shape": list(original_shape),
            "processed_shape": list(dataframe.shape),
            "original_missing_values": original_missing_values,
            "remaining_missing_values": int(
                dataframe.isna().sum().sum()
            ),
            "removed_duplicate_rows": (
                original_shape[0]
                - len(dataframe)
                if request.remove_duplicates
                else 0
            ),
            "removed_columns": [
                column
                for column in original_columns
                if column not in dataframe.columns
            ]
        }

        history_path = (
            DatasetService._get_paths(
                processed_metadata["dataset_id"]
            )[1].with_name(
                f"{processed_metadata['dataset_id']}_preprocessing.json"
            )
        )

        history_path.write_text(
            json.dumps(
                history,
                indent=4,
                default=str
            ),
            encoding="utf-8"
        )

        return {
            "message": "Preprocessing completed successfully.",
            "source_dataset_id": request.dataset_id,
            "processed_dataset": processed_metadata,
            "original_shape": list(original_shape),
            "processed_shape": list(dataframe.shape),
            "remaining_missing_values": int(
                dataframe.isna().sum().sum()
            ),
            "history": history
        }