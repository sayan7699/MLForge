import uuid
from io import BytesIO

import numpy as np
import pandas as pd

from algorithms.feature_selection.feature_selection import (
    VarianceThreshold,
    CorrelationSelector,
    SelectKBest
)

from backend.app.services.dataset_service import DatasetService


class FeatureSelectionService:

    @staticmethod
    def apply_feature_selection(request):

        # ==========================================
        # 1. LOAD DATASET
        # ==========================================

        dataframe, metadata = DatasetService.load_dataset(
            request.dataset_id
        )

        original_columns = dataframe.columns.tolist()

        # ==========================================
        # 2. VALIDATE COLUMNS
        # ==========================================

        feature_columns = request.feature_columns

        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError(
                "Duplicate feature columns are not allowed."
            )

        for column in feature_columns:

            if column not in dataframe.columns:
                raise ValueError(
                    f"Feature column '{column}' not found."
                )

        target_column = request.target_column

        if target_column:

            if target_column not in dataframe.columns:
                raise ValueError(
                    f"Target column '{target_column}' not found."
                )

            if target_column in feature_columns:
                raise ValueError(
                    "Target column cannot be selected as a feature."
                )

        # ==========================================
        # 3. PREPARE NUMERICAL FEATURES
        # ==========================================

        feature_dataframe = dataframe[feature_columns].copy()

        for column in feature_columns:

            if not pd.api.types.is_numeric_dtype(
                feature_dataframe[column]
            ):
                raise ValueError(
                    f"Feature '{column}' must be numerical. "
                    "Encode categorical columns first."
                )

            if pd.api.types.is_bool_dtype(
                feature_dataframe[column]
            ):
                raise ValueError(
                    f"Feature '{column}' cannot be boolean."
                )

        X = feature_dataframe.to_numpy(dtype=float)

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "Selected features contain missing or "
                "infinite values. Clean the dataset first."
            )

        # ==========================================
        # 4. INITIALIZE SELECTOR
        # ==========================================

        selector = None

        if request.method == "variance":

            selector = VarianceThreshold(
                threshold=request.threshold
            )

            selector.fit(X)

        elif request.method == "correlation":

            selector = CorrelationSelector(
                threshold=request.correlation_threshold
            )

            selector.fit(X)

        elif request.method == "select_k_best":

            if request.k > len(feature_columns):
                raise ValueError(
                    "K cannot exceed the number of selected features."
                )

            if target_column is None:
                raise ValueError(
                    "Target column is required."
                )

            y = dataframe[target_column].to_numpy()

            selector = SelectKBest(
                k=request.k,
                score_func=request.score_function
            )

            selector.fit(X, y)

        else:

            raise ValueError(
                "Unsupported feature selection method."
            )

        # ==========================================
        # 5. GET SELECTED FEATURES
        # ==========================================

        support = selector.get_support()

        selected_features = [
            feature_columns[index]
            for index, selected in enumerate(support)
            if selected
        ]

        removed_features = [
            feature_columns[index]
            for index, selected in enumerate(support)
            if not selected
        ]

        if not selected_features:
            raise ValueError(
                "Feature selection removed all features."
            )

        # ==========================================
        # 6. CALCULATE FEATURE SCORES
        # ==========================================

        scores = {}

        if request.method == "variance":

            scores = {
                column: float(score)
                for column, score in zip(
                    feature_columns,
                    selector.variances_
                )
            }

        elif request.method == "select_k_best":

            scores = {
                column: (
                    float(score)
                    if np.isfinite(score)
                    else None
                )
                for column, score in zip(
                    feature_columns,
                    selector.scores_
                )
            }

        elif request.method == "correlation":

            correlation_matrix = (
                selector.correlation_matrix_
            )

            for index, column in enumerate(feature_columns):

                other_correlations = [
                    abs(float(correlation_matrix[index, j]))
                    for j in range(len(feature_columns))
                    if j != index
                ]

                scores[column] = (
                    max(other_correlations)
                    if other_correlations
                    else 0.0
                )

        # ==========================================
        # 7. CREATE REDUCED DATASET
        # ==========================================

        output_columns = selected_features.copy()

        # Preserve target column.
        if target_column:
            output_columns.append(target_column)

        processed_dataframe = dataframe[
            output_columns
        ].copy()

        # ==========================================
        # 8. SAVE REDUCED DATASET
        # ==========================================

        csv_content = processed_dataframe.to_csv(
            index=False
        ).encode("utf-8")

        output_filename = (
            f"selected_{metadata['filename']}"
        )

        processed_metadata = DatasetService.save_dataset(
            csv_content,
            output_filename
        )

        # ==========================================
        # 9. BUILD FEATURE REPORT
        # ==========================================

        feature_report = []

        for column in feature_columns:

            feature_report.append({
                "feature": column,
                "score": scores.get(column),
                "selected": column in selected_features
            })

        # Sort by score where available.
        feature_report.sort(
            key=lambda item: (
                item["score"] is None,
                -(item["score"] or 0)
            )
        )

        # ==========================================
        # 10. BUILD RESPONSE
        # ==========================================

        experiment_id = uuid.uuid4().hex

        return {

            "experiment_id": experiment_id,

            "source_dataset": {
                "dataset_id": request.dataset_id,
                "filename": metadata["filename"]
            },

            "selected_dataset": processed_metadata,

            "method": request.method,

            "original_features": len(original_columns),

            "considered_features": len(feature_columns),

            "selected_features": selected_features,

            "removed_features": removed_features,

            "total_selected": len(selected_features),

            "total_removed": len(removed_features),

            "feature_scores": feature_report,

            "parameters": selector.get_params(),

            "original_shape": [
                len(dataframe),
                len(dataframe.columns)
            ],

            "selected_shape": [
                len(processed_dataframe),
                len(processed_dataframe.columns)
            ]
        }