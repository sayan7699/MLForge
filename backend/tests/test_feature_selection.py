import json

import numpy as np
import pandas as pd
import pytest

from backend.app.schemas.feature_selection import FeatureSelectionRequest
from backend.app.services.feature_selection_service import FeatureSelectionService
from backend.app.services.dataset_service import DatasetService


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "feature_1": [1, 2, 3, 4, 5, 6],
        "feature_2": [2, 4, 6, 8, 10, 12],
        "feature_3": [10, 20, 15, 25, 30, 35],
        "target": [0, 0, 0, 1, 1, 1]
    })


@pytest.fixture
def mock_dataset(monkeypatch, sample_dataframe):
    def mock_load_dataset(dataset_id):
        return sample_dataframe.copy(), {
            "dataset_id": dataset_id,
            "filename": "sample.csv",
            "rows": len(sample_dataframe),
            "columns": len(sample_dataframe.columns)
        }

    def mock_save_dataset(file_content, original_filename):
        return {
            "dataset_id": "processed123",
            "filename": original_filename,
            "rows": 6,
            "columns": 3
        }

    monkeypatch.setattr(
        DatasetService,
        "load_dataset",
        staticmethod(mock_load_dataset)
    )

    monkeypatch.setattr(
        DatasetService,
        "save_dataset",
        staticmethod(mock_save_dataset)
    )


def test_variance_selection(mock_dataset):
    request = FeatureSelectionRequest(
        dataset_id="source123",
        method="variance",
        feature_columns=["feature_1", "feature_2", "feature_3"],
        threshold=1.0
    )

    result = FeatureSelectionService.apply_feature_selection(request)

    assert result["method"] == "variance"
    assert result["total_selected"] >= 1
    assert result["total_removed"] + result["total_selected"] == 3
    assert result["selected_dataset"]["dataset_id"] == "processed123"


def test_correlation_selection(mock_dataset):
    request = FeatureSelectionRequest(
        dataset_id="source123",
        method="correlation",
        feature_columns=["feature_1", "feature_2", "feature_3"],
        correlation_threshold=0.95
    )

    result = FeatureSelectionService.apply_feature_selection(request)

    assert result["method"] == "correlation"
    assert result["total_selected"] >= 1
    assert "feature_1" in result["selected_features"]
    assert "feature_2" not in result["selected_features"]


def test_select_k_best(mock_dataset):
    request = FeatureSelectionRequest(
        dataset_id="source123",
        method="select_k_best",
        feature_columns=["feature_1", "feature_2", "feature_3"],
        target_column="target",
        k=2,
        score_function="f_classif"
    )

    result = FeatureSelectionService.apply_feature_selection(request)

    assert result["method"] == "select_k_best"
    assert result["total_selected"] == 2
    assert "target" in result["selected_dataset"]["filename"] or (
        result["selected_dataset"]["columns"] == 3
    )


def test_target_column_is_preserved(mock_dataset):
    request = FeatureSelectionRequest(
        dataset_id="source123",
        method="variance",
        feature_columns=["feature_1", "feature_2", "feature_3"],
        target_column="target",
        threshold=0.0
    )

    result = FeatureSelectionService.apply_feature_selection(request)

    assert result["selected_shape"][1] == result["total_selected"] + 1


def test_invalid_feature_column(mock_dataset):
    request = FeatureSelectionRequest(
        dataset_id="source123",
        method="variance",
        feature_columns=["unknown_column"]
    )

    with pytest.raises(ValueError):
        FeatureSelectionService.apply_feature_selection(request)


def test_missing_values_are_rejected(mock_dataset, monkeypatch):
    original_load = DatasetService.load_dataset

    def load_with_missing(dataset_id):
        dataframe, metadata = original_load(dataset_id)
        dataframe.loc[0, "feature_1"] = np.nan
        return dataframe, metadata

    monkeypatch.setattr(
        DatasetService,
        "load_dataset",
        staticmethod(load_with_missing)
    )

    request = FeatureSelectionRequest(
        dataset_id="source123",
        method="variance",
        feature_columns=["feature_1", "feature_2"]
    )

    with pytest.raises(ValueError):
        FeatureSelectionService.apply_feature_selection(request)


def test_duplicate_features_rejected():
    with pytest.raises(ValueError):
        FeatureSelectionRequest(
            dataset_id="source123",
            method="variance",
            feature_columns=["feature_1", "feature_1"]
        )


def test_target_cannot_be_a_feature():
    with pytest.raises(ValueError):
        FeatureSelectionRequest(
            dataset_id="source123",
            method="variance",
            feature_columns=["feature_1", "target"],
            target_column="target"
        )


def test_select_k_best_requires_target():
    with pytest.raises(ValueError):
        FeatureSelectionRequest(
            dataset_id="source123",
            method="select_k_best",
            feature_columns=["feature_1", "feature_2"]
        )