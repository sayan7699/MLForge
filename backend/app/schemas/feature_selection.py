from typing import Literal

from pydantic import BaseModel, Field, model_validator


class FeatureSelectionRequest(BaseModel):

    dataset_id: str

    method: Literal[
        "variance",
        "correlation",
        "select_k_best"
    ]

    feature_columns: list[str] = Field(
        min_length=1
    )

    target_column: str | None = None

    threshold: float = Field(
        default=0.0,
        ge=0.0
    )

    correlation_threshold: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0
    )

    k: int = Field(
        default=5,
        ge=1
    )

    score_function: Literal[
        "f_classif",
        "f_regression"
    ] = "f_classif"

    @model_validator(mode="after")
    def validate_request(self):

        if len(self.feature_columns) != len(
            set(self.feature_columns)
        ):
            raise ValueError(
                "Duplicate feature columns are not allowed."
            )

        if self.target_column in self.feature_columns:
            raise ValueError(
                "Target column cannot be included "
                "in feature_columns."
            )

        if (
            self.method == "select_k_best"
            and not self.target_column
        ):
            raise ValueError(
                "Target column is required for SelectKBest."
            )

        return self