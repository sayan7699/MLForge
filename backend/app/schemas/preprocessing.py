from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class PreprocessingRequest(BaseModel):
    dataset_id: str

    # Missing-value handling
    imputation_strategy: Literal[
        "none", "mean", "median", "most_frequent", "constant"
    ] = "none"

    fill_value: Any = 0

    # Categorical encoding
    encoding_method: Literal[
        "none", "label", "onehot"
    ] = "none"

    encoding_columns: list[str] = Field(default_factory=list)

    # Scaling
    scaling_method: Literal[
        "none", "standard", "minmax"
    ] = "none"

    scaling_columns: list[str] = Field(default_factory=list)

    # Data cleaning
    remove_duplicates: bool = False
    replace_infinity: bool = True

    # Feature selection
    feature_selection_method: Literal[
        "none", "variance", "correlation", "select_k_best"
    ] = "none"

    selection_columns: list[str] = Field(default_factory=list)

    selection_threshold: float = Field(default=0.0, ge=0.0)
    correlation_threshold: float = Field(default=0.95, ge=0.0, le=1.0)

    k: int = Field(default=5, ge=1)

    score_function: Literal[
        "f_classif", "f_regression"
    ] = "f_classif"

    target_column: str | None = None

    @model_validator(mode="after")
    def validate_selection(self):
        if self.feature_selection_method == "select_k_best":
            if not self.target_column:
                raise ValueError(
                    "Target column is required for SelectKBest."
                )

        return self