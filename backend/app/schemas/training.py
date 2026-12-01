from pydantic import BaseModel, Field, model_validator


class TrainingRequest(BaseModel):
    """
    Request schema for training a machine learning model.
    """

    dataset_id: str

    algorithm_id: str

    target_column: str

    features: list[str] = Field(min_length=1)

    hyperparameters: dict = Field(default_factory=dict)

    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)

    random_state: int = 42

    @model_validator(mode="after")
    def validate_features(self):

        if self.target_column in self.features:
            raise ValueError(
                "Target column cannot be included in features."
            )

        if len(self.features) != len(set(self.features)):
            raise ValueError(
                "Duplicate feature columns are not allowed."
            )

        return self


class TrainingResponse(BaseModel):
    """
    Response schema containing training results.
    """

    experiment_id: str

    algorithm_id: str

    dataset_id: str

    target_column: str

    features: list[str]

    training_samples: int

    testing_samples: int

    metrics: dict[str, float]

    predictions: list[float]

    actual_values: list[float]

    training_loss: list[float]

    model_parameters: dict

    scaler_parameters: dict