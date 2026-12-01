import numpy as np
import pandas as pd
import pytest

from backend.app.schemas.training import TrainingRequest
from backend.app.services.training_service import TrainingService


# --------------------------------------------------
# Test Dataset
# --------------------------------------------------

@pytest.fixture
def sample_dataset():
    rng = np.random.default_rng(42)

    X1 = rng.uniform(1, 10, 100)
    X2 = rng.uniform(10, 50, 100)

    noise = rng.normal(0, 0.5, 100)

    y = 5 * X1 + 2 * X2 + 10 + noise

    return pd.DataFrame({
        "Feature_1": X1,
        "Feature_2": X2,
        "Target": y
    })


@pytest.fixture
def training_service(monkeypatch, sample_dataset):

    service = TrainingService()

    def mock_load_dataset(dataset_id):
        if dataset_id == "missing-dataset":
            raise FileNotFoundError("Dataset not found.")

        return sample_dataset.copy(), {}

    monkeypatch.setattr(
        service.dataset_service,
        "load_dataset",
        mock_load_dataset
    )

    return service


@pytest.fixture
def valid_request():

    return TrainingRequest(
        dataset_id="test-dataset",
        algorithm_id="linear_regression",
        target_column="Target",
        features=["Feature_1", "Feature_2"],
        hyperparameters={
            "learning_rate": 0.01,
            "n_iterations": 2000
        },
        test_size=0.2,
        random_state=42
    )


# --------------------------------------------------
# 1. Successful Training
# --------------------------------------------------

def test_successful_training(training_service, valid_request):

    result = training_service.train_model(valid_request)

    assert result["algorithm_id"] == "linear_regression"
    assert result["dataset_id"] == "test-dataset"

    assert result["training_samples"] == 80
    assert result["testing_samples"] == 20

    assert len(result["predictions"]) == 20
    assert len(result["actual_values"]) == 20

    assert result["experiment_id"]


# --------------------------------------------------
# 2. Regression Metrics
# --------------------------------------------------

def test_regression_metrics(training_service, valid_request):

    result = training_service.train_model(valid_request)

    metrics = result["metrics"]

    assert "MSE" in metrics
    assert "RMSE" in metrics
    assert "MAE" in metrics
    assert "R2 Score" in metrics

    assert all(np.isfinite(value) for value in metrics.values())


# --------------------------------------------------
# 3. Training Loss History
# --------------------------------------------------

def test_training_loss_history(training_service, valid_request):

    result = training_service.train_model(valid_request)

    loss = result["training_loss"]

    assert len(loss) == 2000
    assert all(np.isfinite(value) for value in loss)


# --------------------------------------------------
# 4. Model Parameters
# --------------------------------------------------

def test_model_parameters(training_service, valid_request):

    result = training_service.train_model(valid_request)

    parameters = result["model_parameters"]

    assert len(parameters["weights"]) == 2
    assert isinstance(parameters["bias"], float)

    assert parameters["learning_rate"] == 0.01
    assert parameters["n_iterations"] == 2000


# --------------------------------------------------
# 5. Scaler Parameters
# --------------------------------------------------

def test_scaler_parameters(training_service, valid_request):

    result = training_service.train_model(valid_request)

    scaler = result["scaler_parameters"]

    assert len(scaler["mean"]) == 2
    assert len(scaler["scale"]) == 2
    assert len(scaler["variance"]) == 2

    assert scaler["with_mean"] is True
    assert scaler["with_std"] is True


# --------------------------------------------------
# 6. Invalid Algorithm
# --------------------------------------------------

def test_invalid_algorithm(training_service):

    request = TrainingRequest(
        dataset_id="test-dataset",
        algorithm_id="random_forest",
        target_column="Target",
        features=["Feature_1"],
    )

    with pytest.raises(ValueError, match="only Linear Regression"):
        training_service.train_model(request)


# --------------------------------------------------
# 7. Missing Dataset
# --------------------------------------------------

def test_missing_dataset(training_service):

    request = TrainingRequest(
        dataset_id="missing-dataset",
        algorithm_id="linear_regression",
        target_column="Target",
        features=["Feature_1"]
    )

    with pytest.raises(ValueError, match="Dataset not found"):
        training_service.train_model(request)


# --------------------------------------------------
# 8. Missing Column
# --------------------------------------------------

def test_missing_column(training_service):

    request = TrainingRequest(
        dataset_id="test-dataset",
        algorithm_id="linear_regression",
        target_column="Target",
        features=["Unknown_Feature"]
    )

    with pytest.raises(ValueError, match="Columns not found"):
        training_service.train_model(request)


# --------------------------------------------------
# 9. Categorical Feature Rejection
# --------------------------------------------------

def test_categorical_feature_rejection(training_service, monkeypatch):

    categorical_dataset = pd.DataFrame({
        "Feature": ["A", "B", "C", "D", "E"],
        "Target": [10, 20, 30, 40, 50]
    })

    monkeypatch.setattr(
        training_service.dataset_service,
        "load_dataset",
        lambda dataset_id: (categorical_dataset, {})
    )

    request = TrainingRequest(
        dataset_id="test-dataset",
        algorithm_id="linear_regression",
        target_column="Target",
        features=["Feature"]
    )

    with pytest.raises(ValueError, match="must contain numerical data"):
        training_service.train_model(request)


# --------------------------------------------------
# 10. Missing Values Rejection
# --------------------------------------------------

def test_missing_values_rejection(training_service, monkeypatch):

    invalid_dataset = pd.DataFrame({
        "Feature": [1.0, 2.0, np.nan, 4.0, 5.0],
        "Target": [10.0, 20.0, 30.0, 40.0, 50.0]
    })

    monkeypatch.setattr(
        training_service.dataset_service,
        "load_dataset",
        lambda dataset_id: (invalid_dataset, {})
    )

    request = TrainingRequest(
        dataset_id="test-dataset",
        algorithm_id="linear_regression",
        target_column="Target",
        features=["Feature"]
    )

    with pytest.raises(ValueError, match="missing or infinite"):
        training_service.train_model(request)


# --------------------------------------------------
# 11. Invalid Learning Rate
# --------------------------------------------------

@pytest.mark.parametrize("learning_rate", [0, -0.1, float("inf"), float("nan"), True])
def test_invalid_learning_rate(
    training_service,
    valid_request,
    learning_rate
):

    valid_request.hyperparameters["learning_rate"] = learning_rate

    with pytest.raises(ValueError, match="learning_rate"):
        training_service.train_model(valid_request)


# --------------------------------------------------
# 12. Invalid Iterations
# --------------------------------------------------

@pytest.mark.parametrize("iterations", [0, -10, 1.5, True])
def test_invalid_iterations(
    training_service,
    valid_request,
    iterations
):

    valid_request.hyperparameters["n_iterations"] = iterations

    with pytest.raises(ValueError, match="n_iterations"):
        training_service.train_model(valid_request)


# --------------------------------------------------
# 13. Unsupported Hyperparameters
# --------------------------------------------------

def test_unsupported_hyperparameter(training_service, valid_request):

    valid_request.hyperparameters["unknown_parameter"] = 100

    with pytest.raises(ValueError, match="Unsupported hyperparameters"):
        training_service.train_model(valid_request)


# --------------------------------------------------
# 14. Reproducibility
# --------------------------------------------------

def test_reproducible_training(training_service, valid_request):

    first_result = training_service.train_model(valid_request)

    second_result = training_service.train_model(valid_request)

    np.testing.assert_allclose(
        first_result["predictions"],
        second_result["predictions"]
    )

    assert first_result["metrics"] == second_result["metrics"]


# --------------------------------------------------
# 15. Feature Selection
# --------------------------------------------------

def test_feature_selection(training_service, valid_request):

    valid_request.features = ["Feature_1"]

    result = training_service.train_model(valid_request)

    assert result["features"] == ["Feature_1"]
    assert len(result["model_parameters"]["weights"]) == 1