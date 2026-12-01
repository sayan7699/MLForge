import uuid
import pandas as pd
import numpy as np

from backend.app.services.dataset_service import DatasetService
from algorithms.data.data_preparation import DataPreparer
from algorithms.preprocessing.standard_scaler import StandardScaler
from algorithms.supervised.linear_regression import LinearRegression
from algorithms.evaluation.regression_metrics import regression_report


class TrainingService:
    """
    Handles machine learning model training and evaluation.

    Currently supported:
        - Linear Regression
    """

    def __init__(self):
        self.dataset_service = DatasetService()

    def train_model(self, request):

        # --------------------------------------------------
        # 1. Validate algorithm
        # --------------------------------------------------

        if request.algorithm_id != "linear_regression":
            raise ValueError(
                "Currently, only Linear Regression is supported."
            )

        # --------------------------------------------------
        # 2. Validate hyperparameters
        # --------------------------------------------------

        hyperparameters = request.hyperparameters or {}

        allowed_parameters = {
            "learning_rate",
            "n_iterations"
        }

        unknown_parameters = (
            set(hyperparameters.keys()) - allowed_parameters
        )

        if unknown_parameters:
            raise ValueError(
                f"Unsupported hyperparameters: {sorted(unknown_parameters)}"
            )

        learning_rate = hyperparameters.get(
            "learning_rate", 0.01
        )

        n_iterations = hyperparameters.get(
            "n_iterations", 1000
        )

        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not np.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError(
                "learning_rate must be a positive finite number."
            )

        if (
            isinstance(n_iterations, bool)
            or not isinstance(n_iterations, int)
            or n_iterations <= 0
        ):
            raise ValueError(
                "n_iterations must be a positive integer."
            )

        # --------------------------------------------------
        # 3. Load complete dataset
        # --------------------------------------------------

        try:
            dataset, metadata = self.dataset_service.load_dataset(
                request.dataset_id
            )
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError(str(exc)) from exc

        # --------------------------------------------------
        # 4. Validate selected columns
        # --------------------------------------------------

        selected_columns = request.features + [
            request.target_column
        ]

        if len(selected_columns) != len(set(selected_columns)):
            raise ValueError(
                "Selected columns must be unique."
            )

        missing_columns = [
            column
            for column in selected_columns
            if column not in dataset.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        training_dataframe = dataset[selected_columns].copy()

        # --------------------------------------------------
        # 5. Validate numerical data
        # --------------------------------------------------

        for column in selected_columns:

            column_dtype = training_dataframe[column].dtype

            if (
                not pd.api.types.is_numeric_dtype(column_dtype)
                or pd.api.types.is_bool_dtype(column_dtype)
            ):
                raise ValueError(
                    f"Column '{column}' must contain numerical data. "
                    "Encode categorical columns before training."
                )

        numeric_data = training_dataframe.to_numpy(
            dtype=float
        )

        if not np.all(np.isfinite(numeric_data)):
            raise ValueError(
                "Selected columns contain missing or infinite values. "
                "Clean the dataset before training."
            )

        if len(training_dataframe) < 2:
            raise ValueError(
                "At least two samples are required for training."
            )

        # --------------------------------------------------
        # 6. Split dataset
        # --------------------------------------------------

        preparer = DataPreparer(
            test_size=request.test_size,
            shuffle=True,
            random_state=request.random_state
        )

        X_train, X_test, y_train, y_test = preparer.split(
            training_dataframe,
            target_column=request.target_column
        )

        X_train = X_train.to_numpy(dtype=float)
        X_test = X_test.to_numpy(dtype=float)

        y_train = y_train.to_numpy(dtype=float)
        y_test = y_test.to_numpy(dtype=float)

        # --------------------------------------------------
        # 7. Feature scaling
        # --------------------------------------------------

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)

        X_test_scaled = scaler.transform(X_test)

        # --------------------------------------------------
        # 8. Initialize Linear Regression
        # --------------------------------------------------

        model = LinearRegression(
            learning_rate=float(learning_rate),
            n_iterations=n_iterations
        )

        # --------------------------------------------------
        # 9. Train model
        # --------------------------------------------------

        model.fit(
            X_train_scaled,
            y_train
        )

        # --------------------------------------------------
        # 10. Generate predictions
        # --------------------------------------------------

        predictions = model.predict(
            X_test_scaled
        )

        # --------------------------------------------------
        # 11. Evaluate model
        # --------------------------------------------------

        metrics = regression_report(
            y_test,
            predictions
        )

        # --------------------------------------------------
        # 12. Prepare model parameters
        # --------------------------------------------------

        model_parameters = {
            "weights": model.weights.tolist(),
            "bias": float(model.bias),
            "learning_rate": float(learning_rate),
            "n_iterations": n_iterations
        }

        scaler_parameters = {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "variance": scaler.var_.tolist(),
            "with_mean": scaler.with_mean,
            "with_std": scaler.with_std
        }

        # --------------------------------------------------
        # 13. Return training results
        # --------------------------------------------------

        return {
            "experiment_id": str(uuid.uuid4()),

            "algorithm_id": request.algorithm_id,

            "dataset_id": request.dataset_id,

            "target_column": request.target_column,

            "features": request.features,

            "training_samples": len(X_train),

            "testing_samples": len(X_test),

            "metrics": {
                key: float(value)
                for key, value in metrics.items()
            },

            "predictions": predictions.tolist(),

            "actual_values": y_test.tolist(),

            "training_loss": [
                float(loss)
                for loss in model.loss_history
            ],

            "model_parameters": model_parameters,

            "scaler_parameters": scaler_parameters
        }