import numpy as np
import pandas as pd


class PreprocessingPipeline:
    """
    Sequential preprocessing pipeline.

    Supports:
    - Multiple preprocessing transformations
    - Sequential fit and transform operations
    - NumPy arrays and Pandas DataFrames
    - Named pipeline steps
    - Individual step retrieval
    - Parameter inspection
    """

    def __init__(self, steps):
        self._validate_steps(steps)

        self.steps = steps
        self._is_fitted = False
        self._training_output = None

    @staticmethod
    def _validate_steps(steps):
        if not isinstance(steps, list) or len(steps) == 0:
            raise ValueError(
                "steps must be a non-empty list of (name, transformer) tuples."
            )

        names = []

        for step in steps:
            if not isinstance(step, tuple) or len(step) != 2:
                raise TypeError(
                    "Each step must be a tuple: (name, transformer)."
                )

            name, transformer = step

            if not isinstance(name, str) or not name:
                raise ValueError(
                    "Every step must have a non-empty string name."
                )

            if not hasattr(transformer, "fit"):
                raise TypeError(
                    f"Step '{name}' must implement fit()."
                )

            if not hasattr(transformer, "transform"):
                raise TypeError(
                    f"Step '{name}' must implement transform()."
                )

            names.append(name)

        if len(names) != len(set(names)):
            raise ValueError(
                "Pipeline step names must be unique."
            )

    @staticmethod
    def _copy_input(X):
        if isinstance(X, pd.DataFrame):
            return X.copy(deep=True)

        if isinstance(X, pd.Series):
            return X.copy(deep=True)

        return np.asarray(X).copy()

    @staticmethod
    def _apply_fit_transform(transformer, X):
        """
        Fit a transformer and transform the input.

        Uses fit_transform when available.
        Otherwise uses fit followed by transform.
        """

        if hasattr(transformer, "fit_transform"):
            result = transformer.fit_transform(X)
        else:
            transformer.fit(X)
            result = transformer.transform(X)

        if result is None:
            raise ValueError(
                "Transformer returned None during fit_transform."
            )

        return result

    def fit(self, X):
        """
        Fit all preprocessing steps sequentially.

        Returns
        -------
        self
        """

        current = self._copy_input(X)

        if len(current) == 0:
            raise ValueError("Input dataset cannot be empty.")

        for name, transformer in self.steps:
            current = self._apply_fit_transform(
                transformer,
                current
            )

        self._training_output = self._copy_input(current)
        self._is_fitted = True

        return self

    def transform(self, X):
        """
        Transform new data using previously fitted steps.

        Returns
        -------
        Transformed dataset
        """

        if not self._is_fitted:
            raise RuntimeError(
                "Pipeline must be fitted before calling transform()."
            )

        current = self._copy_input(X)

        for name, transformer in self.steps:
            current = transformer.transform(current)

            if current is None:
                raise ValueError(
                    f"Transformer '{name}' returned None."
                )

        return current

    def fit_transform(self, X):
        """
        Fit the complete pipeline and return transformed data.
        """

        self.fit(X)

        return self._copy_input(self._training_output)

    def get_step(self, name):
        """
        Retrieve a transformer using its name.
        """

        for step_name, transformer in self.steps:
            if step_name == name:
                return transformer

        raise KeyError(
            f"No pipeline step named '{name}' exists."
        )

    @property
    def named_steps(self):
        """
        Return all steps as a dictionary.
        """

        return {
            name: transformer
            for name, transformer in self.steps
        }

    def get_params(self):
        """
        Return pipeline configuration and transformer parameters.
        """

        params = {
            "steps": [
                name for name, transformer in self.steps
            ]
        }

        for name, transformer in self.steps:
            if hasattr(transformer, "get_params"):
                params[name] = transformer.get_params()
            else:
                params[name] = {}

        return params

    def get_training_output(self):
        """
        Return the output generated during fitting.
        """

        if not self._is_fitted:
            raise RuntimeError(
                "Pipeline has not been fitted yet."
            )

        return self._copy_input(self._training_output)

    def __repr__(self):
        step_names = [
            name for name, transformer in self.steps
        ]

        return (
            f"PreprocessingPipeline("
            f"steps={step_names}, "
            f"fitted={self._is_fitted})"
        )