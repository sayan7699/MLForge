import numpy as np


class SimpleImputer:
    """
    Replace missing values using statistical strategies.

    Supported strategies:
        - mean
        - median
        - most_frequent
        - constant
    """

    VALID_STRATEGIES = {
        "mean",
        "median",
        "most_frequent",
        "constant"
    }

    def __init__(
        self,
        strategy="mean",
        missing_values=np.nan,
        fill_value=None
    ):

        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy: {strategy}"
            )

        self.strategy = strategy
        self.missing_values = missing_values

        if strategy == "constant" and fill_value is None:
            fill_value = 0

        self.fill_value = fill_value

        self.statistics_ = None
        self.n_features_in_ = None
        self.n_samples_seen_ = None

        self.is_fitted = False

    def _is_missing(self, value):

        if value is None:
            return True

        if isinstance(value, (float, np.floating)):
            if np.isnan(self.missing_values):
                return np.isnan(value)

        try:
            result = value == self.missing_values

            if isinstance(result, (bool, np.bool_)):
                return bool(result)

        except (TypeError, ValueError):
            pass

        return False

    def _validate_input(self, X):

        X = np.asarray(X)

        if X.ndim != 2:
            raise ValueError("Input must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Input cannot be empty.")

        return X

    def _get_most_frequent(self, values):

        unique_values = []

        for value in values:

            found = False

            for existing in unique_values:
                try:
                    if bool(value == existing):
                        found = True
                        break
                except (TypeError, ValueError):
                    pass

            if not found:
                unique_values.append(value)

        counts = []

        for candidate in unique_values:

            count = sum(
                bool(value == candidate)
                for value in values
            )

            counts.append(count)

        # In a tie, the first occurring value is selected.
        return unique_values[int(np.argmax(counts))]

    def fit(self, X):

        X = self._validate_input(X)

        self.n_features_in_ = X.shape[1]
        self.n_samples_seen_ = X.shape[0]

        statistics = []

        for column_index in range(self.n_features_in_):

            column = X[:, column_index]

            valid_values = [
                value
                for value in column
                if not self._is_missing(value)
            ]

            if self.strategy == "constant":

                statistic = self.fill_value

            else:

                if len(valid_values) == 0:
                    raise ValueError(
                        f"Column {column_index} contains only missing values."
                    )

                if self.strategy == "mean":

                    try:
                        statistic = np.mean(
                            np.asarray(valid_values, dtype=float)
                        )
                    except (TypeError, ValueError):
                        raise ValueError(
                            "Mean imputation requires numerical data."
                        )

                elif self.strategy == "median":

                    try:
                        statistic = np.median(
                            np.asarray(valid_values, dtype=float)
                        )
                    except (TypeError, ValueError):
                        raise ValueError(
                            "Median imputation requires numerical data."
                        )

                elif self.strategy == "most_frequent":

                    statistic = self._get_most_frequent(
                        valid_values
                    )

            statistics.append(statistic)

        self.statistics_ = np.asarray(statistics)

        self.is_fitted = True

        return self

    def transform(self, X):

        if not self.is_fitted:
            raise RuntimeError(
                "Imputer must be fitted before transformation."
            )

        X = self._validate_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Number of features does not match fitted data."
            )

        X_imputed = X.copy()

        for column_index in range(self.n_features_in_):

            for row_index in range(X.shape[0]):

                value = X_imputed[row_index, column_index]

                if self._is_missing(value):

                    X_imputed[row_index, column_index] = (
                        self.statistics_[column_index]
                    )

        # Return numerical arrays as float arrays.
        if X.dtype.kind in "iuf":
            X_imputed = X_imputed.astype(float)

        return X_imputed

    def fit_transform(self, X):

        return self.fit(X).transform(X)

    def get_params(self):

        return {
            "strategy": self.strategy,
            "missing_values": self.missing_values,
            "fill_value": self.fill_value
        }