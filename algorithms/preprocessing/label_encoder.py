import numpy as np


class LabelEncoder:
    """
    Encode categorical labels into integer values.

    Example:
        ["Apple", "Banana", "Orange"]

    Becomes:
        [0, 1, 2]
    """

    def __init__(self):

        self.classes_ = None
        self.class_to_index_ = None
        self.n_classes_ = None

        self.is_fitted = False

    def _validate_input(self, y):

        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("Input must be a 1D array.")

        if len(y) == 0:
            raise ValueError("Input cannot be empty.")

        for value in y:

            if value is None:
                raise ValueError("Input contains missing values.")

            if isinstance(value, (float, np.floating)):
                if np.isnan(value):
                    raise ValueError("Input contains missing values.")

            try:
                hash(value)
            except TypeError:
                raise ValueError("Labels must be hashable.")

        return y

    def fit(self, y):

        y = self._validate_input(y)

        unique_classes = list(dict.fromkeys(y.tolist()))

        # Sort classes for deterministic encoding.
        # If different types cannot be compared, preserve
        # their first-occurrence order.
        try:
            unique_classes = sorted(unique_classes)
        except TypeError:
            pass

        self.classes_ = np.asarray(unique_classes, dtype=object)

        self.class_to_index_ = {
            label: index
            for index, label in enumerate(unique_classes)
        }

        self.n_classes_ = len(self.classes_)

        self.is_fitted = True

        return self

    def transform(self, y):

        if not self.is_fitted:
            raise RuntimeError(
                "Encoder must be fitted before transformation."
            )

        y = self._validate_input(y)

        encoded = []

        for label in y:

            if label not in self.class_to_index_:
                raise ValueError(
                    f"Unknown category encountered: {label}"
                )

            encoded.append(
                self.class_to_index_[label]
            )

        return np.asarray(encoded, dtype=int)

    def fit_transform(self, y):

        return self.fit(y).transform(y)

    def inverse_transform(self, y):

        if not self.is_fitted:
            raise RuntimeError(
                "Encoder must be fitted before inverse transformation."
            )

        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("Input must be a 1D array.")

        if len(y) == 0:
            raise ValueError("Input cannot be empty.")

        decoded = []

        for value in y:

            if isinstance(value, (bool, np.bool_)):
                raise ValueError("Encoded labels must be integers.")

            if not isinstance(value, (int, np.integer)):
                raise ValueError("Encoded labels must be integers.")

            if value < 0 or value >= self.n_classes_:
                raise ValueError(
                    f"Invalid encoded label: {value}"
                )

            decoded.append(self.classes_[value])

        return np.asarray(decoded, dtype=object)

    def get_mapping(self):

        if not self.is_fitted:
            raise RuntimeError(
                "Encoder must be fitted before retrieving mapping."
            )

        return self.class_to_index_.copy()

    def get_params(self):

        return {}