import numpy as np


class OneHotEncoder:
    """
    Encode categorical features into a binary matrix.

    Parameters
    ----------
    handle_unknown : str
        "error" raises an error for unseen categories.
        "ignore" produces an all-zero encoded block.

    """

    def __init__(self, handle_unknown="error"):

        if handle_unknown not in ("error", "ignore"):
            raise ValueError(
                "handle_unknown must be 'error' or 'ignore'."
            )

        self.handle_unknown = handle_unknown

        self.categories_ = None
        self.n_features_in_ = None
        self.n_features_out_ = None
        self.is_fitted = False

    def _validate_input(self, X):

        X = np.asarray(X, dtype=object)

        if X.ndim != 2:
            raise ValueError("Input must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Input cannot be empty.")

        for value in X.flat:

            if value is None:
                raise ValueError("Missing values are not supported.")

            if isinstance(value, (float, np.floating)):
                if np.isnan(value):
                    raise ValueError("Missing values are not supported.")

            try:
                hash(value)
            except TypeError:
                raise ValueError("Categories must be hashable.")

        return X

    def fit(self, X):

        X = self._validate_input(X)

        self.n_features_in_ = X.shape[1]

        categories = []

        for column_index in range(self.n_features_in_):

            column = X[:, column_index]

            unique_values = list(dict.fromkeys(column.tolist()))

            try:
                unique_values = sorted(unique_values)
            except TypeError:
                # Preserve first-occurrence order for mixed types.
                pass

            categories.append(
                np.asarray(unique_values, dtype=object)
            )

        self.categories_ = categories

        self.n_features_out_ = sum(
            len(category)
            for category in self.categories_
        )

        self.is_fitted = True

        return self

    def transform(self, X):

        if not self.is_fitted:
            raise RuntimeError(
                "Encoder must be fitted before transformation."
            )

        X = self._validate_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Number of features does not match fitted data."
            )

        encoded = np.zeros(
            (X.shape[0], self.n_features_out_),
            dtype=float
        )

        output_offset = 0

        for feature_index in range(self.n_features_in_):

            categories = self.categories_[feature_index]

            category_mapping = {
                category: index
                for index, category in enumerate(categories)
            }

            for row_index in range(X.shape[0]):

                value = X[row_index, feature_index]

                if value not in category_mapping:

                    if self.handle_unknown == "error":
                        raise ValueError(
                            f"Unknown category '{value}' "
                            f"in feature {feature_index}."
                        )

                    continue

                category_index = category_mapping[value]

                encoded[
                    row_index,
                    output_offset + category_index
                ] = 1.0

            output_offset += len(categories)

        return encoded

    def fit_transform(self, X):

        return self.fit(X).transform(X)

    def inverse_transform(self, X):

        if not self.is_fitted:
            raise RuntimeError(
                "Encoder must be fitted before inverse transformation."
            )

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("Input must be a 2D array.")

        if X.shape[0] == 0:
            raise ValueError("Input cannot be empty.")

        if X.shape[1] != self.n_features_out_:
            raise ValueError(
                "Encoded feature count does not match fitted data."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("Input contains NaN or infinite values.")

        if not np.all((X == 0) | (X == 1)):
            raise ValueError("Encoded values must be binary (0 or 1).")

        decoded = np.empty(
            (X.shape[0], self.n_features_in_),
            dtype=object
        )

        output_offset = 0

        for feature_index in range(self.n_features_in_):

            categories = self.categories_[feature_index]

            block_width = len(categories)

            block = X[
                :,
                output_offset:output_offset + block_width
            ]

            for row_index in range(X.shape[0]):

                active_indices = np.flatnonzero(
                    block[row_index]
                )

                if len(active_indices) == 0:

                    if self.handle_unknown == "ignore":
                        decoded[row_index, feature_index] = None
                        continue

                    raise ValueError(
                        "Each feature must have exactly one active category."
                    )

                if len(active_indices) > 1:
                    raise ValueError(
                        "Each feature must have exactly one active category."
                    )

                decoded[row_index, feature_index] = (
                    categories[active_indices[0]]
                )

            output_offset += block_width

        return decoded

    def get_feature_names_out(self, input_features=None):

        if not self.is_fitted:
            raise RuntimeError(
                "Encoder must be fitted before retrieving feature names."
            )

        if input_features is None:

            input_features = [
                f"x{i}"
                for i in range(self.n_features_in_)
            ]

        if len(input_features) != self.n_features_in_:
            raise ValueError(
                "Number of input feature names does not match fitted data."
            )

        feature_names = []

        for feature_name, categories in zip(
            input_features,
            self.categories_
        ):

            for category in categories:

                feature_names.append(
                    f"{feature_name}_{category}"
                )

        return np.asarray(feature_names, dtype=str)

    def get_params(self):

        return {
            "handle_unknown": self.handle_unknown
        }