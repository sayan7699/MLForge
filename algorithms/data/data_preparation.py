import numpy as np
import pandas as pd


class DataPreparer:
    """
    Prepare datasets for machine learning model training.

    Features:
    - Feature and target separation
    - Train/test splitting
    - Stratified splitting
    - Reproducible randomization
    - Column removal
    - Split summary
    """

    def __init__(
        self,
        test_size=0.2,
        shuffle=True,
        random_state=None,
        stratify=False
    ):
        if isinstance(test_size, float):
            if not 0 < test_size < 1:
                raise ValueError(
                    "Float test_size must be between 0 and 1."
                )
        elif isinstance(test_size, int):
            if test_size <= 0:
                raise ValueError(
                    "Integer test_size must be positive."
                )
        else:
            raise TypeError(
                "test_size must be an integer or float."
            )

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a boolean.")

        if not isinstance(stratify, bool):
            raise TypeError("stratify must be a boolean.")

        self.test_size = test_size
        self.shuffle = shuffle
        self.random_state = random_state
        self.stratify = stratify

        self.split_summary_ = None

    def _calculate_test_count(self, n_samples):
        if isinstance(self.test_size, float):
            n_test = int(np.ceil(n_samples * self.test_size))
        else:
            n_test = self.test_size

        if n_test <= 0 or n_test >= n_samples:
            raise ValueError(
                "Test size must leave at least one sample "
                "in both training and testing sets."
            )

        return n_test

    def _stratified_indices(self, y, n_test, rng):
        """
        Generate stratified train/test indices.
        """

        if pd.isna(y).any():
            raise ValueError(
                "Target column cannot contain missing values "
                "when stratify=True."
            )

        codes, classes = pd.factorize(y, sort=False)

        n_classes = len(classes)
        n_samples = len(y)
        n_train = n_samples - n_test

        if n_test < n_classes:
            raise ValueError(
                "Test set must contain at least one sample "
                "from every class."
            )

        if n_train < n_classes:
            raise ValueError(
                "Training set must contain at least one sample "
                "from every class."
            )

        class_counts = np.bincount(codes)

        if np.any(class_counts < 2):
            raise ValueError(
                "Each class must contain at least two samples "
                "for stratified splitting."
            )

        ideal_counts = class_counts * n_test / n_samples

        allocations = np.floor(ideal_counts).astype(int)

        # Every class must appear in both sets.
        allocations = np.maximum(allocations, 1)
        allocations = np.minimum(allocations, class_counts - 1)

        # Adjust allocations to match the exact test size.
        while allocations.sum() < n_test:
            candidates = np.where(
                allocations < class_counts - 1
            )[0]

            if len(candidates) == 0:
                raise ValueError("Unable to allocate test samples.")

            errors = ideal_counts[candidates] - allocations[candidates]
            selected = candidates[np.argmax(errors)]

            allocations[selected] += 1

        while allocations.sum() > n_test:
            candidates = np.where(allocations > 1)[0]

            if len(candidates) == 0:
                raise ValueError("Unable to allocate test samples.")

            errors = allocations[candidates] - ideal_counts[candidates]
            selected = candidates[np.argmax(errors)]

            allocations[selected] -= 1

        train_indices = []
        test_indices = []

        for class_id, class_test_count in enumerate(allocations):
            class_indices = np.where(codes == class_id)[0]

            if self.shuffle:
                class_indices = rng.permutation(class_indices)

            test_indices.extend(class_indices[:class_test_count])
            train_indices.extend(class_indices[class_test_count:])

        train_indices = np.asarray(train_indices, dtype=int)
        test_indices = np.asarray(test_indices, dtype=int)

        if self.shuffle:
            train_indices = rng.permutation(train_indices)
            test_indices = rng.permutation(test_indices)

        return train_indices, test_indices

    def split(self, data, target_column, drop_columns=None):
        """
        Separate features and target, then split into train/test sets.

        Parameters
        ----------
        data : pandas.DataFrame
            Input dataset.

        target_column : str
            Name of the target column.

        drop_columns : list, optional
            Additional columns to remove from the features.

        Returns
        -------
        X_train, X_test, y_train, y_test
        """

        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")

        if data.empty:
            raise ValueError("Dataset cannot be empty.")

        if not data.columns.is_unique:
            raise ValueError("Dataset columns must be unique.")

        if target_column not in data.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        if data[target_column].isna().any():
            raise ValueError(
                "Target column cannot contain missing values."
            )

        if drop_columns is None:
            drop_columns = []

        if not isinstance(drop_columns, (list, tuple)):
            raise TypeError("drop_columns must be a list or tuple.")

        if target_column in drop_columns:
            raise ValueError(
                "Target column cannot be included in drop_columns."
            )

        missing_columns = [
            col for col in drop_columns
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        X = data.drop(
            columns=[target_column] + list(drop_columns)
        ).copy()

        y = data[target_column].copy()

        if X.shape[1] == 0:
            raise ValueError(
                "Dataset must contain at least one feature."
            )

        n_samples = len(data)
        n_test = self._calculate_test_count(n_samples)

        rng = np.random.default_rng(self.random_state)

        if self.stratify:
            train_indices, test_indices = self._stratified_indices(
                y,
                n_test,
                rng
            )
        else:
            indices = np.arange(n_samples)

            if self.shuffle:
                indices = rng.permutation(indices)

            test_indices = indices[:n_test]
            train_indices = indices[n_test:]

        X_train = X.iloc[train_indices].copy()
        X_test = X.iloc[test_indices].copy()

        y_train = y.iloc[train_indices].copy()
        y_test = y.iloc[test_indices].copy()

        self.split_summary_ = {
            "total_samples": n_samples,
            "training_samples": len(X_train),
            "testing_samples": len(X_test),
            "training_percentage": round(
                len(X_train) / n_samples * 100, 2
            ),
            "testing_percentage": round(
                len(X_test) / n_samples * 100, 2
            ),
            "number_of_features": X.shape[1],
            "target_column": target_column,
            "stratified": self.stratify
        }

        return X_train, X_test, y_train, y_test

    def get_split_summary(self):
        """
        Return information about the most recent split.
        """

        if self.split_summary_ is None:
            raise RuntimeError(
                "Call split() before requesting the summary."
            )

        return self.split_summary_.copy()