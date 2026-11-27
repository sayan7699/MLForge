import numpy as np


class KFold:

    def __init__(
        self,
        n_splits=5,
        shuffle=False,
        random_state=None
    ):

        if not isinstance(n_splits, (int, np.integer)) or isinstance(n_splits, bool):
            raise ValueError("n_splits must be an integer")

        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")

        if not isinstance(shuffle, (bool, np.bool_)):
            raise ValueError("shuffle must be a boolean")

        if random_state is not None and not shuffle:
            raise ValueError(
                "random_state is only meaningful when shuffle=True"
            )

        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X):

        X = np.asarray(X)

        if X.ndim == 0:
            raise ValueError("X must have a sample dimension")

        n_samples = len(X)

        if self.n_splits > n_samples:
            raise ValueError(
                "n_splits cannot exceed the number of samples"
            )

        indices = np.arange(n_samples)

        if self.shuffle:

            rng = np.random.default_rng(self.random_state)

            rng.shuffle(indices)

        # Determine fold sizes

        fold_sizes = np.full(
            self.n_splits,
            n_samples // self.n_splits,
            dtype=int
        )

        fold_sizes[:n_samples % self.n_splits] += 1

        current = 0

        for fold_size in fold_sizes:

            start = current
            stop = current + fold_size

            validation_indices = indices[start:stop]

            training_indices = np.concatenate([
                indices[:start],
                indices[stop:]
            ])

            yield training_indices, validation_indices

            current = stop

    def get_params(self):

        return {
            "n_splits": self.n_splits,
            "shuffle": self.shuffle,
            "random_state": self.random_state
        }


def cross_val_score(
    estimator,
    X,
    y,
    cv=5,
    scoring=None
):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    if y.ndim != 1:
        raise ValueError("y must be a 1D array")

    if len(X) != len(y):
        raise ValueError("X and y must have equal sample counts")

    if len(X) == 0:
        raise ValueError("Dataset cannot be empty")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain finite values")

    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain finite values")

    if isinstance(cv, int):

        if isinstance(cv, bool):
            raise ValueError("cv must be an integer or KFold object")

        kfold = KFold(n_splits=cv)

    elif isinstance(cv, KFold):

        kfold = cv

    else:

        raise ValueError("cv must be an integer or KFold object")

    if scoring is not None and not callable(scoring):
        raise ValueError("scoring must be a callable or None")

    scores = []

    for train_indices, validation_indices in kfold.split(X):

        # Create independent estimator for each fold

        import copy

        model = copy.deepcopy(estimator)

        X_train = X[train_indices]
        y_train = y[train_indices]

        X_validation = X[validation_indices]
        y_validation = y[validation_indices]

        # Train model

        model.fit(X_train, y_train)

        # Evaluate model

        if scoring is not None:

            score = scoring(
                y_validation,
                model.predict(X_validation)
            )

        elif hasattr(model, "score"):

            score = model.score(
                X_validation,
                y_validation
            )

        else:

            raise ValueError(
                "Estimator must implement score() or provide scoring"
            )

        scores.append(float(score))

    return np.asarray(scores)