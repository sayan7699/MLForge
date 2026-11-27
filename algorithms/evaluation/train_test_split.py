import numpy as np


def train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=True,
    random_state=None
):
    """
    Split arrays into random training and testing subsets.

    Parameters
    ----------
    X : array-like
        Feature dataset.

    y : array-like
        Target values.

    test_size : float or int
        If float, represents the proportion of test samples.
        If int, represents the number of test samples.

    shuffle : bool
        Whether to shuffle the dataset before splitting.

    random_state : int or None
        Controls reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """

    X = np.asarray(X)
    y = np.asarray(y)

    # Validate dimensions

    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    if y.ndim != 1:
        raise ValueError("y must be a 1D array")

    if len(X) != len(y):
        raise ValueError("X and y must have equal sample counts")

    n_samples = len(X)

    if n_samples < 2:
        raise ValueError("At least two samples are required")

    # Validate test_size

    if isinstance(test_size, bool):
        raise ValueError("test_size must be an integer or float")

    if isinstance(test_size, float):

        if not 0 < test_size < 1:
            raise ValueError(
                "Float test_size must be between 0 and 1"
            )

        n_test = int(np.ceil(n_samples * test_size))

    elif isinstance(test_size, (int, np.integer)):

        if not 1 <= test_size < n_samples:
            raise ValueError(
                "Integer test_size must be between 1 and n_samples - 1"
            )

        n_test = int(test_size)

    else:
        raise ValueError("test_size must be an integer or float")

    if not isinstance(shuffle, (bool, np.bool_)):
        raise ValueError("shuffle must be a boolean")

    # Generate indices

    indices = np.arange(n_samples)

    if shuffle:

        rng = np.random.default_rng(random_state)

        rng.shuffle(indices)

    # Split indices

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    # Split datasets

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test