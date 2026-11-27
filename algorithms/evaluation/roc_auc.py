import numpy as np


def _validate_inputs(y_true, y_score, pos_label):

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("Inputs must be 1D arrays")

    if len(y_true) == 0:
        raise ValueError("Inputs cannot be empty")

    if len(y_true) != len(y_score):
        raise ValueError("Input arrays must have equal lengths")

    if not np.all(np.isfinite(y_true)):
        raise ValueError("y_true must contain finite values")

    if not np.all(np.isfinite(y_score)):
        raise ValueError("y_score must contain finite values")

    classes = np.unique(y_true)

    if len(classes) != 2:
        raise ValueError("ROC AUC requires exactly two classes")

    if pos_label not in classes:
        raise ValueError("pos_label must exist in y_true")

    return y_true, y_score


def roc_curve(y_true, y_score, pos_label=1):

    """
    Calculate False Positive Rate and True Positive Rate
    at different classification thresholds.

    Returns
    -------
    fpr : ndarray
        False Positive Rates.

    tpr : ndarray
        True Positive Rates.

    thresholds : ndarray
        Classification thresholds.
    """

    y_true, y_score = _validate_inputs(
        y_true,
        y_score,
        pos_label
    )

    # Convert labels into binary values

    y_binary = (y_true == pos_label).astype(int)

    # Count positive and negative samples

    total_positives = np.sum(y_binary)

    total_negatives = len(y_binary) - total_positives

    # Sort scores in descending order

    sorted_indices = np.argsort(
        -y_score,
        kind="mergesort"
    )

    y_binary = y_binary[sorted_indices]

    sorted_scores = y_score[sorted_indices]

    # Find the last index of each distinct threshold

    distinct_indices = np.where(
        np.diff(sorted_scores)
    )[0]

    threshold_indices = np.r_[
        distinct_indices,
        len(sorted_scores) - 1
    ]

    # Calculate cumulative true positives

    true_positives = np.cumsum(y_binary)[threshold_indices]

    # Calculate cumulative false positives

    false_positives = (
        threshold_indices + 1 - true_positives
    )

    # Calculate TPR and FPR

    tpr = true_positives / total_positives

    fpr = false_positives / total_negatives

    # Add the starting point

    tpr = np.r_[0.0, tpr]

    fpr = np.r_[0.0, fpr]

    thresholds = np.r_[np.inf, sorted_scores[threshold_indices]]

    return fpr, tpr, thresholds


def auc(x, y):

    """
    Calculate Area Under the Curve using
    the trapezoidal integration method.
    """

    x = np.asarray(x, dtype=float)

    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Inputs must be 1D arrays")

    if len(x) != len(y):
        raise ValueError("Inputs must have equal lengths")

    if len(x) < 2:
        raise ValueError("At least two points are required")

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Inputs must contain finite values")

    if np.any(np.diff(x) < 0):
        raise ValueError("x values must be non-decreasing")

    return np.sum(
        (x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2
    )


def roc_auc_score(y_true, y_score, pos_label=1):

    """
    Calculate ROC AUC score directly from
    actual labels and prediction scores.
    """

    fpr, tpr, _ = roc_curve(
        y_true,
        y_score,
        pos_label=pos_label
    )

    return auc(fpr, tpr)