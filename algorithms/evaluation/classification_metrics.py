import numpy as np


def _validate_inputs(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Inputs must be 1D arrays")

    if len(y_true) == 0:
        raise ValueError("Inputs cannot be empty")

    if len(y_true) != len(y_pred):
        raise ValueError("Input arrays must have equal lengths")

    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Inputs must contain finite values")

    return y_true, y_pred


def accuracy_score(y_true, y_pred):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return np.mean(y_true == y_pred)


def confusion_matrix(y_true, y_pred, labels=None):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    else:
        labels = np.asarray(labels)

        if labels.ndim != 1 or len(labels) == 0:
            raise ValueError("labels must be a non-empty 1D array")

        if len(np.unique(labels)) != len(labels):
            raise ValueError("labels must not contain duplicates")

        if not np.all(np.isin(y_true, labels)):
            raise ValueError("y_true contains labels not specified in labels")

        if not np.all(np.isin(y_pred, labels)):
            raise ValueError("y_pred contains labels not specified in labels")

    matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=int
    )

    for true_value, predicted_value in zip(y_true, y_pred):

        true_index = np.where(labels == true_value)[0][0]

        predicted_index = np.where(labels == predicted_value)[0][0]

        matrix[true_index, predicted_index] += 1

    return matrix


def _calculate_class_metrics(y_true, y_pred, labels):

    matrix = confusion_matrix(y_true, y_pred, labels)

    true_positives = np.diag(matrix)

    false_positives = np.sum(matrix, axis=0) - true_positives

    false_negatives = np.sum(matrix, axis=1) - true_positives

    supports = np.sum(matrix, axis=1)

    precision = np.divide(
        true_positives,
        true_positives + false_positives,
        out=np.zeros(len(labels), dtype=float),
        where=(true_positives + false_positives) != 0
    )

    recall = np.divide(
        true_positives,
        true_positives + false_negatives,
        out=np.zeros(len(labels), dtype=float),
        where=(true_positives + false_negatives) != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(labels), dtype=float),
        where=(precision + recall) != 0
    )

    return precision, recall, f1, supports


def _average_score(values, supports, average):

    if average == "macro":
        return np.mean(values)

    if average == "weighted":

        total = np.sum(supports)

        if total == 0:
            return 0.0

        return np.sum(values * supports) / total

    if average == "micro":
        return None

    raise ValueError(
        "average must be 'binary', 'macro', 'micro', or 'weighted'"
    )


def precision_score(
    y_true,
    y_pred,
    average="binary",
    pos_label=1
):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    labels = np.unique(np.concatenate([y_true, y_pred]))

    if average == "binary":

        if len(labels) != 2 or pos_label not in labels:
            raise ValueError(
                "Binary averaging requires exactly two classes "
                "and pos_label must be present"
            )

        tp = np.sum((y_true == pos_label) & (y_pred == pos_label))

        fp = np.sum((y_true != pos_label) & (y_pred == pos_label))

        return tp / (tp + fp) if tp + fp else 0.0

    if average not in ("macro", "micro", "weighted"):
        raise ValueError("Invalid averaging method")

    precision, _, _, supports = _calculate_class_metrics(
        y_true, y_pred, labels
    )

    if average == "micro":

        tp = np.sum(y_true == y_pred)

        total_predictions = len(y_pred)

        return tp / total_predictions

    return _average_score(precision, supports, average)


def recall_score(
    y_true,
    y_pred,
    average="binary",
    pos_label=1
):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    labels = np.unique(np.concatenate([y_true, y_pred]))

    if average == "binary":

        if len(labels) != 2 or pos_label not in labels:
            raise ValueError(
                "Binary averaging requires exactly two classes "
                "and pos_label must be present"
            )

        tp = np.sum((y_true == pos_label) & (y_pred == pos_label))

        fn = np.sum((y_true == pos_label) & (y_pred != pos_label))

        return tp / (tp + fn) if tp + fn else 0.0

    if average not in ("macro", "micro", "weighted"):
        raise ValueError("Invalid averaging method")

    _, recall, _, supports = _calculate_class_metrics(
        y_true, y_pred, labels
    )

    if average == "micro":

        tp = np.sum(y_true == y_pred)

        return tp / len(y_true)

    return _average_score(recall, supports, average)


def f1_score(
    y_true,
    y_pred,
    average="binary",
    pos_label=1
):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    labels = np.unique(np.concatenate([y_true, y_pred]))

    if average == "binary":

        if len(labels) != 2 or pos_label not in labels:
            raise ValueError(
                "Binary averaging requires exactly two classes "
                "and pos_label must be present"
            )

        precision = precision_score(
            y_true, y_pred, average="binary", pos_label=pos_label
        )

        recall = recall_score(
            y_true, y_pred, average="binary", pos_label=pos_label
        )

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    if average not in ("macro", "micro", "weighted"):
        raise ValueError("Invalid averaging method")

    _, _, f1, supports = _calculate_class_metrics(
        y_true, y_pred, labels
    )

    if average == "micro":

        tp = np.sum(y_true == y_pred)

        return tp / len(y_true)

    return _average_score(f1, supports, average)