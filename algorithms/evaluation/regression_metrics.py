import numpy as np


def _validate_inputs(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Inputs must be 1D arrays")

    if len(y_true) == 0:
        raise ValueError("Inputs cannot be empty")

    if len(y_true) != len(y_pred):
        raise ValueError("Input arrays must have equal lengths")

    if not np.all(np.isfinite(y_true)):
        raise ValueError("y_true must contain finite values")

    if not np.all(np.isfinite(y_pred)):
        raise ValueError("y_pred must contain finite values")

    return y_true, y_pred


def mean_squared_error(y_true, y_pred):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):

    return np.sqrt(
        mean_squared_error(y_true, y_pred)
    )


def mean_absolute_error(y_true, y_pred):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true, y_pred):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2)

    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:

        return 1.0 if ss_res == 0 else 0.0

    return 1 - (ss_res / ss_tot)


def regression_report(y_true, y_pred):

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2 Score": r2_score(y_true, y_pred)
    }