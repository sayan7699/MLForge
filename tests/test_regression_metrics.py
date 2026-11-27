import numpy as np
import pytest

from algorithms.evaluation.regression_metrics import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
    regression_report
)


def create_dataset():

    y_true = np.array([3, -0.5, 2, 7])

    y_pred = np.array([2.5, 0.0, 2, 8])

    return y_true, y_pred


def test_mean_squared_error():

    y_true, y_pred = create_dataset()

    assert np.isclose(
        mean_squared_error(y_true, y_pred),
        0.375
    )


def test_root_mean_squared_error():

    y_true, y_pred = create_dataset()

    assert np.isclose(
        root_mean_squared_error(y_true, y_pred),
        np.sqrt(0.375)
    )


def test_mean_absolute_error():

    y_true, y_pred = create_dataset()

    assert np.isclose(
        mean_absolute_error(y_true, y_pred),
        0.5
    )


def test_r2_score():

    y_true, y_pred = create_dataset()

    expected = 1 - (1.5 / 29.1875)

    assert np.isclose(
        r2_score(y_true, y_pred),
        expected
    )


def test_perfect_predictions():

    y_true = np.array([1, 2, 3, 4])

    y_pred = np.array([1, 2, 3, 4])

    assert mean_squared_error(y_true, y_pred) == 0

    assert root_mean_squared_error(y_true, y_pred) == 0

    assert mean_absolute_error(y_true, y_pred) == 0

    assert r2_score(y_true, y_pred) == 1.0


def test_r2_negative_score():

    y_true = np.array([1, 2, 3, 4])

    y_pred = np.array([10, 20, 30, 40])

    assert r2_score(y_true, y_pred) < 0


def test_r2_constant_target_perfect_prediction():

    y_true = np.array([5, 5, 5, 5])

    y_pred = np.array([5, 5, 5, 5])

    assert r2_score(y_true, y_pred) == 1.0


def test_r2_constant_target_imperfect_prediction():

    y_true = np.array([5, 5, 5, 5])

    y_pred = np.array([4, 5, 6, 5])

    assert r2_score(y_true, y_pred) == 0.0


def test_regression_report():

    y_true, y_pred = create_dataset()

    report = regression_report(y_true, y_pred)

    assert "MSE" in report
    assert "RMSE" in report
    assert "MAE" in report
    assert "R2 Score" in report

    assert np.isclose(report["MSE"], 0.375)
    assert np.isclose(report["MAE"], 0.5)


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        mean_squared_error(
            np.array([[1, 2]]),
            np.array([1, 2])
        )


def test_mismatched_lengths():

    with pytest.raises(ValueError):

        mean_absolute_error(
            np.array([1, 2, 3]),
            np.array([1, 2])
        )


def test_empty_inputs():

    with pytest.raises(ValueError):

        r2_score(
            np.array([]),
            np.array([])
        )


def test_non_finite_values():

    with pytest.raises(ValueError):

        mean_squared_error(
            np.array([1, 2, np.nan]),
            np.array([1, 2, 3])
        )


def test_non_finite_predictions():

    with pytest.raises(ValueError):

        mean_absolute_error(
            np.array([1, 2, 3]),
            np.array([1, np.inf, 3])
        )


def test_rmse_is_square_root_of_mse():

    y_true = np.array([10, 20, 30, 40])

    y_pred = np.array([12, 18, 32, 38])

    mse = mean_squared_error(y_true, y_pred)

    rmse = root_mean_squared_error(y_true, y_pred)

    assert np.isclose(rmse ** 2, mse)