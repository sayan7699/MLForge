import numpy as np
import pytest

from algorithms.evaluation.classification_metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def create_binary_dataset():

    y_true = np.array([1, 0, 1, 1, 0, 1])

    y_pred = np.array([1, 0, 0, 1, 0, 1])

    return y_true, y_pred


def test_accuracy():

    y_true, y_pred = create_binary_dataset()

    assert np.isclose(
        accuracy_score(y_true, y_pred),
        5 / 6
    )


def test_precision():

    y_true, y_pred = create_binary_dataset()

    assert np.isclose(
        precision_score(y_true, y_pred),
        1.0
    )


def test_recall():

    y_true, y_pred = create_binary_dataset()

    assert np.isclose(
        recall_score(y_true, y_pred),
        3 / 4
    )


def test_f1_score():

    y_true, y_pred = create_binary_dataset()

    assert np.isclose(
        f1_score(y_true, y_pred),
        6 / 7
    )


def test_confusion_matrix():

    y_true, y_pred = create_binary_dataset()

    matrix = confusion_matrix(y_true, y_pred)

    expected = np.array([
        [2, 0],
        [1, 3]
    ])

    assert np.array_equal(matrix, expected)


def test_confusion_matrix_custom_labels():

    y_true = np.array([0, 1, 2, 2])

    y_pred = np.array([0, 2, 2, 1])

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    assert matrix.shape == (3, 3)


def test_macro_precision():

    y_true = np.array([0, 0, 1, 1])

    y_pred = np.array([0, 1, 1, 1])

    score = precision_score(
        y_true,
        y_pred,
        average="macro"
    )

    assert np.isclose(score, 5 / 6)


def test_macro_recall():

    y_true = np.array([0, 0, 1, 1])

    y_pred = np.array([0, 1, 1, 1])

    score = recall_score(
        y_true,
        y_pred,
        average="macro"
    )

    assert np.isclose(score, 0.75)


def test_macro_f1():

    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    score = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    assert np.isclose(score, 11 / 15)


def test_micro_precision():

    y_true = np.array([0, 0, 1, 1])

    y_pred = np.array([0, 1, 1, 1])

    score = precision_score(
        y_true,
        y_pred,
        average="micro"
    )

    assert score == 0.75


def test_weighted_f1():

    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    score = f1_score(
        y_true,
        y_pred,
        average="weighted"
    )

    assert np.isclose(score, 11 / 15)


def test_perfect_predictions():

    y_true = np.array([0, 1, 0, 1])

    assert accuracy_score(y_true, y_true) == 1.0
    assert precision_score(y_true, y_true) == 1.0
    assert recall_score(y_true, y_true) == 1.0
    assert f1_score(y_true, y_true) == 1.0


def test_zero_division():

    y_true = np.array([0, 1])
    y_pred = np.array([0, 0])

    score = precision_score(
        y_true,
        y_pred,
        average="macro"
    )

    assert np.isclose(score, 0.25)


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        accuracy_score(
            np.array([[1, 0]]),
            np.array([1, 0])
        )


def test_mismatched_lengths():

    with pytest.raises(ValueError):

        accuracy_score(
            np.array([0, 1]),
            np.array([0])
        )


def test_empty_inputs():

    with pytest.raises(ValueError):

        accuracy_score(
            np.array([]),
            np.array([])
        )


def test_invalid_average():

    with pytest.raises(ValueError):

        precision_score(
            np.array([0, 1]),
            np.array([0, 1]),
            average="invalid"
        )


def test_invalid_custom_labels():

    with pytest.raises(ValueError):

        confusion_matrix(
            np.array([0, 1]),
            np.array([0, 1]),
            labels=[0]
        )


def test_binary_invalid_positive_label():

    with pytest.raises(ValueError):

        precision_score(
            np.array([0, 1]),
            np.array([0, 1]),
            pos_label=2
        )