import numpy as np
import pytest

from algorithms.evaluation.roc_auc import (
    roc_curve,
    auc,
    roc_auc_score
)


def test_perfect_classifier():

    y_true = np.array([0, 0, 1, 1])

    y_score = np.array([0.1, 0.2, 0.8, 0.9])

    score = roc_auc_score(y_true, y_score)

    assert score == 1.0


def test_worst_classifier():

    y_true = np.array([0, 0, 1, 1])

    y_score = np.array([0.9, 0.8, 0.2, 0.1])

    score = roc_auc_score(y_true, y_score)

    assert score == 0.0


def test_random_classifier_tied_scores():

    y_true = np.array([0, 1, 0, 1])

    y_score = np.array([0.5, 0.5, 0.5, 0.5])

    score = roc_auc_score(y_true, y_score)

    assert np.isclose(score, 0.5)


def test_roc_curve_shapes():

    y_true = np.array([0, 1, 0, 1])

    y_score = np.array([0.1, 0.9, 0.3, 0.8])

    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    assert fpr.shape == tpr.shape
    assert tpr.shape == thresholds.shape


def test_roc_curve_starts_at_zero():

    y_true = np.array([0, 1, 0, 1])

    y_score = np.array([0.1, 0.9, 0.3, 0.8])

    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    assert fpr[0] == 0
    assert tpr[0] == 0
    assert np.isinf(thresholds[0])


def test_roc_curve_ends_at_one():

    y_true = np.array([0, 1, 0, 1])

    y_score = np.array([0.1, 0.9, 0.3, 0.8])

    fpr, tpr, _ = roc_curve(y_true, y_score)

    assert fpr[-1] == 1
    assert tpr[-1] == 1


def test_fpr_is_non_decreasing():

    y_true = np.array([0, 1, 0, 1])

    y_score = np.array([0.1, 0.9, 0.3, 0.8])

    fpr, _, _ = roc_curve(y_true, y_score)

    assert np.all(np.diff(fpr) >= 0)


def test_tpr_is_non_decreasing():

    y_true = np.array([0, 1, 0, 1])

    y_score = np.array([0.1, 0.9, 0.3, 0.8])

    _, tpr, _ = roc_curve(y_true, y_score)

    assert np.all(np.diff(tpr) >= 0)


def test_auc_calculation():

    x = np.array([0, 0.5, 1])

    y = np.array([0, 0.5, 1])

    assert np.isclose(auc(x, y), 0.5)


def test_auc_perfect_curve():

    x = np.array([0, 0, 1])

    y = np.array([0, 1, 1])

    assert auc(x, y) == 1.0


def test_auc_zero_curve():

    x = np.array([0, 1, 1])

    y = np.array([0, 0, 1])

    assert auc(x, y) == 0.0


def test_custom_positive_label():

    y_true = np.array([-1, -1, 1, 1])

    y_score = np.array([0.1, 0.2, 0.8, 0.9])

    score = roc_auc_score(
        y_true,
        y_score,
        pos_label=1
    )

    assert score == 1.0


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        roc_curve(
            np.array([[0, 1]]),
            np.array([0.2, 0.8])
        )


def test_mismatched_lengths():

    with pytest.raises(ValueError):

        roc_curve(
            np.array([0, 1]),
            np.array([0.2])
        )


def test_single_class():

    with pytest.raises(ValueError):

        roc_auc_score(
            np.array([1, 1, 1]),
            np.array([0.2, 0.5, 0.8])
        )


def test_invalid_positive_label():

    with pytest.raises(ValueError):

        roc_auc_score(
            np.array([0, 1]),
            np.array([0.2, 0.8]),
            pos_label=2
        )


def test_non_finite_scores():

    with pytest.raises(ValueError):

        roc_auc_score(
            np.array([0, 1]),
            np.array([0.2, np.nan])
        )


def test_auc_invalid_length():

    with pytest.raises(ValueError):

        auc(
            np.array([0]),
            np.array([0])
        )


def test_auc_non_monotonic_x():

    with pytest.raises(ValueError):

        auc(
            np.array([0, 0.8, 0.5]),
            np.array([0, 0.5, 1])
        )