import numpy as np
import pytest

from algorithms.preprocessing.label_encoder import LabelEncoder


def test_basic_encoding():

    y = np.array([
        "Apple",
        "Banana",
        "Orange",
        "Apple"
    ])

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y)

    expected = np.array([0, 1, 2, 0])

    assert np.array_equal(encoded, expected)


def test_classes_are_sorted():

    y = np.array([
        "Orange",
        "Apple",
        "Banana"
    ])

    encoder = LabelEncoder()
    encoder.fit(y)

    assert np.array_equal(
        encoder.classes_,
        ["Apple", "Banana", "Orange"]
    )


def test_class_count():

    y = np.array([
        "Red",
        "Blue",
        "Red",
        "Green"
    ])

    encoder = LabelEncoder()
    encoder.fit(y)

    assert encoder.n_classes_ == 3


def test_inverse_transform():

    y = np.array([
        "Apple",
        "Banana",
        "Orange",
        "Apple"
    ])

    encoder = LabelEncoder()

    encoded = encoder.fit_transform(y)
    decoded = encoder.inverse_transform(encoded)

    assert np.array_equal(decoded, y)


def test_numeric_labels():

    y = np.array([10, 20, 30, 10, 20])

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y)

    expected = np.array([0, 1, 2, 0, 1])

    assert np.array_equal(encoded, expected)


def test_binary_labels():

    y = np.array(["Yes", "No", "Yes", "No"])

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y)

    assert np.array_equal(encoded, [1, 0, 1, 0])


def test_transform_new_data():

    train = np.array([
        "Apple",
        "Banana",
        "Orange"
    ])

    test = np.array([
        "Banana",
        "Apple"
    ])

    encoder = LabelEncoder()
    encoder.fit(train)

    encoded = encoder.transform(test)

    assert np.array_equal(encoded, [1, 0])


def test_unknown_category():

    encoder = LabelEncoder()

    encoder.fit(["Apple", "Banana"])

    with pytest.raises(ValueError):
        encoder.transform(["Orange"])


def test_transform_before_fit():

    encoder = LabelEncoder()

    with pytest.raises(RuntimeError):
        encoder.transform(["Apple"])


def test_inverse_transform_before_fit():

    encoder = LabelEncoder()

    with pytest.raises(RuntimeError):
        encoder.inverse_transform([0])


def test_invalid_dimensions():

    encoder = LabelEncoder()

    with pytest.raises(ValueError):
        encoder.fit(np.array([
            ["Apple", "Banana"],
            ["Orange", "Apple"]
        ]))


def test_empty_input():

    encoder = LabelEncoder()

    with pytest.raises(ValueError):
        encoder.fit(np.array([]))


def test_missing_none_value():

    encoder = LabelEncoder()

    with pytest.raises(ValueError):
        encoder.fit(np.array(["Apple", None], dtype=object))


def test_missing_nan_value():

    encoder = LabelEncoder()

    with pytest.raises(ValueError):
        encoder.fit(np.array(["Apple", np.nan], dtype=object))


def test_invalid_encoded_value():

    encoder = LabelEncoder()
    encoder.fit(["Apple", "Banana"])

    with pytest.raises(ValueError):
        encoder.inverse_transform([5])


def test_negative_encoded_value():

    encoder = LabelEncoder()
    encoder.fit(["Apple", "Banana"])

    with pytest.raises(ValueError):
        encoder.inverse_transform([-1])


def test_non_integer_encoded_value():

    encoder = LabelEncoder()
    encoder.fit(["Apple", "Banana"])

    with pytest.raises(ValueError):
        encoder.inverse_transform([0.5])


def test_get_mapping():

    encoder = LabelEncoder()
    encoder.fit(["Apple", "Banana", "Orange"])

    mapping = encoder.get_mapping()

    assert mapping == {
        "Apple": 0,
        "Banana": 1,
        "Orange": 2
    }


def test_single_class():

    encoder = LabelEncoder()

    encoded = encoder.fit_transform(
        ["Mining", "Mining", "Mining"]
    )

    assert np.array_equal(encoded, [0, 0, 0])

    assert encoder.n_classes_ == 1


def test_mixed_comparable_fallback():

    y = np.array([1, "Apple", 2], dtype=object)

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y)

    # Mixed types cannot be sorted together,
    # so first-occurrence order is preserved.
    assert np.array_equal(encoded, [0, 1, 2])

    assert np.array_equal(
        encoder.inverse_transform(encoded),
        y
    )