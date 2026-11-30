import numpy as np
import pytest

from algorithms.preprocessing.onehot_encoder import OneHotEncoder


def test_basic_encoding():

    X = np.array([
        ["Red"],
        ["Blue"],
        ["Green"],
        ["Red"]
    ])

    encoder = OneHotEncoder()

    result = encoder.fit_transform(X)

    expected = np.array([
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ])

    assert np.array_equal(result, expected)


def test_categories_sorted():

    X = np.array([
        ["Orange"],
        ["Apple"],
        ["Banana"]
    ])

    encoder = OneHotEncoder()
    encoder.fit(X)

    assert np.array_equal(
        encoder.categories_[0],
        ["Apple", "Banana", "Orange"]
    )


def test_multiple_features():

    X = np.array([
        ["Mining", "Dhanbad"],
        ["Computer Science", "Kolkata"],
        ["Mechanical", "Delhi"]
    ])

    encoder = OneHotEncoder()

    result = encoder.fit_transform(X)

    assert result.shape == (3, 6)

    assert np.all(np.sum(result[:, :3], axis=1) == 1)
    assert np.all(np.sum(result[:, 3:], axis=1) == 1)


def test_inverse_transform():

    X = np.array([
        ["Mining", "Dhanbad"],
        ["Computer Science", "Kolkata"],
        ["Mechanical", "Delhi"]
    ])

    encoder = OneHotEncoder()

    encoded = encoder.fit_transform(X)

    decoded = encoder.inverse_transform(encoded)

    assert np.array_equal(decoded, X)


def test_output_feature_count():

    X = np.array([
        ["A", "X"],
        ["B", "Y"],
        ["C", "X"]
    ])

    encoder = OneHotEncoder()
    encoder.fit(X)

    assert encoder.n_features_out_ == 5


def test_transform_new_data():

    train = np.array([
        ["Red"],
        ["Blue"],
        ["Green"]
    ])

    test = np.array([
        ["Blue"],
        ["Red"]
    ])

    encoder = OneHotEncoder()
    encoder.fit(train)

    result = encoder.transform(test)

    expected = np.array([
        [1, 0, 0],
        [0, 0, 1]
    ])

    assert np.array_equal(result, expected)


def test_unknown_category_error():

    encoder = OneHotEncoder()

    encoder.fit(np.array([
        ["Red"],
        ["Blue"]
    ]))

    with pytest.raises(ValueError):
        encoder.transform(np.array([
            ["Yellow"]
        ]))


def test_unknown_category_ignore():

    encoder = OneHotEncoder(handle_unknown="ignore")

    encoder.fit(np.array([
        ["Red"],
        ["Blue"]
    ]))

    result = encoder.transform(np.array([
        ["Yellow"]
    ]))

    assert np.array_equal(result, [[0, 0]])


def test_inverse_unknown_category_ignore():

    encoder = OneHotEncoder(handle_unknown="ignore")

    encoder.fit(np.array([
        ["Red"],
        ["Blue"]
    ]))

    encoded = encoder.transform(np.array([
        ["Yellow"]
    ]))

    decoded = encoder.inverse_transform(encoded)

    assert decoded[0, 0] is None


def test_transform_before_fit():

    encoder = OneHotEncoder()

    with pytest.raises(RuntimeError):
        encoder.transform(np.array([["Red"]]))


def test_inverse_transform_before_fit():

    encoder = OneHotEncoder()

    with pytest.raises(RuntimeError):
        encoder.inverse_transform(np.array([[1, 0]]))


def test_invalid_dimensions():

    encoder = OneHotEncoder()

    with pytest.raises(ValueError):
        encoder.fit(np.array(["Red", "Blue"]))


def test_empty_input():

    encoder = OneHotEncoder()

    with pytest.raises(ValueError):
        encoder.fit(np.empty((0, 2)))


def test_unknown_feature_count():

    encoder = OneHotEncoder()

    encoder.fit(np.array([
        ["Red", "Small"],
        ["Blue", "Large"]
    ]))

    with pytest.raises(ValueError):
        encoder.transform(np.array([
            ["Red"]
        ]))


def test_invalid_handle_unknown():

    with pytest.raises(ValueError):
        OneHotEncoder(handle_unknown="invalid")


def test_missing_values():

    encoder = OneHotEncoder()

    X = np.array([
        ["Red"],
        [None]
    ], dtype=object)

    with pytest.raises(ValueError):
        encoder.fit(X)


def test_nan_values():

    encoder = OneHotEncoder()

    X = np.array([
        ["Red"],
        [np.nan]
    ], dtype=object)

    with pytest.raises(ValueError):
        encoder.fit(X)


def test_feature_names():

    X = np.array([
        ["Red", "Small"],
        ["Blue", "Large"]
    ])

    encoder = OneHotEncoder()
    encoder.fit(X)

    names = encoder.get_feature_names_out(
        ["Color", "Size"]
    )

    expected = [
        "Color_Blue",
        "Color_Red",
        "Size_Large",
        "Size_Small"
    ]

    assert list(names) == expected


def test_invalid_feature_names():

    encoder = OneHotEncoder()

    encoder.fit(np.array([
        ["Red"],
        ["Blue"]
    ]))

    with pytest.raises(ValueError):
        encoder.get_feature_names_out(
            ["Color", "Size"]
        )


def test_invalid_binary_values():

    encoder = OneHotEncoder()

    encoder.fit(np.array([
        ["Red"],
        ["Blue"]
    ]))

    with pytest.raises(ValueError):
        encoder.inverse_transform(
            np.array([[0.5, 0.5]])
        )


def test_multiple_active_categories():

    encoder = OneHotEncoder()

    encoder.fit(np.array([
        ["Red"],
        ["Blue"]
    ]))

    with pytest.raises(ValueError):
        encoder.inverse_transform(
            np.array([[1, 1]])
        )


def test_get_params():

    encoder = OneHotEncoder(handle_unknown="ignore")

    assert encoder.get_params() == {
        "handle_unknown": "ignore"
    }