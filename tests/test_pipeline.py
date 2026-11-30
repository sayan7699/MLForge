import numpy as np
import pandas as pd
import pytest

from algorithms.preprocessing.pipeline import PreprocessingPipeline

from algorithms.preprocessing.standard_scaler import StandardScaler
from algorithms.preprocessing.minmax_scaler import MinMaxScaler
from algorithms.preprocessing.simple_imputer import SimpleImputer


@pytest.fixture
def sample_data():
    return np.array([
        [10.0, 100.0],
        [20.0, 200.0],
        [30.0, 300.0],
        [40.0, 400.0],
        [50.0, 500.0]
    ])


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Age": [20.0, 30.0, 40.0, 50.0],
        "Salary": [20000.0, 30000.0, 40000.0, 50000.0]
    })


def test_pipeline_initialization():
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    assert len(pipeline.steps) == 1


def test_empty_steps():
    with pytest.raises(ValueError):
        PreprocessingPipeline([])


def test_invalid_step_format():
    with pytest.raises(TypeError):
        PreprocessingPipeline(["scaler"])


def test_invalid_step_name():
    with pytest.raises(ValueError):
        PreprocessingPipeline([
            ("", StandardScaler())
        ])


def test_duplicate_step_names():
    with pytest.raises(ValueError):
        PreprocessingPipeline([
            ("scaler", StandardScaler()),
            ("scaler", MinMaxScaler())
        ])


def test_invalid_transformer():
    with pytest.raises(TypeError):
        PreprocessingPipeline([
            ("invalid", object())
        ])


def test_pipeline_fit(sample_data):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    result = pipeline.fit(sample_data)

    assert result is pipeline


def test_pipeline_fit_transform(sample_data):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    transformed = pipeline.fit_transform(sample_data)

    assert transformed.shape == sample_data.shape
    assert np.allclose(transformed.mean(axis=0), 0.0)
    assert np.allclose(transformed.std(axis=0), 1.0)


def test_pipeline_transform(sample_data):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    pipeline.fit(sample_data)

    transformed = pipeline.transform(sample_data)

    assert transformed.shape == sample_data.shape


def test_transform_before_fit(sample_data):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    with pytest.raises(RuntimeError):
        pipeline.transform(sample_data)


def test_multiple_transformations(sample_data):
    pipeline = PreprocessingPipeline([
        ("standard", StandardScaler()),
        ("minmax", MinMaxScaler())
    ])

    transformed = pipeline.fit_transform(sample_data)

    assert transformed.shape == sample_data.shape
    assert np.all(transformed >= 0)
    assert np.all(transformed <= 1)


def test_pipeline_with_imputer():
    data = np.array([
        [10.0, 100.0],
        [20.0, np.nan],
        [30.0, 300.0],
        [40.0, 400.0]
    ])

    pipeline = PreprocessingPipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    transformed = pipeline.fit_transform(data)

    assert not np.isnan(transformed).any()
    assert transformed.shape == data.shape


def test_pipeline_dataframe(sample_dataframe):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    transformed = pipeline.fit_transform(sample_dataframe)

    assert transformed.shape == sample_dataframe.shape


def test_get_step():
    scaler = StandardScaler()

    pipeline = PreprocessingPipeline([
        ("scaler", scaler)
    ])

    assert pipeline.get_step("scaler") is scaler


def test_get_invalid_step():
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    with pytest.raises(KeyError):
        pipeline.get_step("unknown")


def test_named_steps():
    pipeline = PreprocessingPipeline([
        ("standard", StandardScaler()),
        ("minmax", MinMaxScaler())
    ])

    assert "standard" in pipeline.named_steps
    assert "minmax" in pipeline.named_steps


def test_get_params():
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    params = pipeline.get_params()

    assert "steps" in params
    assert "scaler" in params


def test_get_training_output(sample_data):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    pipeline.fit(sample_data)

    output = pipeline.get_training_output()

    assert output.shape == sample_data.shape


def test_training_output_before_fit(sample_data):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    with pytest.raises(RuntimeError):
        pipeline.get_training_output()


def test_original_input_unchanged(sample_data):
    original = sample_data.copy()

    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    pipeline.fit_transform(sample_data)

    assert np.array_equal(sample_data, original)


def test_pipeline_reproducible(sample_data):
    first = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    second = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    result1 = first.fit_transform(sample_data)
    result2 = second.fit_transform(sample_data)

    assert np.allclose(result1, result2)


def test_pipeline_repr():
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    assert "PreprocessingPipeline" in repr(pipeline)
    assert "scaler" in repr(pipeline)


def test_empty_input():
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    with pytest.raises(ValueError):
        pipeline.fit(np.array([]))


def test_transform_does_not_modify_input(sample_data):
    pipeline = PreprocessingPipeline([
        ("scaler", StandardScaler())
    ])

    pipeline.fit(sample_data)

    new_data = np.array([
        [15.0, 150.0],
        [25.0, 250.0]
    ])

    original = new_data.copy()

    pipeline.transform(new_data)

    assert np.array_equal(new_data, original)