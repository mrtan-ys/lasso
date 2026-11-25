import numpy as np
import pytest

from lasso.experiments import load_dataset, load_diabetes, prepare_train_test


def test_load_diabetes_shapes_and_metadata():
    dataset = load_diabetes()
    assert dataset.name == "diabetes"
    assert dataset.A.ndim == 2
    assert dataset.b.shape == (dataset.A.shape[0],)
    assert len(dataset.feature_names) == dataset.A.shape[1]
    assert np.isfinite(dataset.A).all()
    assert np.isfinite(dataset.b).all()


def test_prepare_train_test_standardizes_with_training_statistics():
    dataset = load_diabetes()
    A_train, A_test, b_train, b_test = prepare_train_test(
        dataset.A, dataset.b, test_fraction=0.2, seed=0
    )
    assert A_train.ndim == 2
    assert A_test.shape[1] == A_train.shape[1]
    assert b_train.shape[0] == A_train.shape[0]
    assert b_test.shape[0] == A_test.shape[0]
    np.testing.assert_allclose(A_train.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(A_train.std(axis=0), 1.0, atol=1e-10)
    assert b_train.mean() == pytest.approx(0.0, abs=1e-10)


def test_load_dataset_rejects_unknown_name():
    with pytest.raises(ValueError):
        load_dataset("not-a-dataset")
