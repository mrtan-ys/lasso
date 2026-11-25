import numpy as np
import pytest

from lasso.data import (
    make_synthetic,
    split_train_test,
    standardize_train_test,
)


def test_make_synthetic_shapes_and_support():
    data = make_synthetic(n=80, p=40, s=6, sigma=0.05, seed=7)
    assert data.A.shape == (80, 40)
    assert data.b.shape == (80,)
    assert data.x_true.shape == (40,)
    assert data.support.shape == (6,)
    assert np.count_nonzero(data.x_true) == 6
    assert np.all(data.x_true[data.support] != 0)
    assert np.all(np.diff(data.support) > 0)


def test_make_synthetic_is_reproducible():
    first = make_synthetic(n=50, p=20, s=4, seed=123)
    second = make_synthetic(n=50, p=20, s=4, seed=123)
    np.testing.assert_allclose(first.A, second.A)
    np.testing.assert_allclose(first.b, second.b)
    np.testing.assert_allclose(first.x_true, second.x_true)
    np.testing.assert_array_equal(first.support, second.support)


def test_make_synthetic_correlated_columns():
    data = make_synthetic(n=200, p=30, s=5, corr=0.8, seed=1)
    correlation = np.corrcoef(data.A[:, 0], data.A[:, 1])[0, 1]
    assert correlation > 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 0},
        {"p": 0},
        {"n": 10, "p": 5, "s": 6},
        {"sigma": -0.1},
        {"corr": 1.0},
    ],
)
def test_make_synthetic_rejects_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        make_synthetic(**kwargs)


def test_split_train_test_sizes_and_reproducibility():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((100, 5))
    b = rng.standard_normal(100)

    A_train, A_test, b_train, b_test = split_train_test(A, b, test_fraction=0.2, seed=3)
    assert A_train.shape == (80, 5)
    assert A_test.shape == (20, 5)
    assert b_train.shape == (80,)
    assert b_test.shape == (20,)

    again = split_train_test(A, b, test_fraction=0.2, seed=3)
    for left, right in zip((A_train, A_test, b_train, b_test), again):
        np.testing.assert_allclose(left, right)


def test_standardize_train_test_uses_training_statistics():
    rng = np.random.default_rng(0)
    A_train = rng.standard_normal((50, 3)) * [1.0, 2.0, 5.0] + [10.0, -3.0, 0.5]
    A_test = rng.standard_normal((20, 3)) * [1.0, 2.0, 5.0] + [10.0, -3.0, 0.5]
    b_train = rng.standard_normal(50) + 4.0
    b_test = rng.standard_normal(20) + 4.0

    A_train_std, A_test_std, b_train_std, b_test_std = standardize_train_test(
        A_train, A_test, b_train, b_test
    )

    np.testing.assert_allclose(A_train_std.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(A_train_std.std(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(b_train_std.mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(b_test_std, b_test - b_train.mean())


def test_standardize_handles_constant_columns():
    A_train = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    A_test = np.array([[4.0, 5.0]])
    b_train = np.array([1.0, 2.0, 3.0])
    b_test = np.array([4.0])

    A_train_std, A_test_std, _, _ = standardize_train_test(
        A_train, A_test, b_train, b_test
    )
    assert np.isfinite(A_train_std).all()
    assert np.isfinite(A_test_std).all()
    np.testing.assert_allclose(A_test_std[:, 1], 0.0)
