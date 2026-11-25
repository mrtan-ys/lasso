"""Experiment utilities: benchmarks, paths, cross-validation and reporting."""

from .common import MethodName, lambda_grid, lambda_max, make_solver
from .benchmark import BenchmarkResult, benchmark_solvers, run_synthetic_experiment
from .cross_validation import CrossValidationResult, cross_validate_lasso
from .datasets import (
    RegressionDataset,
    load_california_housing,
    load_dataset,
    load_diabetes,
    prepare_train_test,
)
from .paths import RegularizationPath, regularization_path
from .reporting import benchmark_to_latex, write_benchmark_csv

__all__ = [
    "MethodName",
    "lambda_max",
    "lambda_grid",
    "make_solver",
    "BenchmarkResult",
    "benchmark_solvers",
    "run_synthetic_experiment",
    "RegularizationPath",
    "regularization_path",
    "CrossValidationResult",
    "cross_validate_lasso",
    "RegressionDataset",
    "load_dataset",
    "load_diabetes",
    "load_california_housing",
    "prepare_train_test",
    "write_benchmark_csv",
    "benchmark_to_latex",
]
