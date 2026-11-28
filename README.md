# Lasso: Convex Formulation, KKT Analysis, and First-Order Methods

A small, reproducible study of the Lasso as a convex optimization problem. The
repository contains a from-scratch implementation of coordinate descent, ISTA,
and FISTA, a CVXPY reference solver, and five-seed experiments.

This is a course project for **COMP 6704: Advanced Topics in Optimization**.

## What is inside

- Convex formulation of the Lasso and its QP/SOCP representations.
- Subdifferential, KKT conditions, dual problem, and the
  `lambda_max = ||A^T b||_inf` threshold.
- Implementations of:
  - cyclic coordinate descent,
  - ISTA,
  - FISTA,
  - a CVXPY reference solver,
  - a scikit-learn Lasso baseline,
  - an ADMM baseline with a safeguarded adaptive-rho variant.
- A unified solver interface with problem-bound instances and KKT-based stopping.
- Synthetic sparse-regression generators, including correlated features.
- Real-data experiments on diabetes and California housing.
- Five-seed benchmarking, regularization paths, and cross-validation.
- Step-size and ADMM-penalty sensitivity experiments.
- A fixed-lambda comparison between Lasso and elastic net.
- CSV/LaTeX/NPZ/PDF experiment outputs.

## Quick start

The project is tested with **CPython 3.14.3** and `uv`.

```bash
uv venv --python 3.14 .venv
source .venv/bin/activate
uv pip install -r requirements.lock
```

Run the built-in demo:

```bash
PYTHONPATH=src python -m lasso --n 80 --p 40 --s 6 --seed 2
```

Expected output is a short table comparing CD, ISTA, FISTA, and CVXPY on one
synthetic instance.

## Reproduce all results

After cloning, the full experiment suite can be regenerated with one command:

```bash
make reproduce
```

Prerequisites: `uv` and `make`.  The first California-housing run may need
network access; scikit-learn caches it under `~/scikit_learn_data`.

This target:

1. creates the Python 3.14 virtual environment and installs the pinned `requirements.lock`;
2. runs the test suite;
3. runs five seeds for the low-dimensional, correlated, high-dimensional,
   diabetes, and California housing experiments;
4. runs multi-seed step-size/ADMM-rho sensitivity, a correlation sweep,
   and estimator-level comparisons;
5. aggregates the per-seed CSVs and regenerates the vector figures.

Individual stages are also available:

```bash
make setup        # create venv and install dependencies
make test         # run pytest
make experiments  # regenerate experiments, summaries and figures
make env          # print OS, package, thread and BLAS environment
make reproduce-single-thread  # reproduce with one BLAS/OpenMP thread
make clean        # remove generated raw outputs
```

The main outputs are:

```text
results/multiseed/          # per-seed outputs and aggregated summaries
results/figures/*.pdf       # generated vector figures
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for deterministic vs
environment-dependent outputs and the cross-machine reproduction policy.

## Python API

```python
from lasso import CoordinateDescentSolver, make_synthetic, lambda_grid

data = make_synthetic(n=200, p=100, s=10, sigma=0.1, seed=0)
lams = lambda_grid(data.A, data.b, n_lambdas=20)

solver = CoordinateDescentSolver(data.A, data.b, float(lams[10]))
result = solver.solve()

print(result.objective_history[-1])
print(result.kkt_residual)
print(result.x)
```

Solvers are bound to one `(A, b, lambda)` instance and can be called repeatedly:

```python
result1 = solver.solve()
result2 = solver.solve(x0=result1.x)  # warm start
```

## Experiment CLI

```bash
PYTHONPATH=src python -m lasso.experiments --help
```

### Synthetic experiments

```bash
PYTHONPATH=src python -m lasso.experiments synthetic \
  --n 200 --p 500 --s 20 \
  --methods cd,ista,fista,cvxpy,sklearn,admm \
  --repeats 3 \
  --n-lambdas 30 \
  --outdir results/synthetic
```

Outputs include:

- `synthetic_benchmark.csv`
- `synthetic_benchmark.tex`
- `synthetic_path.npz`
- `synthetic_convergence.pdf`
- `synthetic_objective_vs_time.pdf`
- `synthetic_path.pdf`

### Real-data experiments

```bash
PYTHONPATH=src python -m lasso.experiments real \
  --dataset diabetes \
  --k 5 \
  --methods cd,ista,fista,cvxpy,sklearn,admm \
  --outdir results/real
```

The CLI computes a five-fold cross-validation curve, selects a regularization
strength, benchmarks all methods at that point, and writes test-set errors.

Useful flags:

| Flag | Meaning |
|---|---|
| `--methods` | Comma-separated solvers: `cd,ista,fista,cvxpy,sklearn,admm` |
| `--path-method` | Solver used for the path and cross-validation |
| `--repeats` | Repetitions per solver; runtime is the median |
| `--kkt-tol` | Shared KKT stopping tolerance |
| `--n-lambdas` | Number of logarithmically spaced `lambda` values |
| `--no-plots` | Skip figure generation |
| `--skip-path` | Skip the regularization path |

## Repository layout

```text
.
├── src/lasso/
│   ├── data.py                 # synthetic data, split, standardization
│   ├── metrics.py              # objective, KKT residual, support metrics
│   ├── typing.py               # float/int/array type aliases
│   ├── validation.py           # input validation
│   ├── solvers/
│   │   ├── base.py             # LassoSolver + SolverResult
│   │   ├── common.py           # soft thresholding, step sizes
│   │   ├── coordinate_descent.py
│   │   ├── ista.py
│   │   ├── fista.py
│   │   └── cvxpy.py
│   └── experiments/
│       ├── benchmark.py        # lambda grids, benchmarking
│       ├── paths.py            # regularization paths
│       ├── cross_validation.py
│       ├── sensitivity.py      # step-size and ADMM-rho sweeps
│       ├── estimators.py       # Lasso vs elastic net
│       ├── datasets.py         # diabetes / California housing
│       ├── plots.py
│       └── reporting.py
├── scripts/
│   └── run_experiments.py      # five-seed reproduction driver
├── tests/                      # pytest unit and CLI tests
├── results/                    # generated experiment outputs
│   ├── multiseed/              # aggregated summaries
│   └── figures/                # generated vector figures
├── Makefile                    # make reproduce / test
├── REPRODUCIBILITY.md          # deterministic vs environment-dependent outputs
├── requirements.txt
├── requirements.lock
├── pytest.ini
└── README.md
```

## Tests

```bash
pytest
```

The suite covers data generation, metrics, solver correctness, QP/rotated-SOCP
equivalence, the unified solver interface, CLI smoke tests, plotting, and
reporting. Current status:

```text
69 passed
```

## Results at a glance

All numbers below are averaged over five random seeds.

- CD, ISTA, FISTA, CVXPY, scikit-learn, and ADMM reach the same objective
  within the common KKT tolerance on the tested instances.
- CD uses the fewest iterations, but wall-clock time depends strongly on
  implementation: vectorized ISTA/FISTA can be competitive or faster, and
  compiled/factorization-based baselines are faster on small problems.
- Strong column correlation increases first-order iteration counts by up to two
  orders of magnitude and reduces support F1 from about 0.89 to 0.51.
- Along the regularization path, support F1 peaks at an intermediate `lambda`
  while relative error continues to decrease.
- On diabetes, cross-validation selects a reasonable but seed-sensitive
  regularization strength.
- On the larger California housing data, the same qualitative conclusions hold;
  all solvers agree, and CD is the fastest of our CD/ISTA/FISTA
  implementations.
- ADMM's apparent advantage under strong correlation is driven by its penalty
  scaling; a rho sweep exposes the effect, and safeguarded adaptive rho
  reduces low-dimensional iterations without hurting the correlated case.
- At a matched l1 strength, elastic net does not improve over Lasso on the
  high-dimensional synthetic design.

### Report-to-code map

| Report item | Source |
|---|---|
| Table 1 (complexity) | solver update equations in `src/lasso/solvers/` |
| Table 2 (low-dimensional) | `results/multiseed/lowdim/benchmark_summary.csv` |
| Table 3 (correlation) | `results/multiseed/corr0|corr08/benchmark_summary.csv` |
| Table 4 (real runtime) | `results/multiseed/{real,california}/benchmark_summary.csv` |
| Table 5 (sensitivity) | `results/multiseed/sensitivity/sensitivity.csv` |
| Adaptive-rho text | `results/multiseed/sensitivity/admm_adaptive_summary.csv` |
| Correlation sweep text | `results/multiseed/correlation_sweep.csv` |
| Paired iteration ratios | `results/multiseed/paired_iteration_tests.csv` |
| Fixed-gap iterations | `results/multiseed/convergence_rate_summary.csv` |
| Figure 1 | `scripts/run_experiments.py::write_convergence_figure` |
| Figure 2 | `results/multiseed/highdim/path_summary.csv` |
| Figure 3 | `results/multiseed/real/error_curve_summary.csv` |
| Real-data text | `results/multiseed/{real,california}/seed_summary.csv` |

Only aggregated summary CSVs under `results/multiseed/` are tracked. Raw
per-seed outputs, PNG/PDF figures, NPZ archives, and generated tables are
ignored and can be regenerated with the CLI.

## Contributing

Issues and pull requests are welcome. For code changes, please run:

```bash
pytest
```

and keep new experiment outputs reproducible with fixed seeds.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) for the
full text.

Copyright 2026 The Hong Kong Polytechnic University.
Authored by Yuesheng Tan (mrtan-ys).

## Acknowledgements

Course: COMP 6704, Advanced Topics in Optimization.

The implementation uses NumPy, SciPy, scikit-learn, Matplotlib, CVXPY, and
pytest.
