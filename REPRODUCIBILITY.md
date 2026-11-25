# Reproducibility

This project distinguishes **deterministic results** from **environment-dependent
results**.

## Deterministic under the pinned dependencies

- synthetic data generation and train/test splits;
- objective values and KKT residuals to numerical tolerance;
- support precision/recall/F1 and MSE summaries to numerical tolerance;
- the selected cross-validation index away from validation ties.

## Environment-dependent

- wall-clock times;
- exact iteration counts when a solver stops at the 1e-6 KKT boundary;
- cross-validation choices when validation errors are nearly tied;
- support metrics when the Lasso minimizer is non-unique.

BLAS/LAPACK backends (OpenBLAS, MKL, Accelerate), CPU architecture, and thread
counts can change low-order floating-point bits.  These changes should not alter
the objective/MSE conclusions, but they can change the last digits of iteration
counts and timings.

## Reproduce

```bash
make reproduce
```

To reduce thread-related variation:

```bash
make reproduce-single-thread
```

This sets:

```text
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
```

## Environment snapshot

```bash
make env
```

prints a JSON snapshot containing the OS, Python version, package versions,
thread variables, and NumPy's BLAS/LAPACK configuration.

## Dependency pinning

`requirements.txt` lists the direct dependencies; `requirements.lock` pins the
full transitive dependency set, including CVXPY solver packages.  The Makefile
installs from `requirements.lock`.

## Interpretation of timing tables

Timing tables are representative single-machine medians.  Compare relative
ordering, not absolute seconds.  The report's objective, KKT, support, and MSE
claims do not depend on absolute runtime.
