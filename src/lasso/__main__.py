"""Small command-line demo: ``python -m lasso``."""

from __future__ import annotations

import argparse

import numpy as np

from .data import make_synthetic
from .metrics import lasso_objective
from .solvers import default_solvers


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small Lasso demo.")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--p", type=int, default=100)
    parser.add_argument("--s", type=int, default=10)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = make_synthetic(n=args.n, p=args.p, s=args.s, sigma=args.sigma, seed=args.seed)
    lam_max = float(np.max(np.abs(data.A.T @ data.b)))
    lam = 0.1 * lam_max

    print(f"synthetic data: n={args.n}, p={args.p}, s={args.s}, lambda={lam:.6g}")
    for solver in default_solvers(data.A, data.b, lam):
        result = solver.solve()
        objective = lasso_objective(data.A, data.b, result.x, lam)
        print(
            f"{solver.name:>6}: objective={objective:.6f}  "
            f"kkt={result.kkt_residual:.2e}  iter={result.n_iter}  "
            f"time={result.runtime:.3f}s"
        )


if __name__ == "__main__":
    main()
