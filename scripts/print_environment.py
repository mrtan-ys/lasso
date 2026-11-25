#!/usr/bin/env python3
"""Print a JSON snapshot of the local reproducibility environment."""

from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import sys

import cvxpy
import matplotlib
import numpy as np
import scipy
import sklearn


def main() -> None:
    numpy_config = io.StringIO()
    with contextlib.redirect_stdout(numpy_config):
        np.show_config()

    payload = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "python": sys.version,
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit-learn": sklearn.__version__,
            "cvxpy": cvxpy.__version__,
        },
        "threads": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        "numpy_config": numpy_config.getvalue(),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
