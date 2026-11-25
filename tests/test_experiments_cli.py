import numpy as np

from lasso.experiments.__main__ import main


def test_synthetic_cli_writes_results(tmp_path):
    exit_code = main(
        [
            "synthetic",
            "--n", "30",
            "--p", "10",
            "--s", "3",
            "--methods", "cd",
            "--repeats", "1",
            "--n-lambdas", "4",
            "--outdir", str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "synthetic_benchmark.csv").exists()
    assert (tmp_path / "synthetic_benchmark.tex").exists()
    assert (tmp_path / "synthetic_path.npz").exists()
    assert (tmp_path / "synthetic_convergence.pdf").exists()
    assert (tmp_path / "synthetic_objective_vs_time.pdf").exists()
    assert (tmp_path / "synthetic_path.pdf").exists()

    path_data = np.load(tmp_path / "synthetic_path.npz")
    assert path_data["coefficients"].ndim == 2


def test_real_cli_writes_results(tmp_path):
    exit_code = main(
        [
            "real",
            "--dataset", "diabetes",
            "--methods", "cd",
            "--path-method", "cd",
            "--n-lambdas", "3",
            "--k", "3",
            "--repeats", "1",
            "--no-plots",
            "--outdir", str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "real_benchmark.csv").exists()
    assert (tmp_path / "real_test_mse.csv").exists()
    assert (tmp_path / "real_cv.npz").exists()
    assert (tmp_path / "real_path.npz").exists()
