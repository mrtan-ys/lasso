UV ?= uv
VENV := .venv
PYTHON := $(VENV)/bin/python

.PHONY: setup test experiments reproduce reproduce-single-thread env clean

setup: $(VENV)
	$(UV) pip install --python $(PYTHON) -r requirements.lock

$(VENV):
	$(UV) venv --python 3.14 $(VENV)

test: setup
	$(PYTHON) -m pytest

experiments: setup
	$(PYTHON) scripts/run_experiments.py

reproduce: clean
	$(MAKE) setup
	$(MAKE) test
	$(MAKE) experiments

reproduce-single-thread:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(MAKE) reproduce

env: setup
	$(PYTHON) scripts/print_environment.py

clean:
	rm -rf results/synthetic results/real results/lowdim results/corr0 results/corr08
	find results/multiseed -type f -name '*.png' -delete
	find results/multiseed -type f -name '*.npz' -delete
	find results/multiseed -type f -name '*.tex' -delete
	find results/multiseed -type f -name '*.csv' \
		! -name 'benchmark_summary.csv' \
		! -name 'path_summary.csv' \
		! -name 'path_metrics_by_seed.csv' \
		! -name 'seed_summary.csv' \
		! -name 'error_curve_summary.csv' \
		! -name 'sensitivity.csv' \
		! -name 'admm_adaptive_summary.csv' \
		! -name 'correlation_sweep.csv' \
		! -name 'paired_iteration_tests.csv' \
		! -name 'convergence_rate_summary.csv' \
		! -name 'estimator_comparison_summary.csv' \
		! -name 'estimator_comparison_by_seed.csv' \
		! -name 'correlation_conditioning.csv' \
		! -name 'stability_summary.csv' -delete
	find results/multiseed -type d -empty -delete
	rm -rf results/figures
