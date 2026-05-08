.PHONY: help install dev test lint fmt typecheck cov clean fit-spy

help:
	@echo "regime-hmm — common tasks"
	@echo "  make dev         install dev + data + viz extras"
	@echo "  make test        run tests"
	@echo "  make cov         run tests with coverage"
	@echo "  make lint        ruff check"
	@echo "  make fmt         ruff format + autofix"
	@echo "  make typecheck   mypy strict"
	@echo "  make fit-spy     fit a 3-state HMM on SPY and print regime labels"

install:
	python -m pip install -e .

dev:
	python -m pip install -e ".[all]"

test:
	pytest -q

cov:
	pytest --cov=regime_hmm --cov-report=term-missing

lint:
	ruff check .

fmt:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src

fit-spy:
	python examples/fit_spy.py

clean:
	rm -rf build/ dist/ *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
