.PHONY: setup run test lint report dashboard clean

VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip
PYTEST = $(VENV)/bin/pytest
RUFF = $(VENV)/bin/ruff

setup:
	@echo "Setting up virtual environment..."
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e .[dev]
	@echo "Setup complete. To activate the venv, run: source $(VENV)/bin/activate"

run:
	@echo "Running entire quant pipeline..."
	$(PYTHON) -m cwq_pipeline.cli run --phase all

test:
	@echo "Running tests..."
	$(PYTEST) tests/ -v

lint:
	@echo "Linting and formatting checks..."
	$(RUFF) check src/ tests/
	$(RUFF) format --check src/ tests/

report:
	@echo "Generating evaluation report..."
	$(PYTHON) -m cwq_pipeline.reporting.report_builder

dashboard:
	@echo "Starting quant web dashboard on http://localhost:8000 ..."
	$(PYTHON) -m cwq_pipeline.cli dashboard --port 8000

clean:
	@echo "Cleaning up generated assets..."
	rm -rf $(VENV)
	rm -rf .pytest_cache .coverage htmlcov
	rm -rf src/cwq_pipeline.egg-info
	find . -type d -name "__pycache__" -exec rm -r {} +
	rm -f data/processed/*.parquet
	rm -f reports/figures/*.png
	rm -f reports/models/*.joblib
	rm -f reports/metrics/*.csv
	rm -f reports/evaluation_report.md
	rm -f pipeline_db.sqlite
