PYTHON ?= python
SRC := src scripts tests

.PHONY: install lint test format data

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check $(SRC)
	ruff format --check $(SRC)

test:
	pytest

format:
	ruff format $(SRC)
	ruff check --fix $(SRC)

data:  ## download and verify FiQA into data/raw (no-op if already verified)
	$(PYTHON) scripts/download_data.py --dataset configs/datasets/fiqa.yaml
