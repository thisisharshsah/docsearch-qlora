PYTHON ?= python
SRC := src scripts tests

.PHONY: install lint test format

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
