from pathlib import Path

import pytest

from docsearch.data import BeirDataset, load_beir

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def tiny() -> BeirDataset:
    return load_beir(FIXTURES / "tiny_beir")
