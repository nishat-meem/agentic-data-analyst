from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from app.config import get_settings
from app.data_prep.build import build_database
from app.data_prep.cleaning import load_clean_superstore, load_raw_csv
from app.llm.fake import FakeLLM

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_CSV = FIXTURES / "superstore_sample.csv"


@pytest.fixture(autouse=True)
def temp_app_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Every test gets its own query history file: tests never write to data/app.db."""
    path = tmp_path / "app.db"
    monkeypatch.setenv("APP_DB_PATH", str(path))
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


@pytest.fixture
def fake_llm() -> FakeLLM:
    """A FakeLLM with no scripted responses; tests add their own via FakeLLM([...])."""
    return FakeLLM()


@pytest.fixture
def sample_csv() -> Path:
    """Handmade 30-row CSV in the Superstore format (see tests/fixtures)."""
    return SAMPLE_CSV


@pytest.fixture
def raw_sample(sample_csv: Path) -> pd.DataFrame:
    return load_raw_csv(sample_csv)


@pytest.fixture
def clean_sample(sample_csv: Path) -> pd.DataFrame:
    return load_clean_superstore(sample_csv)


@pytest.fixture(scope="session")
def sample_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """sales.db built once per test session from the fixture CSV. Treat as read-only."""
    db_path = tmp_path_factory.mktemp("db") / "sales.db"
    build_database(SAMPLE_CSV, db_path)
    return db_path
