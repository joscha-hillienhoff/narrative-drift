from pathlib import Path

import pytest
from pydantic import ValidationError

from narrative_drift.config import Settings

URL = "postgresql+psycopg://synthetic_user:synthetic_password@db.example:5432/example"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NARRATIVE_DRIFT_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)


def test_reads_database_url_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", URL)
    assert Settings().database_url == URL


def test_reads_database_url_from_dotenv_and_ignores_other_variables(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        f"POSTGRES_USER=synthetic_user\nNARRATIVE_DRIFT_DATABASE_URL={URL}\n"
    )
    assert Settings().database_url == URL


def test_environment_overrides_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("NARRATIVE_DRIFT_DATABASE_URL=postgresql://from-dotenv/db\n")
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", URL)
    assert Settings().database_url == URL


def test_missing_database_url_is_an_error() -> None:
    with pytest.raises(ValidationError, match="database_url"):
        Settings()
