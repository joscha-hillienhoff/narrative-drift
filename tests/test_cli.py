import subprocess
from pathlib import Path

import pytest
import sqlalchemy as sa

from narrative_drift import __version__
from narrative_drift.cli import main


def test_help_runs_through_installed_entry_point() -> None:
    result = subprocess.run(
        ["narrative-drift", "--help"], capture_output=True, text=True, check=True
    )
    assert "usage: narrative-drift" in result.stdout
    assert "db" in result.stdout


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_missing_settings_exit_with_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("NARRATIVE_DRIFT_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main(["db", "upgrade"])
    assert exit_info.value.code == 2
    assert "invalid settings" in capsys.readouterr().err


@pytest.mark.db
def test_db_upgrade_and_downgrade(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_database_url: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    engine = sa.create_engine(test_database_url)
    try:
        assert main(["db", "upgrade"]) == 0
        assert "articles" in sa.inspect(engine).get_table_names()

        assert main(["db", "downgrade", "base"]) == 0
        assert "articles" not in sa.inspect(engine).get_table_names()
    finally:
        engine.dispose()
