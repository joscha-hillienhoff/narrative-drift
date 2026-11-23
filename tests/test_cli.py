import subprocess
from pathlib import Path

import pytest
import sqlalchemy as sa
import uvicorn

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


def test_serve_starts_the_api_with_the_given_address(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started: dict[str, object] = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", "postgresql+psycopg://u:p@db.example/x")
    monkeypatch.setenv("NARRATIVE_DRIFT_API_CORS_ORIGINS", "http://localhost:5173")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: started.update(app=app, **kwargs))

    assert main(["serve"]) == 0
    assert (started["host"], started["port"]) == ("127.0.0.1", 8000)
    assert main(["serve", "--host", "0.0.0.0", "--port", "9100"]) == 0
    assert (started["host"], started["port"]) == ("0.0.0.0", 9100)
    app = started["app"]
    assert [m.cls.__name__ for m in app.user_middleware] == ["CORSMiddleware"]
    assert not any(getattr(route, "name", None) == "ui" for route in app.routes)


def test_serve_serves_the_ui_build_when_it_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started: dict[str, object] = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", "postgresql+psycopg://u:p@db.example/x")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: started.update(app=app, **kwargs))
    (tmp_path / "web" / "dist").mkdir(parents=True)
    (tmp_path / "web" / "dist" / "index.html").write_text("<!doctype html>")

    assert main(["serve"]) == 0
    assert any(getattr(route, "name", None) == "ui" for route in started["app"].routes)

    build = tmp_path / "elsewhere"
    build.mkdir()
    monkeypatch.setenv("NARRATIVE_DRIFT_UI_DIR", str(build))
    assert main(["serve"]) == 0
    assert not any(getattr(route, "name", None) == "ui" for route in started["app"].routes)


@pytest.mark.parametrize("port", ["0", "65536", "http"])
def test_serve_rejects_an_invalid_port(port: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["serve", "--port", port])
    assert exit_info.value.code == 2
    assert "--port" in capsys.readouterr().err
