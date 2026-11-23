"""Serving the built web UI next to the API. No database is needed: these paths never query it."""

from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from narrative_drift.api.app import create_app

INDEX = "<!doctype html><title>narrative-drift</title>"


@pytest.fixture
def engine() -> sa.Engine:
    # Never connected: creating an engine opens no connection.
    return sa.create_engine("postgresql+psycopg://u:p@db.example/x")


@pytest.fixture
def ui_dir(tmp_path: Path) -> Path:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(INDEX)
    (tmp_path / "assets" / "app.js").write_text("console.log('ui');")
    return tmp_path


def test_ui_is_served_with_client_routes_falling_back_to_its_index(
    engine: sa.Engine, ui_dir: Path
) -> None:
    with TestClient(create_app(engine, ui_dir=ui_dir)) as client:
        for path in ("/ui/", "/ui/runs/default/topics", "/ui/runs/default/shifts/12"):
            reply = client.get(path)
            assert reply.status_code == 200, path
            assert reply.text == INDEX
        asset = client.get("/ui/assets/app.js")
        assert asset.status_code == 200
        assert asset.text == "console.log('ui');"
        assert client.get("/ui/assets/missing.js").status_code == 404
        assert client.post("/ui/").status_code == 405

        root = client.get("/", follow_redirects=False)
        assert root.status_code == 307
        assert root.headers["location"] == "/ui/"
        assert not {"/", "/ui"} & set(client.get("/openapi.json").json()["paths"])


def test_without_a_ui_build_only_the_api_is_served(engine: sa.Engine) -> None:
    with TestClient(create_app(engine)) as client:
        assert client.get("/ui/").status_code == 404
        assert client.get("/").status_code == 404
