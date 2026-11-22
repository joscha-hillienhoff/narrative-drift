import os
from collections.abc import Iterator

import pytest
import sqlalchemy as sa

from narrative_drift import db

TEST_DATABASE_URL_VAR = "NARRATIVE_DRIFT_TEST_DATABASE_URL"


@pytest.fixture
def test_database_url() -> str:
    """URL of a disposable database. Tests using it migrate it up and down, deleting all data."""
    url = os.environ.get(TEST_DATABASE_URL_VAR)
    if url:
        return url
    if os.environ.get("CI"):
        pytest.fail(f"{TEST_DATABASE_URL_VAR} must be set in CI")
    pytest.skip(f"{TEST_DATABASE_URL_VAR} is not set")


@pytest.fixture
def engine(test_database_url: str) -> Iterator[sa.Engine]:
    """Engine on the test database, migrated to the latest revision and emptied afterwards."""
    db.downgrade(test_database_url, "base")
    db.upgrade(test_database_url)
    engine = sa.create_engine(test_database_url)
    yield engine
    engine.dispose()
    db.downgrade(test_database_url, "base")
