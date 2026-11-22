import os

import pytest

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
