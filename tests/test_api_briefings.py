"""The daily-briefing endpoints, on the data of `test_api` with briefings of one week."""

# The fixtures `client`, `seeded` and `stream` are imported from the modules that define them.
# ruff: noqa: F811

from datetime import timedelta

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from test_api import RUN, _get, client, seeded  # noqa: F401
from test_llm_briefing import Scribe, _drift
from test_signals_pipeline import stream  # noqa: F401

from narrative_drift.api import schemas
from narrative_drift.llm.briefing import run_briefings

pytestmark = pytest.mark.db


@pytest.fixture
def briefed(seeded: sa.Engine) -> list[str]:
    """Days of the drift's onset week with a briefing, newest first."""
    onset = _drift(seeded).onset
    run_briefings(seeded, RUN, Scribe("T1", "S1", "O1"), onset, onset + timedelta(days=6))
    with seeded.connect() as conn:
        days = conn.execute(sa.text("SELECT day FROM daily_briefings ORDER BY day DESC"))
        return [str(day) for day in days.scalars()]


def test_briefings_list_newest_first(client: TestClient, briefed: list[str]) -> None:
    page = schemas.Page[schemas.BriefingSummary].model_validate(
        _get(client, f"/runs/{RUN}/briefings")
    )
    assert [str(item.day) for item in page.items] == briefed
    assert page.total == len(briefed)
    assert page.items[0].headline == "An invented day of bread and rockets."

    second = _get(client, f"/runs/{RUN}/briefings", limit=1, offset=1)
    assert [item["day"] for item in second["items"]] == briefed[1:2]
    ranged = _get(client, f"/runs/{RUN}/briefings", since=briefed[2], until=briefed[1])
    assert [item["day"] for item in ranged["items"]] == briefed[1:3]

    _get(client, "/runs/missing/briefings", 404)
    _get(client, f"/runs/{RUN}/briefings", 422, since=briefed[0], until=briefed[-1])


def test_a_briefing_carries_its_inputs_and_call(
    client: TestClient, seeded: sa.Engine, briefed: list[str]
) -> None:
    drift = _drift(seeded)
    detail = schemas.BriefingDetail.model_validate(
        _get(client, f"/runs/{RUN}/briefings/{drift.onset}")
    )
    assert detail.run == RUN
    assert detail.checkpoint.period_start.date() == drift.onset
    assert detail.shifts_summary == "One invented topic drifted towards rockets."
    assert detail.topics[0].cited and not any(t.cited for t in detail.topics[1:])
    assert sum(t.article_count for t in detail.topics) <= detail.article_count
    assert any(t.label for t in detail.topics)
    shift = next(s for s in detail.shifts if s.id == drift.id)
    assert shift.signal_type == "drift"
    assert shift.summary == drift.after_summary
    assert shift.topic_label == "Bakeries and bread"
    assert [s.rank for s in detail.shifts] == list(range(1, len(detail.shifts) + 1))
    assert len(detail.outliers) == min(detail.outlier_count, 40)
    for outlier in detail.outliers:
        assert outlier.title.startswith("Invented shift story")
        assert outlier.cited == (outlier.rank == 1)
    assert (detail.llm_call.purpose, detail.llm_call.prompt_version) == (
        "daily_briefing",
        "briefing-v1",
    )

    _get(client, f"/runs/{RUN}/briefings/2023-01-02", 404)
    _get(client, f"/runs/missing/briefings/{drift.onset}", 404)
    _get(client, f"/runs/{RUN}/briefings/yesterday", 422)


def test_the_ledger_lists_briefing_calls_under_their_purpose(
    client: TestClient, briefed: list[str]
) -> None:
    usage = _get(client, "/system/llm-usage")
    calls = sum(row["calls"] for row in usage if row["purpose"] == "daily_briefing")
    assert calls == len(briefed)
