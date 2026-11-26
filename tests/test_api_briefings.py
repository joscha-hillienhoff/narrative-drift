"""The daily-briefing endpoints, on the data of `test_api` with briefings of one week."""

# The fixtures `client`, `seeded` and `stream` are imported from the modules that define them.
# ruff: noqa: F811

from datetime import timedelta

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from test_api import RUN, _get, client, seeded  # noqa: F401
from test_llm_briefing import Scribe, _drift, with_user_topic
from test_signals_pipeline import SIGNAL_CONFIG, stream  # noqa: F401

from narrative_drift.api import schemas
from narrative_drift.llm.briefing import run_briefings
from narrative_drift.user_topics.run import UserTopicConfig, run_user_topics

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


def test_a_briefing_lists_user_topics_and_their_shifts(
    client: TestClient, seeded: sa.Engine
) -> None:
    onset = with_user_topic(seeded)
    first = Scribe()
    run_briefings(seeded, RUN, first, onset, onset)
    (prompt,) = first.prompts
    refs = [line[3 : line.index("]")] for line in prompt.splitlines() if "(followed by" in line]
    run_briefings(seeded, RUN, Scribe(*refs), onset, onset, regenerate=True)
    # A recomputation gives the user topic's signals new IDs; the briefing still finds its shift.
    run_user_topics(seeded, RUN, UserTopicConfig(), SIGNAL_CONFIG)

    detail = schemas.BriefingDetail.model_validate(_get(client, f"/runs/{RUN}/briefings/{onset}"))
    (user_topic,) = [t for t in detail.topics if t.user_topic_id is not None]
    assert (user_topic.topic_id, user_topic.label, user_topic.cited) == (None, "Bakery", True)
    assert all(t.topic_id is not None for t in detail.topics if t is not user_topic)
    assert [t.rank for t in detail.topics] == list(range(1, len(detail.topics) + 1))
    (user_shift,) = [s for s in detail.shifts if isinstance(s, schemas.BriefingUserShift)]
    assert (user_shift.user_topic_name, user_shift.signal_type, user_shift.cited) == (
        "Bakery",
        "drift",
        True,
    )
    assert user_shift.period_start.date() == onset
    _get(client, f"/user-topic-shifts/{user_shift.id}")
    assert [s.rank for s in detail.shifts] == list(range(1, len(detail.shifts) + 1))


def test_the_ledger_lists_briefing_calls_under_their_purpose(
    client: TestClient, briefed: list[str]
) -> None:
    usage = _get(client, "/system/llm-usage")
    calls = sum(row["calls"] for row in usage if row["purpose"] == "daily_briefing")
    assert calls == len(briefed)
