"""The user-topic endpoints end to end on the test database: definitions are created, replaced
and deleted through the API, and their results in the run `whole` of the shift stream are read
back."""

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from synthetic import SHIFT_WORDS
from test_llm_user_interpretations import Analyst
from test_signals_pipeline import SIGNAL_CONFIG, WEEKS, stream  # noqa: F401

from narrative_drift.api import routes, schemas
from narrative_drift.api.app import create_app
from narrative_drift.llm.interpret import run_user_interpretations

pytestmark = pytest.mark.db

RUN = "whole"
MISSING = 999_999_999
BAKERY = {"name": "Bakery", "description": "An invented bakery.", "keywords": ["bread", "oven"]}


@pytest.fixture
def client(stream: sa.Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:  # noqa: F811
    monkeypatch.setattr(routes, "SignalConfig", lambda: SIGNAL_CONFIG)
    with TestClient(create_app(stream)) as test_client:
        yield test_client


def _call(client: TestClient, method: str, path: str, expect: int = 200, **kwargs: object):
    response = client.request(method, path, **kwargs)
    assert response.status_code == expect, response.text
    return response.json() if response.content else None


def _create(client: TestClient, body: dict = BAKERY) -> dict:
    return _call(client, "POST", "/user-topics", 201, json=body)


def test_creating_a_topic_computes_its_results(client: TestClient) -> None:
    created = schemas.UserTopic.model_validate(_create(client))
    assert (created.name, created.description, created.keywords) == (
        "Bakery",
        "An invented bakery.",
        ["bread", "oven"],
    )
    assert _call(client, "GET", f"/user-topics/{created.id}") == created.model_dump(mode="json")

    page = schemas.Page[schemas.UserTopicEntry].model_validate(
        _call(client, "GET", "/user-topics", params={"run": RUN})
    )
    (entry,) = page.items
    result = entry.result
    assert result is not None and result.run == RUN
    assert result.matched_articles >= result.keyword_articles > 0
    assert result.threshold is not None and result.threshold > 0
    assert result.shifts >= 1
    assert result.first_period_start is not None and result.keywords
    # Without a run, the definitions only.
    assert _call(client, "GET", "/user-topics")["items"][0]["result"] is None

    detail = schemas.UserTopicDetail.model_validate(
        _call(client, "GET", f"/runs/{RUN}/user-topics/{created.id}", params={"keywords": 3})
    )
    assert detail.topic == created and detail.result == result.model_copy(
        update={"keywords": result.keywords[:3]}
    )
    assert len(detail.history) == WEEKS
    assert sum(p.article_count for p in detail.history) == result.matched_articles
    assert all(len(p.keywords) <= 3 for p in detail.history)


def test_matched_articles_page_by_publication_time(client: TestClient) -> None:
    topic_id = _create(client)["id"]
    path = f"/runs/{RUN}/user-topics/{topic_id}/articles"
    first = schemas.Page[schemas.UserTopicArticle].model_validate(
        _call(client, "GET", path, params={"limit": 5})
    )
    assert first.total > 5 and len(first.items) == 5
    times = [a.published_at for a in first.items]
    assert times == sorted(times, reverse=True)
    oldest = _call(client, "GET", path, params={"limit": 1, "order": "asc"})["items"][0]
    assert oldest["published_at"] < first.items[-1].published_at.isoformat()
    assert any(a.keyword_hit for a in first.items)


def test_shifts_of_user_topics_list_and_detail(client: TestClient) -> None:
    topic_id = _create(client)["id"]
    page = schemas.Page[schemas.UserShiftSummary].model_validate(
        _call(client, "GET", "/user-topic-shifts", params={"run": RUN, "user_topic_id": topic_id})
    )
    assert page.total >= 1
    assert all(s.user_topic_id == topic_id and s.user_topic_name == "Bakery" for s in page.items)
    (drift,) = [s for s in page.items if s.signal_type == "drift"]
    only = _call(client, "GET", "/user-topic-shifts", params={"type": "drift"})
    assert [s["id"] for s in only["items"]] == [drift.id]

    since = drift.period_start.date().isoformat()
    later = _call(client, "GET", "/user-topic-shifts", params={"since": since, "order": "desc"})
    starts = [s["period_start"] for s in later["items"]]
    assert starts == sorted(starts, reverse=True) and starts[-1] >= since

    detail = schemas.UserShiftDetail.model_validate(
        _call(client, "GET", f"/user-topic-shifts/{drift.id}")
    )
    assert detail.reference_period_start is not None
    assert detail.reference_period_start < detail.period_start
    assert detail.details["distance"] > 0
    assert any(k.change == "entered" and k.term in SHIFT_WORDS for k in detail.keywords)
    assert [a.rank for a in detail.articles] == list(range(1, len(detail.articles) + 1))
    assert all(a.displacement is not None and a.summary is None for a in detail.articles)
    assert not detail.interpreted and detail.summary is None
    assert detail.interpretation is None and detail.llm_call is None


def test_shifts_of_user_topics_carry_their_interpretation(
    client: TestClient,
    stream: sa.Engine,  # noqa: F811
) -> None:
    topic_id = _create(client)["id"]
    run_user_interpretations(stream, RUN, Analyst(), ["drift"])
    shifts = _call(client, "GET", "/user-topic-shifts", params={"user_topic_id": topic_id})
    items = [schemas.UserShiftSummary.model_validate(s) for s in shifts["items"]]
    (drift,) = [s for s in items if s.signal_type == "drift"]
    assert (drift.interpreted, drift.classification, drift.summary) == (
        True,
        "content_shift",
        "It now covers rocket launches.",
    )
    assert drift.low_grounding is not None
    assert all(not s.interpreted and s.summary is None for s in items if s.signal_type != "drift")

    detail = schemas.UserShiftDetail.model_validate(
        _call(client, "GET", f"/user-topic-shifts/{drift.id}")
    )
    interpretation = detail.interpretation
    assert interpretation is not None and interpretation.summary is None
    assert interpretation.before_summary == "The bakery topic covered bread and ovens."
    assert interpretation.justification == "The articles turn to rockets [Article 1]."
    assert {g.term for g in interpretation.grounding} >= {k.term for k in detail.keywords}
    assert detail.llm_call is not None
    assert (detail.llm_call.purpose, detail.llm_call.prompt_version) == (
        "interpret_user_drift",
        "user-drift-v1",
    )
    assert all(a.summary == f"Invented article {a.rank}." for a in detail.articles)

    # The dashboard's ledger lists the new purpose.
    usage = _call(client, "GET", "/system/llm-usage")
    assert "interpret_user_drift" in {row["purpose"] for row in usage}

    # Replacing the definition drops the interpretation with the recomputed shifts.
    _call(client, "PUT", f"/user-topics/{topic_id}", json=BAKERY | {"description": "Changed."})
    shifts = _call(client, "GET", "/user-topic-shifts", params={"user_topic_id": topic_id})
    assert shifts["total"] > 0
    assert not any(s["interpreted"] for s in shifts["items"])


def test_replacing_a_topic_recomputes_it(client: TestClient) -> None:
    topic_id = _create(client)["id"]
    before = _call(client, "GET", "/user-topics", params={"run": RUN})["items"][0]["result"]
    body = {"name": "Weather", "keywords": ["umbrella", "  rain  ", "Rain"]}
    replaced = _call(client, "PUT", f"/user-topics/{topic_id}", json=body)
    assert (replaced["name"], replaced["description"], replaced["keywords"]) == (
        "Weather",
        "",
        ["umbrella", "rain"],
    )
    assert replaced["updated_at"] > replaced["created_at"]
    after = _call(client, "GET", "/user-topics", params={"run": RUN})["items"][0]["result"]
    assert after["computed_at"] > before["computed_at"]
    assert after["keyword_articles"] != before["keyword_articles"]


def test_deleting_a_topic(client: TestClient) -> None:
    topic_id = _create(client)["id"]
    assert _call(client, "DELETE", f"/user-topics/{topic_id}", 204) is None
    _call(client, "GET", f"/user-topics/{topic_id}", 404)
    _call(client, "DELETE", f"/user-topics/{topic_id}", 404)
    assert _call(client, "GET", "/user-topic-shifts")["total"] == 0
    assert _call(client, "GET", f"/runs/{RUN}/summary")["user_topics"] == []


def test_period_summary_counts_matched_articles(client: TestClient) -> None:
    topic_id = _create(client)["id"]
    summary = schemas.PeriodSummary.model_validate(_call(client, "GET", f"/runs/{RUN}/summary"))
    (count,) = summary.user_topics
    matched = _call(client, "GET", "/user-topics", params={"run": RUN})["items"][0]["result"]
    assert (count.user_topic_id, count.name) == (topic_id, "Bakery")
    assert count.article_count == matched["matched_articles"]
    empty = _call(client, "GET", f"/runs/{RUN}/summary", params={"since": "2030-01-01"})
    assert empty["user_topics"] == []


def test_write_errors(client: TestClient) -> None:
    topic_id = _create(client)["id"]
    _call(client, "POST", "/user-topics", 409, json=BAKERY)
    other = _create(client, {"name": "Other", "keywords": ["flour"]})["id"]
    _call(client, "PUT", f"/user-topics/{other}", 409, json=BAKERY)
    _call(client, "PUT", f"/user-topics/{MISSING}", 404, json=BAKERY)
    for invalid in (
        {"name": "  ", "keywords": ["bread"]},
        {"name": "x" * 81, "keywords": ["bread"]},
        {"name": "No keywords", "keywords": []},
        {"name": "Blank keyword", "keywords": [" "]},
        {"name": "Too many", "keywords": [f"k{i}" for i in range(21)]},
        {"keywords": ["bread"]},
    ):
        _call(client, "POST", "/user-topics", 422, json=invalid)
    _call(client, "PUT", f"/user-topics/{topic_id}", 422, json={"name": "Bakery"})
    assert _call(client, "GET", "/user-topics")["total"] == 2


def test_read_errors(client: TestClient) -> None:
    topic_id = _create(client)["id"]
    _call(client, "GET", f"/user-topics/{MISSING}", 404)
    _call(client, "GET", "/user-topics", 404, params={"run": "nope"})
    _call(client, "GET", f"/runs/nope/user-topics/{topic_id}", 404)
    _call(client, "GET", f"/runs/{RUN}/user-topics/{MISSING}", 404)
    _call(client, "GET", f"/runs/nope/user-topics/{topic_id}/articles", 404)
    _call(client, "GET", f"/runs/{RUN}/user-topics/{MISSING}/articles", 404)
    _call(client, "GET", "/user-topic-shifts", 404, params={"run": "nope"})
    _call(client, "GET", "/user-topic-shifts", 422, params={"type": "birth"})
    _call(
        client,
        "GET",
        "/user-topic-shifts",
        422,
        params={"since": "2024-02-01", "until": "2024-01-01"},
    )
    _call(client, "GET", f"/user-topic-shifts/{MISSING}", 404)


def test_a_topic_before_it_is_computed_in_a_run(client: TestClient, stream: sa.Engine) -> None:  # noqa: F811
    with stream.begin() as conn:
        conn.execute(
            sa.text("INSERT INTO user_topics (name, keywords) VALUES ('Pending', ARRAY['bread'])")
        )
    (entry,) = _call(client, "GET", "/user-topics", params={"run": RUN})["items"]
    assert entry["result"] is None
    detail = _call(client, "GET", f"/runs/{RUN}/user-topics/{entry['id']}")
    assert detail["result"] is None and detail["history"] == []
