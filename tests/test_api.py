"""The read API, end to end on the test database.

The data is the shift stream of `test_signals_pipeline` with its topic run `whole`, signals,
labels and interpretations (hand-written replay files), so every endpoint reads what the pipeline
really wrote. Nothing here calls a network service.
"""

from collections.abc import Iterator
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from synthetic import FIRST_WEEK, SHIFT_WORDS
from test_llm_pipeline import FIXTURES
from test_signals_pipeline import SHIFT_WEEK, SIGNAL_CONFIG, WEEKS, stream  # noqa: F401

from narrative_drift import __version__
from narrative_drift.api import schemas
from narrative_drift.api.app import create_app
from narrative_drift.api.routes import get_connection
from narrative_drift.llm.interpret import run_interpretations
from narrative_drift.llm.labels import run_labels
from narrative_drift.llm.providers import ReplayProvider
from narrative_drift.signals.detect import SIGNAL_TYPES
from narrative_drift.signals.run import run_signals

pytestmark = pytest.mark.db

RUN = "whole"
MISSING = 999_999_999


def _seed_llm(engine: sa.Engine) -> None:
    provider = ReplayProvider("hand-written", FIXTURES)
    run_labels(engine, RUN, provider)
    run_interpretations(engine, RUN, provider, list(SIGNAL_TYPES))


@pytest.fixture
def seeded(stream: sa.Engine) -> sa.Engine:  # noqa: F811
    run_signals(stream, RUN, SIGNAL_CONFIG)
    _seed_llm(stream)
    return stream


@pytest.fixture
def client(seeded: sa.Engine) -> Iterator[TestClient]:
    with TestClient(create_app(seeded)) as test_client:
        yield test_client


def _get(client: TestClient, path: str, expect: int = 200, **params: object) -> dict | list:
    response = client.get(path, params=params)
    assert response.status_code == expect, response.text
    return response.json()


def _shift_id(client: TestClient, signal_type: str) -> int:
    page = _get(client, "/shifts", type=signal_type)
    assert page["total"] == 1
    return page["items"][0]["id"]


def test_system_reports_counts_latest_checkpoint_and_costs(
    client: TestClient, seeded: sa.Engine
) -> None:
    body = schemas.System.model_validate(_get(client, "/system"))
    assert body.version == __version__
    with seeded.connect() as conn:
        articles = conn.execute(sa.text("SELECT count(*) FROM articles")).scalar_one()
    assert body.counts == schemas.Counts(
        articles=articles,
        embeddings=articles,
        runs=1,
        checkpoints=WEEKS,
        topic_labels=2,
        signals=4,
        interpretations=2,
        llm_calls=4,
    )
    assert body.latest_checkpoint is not None
    assert body.latest_checkpoint.run == RUN
    assert body.latest_checkpoint.period_start == FIRST_WEEK + timedelta(weeks=WEEKS - 1)
    # Two labels and two interpretations, all replayed: calls are free.
    assert (body.costs.calls, body.costs.cache_hits, body.costs.cost_usd) == (4, 4, 0)
    assert {(row.provider, row.purpose) for row in body.costs.rows} == {
        ("replay", "topic_label"),
        ("replay", "interpret_drift"),
        ("replay", "interpret_volume"),
    }
    assert body.costs.input_tokens == sum(row.input_tokens for row in body.costs.rows)


def test_system_of_an_empty_database(engine: sa.Engine) -> None:
    with TestClient(create_app(engine)) as empty:
        body = schemas.System.model_validate(_get(empty, "/system"))
        assert body.latest_checkpoint is None
        assert body.counts.articles == 0
        assert (body.costs.rows, body.costs.cost_usd) == ([], 0)
        assert _get(empty, "/runs") == []
        assert _get(empty, "/shifts") == {"items": [], "total": 0, "limit": 50, "offset": 0}


def test_runs(client: TestClient, seeded: sa.Engine) -> None:
    runs = [schemas.RunSummary.model_validate(r) for r in _get(client, "/runs")]
    assert [run.name for run in runs] == [RUN]
    run = runs[0]
    assert (run.period, run.embedding_model) == ("week", "synthetic/shift")
    assert (run.checkpoints, run.signals, run.interpreted_signals) == (WEEKS, 4, 2)
    assert run.first_period_start == FIRST_WEEK
    assert run.last_period_end == FIRST_WEEK + timedelta(weeks=WEEKS)
    assert run.last_day == (FIRST_WEEK + timedelta(weeks=WEEKS, days=-1)).date()
    with seeded.connect() as conn:
        written = conn.execute(sa.text("SELECT max(created_at) FROM topic_checkpoints")).scalar()
    assert run.updated_at == written
    assert _get(client, f"/runs/{RUN}") == runs[0].model_dump(mode="json")
    assert _get(client, "/runs/nope", 404) == {"detail": "run 'nope' not found"}


def test_topics_list_the_latest_checkpoint_with_labels(client: TestClient) -> None:
    page = schemas.TopicList.model_validate(_get(client, f"/runs/{RUN}/topics"))
    assert page.checkpoint.run == RUN
    assert page.checkpoint.period_start == FIRST_WEEK + timedelta(weeks=WEEKS - 1)
    assert (page.total, page.limit, page.offset) == (2, 50, 0)
    assert [t.label for t in page.items] == sorted(
        ["Bakeries and bread", "Rain and umbrellas"], key=lambda label: label != page.items[0].label
    )
    counts = [t.article_count for t in page.items]
    assert counts == sorted(counts, reverse=True)
    for topic in page.items:
        assert topic.status == "active"
        assert topic.description
        assert 1 <= len(topic.keywords) <= 10
        weights = [k.weight for k in topic.keywords]
        assert weights == sorted(weights, reverse=True)
    bakery = next(t for t in page.items if t.label == "Bakeries and bread")
    assert {k.term for k in bakery.keywords} & set(SHIFT_WORDS)  # the shifted vocabulary

    few = schemas.TopicList.model_validate(_get(client, f"/runs/{RUN}/topics", keywords=2))
    assert all(len(t.keywords) == 2 for t in few.items)
    none = schemas.TopicList.model_validate(_get(client, f"/runs/{RUN}/topics", keywords=0))
    assert all(t.keywords == [] for t in none.items)


def test_topics_page_through_results_and_filter_by_status(
    client: TestClient, seeded: sa.Engine
) -> None:
    first = _get(client, f"/runs/{RUN}/topics", limit=1)
    second = _get(client, f"/runs/{RUN}/topics", limit=1, offset=1)
    assert (first["total"], second["total"]) == (2, 2)
    assert first["items"][0]["topic_id"] != second["items"][0]["topic_id"]
    assert _get(client, f"/runs/{RUN}/topics", offset=2)["items"] == []

    assert _get(client, f"/runs/{RUN}/topics", status="retired")["total"] == 0
    checkpoint_id = first["checkpoint"]["id"]
    with seeded.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO topic_states (checkpoint_id, topic_id, article_count, status) "
                "VALUES (:c, 900, 0, 'retired')"
            ),
            {"c": checkpoint_id},
        )
    retired = _get(client, f"/runs/{RUN}/topics", status="retired")
    assert [(t["topic_id"], t["status"], t["label"]) for t in retired["items"]] == [
        (900, "retired", None)
    ]
    assert _get(client, f"/runs/{RUN}/topics", status="active")["total"] == 2
    assert _get(client, f"/runs/{RUN}/topics")["total"] == 3


def test_topics_at_an_earlier_checkpoint(client: TestClient) -> None:
    timeline = _get(client, f"/runs/{RUN}/timeline")
    middle = timeline["checkpoints"][5]
    page = _get(client, f"/runs/{RUN}/topics", checkpoint_id=middle["checkpoint_id"])
    assert page["checkpoint"]["id"] == middle["checkpoint_id"]
    assert sorted(t["topic_id"] for t in page["items"]) == sorted(
        v["topic_id"] for v in middle["volumes"]
    )


def test_topics_errors(client: TestClient) -> None:
    assert _get(client, "/runs/nope/topics", 404) == {"detail": "run 'nope' not found"}
    assert _get(client, f"/runs/{RUN}/topics", 404, checkpoint_id=MISSING)["detail"] == (
        f"checkpoint {MISSING} of run 'whole' not found"
    )
    for params in ({"limit": 0}, {"limit": 201}, {"offset": -1}, {"keywords": 51}, {"status": "x"}):
        _get(client, f"/runs/{RUN}/topics", 422, **params)
    _get(client, f"/runs/{RUN}/topics", 422, checkpoint_id=2**63)


def test_topic_history_and_labels(client: TestClient) -> None:
    topics = _get(client, f"/runs/{RUN}/topics")["items"]
    bakery = next(t for t in topics if t["label"] == "Bakeries and bread")
    detail = schemas.TopicDetail.model_validate(
        _get(client, f"/runs/{RUN}/topics/{bakery['topic_id']}", keywords=3)
    )
    assert (detail.run, detail.topic_id) == (RUN, bakery["topic_id"])
    assert (detail.label, detail.description) == (bakery["label"], bakery["description"])
    assert [label.label for label in detail.labels] == ["Bakeries and bread"]
    assert detail.labels[0].llm_call_id > 0

    assert len(detail.history) == WEEKS
    starts = [point.period_start for point in detail.history]
    assert starts == sorted(starts)
    assert detail.history[-1].article_count == bakery["article_count"]
    assert all(len(point.keywords) == 3 for point in detail.history)
    # The vocabulary moves with the injected shift.
    before = {k.term for k in detail.history[5].keywords}
    after = {k.term for k in detail.history[-1].keywords}
    assert before != after


def test_topic_errors(client: TestClient) -> None:
    assert _get(client, f"/runs/{RUN}/topics/{MISSING // 1000}", 404)["detail"] == (
        f"topic {MISSING // 1000} of run 'whole' not found"
    )
    assert _get(client, "/runs/nope/topics/0", 404)["detail"] == "run 'nope' not found"
    _get(client, f"/runs/{RUN}/topics/-1", 422)
    _get(client, f"/runs/{RUN}/topics/{2**31}", 422)
    _get(client, f"/runs/{RUN}/topics/abc", 422)


def test_timeline_has_volumes_per_checkpoint_and_shift_markers(client: TestClient) -> None:
    timeline = schemas.Timeline.model_validate(_get(client, f"/runs/{RUN}/timeline"))
    assert timeline.run == RUN
    assert len(timeline.checkpoints) == WEEKS
    starts = [c.period_start for c in timeline.checkpoints]
    assert starts == sorted(starts)
    assert starts[0] == FIRST_WEEK
    for checkpoint in timeline.checkpoints:
        assigned = sum(v.article_count for v in checkpoint.volumes)
        assert assigned + checkpoint.outlier_count == checkpoint.article_count
    assert [t.topic_id for t in timeline.topics] == sorted(t.topic_id for t in timeline.topics)
    assert {t.label for t in timeline.topics} == {"Bakeries and bread", "Rain and umbrellas"}
    assert sum(t.article_count for t in timeline.topics) == sum(
        v.article_count for c in timeline.checkpoints for v in c.volumes
    )

    ids = {c.checkpoint_id: c for c in timeline.checkpoints}
    assert {m.signal_type for m in timeline.shifts} == {"birth", "drift", "volume"}
    drift = next(m for m in timeline.shifts if m.signal_type == "drift")
    assert ids[drift.checkpoint_id].period_start.date() >= SHIFT_WEEK
    assert ids[drift.last_checkpoint_id].period_start >= ids[drift.checkpoint_id].period_start


def test_timeline_filters(client: TestClient) -> None:
    since = FIRST_WEEK.date() + timedelta(weeks=10)
    until = FIRST_WEEK.date() + timedelta(weeks=12)
    windowed = schemas.Timeline.model_validate(
        _get(client, f"/runs/{RUN}/timeline", since=since.isoformat(), until=until.isoformat())
    )
    # Both bounds are inclusive days: the periods starting in weeks 10, 11 and 12.
    assert [c.period_start.date() for c in windowed.checkpoints] == [
        since,
        since + timedelta(weeks=1),
        until,
    ]
    assert all(
        m.checkpoint_id in {c.checkpoint_id for c in windowed.checkpoints} for m in windowed.shifts
    )

    topic_id = windowed.topics[0].topic_id
    one = schemas.Timeline.model_validate(_get(client, f"/runs/{RUN}/timeline", topic_id=topic_id))
    assert {t.topic_id for t in one.topics} == {topic_id}
    assert all(v.topic_id == topic_id for c in one.checkpoints for v in c.volumes)
    assert len(one.checkpoints) == WEEKS

    empty = schemas.Timeline.model_validate(
        _get(client, f"/runs/{RUN}/timeline", since="2030-01-01")
    )
    assert (empty.checkpoints, empty.topics, empty.shifts) == ([], [], [])


def test_timeline_errors(client: TestClient) -> None:
    _get(client, "/runs/nope/timeline", 404)
    _get(client, f"/runs/{RUN}/timeline", 422, since="2024-02-01", until="2024-01-01")
    _get(client, f"/runs/{RUN}/timeline", 422, since="yesterday")


def test_shifts_list_with_filters_and_pagination(client: TestClient) -> None:
    page = schemas.Page[schemas.ShiftSummary].model_validate(_get(client, "/shifts"))
    assert (page.total, page.limit, page.offset) == (4, 50, 0)
    assert sorted(s.signal_type for s in page.items) == ["birth", "birth", "drift", "volume"]
    starts = [s.period_start for s in page.items]
    assert starts == sorted(starts)
    assert {s.run for s in page.items} == {RUN}
    drift = next(s for s in page.items if s.signal_type == "drift")
    assert drift.interpreted and drift.classification == "content_shift"
    assert drift.low_grounding is False
    assert drift.topic_label == "Bakeries and bread"
    assert drift.period_start.date() >= SHIFT_WEEK
    births = [s for s in page.items if s.signal_type == "birth"]
    assert all(not s.interpreted and s.classification is None for s in births)
    volume = next(s for s in page.items if s.signal_type == "volume")
    assert volume.low_grounding is True

    assert _get(client, "/shifts", run=RUN)["total"] == 4
    assert _get(client, "/shifts", type="drift")["total"] == 1
    assert _get(client, "/shifts", type=["drift", "volume"])["total"] == 2
    assert _get(client, "/shifts", topic_id=drift.topic_id)["total"] >= 2
    assert {s["topic_id"] for s in _get(client, "/shifts", topic_id=drift.topic_id)["items"]} == {
        drift.topic_id
    }

    after = (drift.period_start.date() - timedelta(days=1)).isoformat()
    on_day = drift.period_start.date().isoformat()
    assert [s["id"] for s in _get(client, "/shifts", since=after, until=on_day)["items"]] == [
        s.id for s in page.items if s.period_start == drift.period_start
    ]
    assert _get(
        client, "/shifts", since=(drift.period_start.date() + timedelta(days=1)).isoformat()
    )["total"] == len([s for s in page.items if s.period_start > drift.period_start])
    assert _get(client, "/shifts", until=after)["total"] == len(
        [s for s in page.items if s.period_start.date() <= date.fromisoformat(after)]
    )

    first = _get(client, "/shifts", limit=1)
    third = _get(client, "/shifts", limit=1, offset=2)
    assert (first["total"], len(first["items"])) == (4, 1)
    assert first["items"][0]["id"] == page.items[0].id
    assert third["items"][0]["id"] == page.items[2].id
    assert _get(client, "/shifts", offset=4)["items"] == []

    newest = _get(client, "/shifts", order="desc")["items"]
    assert [s["id"] for s in newest] == [s.id for s in reversed(page.items)]


def test_shifts_errors(client: TestClient) -> None:
    assert _get(client, "/shifts", 404, run="nope")["detail"] == "run 'nope' not found"
    for params in (
        {"type": "burst"},
        {"limit": 0},
        {"limit": 201},
        {"offset": -1},
        {"order": "up"},
        {"topic_id": -1},
        {"since": "2024-02-01", "until": "2024-01-01"},
    ):
        _get(client, "/shifts", 422, **params)


def test_shift_detail_of_a_drift_with_interpretation_and_cost(client: TestClient) -> None:
    detail = schemas.ShiftDetail.model_validate(
        _get(client, f"/shifts/{_shift_id(client, 'drift')}")
    )
    assert (detail.run, detail.signal_type, detail.topic_label) == (
        RUN,
        "drift",
        "Bakeries and bread",
    )
    assert detail.period_start.date() >= SHIFT_WEEK
    assert detail.reference_checkpoint_id is not None
    assert detail.reference_period_start is not None
    assert detail.reference_period_start < detail.period_start
    assert {"distance", "mean", "stddev"} <= detail.details.keys()

    entered = {k.term for k in detail.keywords if k.change == "entered"}
    assert entered & set(SHIFT_WORDS)
    assert not {k.term for k in detail.keywords if k.change == "left"} & set(SHIFT_WORDS)
    first = detail.keywords[0]
    assert first.change == "entered" and first.weight_before is None and first.weight_after

    assert [a.rank for a in detail.articles] == [1, 2, 3, 4, 5]
    assert all(a.url.startswith("https://news.example/shift/") for a in detail.articles)
    assert detail.articles[0].displacement is not None
    assert detail.articles[4].summary == "A rocket launch carrying satellites."

    interpretation = detail.interpretation
    assert interpretation is not None
    assert interpretation.classification == "content_shift"
    assert "rocket" in (interpretation.after_summary or "")
    assert interpretation.summary is None
    assert interpretation.term_coverage == pytest.approx(8 / 9)
    assert interpretation.coverage_disagreements == 1
    assert interpretation.low_grounding is False
    crust = next(t for t in interpretation.grounding if t.term == "crust")
    assert len(crust.cited_in) == 1 and crust.found_in == []

    call = detail.llm_call
    assert call is not None
    assert (call.provider, call.model, call.purpose, call.prompt_version) == (
        "replay",
        "hand-written",
        "interpret_drift",
        "drift-v1",
    )
    assert call.cost_usd == 0 and call.cache_hit


def test_shift_detail_of_a_birth_has_no_interpretation(client: TestClient) -> None:
    page = _get(client, "/shifts", type="birth")
    detail = schemas.ShiftDetail.model_validate(_get(client, f"/shifts/{page['items'][0]['id']}"))
    assert detail.signal_type == "birth"
    assert (detail.reference_checkpoint_id, detail.reference_period_start) == (None, None)
    assert (detail.interpretation, detail.llm_call, detail.low_grounding) == (None, None, None)
    assert detail.articles and all(a.summary is None for a in detail.articles)
    assert detail.keywords and {k.change for k in detail.keywords} == {"entered"}


def test_shift_errors(client: TestClient) -> None:
    assert _get(client, f"/shifts/{MISSING}", 404) == {"detail": f"shift {MISSING} not found"}
    _get(client, "/shifts/0", 422)
    _get(client, f"/shifts/{2**63}", 422)
    _get(client, "/shifts/abc", 422)


def test_articles_by_id_and_by_url(client: TestClient, seeded: sa.Engine) -> None:
    with seeded.connect() as conn:
        row = conn.execute(sa.text("SELECT id, url, title FROM articles ORDER BY id")).first()
    assert row is not None
    by_id = schemas.Article.model_validate(_get(client, f"/articles/{row.id}"))
    assert (by_id.id, by_id.url, by_id.title) == (row.id, row.url, row.title)
    assert by_id.source == "synthetic"
    assert by_id.clean_text and by_id.categories == [] and by_id.description is None

    assert _get(client, "/articles/by-url", url=row.url) == by_id.model_dump(mode="json")
    spelled = row.url.replace("https://news.example", "HTTPS://News.Example") + "/"
    assert _get(client, "/articles/by-url", url=spelled)["id"] == row.id


def test_article_errors(client: TestClient) -> None:
    assert _get(client, f"/articles/{MISSING}", 404) == {"detail": f"article {MISSING} not found"}
    assert _get(client, "/articles/by-url", 404, url="https://news.example/none") == {
        "detail": "article not found"
    }
    _get(client, "/articles/by-url", 422)
    _get(client, "/articles/0", 422)
    _get(client, "/articles/abc", 422)


def test_topic_labels_are_absent_before_the_llm_layer_ran(stream: sa.Engine) -> None:  # noqa: F811
    run_signals(stream, RUN, SIGNAL_CONFIG)
    with TestClient(create_app(stream)) as bare:
        topics = _get(bare, f"/runs/{RUN}/topics")["items"]
        assert [(t["label"], t["description"]) for t in topics] == [(None, None)] * 2
        detail = _get(bare, f"/runs/{RUN}/topics/{topics[0]['topic_id']}")
        assert (detail["label"], detail["labels"]) == (None, [])
        shift = _get(bare, "/shifts")["items"][0]
        assert (shift["topic_label"], shift["interpreted"]) == (None, False)
        assert _get(bare, "/system")["costs"]["rows"] == []


def test_only_user_topic_definitions_are_written(client: TestClient) -> None:
    writes = {
        (path, method)
        for path, operations in _get(client, "/openapi.json")["paths"].items()
        for method in operations
        if method != "get"
    }
    assert writes == {
        ("/user-topics", "post"),
        ("/user-topics/{topic_id}", "put"),
        ("/user-topics/{topic_id}", "delete"),
    }
    for path in ("/system", "/runs", "/shifts", f"/runs/{RUN}/topics"):
        assert client.post(path).status_code == 405
        assert client.delete(path).status_code == 405


def test_requests_run_in_a_read_only_transaction(seeded: sa.Engine) -> None:
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(engine=seeded)))
    connections = get_connection(request)  # type: ignore[arg-type]
    conn = next(connections)
    with pytest.raises(sa.exc.DBAPIError, match="read-only"):
        conn.execute(sa.text("DELETE FROM articles"))
    connections.close()
    with seeded.connect() as check:
        assert check.execute(sa.text("SELECT count(*) FROM articles")).scalar_one() > 0


def test_openapi_schema_and_docs_are_served(client: TestClient) -> None:
    schema = _get(client, "/openapi.json")
    assert schema["info"]["title"] == "narrative-drift"
    assert schema["info"]["version"] == __version__
    assert {
        "/system",
        "/system/llm-usage",
        "/runs",
        "/runs/{run}",
        "/runs/{run}/briefings",
        "/runs/{run}/briefings/{day}",
        "/runs/{run}/topics",
        "/runs/{run}/topics/{topic_id}",
        "/runs/{run}/topics/{topic_id}/diagnostics",
        "/runs/{run}/topic-index",
        "/runs/{run}/timeline",
        "/runs/{run}/summary",
        "/runs/{run}/diagnostics",
        "/runs/{run}/articles",
        "/runs/{run}/articles/{article_id}",
        "/shifts",
        "/shifts/{signal_id}",
        "/articles/by-url",
        "/articles/{article_id}",
        "/user-topics",
        "/user-topics/{topic_id}",
        "/runs/{run}/user-topics/{topic_id}",
        "/runs/{run}/user-topics/{topic_id}/articles",
        "/user-topic-shifts",
        "/user-topic-shifts/{signal_id}",
    } == set(schema["paths"])
    assert "ShiftDetail" in schema["components"]["schemas"]
    assert client.get("/docs").status_code == 200


def test_cors_headers_only_for_configured_origins(seeded: sa.Engine) -> None:
    origin = "http://localhost:5173"
    preflight = {"Origin": origin, "Access-Control-Request-Method": "GET"}
    with TestClient(create_app(seeded)) as closed:
        reply = closed.get("/runs", headers={"Origin": origin})
        assert "access-control-allow-origin" not in reply.headers
    with TestClient(create_app(seeded, [origin])) as open_to_ui:
        reply = open_to_ui.get("/runs", headers={"Origin": origin})
        assert reply.headers["access-control-allow-origin"] == origin
        assert open_to_ui.options("/runs", headers=preflight).status_code == 200
        other = open_to_ui.get("/runs", headers={"Origin": "https://other.example"})
        assert "access-control-allow-origin" not in other.headers
        write = open_to_ui.options(
            "/user-topics/1",
            headers={"Origin": origin, "Access-Control-Request-Method": "DELETE"},
        )
        assert write.status_code == 200
        patch = open_to_ui.options(
            "/runs", headers={"Origin": origin, "Access-Control-Request-Method": "PATCH"}
        )
        assert patch.status_code == 400
