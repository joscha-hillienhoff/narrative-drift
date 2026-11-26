"""The read endpoints behind the web UI's run-wide views, on the data of `test_api`."""

# The fixtures `client`, `seeded` and `stream` are imported from the modules that define them.
# ruff: noqa: F811

from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from synthetic import FIRST_WEEK, SHIFT_WORDS
from test_api import MISSING, RUN, _get, _shift_id, client, seeded  # noqa: F401
from test_signals_pipeline import WEEKS, stream  # noqa: F401

from narrative_drift.api import schemas

pytestmark = pytest.mark.db


def _assigned(engine: sa.Engine, outliers: bool | None = None) -> int:
    where = {None: "", True: "AND a.topic_id IS NULL", False: "AND a.topic_id IS NOT NULL"}
    with engine.connect() as conn:
        return conn.execute(
            sa.text(
                "SELECT count(*) FROM topic_assignments a JOIN topic_checkpoints c "
                f"ON c.id = a.checkpoint_id WHERE c.run_name = :run {where[outliers]}"
            ),
            {"run": RUN},
        ).scalar_one()


def _bakery(client: TestClient) -> dict:
    topics = _get(client, f"/runs/{RUN}/topic-index")["items"]
    return next(t for t in topics if t["label"] == "Bakeries and bread")


# --- shifts ----------------------------------------------------------------------------------


def test_shift_summaries_carry_the_interpretation_text(client: TestClient) -> None:
    items = {s["signal_type"]: s for s in _get(client, "/shifts")["items"]}
    assert "rocket" in items["drift"]["summary"]  # the after summary, a drift has no summary
    assert items["birth"]["summary"] is None
    detail = _get(client, f"/shifts/{items['drift']['id']}")
    assert detail["summary"] == items["drift"]["summary"]


def test_shifts_filter_by_text_classification_and_article(client: TestClient) -> None:
    drift = _shift_id(client, "drift")
    rocket = _get(client, "/shifts", q="ROCKET")["items"]
    assert drift in {s["id"] for s in rocket}
    assert all("rocket" in s["summary"].lower() for s in rocket)
    assert {s["signal_type"] for s in _get(client, "/shifts", q="birth")["items"]} == {"birth"}
    # Any label of the topic matches, including for its uninterpreted birth.
    by_label = _get(client, "/shifts", q="bakeries")["items"]
    assert drift in {s["id"] for s in by_label}
    assert {s["topic_label"] for s in by_label} <= {"Bakeries and bread", None}
    assert _get(client, "/shifts", q="100%")["total"] == 0

    # Both interpreted shifts, the drift and the volume spike, were judged content shifts.
    content = _get(client, "/shifts", classification="content_shift")["items"]
    assert {s["id"] for s in content} == {drift, _shift_id(client, "volume")}
    assert _get(client, "/shifts", classification="narrative_shift")["total"] == 0
    both = _get(client, "/shifts", classification=["narrative_shift", "content_shift"])
    assert both["total"] == 2

    detail = _get(client, f"/shifts/{drift}")
    article_id = detail["articles"][0]["article_id"]
    attributed = _get(client, "/shifts", article_id=article_id)["items"]
    assert drift in {s["id"] for s in attributed}
    assert _get(client, "/shifts", article_id=MISSING)["total"] == 0

    for params in ({"classification": "other"}, {"q": ""}, {"article_id": 0}):
        _get(client, "/shifts", 422, **params)


def test_attributed_articles_carry_source_and_categories(client: TestClient) -> None:
    detail = _get(client, f"/shifts/{_shift_id(client, 'drift')}")
    assert {(a["source"], tuple(a["categories"])) for a in detail["articles"]} == {
        ("synthetic", ())
    }


# --- topics ----------------------------------------------------------------------------------


def test_topic_index_lists_every_topic_of_the_run(client: TestClient) -> None:
    page = schemas.Page[schemas.TopicIndexEntry].model_validate(
        _get(client, f"/runs/{RUN}/topic-index")
    )
    assert page.total == 2
    assert {t.label for t in page.items} == {"Bakeries and bread", "Rain and umbrellas"}
    counts = [t.article_count for t in page.items]
    assert counts == sorted(counts, reverse=True)
    timeline = _get(client, f"/runs/{RUN}/timeline")
    totals = {t["topic_id"]: t["article_count"] for t in timeline["topics"]}
    shifts = _get(client, "/shifts")["items"]
    for topic in page.items:
        assert topic.article_count == totals[topic.topic_id]
        assert topic.shifts == len([s for s in shifts if s["topic_id"] == topic.topic_id])
        assert topic.status == "active"
        assert topic.first_period_start <= topic.last_period_start
        assert topic.last_period_start == FIRST_WEEK + timedelta(weeks=WEEKS - 1)
        assert 1 <= len(topic.keywords) <= 8
    bakery = next(t for t in page.items if t.label == "Bakeries and bread")
    assert {k.term for k in bakery.keywords} & set(SHIFT_WORDS)


def test_topic_index_search_status_and_paging(client: TestClient) -> None:
    bakery = _bakery(client)
    index = f"/runs/{RUN}/topic-index"
    assert [t["topic_id"] for t in _get(client, index, q="BREAD")["items"]] == [bakery["topic_id"]]
    term = bakery["keywords"][0]["term"].replace("_", " ")
    assert bakery["topic_id"] in {t["topic_id"] for t in _get(client, index, q=term)["items"]}
    assert _get(client, index, q=f"topic {bakery['topic_id']}")["total"] >= 1
    assert _get(client, index, q="no such topic")["total"] == 0
    assert _get(client, index, status="retired")["total"] == 0
    assert _get(client, index, status="active")["total"] == 2
    first, second = (_get(client, index, limit=1, offset=i) for i in (0, 1))
    assert (first["total"], len(first["items"]), len(second["items"])) == (2, 1, 1)
    assert first["items"][0]["topic_id"] != second["items"][0]["topic_id"]
    assert _get(client, index, keywords=0)["items"][0]["keywords"] == []

    assert _get(client, "/runs/nope/topic-index", 404)["detail"] == "run 'nope' not found"
    for params in ({"status": "x"}, {"limit": 0}, {"q": ""}, {"keywords": 51}):
        _get(client, index, 422, **params)


def test_topic_diagnostics(client: TestClient) -> None:
    bakery = _bakery(client)
    diagnostics = schemas.TopicDiagnostics.model_validate(
        _get(client, f"/runs/{RUN}/topics/{bakery['topic_id']}/diagnostics")
    )
    assert (diagnostics.run, diagnostics.topic_id) == (RUN, bakery["topic_id"])
    assert (diagnostics.keyword_count, diagnostics.relabel_overlap) == (15, 0.5)
    assert diagnostics.label == "Bakeries and bread"
    assert len(diagnostics.history) == WEEKS
    first = diagnostics.history[0]
    assert first.keyword_stability is None
    assert all(
        point.keyword_stability is not None and 0 <= point.keyword_stability <= 1
        for point in diagnostics.history[1:]
    )
    assert all(
        point.mean_distance is not None for point in diagnostics.history if point.article_count
    )

    # The label was made from the keywords of its checkpoint, so they overlap fully there.
    [relabel] = diagnostics.relabels
    assert (relabel.label, relabel.previous_label, relabel.previous_overlap) == (
        "Bakeries and bread",
        None,
        None,
    )
    at_label = next(p for p in diagnostics.history if p.checkpoint_id == relabel.checkpoint_id)
    assert at_label.label_overlap == 1
    before = [p for p in diagnostics.history if p.period_start < relabel.period_start]
    assert all(p.label_overlap is None for p in before)

    assert diagnostics.driver_checkpoint is not None
    assert diagnostics.driver_checkpoint.period_start == FIRST_WEEK + timedelta(weeks=WEEKS - 1)
    assert 1 <= len(diagnostics.drivers) <= 10
    assert [d.rank for d in diagnostics.drivers] == list(range(1, len(diagnostics.drivers) + 1))
    distances = [d.distance for d in diagnostics.drivers]
    assert distances == sorted(distances)
    for driver in diagnostics.drivers:
        assignment = _get(client, f"/runs/{RUN}/articles/{driver.article_id}")
        assert assignment["topic_id"] == bakery["topic_id"]
        assert assignment["checkpoint"]["id"] == diagnostics.driver_checkpoint.id


def test_topic_diagnostics_errors(client: TestClient) -> None:
    assert _get(client, f"/runs/{RUN}/topics/99999/diagnostics", 404)["detail"] == (
        "topic 99999 of run 'whole' not found"
    )
    assert _get(client, "/runs/nope/topics/0/diagnostics", 404)["detail"] == "run 'nope' not found"
    _get(client, f"/runs/{RUN}/topics/-1/diagnostics", 422)


# --- articles --------------------------------------------------------------------------------


def test_run_articles_list_newest_first_with_their_topic(
    client: TestClient, seeded: sa.Engine
) -> None:
    path = f"/runs/{RUN}/articles"
    page = schemas.Page[schemas.RunArticle].model_validate(_get(client, path, limit=200))
    assert page.total == _assigned(seeded)
    published = [a.published_at for a in page.items]
    assert published == sorted(published, reverse=True)
    labels = {t["topic_id"]: t["label"] for t in _get(client, f"/runs/{RUN}/topic-index")["items"]}
    for article in page.items:
        assert article.source == "synthetic"
        assert article.excerpt  # the start of the text, the corpus has no descriptions
        if article.topic_id is not None:
            # Before its first label a topic has none in effect.
            assert article.topic_label in {labels[article.topic_id], None}
        else:
            assert article.topic_label is None
    oldest = _get(client, path, order="asc", limit=1)["items"][0]
    assert oldest["published_at"] == min(a["published_at"] for a in _all(client, path))


def _all(client: TestClient, path: str, **params: object) -> list[dict]:
    items: list[dict] = []
    while True:
        page = _get(client, path, limit=200, offset=len(items), **params)
        items += page["items"]
        if len(items) >= page["total"]:
            return items


def test_run_articles_filters(client: TestClient, seeded: sa.Engine) -> None:
    path = f"/runs/{RUN}/articles"
    bakery = _bakery(client)
    of_topic = _all(client, path, topic_id=bakery["topic_id"])
    assert len(of_topic) == bakery["article_count"]
    assert {a["topic_id"] for a in of_topic} == {bakery["topic_id"]}

    outliers = _all(client, path, outliers="true")
    assert len(outliers) == _assigned(seeded, outliers=True)
    assert all(a["topic_id"] is None for a in outliers)

    day = FIRST_WEEK.date() + timedelta(weeks=3)
    in_week = _all(client, path, since=day.isoformat(), until=(day + timedelta(days=6)).isoformat())
    assert in_week
    assert all(
        day.isoformat() <= a["published_at"][:10] <= str(day + timedelta(days=6)) for a in in_week
    )

    title = of_topic[0]["title"]
    assert of_topic[0]["id"] in {a["id"] for a in _all(client, path, q=title.upper())}
    assert _get(client, path, q="no article says this")["total"] == 0

    assert _get(client, "/runs/nope/articles", 404)["detail"] == "run 'nope' not found"
    for params in (
        {"order": "up"},
        {"topic_id": -1},
        {"since": "2024-02-01", "until": "2024-01-01"},
    ):
        _get(client, path, 422, **params)


def test_article_assignment(client: TestClient, seeded: sa.Engine) -> None:
    article = _get(client, f"/runs/{RUN}/articles", limit=1)["items"][0]
    assignment = schemas.ArticleAssignment.model_validate(
        _get(client, f"/runs/{RUN}/articles/{article['id']}")
    )
    assert (assignment.article_id, assignment.topic_id, assignment.topic_label) == (
        article["id"],
        article["topic_id"],
        article["topic_label"],
    )
    assert assignment.checkpoint.id == article["checkpoint_id"]
    assert assignment.checkpoint.period_start <= datetime.fromisoformat(article["published_at"])
    assert assignment.checkpoint.period_end > datetime.fromisoformat(article["published_at"])

    with seeded.begin() as conn:
        unprocessed = conn.execute(
            sa.text(
                "INSERT INTO articles (source, url, title, title_key, published_at, body, "
                "content_hash) VALUES ('synthetic', 'https://news.example/late', 'Late', 'late', "
                "'2030-01-01', 'Late text.', 'late') RETURNING id"
            )
        ).scalar_one()
    assert _get(client, f"/runs/{RUN}/articles/{unprocessed}", 404)["detail"] == (
        f"article {unprocessed} in run 'whole' not found"
    )
    assert _get(client, f"/runs/nope/articles/{unprocessed}", 404)["detail"] == (
        "run 'nope' not found"
    )
    _get(client, f"/runs/{RUN}/articles/0", 422)


# --- summaries and diagnostics ---------------------------------------------------------------


def test_period_summary(client: TestClient, seeded: sa.Engine) -> None:
    whole = schemas.PeriodSummary.model_validate(_get(client, f"/runs/{RUN}/summary"))
    assert whole.run == RUN
    assert (whole.articles, whole.outliers) == (_assigned(seeded), _assigned(seeded, True))
    assert sum(t.article_count for t in whole.topics) == whole.articles - whole.outliers
    counts = [t.article_count for t in whole.topics]
    assert counts == sorted(counts, reverse=True)
    assert {t.label for t in whole.topics} == {"Bakeries and bread", "Rain and umbrellas"}
    assert whole.first_published is not None and whole.last_published is not None
    assert whole.first_published >= FIRST_WEEK
    assert whole.last_published < FIRST_WEEK + timedelta(weeks=WEEKS)

    day = whole.last_published.date()
    one_day = schemas.PeriodSummary.model_validate(
        _get(client, f"/runs/{RUN}/summary", since=day.isoformat(), until=day.isoformat())
    )
    articles = _all(client, f"/runs/{RUN}/articles", since=day.isoformat(), until=day.isoformat())
    assert one_day.articles == len(articles) > 0
    assert one_day.outliers == len([a for a in articles if a["topic_id"] is None])
    # The whole run's span does not depend on the range.
    assert (one_day.first_published, one_day.last_published) == (
        whole.first_published,
        whole.last_published,
    )
    empty = _get(client, f"/runs/{RUN}/summary", since="2030-01-01")
    assert (empty["articles"], empty["outliers"], empty["topics"]) == (0, 0, [])

    _get(client, "/runs/nope/summary", 404)
    _get(client, f"/runs/{RUN}/summary", 422, since="2024-02-01", until="2024-01-01")


def test_run_diagnostics(client: TestClient) -> None:
    diagnostics = schemas.RunDiagnostics.model_validate(_get(client, f"/runs/{RUN}/diagnostics"))
    timeline = _get(client, f"/runs/{RUN}/timeline")
    assert [c.checkpoint_id for c in diagnostics.checkpoints] == [
        c["checkpoint_id"] for c in timeline["checkpoints"]
    ]
    for point, checkpoint in zip(diagnostics.checkpoints, timeline["checkpoints"], strict=True):
        assert (point.articles, point.outliers) == (
            checkpoint["article_count"],
            checkpoint["outlier_count"],
        )
        assert point.labelled_share is None or 0 <= point.labelled_share <= 1
    assert diagnostics.checkpoints[0].keyword_stability is None
    assert diagnostics.checkpoints[-1].topics == 2
    assert diagnostics.checkpoints[-1].labelled_share == 1
    totals = {
        kind: sum(getattr(c.shifts, kind) for c in diagnostics.checkpoints)
        for kind in ("birth", "death", "volume", "drift")
    }
    assert totals == {"birth": 2, "death": 0, "volume": 1, "drift": 1}
    _get(client, "/runs/nope/diagnostics", 404)


def test_llm_usage_by_day(client: TestClient) -> None:
    rows = [schemas.LLMUsageRow.model_validate(r) for r in _get(client, "/system/llm-usage")]
    assert sum(r.calls for r in rows) == 4
    today = datetime.now(UTC).date()
    assert {r.day for r in rows} <= {today - timedelta(days=1), today}  # made by the fixture
    assert {(r.provider, r.purpose) for r in rows} == {
        ("replay", "topic_label"),
        ("replay", "interpret_drift"),
        ("replay", "interpret_volume"),
    }
    assert all(r.cache_hits == r.calls and r.cost_usd == 0 for r in rows)
