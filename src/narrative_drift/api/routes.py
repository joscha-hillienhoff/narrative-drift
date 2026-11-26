"""The endpoints. Every one is a GET that only reads."""

from collections.abc import Iterator
from datetime import date
from typing import Annotated, Literal, NoReturn

import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request

from narrative_drift.api import diagnostics, queries, schemas

router = APIRouter()


def get_connection(request: Request) -> Iterator[sa.Connection]:
    """A connection whose transaction cannot write, closed after the request."""
    with request.app.state.engine.connect() as conn:
        conn.execute(sa.text("SET TRANSACTION READ ONLY"))
        yield conn


Conn = Annotated[sa.Connection, Depends(get_connection)]
# Ranges of the database's bigint and integer columns; larger values could only fail there.
BigintId = Annotated[int, Path(ge=1, le=2**63 - 1)]
TopicId = Annotated[int, Path(ge=0, le=2**31 - 1)]
Limit = Annotated[int, Query(ge=1, le=200, description="Items per page.")]
Offset = Annotated[int, Query(ge=0, description="Items to skip.")]
KeywordLimit = Annotated[
    int, Query(ge=0, le=50, description="Keywords per topic state, best first.")
]
Since = Annotated[date | None, Query(description="First day, inclusive (UTC).")]
Until = Annotated[date | None, Query(description="Last day, inclusive (UTC).")]
Text = Annotated[
    str | None, Query(min_length=1, max_length=200, description="Text to match, ignoring case.")
]


def _not_found(what: str) -> NoReturn:
    raise HTTPException(status_code=404, detail=f"{what} not found")


def _check_range(since: date | None, until: date | None) -> None:
    if since and until and since > until:
        raise HTTPException(status_code=422, detail="since must not be after until")


def _require_run(conn: sa.Connection, run: str) -> None:
    if not queries.runs(conn, run):
        _not_found(f"run {run!r}")


@router.get("/system", tags=["system"])
def get_system(conn: Conn) -> schemas.System:
    """Version, row counts, the latest checkpoint of any run and the LLM cost summary."""
    return queries.system(conn)


@router.get("/system/llm-usage", tags=["system"])
def get_llm_usage(conn: Conn) -> list[schemas.LLMUsageRow]:
    """The cost ledger per day of the call (UTC), provider, model and purpose, latest first."""
    return diagnostics.llm_usage(conn)


@router.get("/runs", tags=["system"])
def list_runs(conn: Conn) -> list[schemas.RunSummary]:
    """Every topic run with its checkpoints and signals."""
    return queries.runs(conn)


@router.get("/runs/{run}", tags=["system"])
def get_run(run: str, conn: Conn) -> schemas.RunSummary:
    runs = queries.runs(conn, run)
    if not runs:
        _not_found(f"run {run!r}")
    return runs[0]


@router.get("/runs/{run}/topics", tags=["topics"])
def list_topics(
    run: str,
    conn: Conn,
    checkpoint_id: Annotated[
        int | None, Query(ge=1, le=2**63 - 1, description="Checkpoint of the run; default latest.")
    ] = None,
    status: Annotated[schemas.TopicStatus | None, Query()] = None,
    keywords: KeywordLimit = 10,
    limit: Limit = 50,
    offset: Offset = 0,
) -> schemas.TopicList:
    """Topic states at a checkpoint, largest first, with the label in effect."""
    _require_run(conn, run)
    checkpoint = queries.checkpoint_ref(conn, run, checkpoint_id)
    if checkpoint is None:
        _not_found(f"checkpoint {checkpoint_id} of run {run!r}")
    return queries.topics(conn, checkpoint, status, keywords, limit, offset)


@router.get("/runs/{run}/topics/{topic_id}", tags=["topics"])
def get_topic(
    run: str, topic_id: TopicId, conn: Conn, keywords: KeywordLimit = 10
) -> schemas.TopicDetail:
    """A topic's labels and its volume and keywords at every checkpoint it was tracked."""
    detail = queries.topic(conn, run, topic_id, keywords)
    if detail is None:
        _require_run(conn, run)
        _not_found(f"topic {topic_id} of run {run!r}")
    return detail


@router.get("/runs/{run}/timeline", tags=["topics"])
def get_timeline(
    run: str,
    conn: Conn,
    since: Since = None,
    until: Until = None,
    topic_id: Annotated[
        list[Annotated[int, Query(ge=0, le=2**31 - 1)]] | None,
        Query(description="Only these topics; repeat for several."),
    ] = None,
) -> schemas.Timeline:
    """Article counts per topic for each checkpoint, with the shift onsets in the same range.

    Filtering by `since` and `until` selects checkpoints by the start of their period.
    """
    _check_range(since, until)
    _require_run(conn, run)
    return queries.timeline(conn, run, since, until, topic_id or [])


@router.get("/runs/{run}/topic-index", tags=["topics"])
def list_run_topics(
    run: str,
    conn: Conn,
    q: Text = None,
    status: Annotated[
        schemas.TopicStatus | None, Query(description="Status at the topic's latest checkpoint.")
    ] = None,
    keywords: KeywordLimit = 8,
    limit: Limit = 50,
    offset: Offset = 0,
) -> schemas.Page[schemas.TopicIndexEntry]:
    """Every topic of a run, largest first, with its first and latest period and its shifts.

    `q` matches the latest label and description, the latest keywords and `topic <id>`.
    """
    _require_run(conn, run)
    return queries.topic_index(conn, run, q, status, keywords, limit, offset)


@router.get("/runs/{run}/topics/{topic_id}/diagnostics", tags=["topics"])
def get_topic_diagnostics(run: str, topic_id: TopicId, conn: Conn) -> schemas.TopicDiagnostics:
    """A topic's spread and keyword overlaps per checkpoint, its relabelling, and the articles
    nearest its centre at its latest checkpoint with articles."""
    found = diagnostics.topic_diagnostics(conn, run, topic_id)
    if found is None:
        _require_run(conn, run)
        _not_found(f"topic {topic_id} of run {run!r}")
    return found


@router.get("/runs/{run}/summary", tags=["topics"])
def get_period_summary(
    run: str, conn: Conn, since: Since = None, until: Until = None
) -> schemas.PeriodSummary:
    """The run's articles published from `since` to `until` (by publication day), the outliers
    among them and the topics they were assigned to."""
    _check_range(since, until)
    _require_run(conn, run)
    return queries.period_summary(conn, run, since, until)


@router.get("/runs/{run}/diagnostics", tags=["system"])
def get_run_diagnostics(run: str, conn: Conn) -> schemas.RunDiagnostics:
    """Per checkpoint: articles, outliers, active topics, label coverage, keyword stability and
    shift onsets by type."""
    _require_run(conn, run)
    return diagnostics.run_diagnostics(conn, run)


@router.get("/runs/{run}/articles", tags=["articles"])
def list_run_articles(
    run: str,
    conn: Conn,
    q: Annotated[
        str | None,
        Query(min_length=1, max_length=200, description="Text in title, description or body."),
    ] = None,
    topic_id: Annotated[int | None, Query(ge=0, le=2**31 - 1)] = None,
    outliers: Annotated[bool, Query(description="Only articles assigned to no topic.")] = False,
    since: Since = None,
    until: Until = None,
    order: Annotated[
        Literal["asc", "desc"], Query(description="Order by publication time.")
    ] = "desc",
    limit: Limit = 50,
    offset: Offset = 0,
) -> schemas.Page[schemas.RunArticle]:
    """The articles a run processed, filtered by the day they were published."""
    _check_range(since, until)
    _require_run(conn, run)
    return queries.run_articles(
        conn, run, q, topic_id, outliers, since, until, order == "desc", limit, offset
    )


@router.get("/runs/{run}/articles/{article_id}", tags=["articles"])
def get_article_assignment(run: str, article_id: BigintId, conn: Conn) -> schemas.ArticleAssignment:
    """The checkpoint and topic the run assigned an article to."""
    found = queries.article_assignment(conn, run, article_id)
    if found is None:
        _require_run(conn, run)
        _not_found(f"article {article_id} in run {run!r}")
    return found


@router.get("/runs/{run}/briefings", tags=["briefings"])
def list_briefings(
    run: str,
    conn: Conn,
    since: Since = None,
    until: Until = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> schemas.Page[schemas.BriefingSummary]:
    """The run's daily briefings, newest first, filtered by their day."""
    _check_range(since, until)
    _require_run(conn, run)
    return queries.briefings(conn, run, since, until, limit, offset)


@router.get("/runs/{run}/briefings/{day}", tags=["briefings"])
def get_briefing(run: str, day: date, conn: Conn) -> schemas.BriefingDetail:
    """The daily briefing of a day (`YYYY-MM-DD`) with the topics, shifts and outlier articles
    it was written from, and its LLM call."""
    found = queries.briefing(conn, run, day)
    if found is None:
        _require_run(conn, run)
        _not_found(f"briefing of {day} in run {run!r}")
    return found


@router.get("/shifts", tags=["shifts"])
def list_shifts(
    conn: Conn,
    run: Annotated[str | None, Query(description="Only signals of this run.")] = None,
    type: Annotated[
        list[schemas.SignalType] | None, Query(description="Only these types; repeat for several.")
    ] = None,
    classification: Annotated[
        list[schemas.Classification] | None,
        Query(description="Only interpretations of these classes; repeat for several."),
    ] = None,
    topic_id: Annotated[int | None, Query(ge=0, le=2**31 - 1)] = None,
    article_id: Annotated[
        int | None, Query(ge=1, le=2**63 - 1, description="Only signals attributed to it.")
    ] = None,
    q: Text = None,
    since: Since = None,
    until: Until = None,
    order: Annotated[Literal["asc", "desc"], Query(description="Order by onset period.")] = "asc",
    limit: Limit = 50,
    offset: Offset = 0,
) -> schemas.Page[schemas.ShiftSummary]:
    """Shift signals, filtered by the day their onset period starts.

    `q` matches the signal type, the interpretation and any label of the topic in the run.
    """
    _check_range(since, until)
    if run is not None:
        _require_run(conn, run)
    return queries.shifts(
        conn,
        run,
        type or [],
        topic_id,
        since,
        until,
        order == "desc",
        limit,
        offset,
        classifications=classification or [],
        article_id=article_id,
        text=q,
    )


@router.get("/shifts/{signal_id}", tags=["shifts"])
def get_shift(signal_id: BigintId, conn: Conn) -> schemas.ShiftDetail:
    """A signal with its keyword changes, attributed articles, interpretation and LLM cost."""
    detail = queries.shift(conn, signal_id)
    if detail is None:
        _not_found(f"shift {signal_id}")
    return detail


@router.get("/articles/by-url", tags=["articles"])
def get_article_by_url(
    conn: Conn, url: Annotated[str, Query(description="Article URL, as ingested or equivalent.")]
) -> schemas.Article:
    found = queries.article(conn, url=url)
    if found is None:
        _not_found("article")
    return found


@router.get("/articles/{article_id}", tags=["articles"])
def get_article(article_id: BigintId, conn: Conn) -> schemas.Article:
    found = queries.article(conn, article_id=article_id)
    if found is None:
        _not_found(f"article {article_id}")
    return found
