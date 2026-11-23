"""The endpoints. Every one is a GET that only reads."""

from collections.abc import Iterator
from datetime import date
from typing import Annotated, Literal, NoReturn

import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request

from narrative_drift.api import queries, schemas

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


@router.get("/shifts", tags=["shifts"])
def list_shifts(
    conn: Conn,
    run: Annotated[str | None, Query(description="Only signals of this run.")] = None,
    type: Annotated[
        list[schemas.SignalType] | None, Query(description="Only these types; repeat for several.")
    ] = None,
    topic_id: Annotated[int | None, Query(ge=0, le=2**31 - 1)] = None,
    since: Since = None,
    until: Until = None,
    order: Annotated[Literal["asc", "desc"], Query(description="Order by onset period.")] = "asc",
    limit: Limit = 50,
    offset: Offset = 0,
) -> schemas.Page[schemas.ShiftSummary]:
    """Shift signals, filtered by the day their onset period starts."""
    _check_range(since, until)
    if run is not None:
        _require_run(conn, run)
    return queries.shifts(
        conn, run, type or [], topic_id, since, until, order == "desc", limit, offset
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
