"""Database queries behind the user-topic endpoints, returning response models."""

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, distinct_on

from narrative_drift.api import calls, schemas
from narrative_drift.topics.periods import to_datetime
from narrative_drift.topics.store import checkpoints
from narrative_drift.user_topics import store
from narrative_drift.user_topics.store import (
    user_interpretation_articles,
    user_interpretations,
    user_signal_articles,
    user_signal_keywords,
    user_signals,
    user_topic_articles,
    user_topic_states,
    user_topics,
)

articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("source", sa.Text),
    sa.column("url", sa.Text),
    sa.column("title", sa.Text),
    sa.column("description", sa.Text),
    sa.column("published_at", sa.DateTime(timezone=True)),
    sa.column("categories", ARRAY(sa.Text)),
    sa.column("clean_text", sa.Text),
)
_KEYWORD_ORDER = sa.case(
    {"entered": 0, "rose": 1, "left": 2, "fell": 3}, value=user_signal_keywords.c.change
)


def topic(found: store.UserTopic) -> schemas.UserTopic:
    return schemas.UserTopic(
        id=found.id,
        name=found.name,
        description=found.description,
        keywords=found.keywords,
        created_at=found.created_at,
        updated_at=found.updated_at,
    )


def _keywords(raw: list[dict[str, Any]], limit: int) -> list[schemas.Keyword]:
    return [schemas.Keyword(term=k["term"], weight=k["weight"]) for k in raw[:limit]]


def _results(
    conn: sa.Connection, run: str, keyword_limit: int
) -> dict[int, schemas.UserTopicResult]:
    """The results of every user topic computed in a run, by user topic ID."""
    s, cp = user_topic_states.c, checkpoints.c
    in_run = sa.join(user_topic_states, checkpoints, cp.id == s.checkpoint_id)
    spans = {
        row.user_topic_id: row
        for row in conn.execute(
            sa.select(
                s.user_topic_id,
                sa.func.min(cp.period_start).label("first"),
                sa.func.max(cp.period_start).filter(s.article_count > 0).label("last"),
            )
            .select_from(in_run)
            .where(cp.run_name == run)
            .group_by(s.user_topic_id)
        )
    }
    latest = dict(
        conn.execute(
            sa.select(s.user_topic_id, s.keywords)
            .select_from(in_run)
            .where(cp.run_name == run)
            .ext(distinct_on(s.user_topic_id))
            .order_by(s.user_topic_id, cp.period_end.desc())
        ).all()
    )
    results = {}
    for topic_id, result in store.run_results(conn, run).items():
        span = spans.get(topic_id)
        results[topic_id] = schemas.UserTopicResult(
            run=run,
            keyword_articles=result.keyword_articles,
            matched_articles=result.matched_articles,
            threshold=result.threshold,
            shifts=result.shifts,
            first_period_start=span.first if span else None,
            last_period_start=span.last if span else None,
            keywords=_keywords(latest.get(topic_id, []), keyword_limit),
            computed_at=result.computed_at,
        )
    return results


def entries(
    conn: sa.Connection, run: str | None, keyword_limit: int, limit: int, offset: int
) -> schemas.Page[schemas.UserTopicEntry]:
    """Every user topic by name, with its results in `run` when one is given."""
    found = store.list_topics(conn)
    results = _results(conn, run, keyword_limit) if run else {}
    items = [
        schemas.UserTopicEntry(**topic(t).model_dump(), result=results.get(t.id))
        for t in found[offset : offset + limit]
    ]
    return schemas.Page(items=items, total=len(found), limit=limit, offset=offset)


def detail(
    conn: sa.Connection, run: str, topic_id: int, keyword_limit: int
) -> schemas.UserTopicDetail | None:
    """A user topic with its results and state at every checkpoint of a run; None when the
    topic does not exist."""
    found = store.get_topic(conn, topic_id)
    if found is None:
        return None
    s, cp = user_topic_states.c, checkpoints.c
    rows = conn.execute(
        sa.select(
            s.checkpoint_id,
            cp.period_start,
            cp.period_end,
            s.article_count,
            s.window_articles,
            s.mean_distance,
            s.keywords,
        )
        .join(checkpoints, cp.id == s.checkpoint_id)
        .where(cp.run_name == run, s.user_topic_id == topic_id)
        .order_by(cp.period_end)
    ).all()
    return schemas.UserTopicDetail(
        topic=topic(found),
        result=_results(conn, run, keyword_limit).get(topic_id),
        history=[
            schemas.UserTopicPoint(
                checkpoint_id=row.checkpoint_id,
                period_start=row.period_start,
                period_end=row.period_end,
                article_count=row.article_count,
                window_articles=row.window_articles,
                mean_distance=row.mean_distance,
                keywords=_keywords(row.keywords, keyword_limit),
            )
            for row in rows
        ],
    )


def matched_articles(
    conn: sa.Connection, run: str, topic_id: int, descending: bool, limit: int, offset: int
) -> schemas.Page[schemas.UserTopicArticle]:
    """The articles matched to a user topic in a run, by publication time."""
    m, a, cp = user_topic_articles.c, articles.c, checkpoints.c
    source = user_topic_articles.join(checkpoints, cp.id == m.checkpoint_id).join(
        articles, a.id == m.article_id
    )
    where = [cp.run_name == run, m.user_topic_id == topic_id]
    total = conn.execute(sa.select(sa.func.count()).select_from(source).where(*where)).scalar_one()
    direction = sa.desc if descending else sa.asc
    rows = conn.execute(
        sa.select(
            a.id,
            a.source,
            a.url,
            a.title,
            a.published_at,
            sa.func.coalesce(a.description, sa.func.left(a.clean_text, 300)).label("excerpt"),
            m.checkpoint_id,
            m.distance,
            m.keyword_hit,
        )
        .select_from(source)
        .where(*where)
        .order_by(direction(a.published_at), direction(a.id))
        .limit(limit)
        .offset(offset)
    ).all()
    return schemas.Page(
        items=[schemas.UserTopicArticle(**row._mapping) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


_onset = checkpoints.alias("onset")
_last = checkpoints.alias("last")
_reference = checkpoints.alias("reference")
_SHIFT_COLUMNS = (
    user_signals.c.id,
    _onset.c.run_name.label("run"),
    user_signals.c.user_topic_id,
    user_topics.c.name.label("user_topic_name"),
    user_signals.c.signal_type,
    user_signals.c.score,
    user_signals.c.checkpoint_id,
    _onset.c.period_start,
    _last.c.period_start.label("last_period_start"),
    (user_interpretations.c.signal_id.is_not(None)).label("interpreted"),
    user_interpretations.c.classification,
    user_interpretations.c.low_grounding,
    user_interpretations.c.after_summary.label("summary"),
)


def _shift_source() -> sa.Join:
    return (
        sa.join(user_signals, _onset, _onset.c.id == user_signals.c.checkpoint_id)
        .join(_last, _last.c.id == user_signals.c.last_checkpoint_id)
        .join(user_topics, user_topics.c.id == user_signals.c.user_topic_id)
        .outerjoin(user_interpretations, user_interpretations.c.signal_id == user_signals.c.id)
    )


def shifts(
    conn: sa.Connection,
    run: str | None,
    topic_id: int | None,
    types: Sequence[str],
    since: date | None,
    until: date | None,
    descending: bool,
    limit: int,
    offset: int,
) -> schemas.Page[schemas.UserShiftSummary]:
    """User-topic signals by onset, optionally of one run, one user topic, some types and an
    onset range."""
    where = []
    if run:
        where.append(_onset.c.run_name == run)
    if topic_id is not None:
        where.append(user_signals.c.user_topic_id == topic_id)
    if types:
        where.append(user_signals.c.signal_type.in_(types))
    if since:
        where.append(_onset.c.period_start >= to_datetime(since))
    if until:
        where.append(_onset.c.period_start < to_datetime(until + timedelta(days=1)))
    total = conn.execute(
        sa.select(sa.func.count()).select_from(_shift_source()).where(*where)
    ).scalar_one()
    direction = sa.desc if descending else sa.asc
    rows = conn.execute(
        sa.select(*_SHIFT_COLUMNS)
        .select_from(_shift_source())
        .where(*where)
        .order_by(
            direction(_onset.c.period_start),
            direction(user_topics.c.name),
            direction(user_signals.c.id),
        )
        .limit(limit)
        .offset(offset)
    ).all()
    return schemas.Page(
        items=[schemas.UserShiftSummary(**row._mapping) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


ShiftKey = tuple[int, int, str]
"""(user topic, onset checkpoint, signal type): what identifies a user-topic signal across
recomputations of the topic."""


def shifts_by_key(
    conn: sa.Connection, keys: Sequence[ShiftKey]
) -> dict[ShiftKey, schemas.UserShiftSummary]:
    """The user-topic signals currently stored under the given keys; missing keys are left out."""
    if not keys:
        return {}
    s = user_signals.c
    rows = conn.execute(
        sa.select(*_SHIFT_COLUMNS)
        .select_from(_shift_source())
        .where(sa.tuple_(s.user_topic_id, s.checkpoint_id, s.signal_type).in_(list(keys)))
    ).all()
    return {
        (row.user_topic_id, row.checkpoint_id, row.signal_type): schemas.UserShiftSummary(
            **row._mapping
        )
        for row in rows
    }


def shift(conn: sa.Connection, signal_id: int) -> schemas.UserShiftDetail | None:
    """A user-topic signal with its keyword changes and attributed articles."""
    row = conn.execute(
        sa.select(
            *_SHIFT_COLUMNS,
            user_signals.c.reference_checkpoint_id,
            _reference.c.period_start.label("reference_period_start"),
            user_signals.c.details,
        )
        .select_from(
            _shift_source().outerjoin(
                _reference, _reference.c.id == user_signals.c.reference_checkpoint_id
            )
        )
        .where(user_signals.c.id == signal_id)
    ).one_or_none()
    if row is None:
        return None
    k = user_signal_keywords.c
    keywords = conn.execute(
        sa.select(k.term, k.change, k.weight_before, k.weight_after, k.rank_before, k.rank_after)
        .where(k.signal_id == signal_id)
        .order_by(
            _KEYWORD_ORDER,
            sa.func.abs(
                sa.func.coalesce(k.weight_after, 0) - sa.func.coalesce(k.weight_before, 0)
            ).desc(),
            k.term,
        )
    ).all()
    sa_, a, ia = user_signal_articles.c, articles.c, user_interpretation_articles.c
    ranked = conn.execute(
        sa.select(
            sa_.rank,
            sa_.article_id,
            a.source,
            a.url,
            a.title,
            a.published_at,
            a.categories,
            sa_.distance,
            sa_.displacement,
            ia.summary,
        )
        .join(articles, a.id == sa_.article_id)
        .outerjoin(
            user_interpretation_articles,
            sa.and_(ia.signal_id == sa_.signal_id, ia.article_id == sa_.article_id),
        )
        .where(sa_.signal_id == signal_id)
        .order_by(sa_.rank)
    ).all()
    interpretation, call = calls.interpretation(conn, user_interpretations, signal_id)
    return schemas.UserShiftDetail(
        **row._mapping,
        keywords=[schemas.ShiftKeyword(**kw._mapping) for kw in keywords],
        articles=[schemas.ShiftArticle(**art._mapping) for art in ranked],
        interpretation=interpretation,
        llm_call=call,
    )


def period_counts(
    conn: sa.Connection, run: str, since: date | None, until: date | None
) -> list[schemas.UserTopicCount]:
    """The articles matched to each user topic in a run, published in a range, largest first."""
    m, a, cp = user_topic_articles.c, articles.c, checkpoints.c
    where = [cp.run_name == run]
    if since:
        where.append(a.published_at >= to_datetime(since))
    if until:
        where.append(a.published_at < to_datetime(until + timedelta(days=1)))
    rows = conn.execute(
        sa.select(m.user_topic_id, user_topics.c.name, sa.func.count().label("articles"))
        .select_from(
            user_topic_articles.join(checkpoints, cp.id == m.checkpoint_id)
            .join(articles, a.id == m.article_id)
            .join(user_topics, user_topics.c.id == m.user_topic_id)
        )
        .where(*where)
        .group_by(m.user_topic_id, user_topics.c.name)
        .order_by(sa.func.count().desc(), user_topics.c.name)
    ).all()
    return [
        schemas.UserTopicCount(
            user_topic_id=row.user_topic_id, name=row.name, article_count=row.articles
        )
        for row in rows
    ]
