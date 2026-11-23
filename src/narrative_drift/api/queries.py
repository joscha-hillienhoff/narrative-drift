"""Read-only database queries behind the API, returning response models."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, distinct_on

from narrative_drift import __version__
from narrative_drift.api import schemas
from narrative_drift.ingest import canonical_url
from narrative_drift.llm import ledger
from narrative_drift.llm.store import interpretation_articles, interpretations, topic_labels
from narrative_drift.signals.store import signal_articles, signal_keywords, signals
from narrative_drift.topics.periods import to_datetime
from narrative_drift.topics.store import assignments, checkpoints, topic_states

articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("source", sa.Text),
    sa.column("url", sa.Text),
    sa.column("title", sa.Text),
    sa.column("description", sa.Text),
    sa.column("published_at", sa.DateTime(timezone=True)),
    sa.column("categories", ARRAY(sa.Text)),
    sa.column("keywords", ARRAY(sa.Text)),
    sa.column("clean_text", sa.Text),
    sa.column("created_at", sa.DateTime(timezone=True)),
)
embeddings = sa.table("article_embeddings", sa.column("article_id", sa.BigInteger))

_KEYWORD_ORDER = sa.case(
    {"entered": 0, "rose": 1, "left": 2, "fell": 3}, value=signal_keywords.c.change
)


def _count(conn: sa.Connection, table: sa.TableClause) -> int:
    return conn.execute(sa.select(sa.func.count()).select_from(table)).scalar_one()


# --- system and runs -------------------------------------------------------------------------


def system(conn: sa.Connection) -> schemas.System:
    latest = conn.execute(
        sa.select(
            checkpoints.c.id,
            checkpoints.c.run_name,
            checkpoints.c.period_start,
            checkpoints.c.period_end,
        )
        .order_by(checkpoints.c.period_end.desc(), checkpoints.c.id.desc())
        .limit(1)
    ).one_or_none()
    runs = conn.execute(sa.select(sa.func.count(sa.distinct(checkpoints.c.run_name)))).scalar_one()
    return schemas.System(
        version=__version__,
        counts=schemas.Counts(
            articles=_count(conn, articles),
            embeddings=_count(conn, embeddings),
            runs=runs,
            checkpoints=_count(conn, checkpoints),
            topic_labels=_count(conn, topic_labels),
            signals=_count(conn, signals),
            interpretations=_count(conn, interpretations),
            llm_calls=_count(conn, ledger.llm_calls),
        ),
        latest_checkpoint=(
            None
            if latest is None
            else schemas.CheckpointRef(
                id=latest.id,
                run=latest.run_name,
                period_start=latest.period_start,
                period_end=latest.period_end,
            )
        ),
        costs=_costs(conn),
    )


def _costs(conn: sa.Connection) -> schemas.CostSummary:
    rows = ledger.cost_summary(conn)
    return schemas.CostSummary(
        rows=[schemas.CostRow(**vars(row)) for row in rows],
        calls=sum(row.calls for row in rows),
        cache_hits=sum(row.cache_hits for row in rows),
        input_tokens=sum(row.input_tokens for row in rows),
        output_tokens=sum(row.output_tokens for row in rows),
        cost_usd=sum(row.cost_usd for row in rows),
        unpriced=sum(row.unpriced for row in rows),
    )


def runs(conn: sa.Connection, name: str | None = None) -> list[schemas.RunSummary]:
    """Runs by name, or the one run `name`."""
    c = checkpoints.c
    query = (
        sa.select(
            c.run_name,
            sa.func.count().label("checkpoints"),
            sa.func.min(c.period_start).label("first_period_start"),
            sa.func.max(c.period_end).label("last_period_end"),
        )
        .group_by(c.run_name)
        .order_by(c.run_name)
    )
    params_query = (
        sa.select(c.run_name, c.params)
        .ext(distinct_on(c.run_name))
        .order_by(c.run_name, c.period_end.desc())
    )
    signal_query = (
        sa.select(
            c.run_name,
            sa.func.count(signals.c.id).label("signals"),
            sa.func.count(interpretations.c.signal_id).label("interpreted"),
        )
        .select_from(signals)
        .join(checkpoints, c.id == signals.c.checkpoint_id)
        .outerjoin(interpretations, interpretations.c.signal_id == signals.c.id)
        .group_by(c.run_name)
    )
    if name is not None:
        query = query.where(c.run_name == name)
        params_query = params_query.where(c.run_name == name)
        signal_query = signal_query.where(c.run_name == name)
    params = {row.run_name: row.params for row in conn.execute(params_query)}
    signal_counts = {row.run_name: row for row in conn.execute(signal_query)}
    return [
        schemas.RunSummary(
            name=row.run_name,
            period=params[row.run_name].get("period"),
            embedding_model=params[row.run_name].get("embedding_model"),
            checkpoints=row.checkpoints,
            first_period_start=row.first_period_start,
            last_period_end=row.last_period_end,
            signals=signal_counts[row.run_name].signals if row.run_name in signal_counts else 0,
            interpreted_signals=(
                signal_counts[row.run_name].interpreted if row.run_name in signal_counts else 0
            ),
        )
        for row in conn.execute(query)
    ]


def checkpoint_ref(
    conn: sa.Connection, run: str, checkpoint_id: int | None
) -> schemas.CheckpointRef | None:
    """The checkpoint of a run with this ID, or its latest when `checkpoint_id` is None."""
    c = checkpoints.c
    query = sa.select(c.id, c.run_name, c.period_start, c.period_end).where(c.run_name == run)
    if checkpoint_id is None:
        query = query.order_by(c.period_end.desc()).limit(1)
    else:
        query = query.where(c.id == checkpoint_id)
    row = conn.execute(query).one_or_none()
    if row is None:
        return None
    return schemas.CheckpointRef(
        id=row.id, run=row.run_name, period_start=row.period_start, period_end=row.period_end
    )


# --- labels ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Label:
    checkpoint_id: int
    period_start: datetime
    period_end: datetime
    label: str
    description: str
    llm_call_id: int


def _labels(conn: sa.Connection, run: str, topic_ids: Sequence[int]) -> dict[int, list[_Label]]:
    """The labels of these topics of a run, oldest first."""
    rows = conn.execute(
        sa.select(
            topic_labels.c.topic_id,
            topic_labels.c.checkpoint_id,
            checkpoints.c.period_start,
            checkpoints.c.period_end,
            topic_labels.c.label,
            topic_labels.c.description,
            topic_labels.c.llm_call_id,
        )
        .join(checkpoints, checkpoints.c.id == topic_labels.c.checkpoint_id)
        .where(checkpoints.c.run_name == run, topic_labels.c.topic_id.in_(topic_ids))
        .order_by(checkpoints.c.period_end)
    )
    result: dict[int, list[_Label]] = {}
    for row in rows:
        result.setdefault(row.topic_id, []).append(
            _Label(
                row.checkpoint_id,
                row.period_start,
                row.period_end,
                row.label,
                row.description,
                row.llm_call_id,
            )
        )
    return result


def _label_at(labels: list[_Label] | None, period_end: datetime) -> _Label | None:
    """The label in effect at a checkpoint: the latest generated at or before it."""
    in_effect = [label for label in labels or [] if label.period_end <= period_end]
    return in_effect[-1] if in_effect else None


# --- topics and timeline -------------------------------------------------------------------


def _keywords(raw: list[dict[str, Any]], limit: int) -> list[schemas.Keyword]:
    return [schemas.Keyword(term=k["term"], weight=k["weight"]) for k in raw[:limit]]


def topics(
    conn: sa.Connection,
    checkpoint: schemas.CheckpointRef,
    status: schemas.TopicStatus | None,
    keyword_limit: int,
    limit: int,
    offset: int,
) -> schemas.TopicList:
    """Topic states at a checkpoint, largest first."""
    c = topic_states.c
    where = [c.checkpoint_id == checkpoint.id]
    if status:
        where.append(c.status == status)
    total = conn.execute(
        sa.select(sa.func.count()).select_from(topic_states).where(*where)
    ).scalar_one()
    rows = conn.execute(
        sa.select(c.topic_id, c.status, c.article_count, c.macro_id, c.keywords)
        .where(*where)
        .order_by(c.article_count.desc(), c.topic_id)
        .limit(limit)
        .offset(offset)
    ).all()
    labels = _labels(conn, checkpoint.run, [row.topic_id for row in rows])
    items = []
    for row in rows:
        label = _label_at(labels.get(row.topic_id), checkpoint.period_end)
        items.append(
            schemas.TopicSummary(
                topic_id=row.topic_id,
                status=row.status,
                article_count=row.article_count,
                macro_id=row.macro_id,
                label=label.label if label else None,
                description=label.description if label else None,
                keywords=_keywords(row.keywords, keyword_limit),
            )
        )
    return schemas.TopicList(
        items=items, total=total, limit=limit, offset=offset, checkpoint=checkpoint
    )


def topic(
    conn: sa.Connection, run: str, topic_id: int, keyword_limit: int
) -> schemas.TopicDetail | None:
    """A topic's states across the checkpoints of a run, or None if the run never had it."""
    c = topic_states.c
    rows = conn.execute(
        sa.select(
            checkpoints.c.id,
            checkpoints.c.period_start,
            checkpoints.c.period_end,
            c.status,
            c.article_count,
            c.macro_id,
            c.keywords,
        )
        .join(checkpoints, checkpoints.c.id == c.checkpoint_id)
        .where(checkpoints.c.run_name == run, c.topic_id == topic_id)
        .order_by(checkpoints.c.period_end)
    ).all()
    if not rows:
        return None
    labels = _labels(conn, run, [topic_id]).get(topic_id, [])
    return schemas.TopicDetail(
        run=run,
        topic_id=topic_id,
        label=labels[-1].label if labels else None,
        description=labels[-1].description if labels else None,
        labels=[
            schemas.TopicLabel(
                checkpoint_id=label.checkpoint_id,
                period_start=label.period_start,
                label=label.label,
                description=label.description,
                llm_call_id=label.llm_call_id,
            )
            for label in labels
        ],
        history=[
            schemas.TopicPoint(
                checkpoint_id=row.id,
                period_start=row.period_start,
                period_end=row.period_end,
                status=row.status,
                article_count=row.article_count,
                macro_id=row.macro_id,
                keywords=_keywords(row.keywords, keyword_limit),
            )
            for row in rows
        ],
    )


def timeline(
    conn: sa.Connection,
    run: str,
    since: date | None,
    until: date | None,
    topic_ids: Sequence[int],
) -> schemas.Timeline:
    """Per-checkpoint topic volumes of a run with its shift onsets."""
    c = checkpoints.c
    where = [c.run_name == run]
    if since:
        where.append(c.period_start >= to_datetime(since))
    if until:
        where.append(c.period_start < to_datetime(until + timedelta(days=1)))
    periods = conn.execute(
        sa.select(c.id, c.period_start, c.period_end).where(*where).order_by(c.period_end)
    ).all()
    ids = [row.id for row in periods]

    volume_query = sa.select(
        topic_states.c.checkpoint_id, topic_states.c.topic_id, topic_states.c.article_count
    ).where(topic_states.c.checkpoint_id.in_(ids))
    signal_query = sa.select(
        signals.c.id,
        signals.c.topic_id,
        signals.c.signal_type,
        signals.c.score,
        signals.c.checkpoint_id,
        signals.c.last_checkpoint_id,
    ).where(signals.c.checkpoint_id.in_(ids))
    if topic_ids:
        volume_query = volume_query.where(topic_states.c.topic_id.in_(topic_ids))
        signal_query = signal_query.where(signals.c.topic_id.in_(topic_ids))
    volumes: dict[int, list[schemas.TimelineVolume]] = {}
    totals: dict[int, int] = {}
    for row in conn.execute(volume_query.order_by(topic_states.c.topic_id)):
        volumes.setdefault(row.checkpoint_id, []).append(
            schemas.TimelineVolume(topic_id=row.topic_id, article_count=row.article_count)
        )
        totals[row.topic_id] = totals.get(row.topic_id, 0) + row.article_count

    sizes = {
        row.checkpoint_id: row
        for row in conn.execute(
            sa.select(
                assignments.c.checkpoint_id,
                sa.func.count().label("articles"),
                sa.func.count().filter(assignments.c.topic_id.is_(None)).label("outliers"),
            )
            .where(assignments.c.checkpoint_id.in_(ids))
            .group_by(assignments.c.checkpoint_id)
        )
    }
    markers = [
        schemas.ShiftMarker(
            signal_id=row.id,
            topic_id=row.topic_id,
            signal_type=row.signal_type,
            score=row.score,
            checkpoint_id=row.checkpoint_id,
            last_checkpoint_id=row.last_checkpoint_id,
        )
        for row in conn.execute(signal_query.order_by(signals.c.checkpoint_id, signals.c.id))
    ]
    labels = _labels(conn, run, list(totals))
    return schemas.Timeline(
        run=run,
        checkpoints=[
            schemas.TimelineCheckpoint(
                checkpoint_id=row.id,
                period_start=row.period_start,
                period_end=row.period_end,
                article_count=sizes[row.id].articles if row.id in sizes else 0,
                outlier_count=sizes[row.id].outliers if row.id in sizes else 0,
                volumes=volumes.get(row.id, []),
            )
            for row in periods
        ],
        topics=[
            schemas.TimelineTopic(
                topic_id=topic_id,
                label=labels[topic_id][-1].label if topic_id in labels else None,
                article_count=totals[topic_id],
            )
            for topic_id in sorted(totals)
        ],
        shifts=markers,
    )


# --- shifts ----------------------------------------------------------------------------------

_onset = checkpoints.alias("onset")
_last = checkpoints.alias("last")
_reference = checkpoints.alias("reference")

_SHIFT_COLUMNS = (
    signals.c.id,
    _onset.c.run_name,
    signals.c.topic_id,
    signals.c.signal_type,
    signals.c.score,
    signals.c.checkpoint_id,
    _onset.c.period_start,
    _onset.c.period_end,
    _last.c.period_start.label("last_period_start"),
    interpretations.c.signal_id.label("interpreted"),
    interpretations.c.classification,
    interpretations.c.low_grounding,
)


def _shift_source() -> sa.Join:
    return (
        sa.join(signals, _onset, _onset.c.id == signals.c.checkpoint_id)
        .join(_last, _last.c.id == signals.c.last_checkpoint_id)
        .outerjoin(interpretations, interpretations.c.signal_id == signals.c.id)
    )


def _shift_summary(row: sa.Row, label: _Label | None) -> dict[str, Any]:
    return {
        "id": row.id,
        "run": row.run_name,
        "topic_id": row.topic_id,
        "topic_label": label.label if label else None,
        "signal_type": row.signal_type,
        "score": row.score,
        "checkpoint_id": row.checkpoint_id,
        "period_start": row.period_start,
        "last_period_start": row.last_period_start,
        "interpreted": row.interpreted is not None,
        "classification": row.classification,
        "low_grounding": row.low_grounding,
    }


def shifts(
    conn: sa.Connection,
    run: str | None,
    types: Sequence[str],
    topic_id: int | None,
    since: date | None,
    until: date | None,
    descending: bool,
    limit: int,
    offset: int,
) -> schemas.Page[schemas.ShiftSummary]:
    """Signals by onset, optionally of one run, of some types, of one topic and onset range."""
    where = []
    if run:
        where.append(_onset.c.run_name == run)
    if types:
        where.append(signals.c.signal_type.in_(types))
    if topic_id is not None:
        where.append(signals.c.topic_id == topic_id)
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
            direction(_onset.c.period_start), direction(signals.c.topic_id), direction(signals.c.id)
        )
        .limit(limit)
        .offset(offset)
    ).all()
    labels: dict[str, dict[int, list[_Label]]] = {}
    for name in {row.run_name for row in rows}:
        labels[name] = _labels(conn, name, [row.topic_id for row in rows if row.run_name == name])
    return schemas.Page(
        items=[
            schemas.ShiftSummary(
                **_shift_summary(
                    row, _label_at(labels[row.run_name].get(row.topic_id), row.period_end)
                )
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


def shift(conn: sa.Connection, signal_id: int) -> schemas.ShiftDetail | None:
    """A signal with its keyword changes, attributed articles, interpretation and ledger row."""
    s = signals.c
    row = conn.execute(
        sa.select(
            *_SHIFT_COLUMNS,
            s.reference_checkpoint_id,
            _reference.c.period_start.label("reference_period_start"),
            s.details,
        )
        .select_from(
            _shift_source().outerjoin(_reference, _reference.c.id == s.reference_checkpoint_id)
        )
        .where(s.id == signal_id)
    ).one_or_none()
    if row is None:
        return None
    label = _label_at(_labels(conn, row.run_name, [row.topic_id]).get(row.topic_id), row.period_end)

    k = signal_keywords.c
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
    a = signal_articles.c
    attributed = conn.execute(
        sa.select(
            a.rank,
            a.article_id,
            articles.c.url,
            articles.c.title,
            articles.c.published_at,
            a.distance,
            a.displacement,
            interpretation_articles.c.summary,
        )
        .select_from(
            signal_articles.join(articles, articles.c.id == a.article_id).outerjoin(
                interpretation_articles,
                sa.and_(
                    interpretation_articles.c.signal_id == a.signal_id,
                    interpretation_articles.c.article_id == a.article_id,
                ),
            )
        )
        .where(a.signal_id == signal_id)
        .order_by(a.rank)
    ).all()

    i = interpretations.c
    interpretation = None
    llm_call = None
    stored = conn.execute(
        sa.select(
            i.summary,
            i.before_summary,
            i.after_summary,
            i.classification,
            i.justification,
            i.term_coverage,
            i.coverage_disagreements,
            i.low_grounding,
            i.grounding,
            i.llm_call_id,
            sa.column("created_at", sa.DateTime(timezone=True)),
        )
        .select_from(interpretations)
        .where(i.signal_id == signal_id)
    ).one_or_none()
    if stored is not None:
        interpretation = schemas.Interpretation(
            **{name: getattr(stored, name) for name in schemas.Interpretation.model_fields}
        )
        call = conn.execute(
            sa.select(ledger.llm_calls).where(ledger.llm_calls.c.id == stored.llm_call_id)
        ).one()
        llm_call = schemas.LLMCall(
            id=call.id,
            provider=call.provider,
            model=call.model,
            prompt_version=call.prompt_version,
            purpose=call.purpose,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            cost_usd=None if call.cost_usd is None else float(call.cost_usd),
            latency_ms=call.latency_ms,
            cache_hit=call.cache_hit,
        )
    return schemas.ShiftDetail(
        **_shift_summary(row, label),
        reference_checkpoint_id=row.reference_checkpoint_id,
        reference_period_start=row.reference_period_start,
        details=row.details,
        keywords=[schemas.ShiftKeyword(**keyword._asdict()) for keyword in keywords],
        articles=[
            schemas.ShiftArticle(
                rank=article.rank,
                article_id=article.article_id,
                url=article.url,
                title=article.title,
                published_at=article.published_at,
                distance=article.distance,
                displacement=article.displacement,
                summary=article.summary,
            )
            for article in attributed
        ],
        interpretation=interpretation,
        llm_call=llm_call,
    )


# --- articles --------------------------------------------------------------------------------


def article(
    conn: sa.Connection, article_id: int | None = None, url: str | None = None
) -> schemas.Article | None:
    """An article by ID or by URL (matched in its canonical form, as ingestion stores it)."""
    c = articles.c
    query = sa.select(*c)
    if article_id is not None:
        query = query.where(c.id == article_id)
    else:
        assert url is not None
        query = query.where(c.url == canonical_url(url))
    row = conn.execute(query).one_or_none()
    if row is None:
        return None
    return schemas.Article(**{name: getattr(row, name) for name in schemas.Article.model_fields})
