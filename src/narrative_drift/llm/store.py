"""Reading the evidence for prompts and writing topic labels and shift interpretations."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from narrative_drift.llm.prompts import KeywordLists
from narrative_drift.signals.store import signal_articles, signal_keywords, signals
from narrative_drift.topics.store import assignments, checkpoints, topic_states

articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("title", sa.Text),
    sa.column("clean_text", sa.Text),
    sa.column("keyword_text", sa.Text),
)
topic_labels = sa.table(
    "topic_labels",
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("topic_id", sa.Integer),
    sa.column("label", sa.Text),
    sa.column("description", sa.Text),
    sa.column("keywords", JSONB),
    sa.column("llm_call_id", sa.BigInteger),
)
interpretations = sa.table(
    "shift_interpretations",
    sa.column("signal_id", sa.BigInteger),
    sa.column("summary", sa.Text),
    sa.column("before_summary", sa.Text),
    sa.column("after_summary", sa.Text),
    sa.column("classification", sa.Text),
    sa.column("justification", sa.Text),
    sa.column("term_coverage", sa.Double),
    sa.column("coverage_disagreements", sa.Integer),
    sa.column("low_grounding", sa.Boolean),
    sa.column("grounding", JSONB),
    sa.column("llm_call_id", sa.BigInteger),
)
interpretation_articles = sa.table(
    "shift_interpretation_articles",
    sa.column("signal_id", sa.BigInteger),
    sa.column("article_id", sa.BigInteger),
    sa.column("summary", sa.Text),
)


def stored_labels(
    conn: sa.Connection, checkpoint_ids: Sequence[int]
) -> dict[tuple[int, int], list]:
    """The keywords each stored label was generated from, by (checkpoint, topic)."""
    rows = conn.execute(
        sa.select(
            topic_labels.c.checkpoint_id, topic_labels.c.topic_id, topic_labels.c.keywords
        ).where(topic_labels.c.checkpoint_id.in_(checkpoint_ids))
    ).all()
    return {(row.checkpoint_id, row.topic_id): row.keywords for row in rows}


def representative_titles(
    conn: sa.Connection, checkpoint_id: int, topic_id: int, limit: int
) -> list[str]:
    """Titles of the topic's articles in a checkpoint, nearest the topic's centre first."""
    return list(
        conn.execute(
            sa.select(articles.c.title)
            .join(assignments, assignments.c.article_id == articles.c.id)
            .where(assignments.c.checkpoint_id == checkpoint_id)
            .where(assignments.c.topic_id == topic_id)
            .order_by(assignments.c.distance, articles.c.id)
            .limit(limit)
        ).scalars()
    )


def insert_label(
    conn: sa.Connection,
    checkpoint_id: int,
    topic_id: int,
    label: str,
    description: str,
    keywords: list[str],
    llm_call_id: int,
) -> None:
    conn.execute(
        sa.insert(topic_labels).values(
            checkpoint_id=checkpoint_id,
            topic_id=topic_id,
            label=label,
            description=description,
            keywords=keywords,
            llm_call_id=llm_call_id,
        )
    )


@dataclass(frozen=True)
class PendingSignal:
    id: int
    signal_type: str
    topic_id: int
    checkpoint_id: int
    reference_checkpoint_id: int | None
    period_start: date
    details: dict[str, Any]


@dataclass(frozen=True)
class SignalArticle:
    rank: int
    article_id: int
    title: str
    text: str
    keyword_text: str


def pending_signals(
    conn: sa.Connection, run_name: str, signal_types: Sequence[str]
) -> tuple[int, list[PendingSignal]]:
    """How many signals of these types are already interpreted, and the others by onset."""
    query = (
        sa.select(
            signals.c.id,
            signals.c.signal_type,
            signals.c.topic_id,
            signals.c.checkpoint_id,
            signals.c.reference_checkpoint_id,
            signals.c.details,
            checkpoints.c.period_start,
            interpretations.c.signal_id.label("interpreted"),
        )
        .join(checkpoints, checkpoints.c.id == signals.c.checkpoint_id)
        .outerjoin(interpretations, interpretations.c.signal_id == signals.c.id)
        .where(checkpoints.c.run_name == run_name)
        .where(signals.c.signal_type.in_(signal_types))
        .order_by(checkpoints.c.period_start, signals.c.topic_id, signals.c.signal_type)
    )
    rows = conn.execute(query).all()
    pending = [
        PendingSignal(
            id=row.id,
            signal_type=row.signal_type,
            topic_id=row.topic_id,
            checkpoint_id=row.checkpoint_id,
            reference_checkpoint_id=row.reference_checkpoint_id,
            period_start=row.period_start.date(),
            details=row.details,
        )
        for row in rows
        if row.interpreted is None
    ]
    return len(rows) - len(pending), pending


def keyword_lists(conn: sa.Connection, signal_id: int) -> KeywordLists:
    """The signal's attributed keywords by kind of change, largest change in weight first."""
    k = signal_keywords.c
    rows = conn.execute(
        sa.select(k.change, k.term)
        .where(k.signal_id == signal_id)
        .order_by(
            sa.func.abs(
                sa.func.coalesce(k.weight_after, 0) - sa.func.coalesce(k.weight_before, 0)
            ).desc(),
            k.term,
        )
    ).all()
    lists: dict[str, list[str]] = {"entered": [], "left": [], "rose": [], "fell": []}
    for row in rows:
        lists[row.change].append(row.term)
    return KeywordLists(**lists)


def attributed_articles(conn: sa.Connection, signal_id: int, max_chars: int) -> list[SignalArticle]:
    """The signal's attributed articles by rank, their cleaned text cut to `max_chars`."""
    rows = conn.execute(
        sa.select(
            signal_articles.c.rank,
            articles.c.id,
            articles.c.title,
            articles.c.clean_text,
            articles.c.keyword_text,
        )
        .join(articles, articles.c.id == signal_articles.c.article_id)
        .where(signal_articles.c.signal_id == signal_id)
        .order_by(signal_articles.c.rank)
    ).all()
    return [
        SignalArticle(
            rank=row.rank,
            article_id=row.id,
            title=row.title,
            text=_cut(row.clean_text or "", max_chars),
            keyword_text=row.keyword_text or "",
        )
        for row in rows
    ]


def _cut(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."


def topic_keywords(conn: sa.Connection, checkpoint_id: int, topic_id: int, limit: int) -> list[str]:
    keywords = conn.execute(
        sa.select(topic_states.c.keywords).where(
            topic_states.c.checkpoint_id == checkpoint_id, topic_states.c.topic_id == topic_id
        )
    ).scalar_one_or_none()
    return [k["term"] for k in (keywords or [])[:limit]]


def topic_context(
    conn: sa.Connection, run_name: str, checkpoint_id: int, topic_id: int, keywords: int
) -> str:
    """The topic's label in effect at a checkpoint, else its keywords there."""
    at = checkpoints.alias("at")
    label = conn.execute(
        sa.select(topic_labels.c.label, topic_labels.c.description)
        .join(checkpoints, checkpoints.c.id == topic_labels.c.checkpoint_id)
        .join(at, at.c.id == checkpoint_id)
        .where(checkpoints.c.run_name == run_name)
        .where(checkpoints.c.period_end <= at.c.period_end)
        .where(topic_labels.c.topic_id == topic_id)
        .order_by(checkpoints.c.period_end.desc())
        .limit(1)
    ).one_or_none()
    if label is not None:
        return f"{label.label}: {label.description}"
    terms = topic_keywords(conn, checkpoint_id, topic_id, keywords)
    return f"top keywords {', '.join(terms)}" if terms else "(no label or keywords)"


def topic_history(
    conn: sa.Connection, run_name: str, topic_id: int, until_checkpoint_id: int
) -> list[tuple[date, int]]:
    """(period start, articles) of every checkpoint of the topic up to the given one."""
    until = checkpoints.alias("until")
    rows = conn.execute(
        sa.select(checkpoints.c.period_start, topic_states.c.article_count)
        .join(topic_states, topic_states.c.checkpoint_id == checkpoints.c.id)
        .join(until, until.c.id == until_checkpoint_id)
        .where(checkpoints.c.run_name == run_name)
        .where(topic_states.c.topic_id == topic_id)
        .where(checkpoints.c.period_end <= until.c.period_end)
        .order_by(checkpoints.c.period_end)
    ).all()
    return [(row.period_start.date(), row.article_count) for row in rows]


def first_period(conn: sa.Connection, run_name: str) -> date:
    first = conn.execute(
        sa.select(sa.func.min(checkpoints.c.period_start)).where(checkpoints.c.run_name == run_name)
    ).scalar_one()
    return first.date()


def insert_interpretation(
    conn: sa.Connection,
    signal_id: int,
    values: dict[str, Any],
    article_summaries: dict[int, str],
    llm_call_id: int,
) -> None:
    conn.execute(
        sa.insert(interpretations).values(signal_id=signal_id, llm_call_id=llm_call_id, **values)
    )
    if article_summaries:
        conn.execute(
            sa.insert(interpretation_articles),
            [
                {"signal_id": signal_id, "article_id": article_id, "summary": summary}
                for article_id, summary in article_summaries.items()
            ],
        )
