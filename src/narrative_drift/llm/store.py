"""Reading the evidence for prompts and writing topic labels and shift interpretations, of the
detected topics and of user topics."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from narrative_drift.llm.prompts import KeywordLists, UserTopicContext
from narrative_drift.signals.store import signal_articles, signal_keywords, signals
from narrative_drift.topics.store import assignments, checkpoints, topic_states
from narrative_drift.user_topics.store import (
    user_interpretation_articles,
    user_interpretations,
    user_signal_articles,
    user_signal_keywords,
    user_signals,
    user_topic_states,
    user_topics,
)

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
    conn: sa.Connection, run_name: str, signal_types: Sequence[str], regenerate: bool = False
) -> tuple[int, list[PendingSignal]]:
    """How many signals of these types are already interpreted, and the others by onset; with
    `regenerate`, none and all of them."""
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
        if regenerate or row.interpreted is None
    ]
    return len(rows) - len(pending), pending


@dataclass(frozen=True)
class PendingUserSignal:
    id: int
    signal_type: str
    user_topic_id: int
    checkpoint_id: int
    reference_checkpoint_id: int | None
    period_start: date
    details: dict[str, Any]


def pending_user_signals(
    conn: sa.Connection, run_name: str, signal_types: Sequence[str], regenerate: bool = False
) -> tuple[int, list[PendingUserSignal]]:
    """How many user-topic signals of these types are already interpreted, and the others by
    onset; with `regenerate`, none and all of them."""
    s = user_signals.c
    rows = conn.execute(
        sa.select(
            s.id,
            s.signal_type,
            s.user_topic_id,
            s.checkpoint_id,
            s.reference_checkpoint_id,
            s.details,
            checkpoints.c.period_start,
            user_interpretations.c.signal_id.label("interpreted"),
        )
        .join(checkpoints, checkpoints.c.id == s.checkpoint_id)
        .outerjoin(user_interpretations, user_interpretations.c.signal_id == s.id)
        .where(checkpoints.c.run_name == run_name)
        .where(s.signal_type.in_(signal_types))
        .order_by(checkpoints.c.period_start, s.user_topic_id, s.signal_type)
    ).all()
    pending = [
        PendingUserSignal(
            id=row.id,
            signal_type=row.signal_type,
            user_topic_id=row.user_topic_id,
            checkpoint_id=row.checkpoint_id,
            reference_checkpoint_id=row.reference_checkpoint_id,
            period_start=row.period_start.date(),
            details=row.details,
        )
        for row in rows
        if regenerate or row.interpreted is None
    ]
    return len(rows) - len(pending), pending


def lock_user_signal(conn: sa.Connection, signal_id: int) -> bool:
    """Keep a user topic's signal from being deleted until the transaction ends; False when it
    is gone already, replaced by a recomputation of its topic."""
    found = conn.execute(
        sa.select(user_signals.c.id)
        .where(user_signals.c.id == signal_id)
        .with_for_update(key_share=True)
    ).scalar_one_or_none()
    return found is not None


def user_topic_context(conn: sa.Connection, user_topic_id: int) -> UserTopicContext:
    row = conn.execute(
        sa.select(user_topics.c.name, user_topics.c.description, user_topics.c.keywords).where(
            user_topics.c.id == user_topic_id
        )
    ).one()
    return UserTopicContext(row.name, row.description, list(row.keywords))


def user_topic_keywords(
    conn: sa.Connection, user_topic_id: int, checkpoint_id: int, limit: int
) -> list[str]:
    """The keywords of a user topic's matched articles at a checkpoint, best first."""
    keywords = conn.execute(
        sa.select(user_topic_states.c.keywords).where(
            user_topic_states.c.user_topic_id == user_topic_id,
            user_topic_states.c.checkpoint_id == checkpoint_id,
        )
    ).scalar_one_or_none()
    return [k["term"] for k in (keywords or [])[:limit]]


def keyword_lists(conn: sa.Connection, signal_id: int, user: bool = False) -> KeywordLists:
    """The signal's attributed keywords by kind of change, largest change in weight first; of a
    user topic's signal with `user`."""
    k = (user_signal_keywords if user else signal_keywords).c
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


def attributed_articles(
    conn: sa.Connection, signal_id: int, max_chars: int, user: bool = False
) -> list[SignalArticle]:
    """The signal's attributed articles by rank, their cleaned text cut to `max_chars`; of a
    user topic's signal with `user`."""
    ranked = user_signal_articles if user else signal_articles
    rows = conn.execute(
        sa.select(
            ranked.c.rank,
            articles.c.id,
            articles.c.title,
            articles.c.clean_text,
            articles.c.keyword_text,
        )
        .join(articles, articles.c.id == ranked.c.article_id)
        .where(ranked.c.signal_id == signal_id)
        .order_by(ranked.c.rank)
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
    user: bool = False,
) -> None:
    """Store the interpretation of a signal, of a user topic's signal with `user`, replacing one
    stored before."""
    table, summaries = (
        (user_interpretations, user_interpretation_articles)
        if user
        else (interpretations, interpretation_articles)
    )
    conn.execute(sa.delete(table).where(table.c.signal_id == signal_id))
    conn.execute(sa.insert(table).values(signal_id=signal_id, llm_call_id=llm_call_id, **values))
    if article_summaries:
        conn.execute(
            sa.insert(summaries),
            [
                {"signal_id": signal_id, "article_id": article_id, "summary": summary}
                for article_id, summary in article_summaries.items()
            ],
        )
