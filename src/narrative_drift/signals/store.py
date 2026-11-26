"""Reading topic histories and attribution candidates, writing and listing shift signals."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from narrative_drift.signals.detect import KeywordChange, RankedArticle, Signal
from narrative_drift.topics.model import TopicModelState
from narrative_drift.topics.store import (
    assignments,
    checkpoints,
    deserialize,
    embeddings,
    topic_states,
)

articles = sa.table("articles", sa.column("id", sa.BigInteger), sa.column("title", sa.Text))
briefings = sa.table("daily_briefings", sa.column("checkpoint_id", sa.BigInteger))
signal_checkpoints = sa.table(
    "signal_checkpoints",
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("params", JSONB),
)
signals = sa.table(
    "shift_signals",
    sa.column("id", sa.BigInteger),
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("last_checkpoint_id", sa.BigInteger),
    sa.column("reference_checkpoint_id", sa.BigInteger),
    sa.column("topic_id", sa.Integer),
    sa.column("signal_type", sa.Text),
    sa.column("score", sa.Double),
    sa.column("details", JSONB),
)
signal_articles = sa.table(
    "shift_signal_articles",
    sa.column("signal_id", sa.BigInteger),
    sa.column("article_id", sa.BigInteger),
    sa.column("rank", sa.Integer),
    sa.column("distance", sa.Double),
    sa.column("displacement", sa.Double),
)
signal_keywords = sa.table(
    "shift_signal_keywords",
    sa.column("signal_id", sa.BigInteger),
    sa.column("term", sa.Text),
    sa.column("change", sa.Text),
    sa.column("weight_before", sa.Double),
    sa.column("weight_after", sa.Double),
    sa.column("rank_before", sa.Integer),
    sa.column("rank_after", sa.Integer),
)


@dataclass(frozen=True)
class RunCheckpoint:
    id: int
    period_start: date
    params: dict[str, Any]


@dataclass(frozen=True)
class TopicRow:
    checkpoint_id: int
    topic_id: int
    article_count: int
    centroid: np.ndarray
    keywords: list[tuple[str, float]]
    retired: bool


@dataclass(frozen=True)
class ListedSignal:
    period_start: date
    last_period_start: date
    topic_id: int
    signal_type: str
    score: float
    keywords: list[tuple[str, str]]
    """(change, term), in the order they were attributed."""
    article_title: str | None
    """Title of the best-ranked attributed article."""


def run_checkpoints(conn: sa.Connection, run_name: str) -> list[RunCheckpoint]:
    """The checkpoints of a run in period order, without their model state."""
    rows = conn.execute(
        sa.select(checkpoints.c.id, checkpoints.c.period_start, checkpoints.c.params)
        .where(checkpoints.c.run_name == run_name)
        .order_by(checkpoints.c.period_end)
    ).all()
    return [RunCheckpoint(row.id, row.period_start.date(), row.params) for row in rows]


def model_state(conn: sa.Connection, checkpoint_id: int) -> TopicModelState:
    blob = conn.execute(
        sa.select(checkpoints.c.model_state).where(checkpoints.c.id == checkpoint_id)
    ).scalar_one()
    return deserialize(blob)


def topic_rows(conn: sa.Connection, checkpoint_ids: Sequence[int]) -> list[TopicRow]:
    """Topic states of the given checkpoints."""
    rows = conn.execute(
        sa.select(topic_states).where(topic_states.c.checkpoint_id.in_(checkpoint_ids))
    ).all()
    return [
        TopicRow(
            checkpoint_id=row.checkpoint_id,
            topic_id=row.topic_id,
            article_count=row.article_count,
            centroid=np.asarray(row.centroid, dtype=np.float64),
            keywords=[(k["term"], k["weight"]) for k in row.keywords],
            retired=row.status == "retired",
        )
        for row in rows
    ]


def processed_params(conn: sa.Connection, checkpoint_ids: Sequence[int]) -> dict[int, dict]:
    """Detection parameters of the given checkpoints that were already processed."""
    rows = conn.execute(
        sa.select(signal_checkpoints).where(signal_checkpoints.c.checkpoint_id.in_(checkpoint_ids))
    ).all()
    return {row.checkpoint_id: row.params for row in rows}


def delete_signals(conn: sa.Connection, checkpoint_ids: Sequence[int]) -> None:
    """Remove the signals of the given checkpoints and mark them unprocessed.

    The daily briefings of these checkpoints go too: they were written from the signals.
    """
    conn.execute(sa.delete(briefings).where(briefings.c.checkpoint_id.in_(checkpoint_ids)))
    conn.execute(sa.delete(signals).where(signals.c.checkpoint_id.in_(checkpoint_ids)))
    conn.execute(
        sa.delete(signal_checkpoints).where(signal_checkpoints.c.checkpoint_id.in_(checkpoint_ids))
    )


def candidate_articles(
    conn: sa.Connection, checkpoint_ids: Sequence[int], topic_id: int, model_name: str
) -> list[tuple[int, np.ndarray]]:
    """Articles assigned to a topic in the given checkpoints, with their embedding."""
    rows = conn.execute(
        sa.select(assignments.c.article_id, embeddings.c.embedding)
        .join(
            embeddings,
            sa.and_(
                embeddings.c.article_id == assignments.c.article_id,
                embeddings.c.model_name == model_name,
            ),
        )
        .where(assignments.c.checkpoint_id.in_(checkpoint_ids))
        .where(assignments.c.topic_id == topic_id)
    ).all()
    return [(row.article_id, np.asarray(row.embedding, dtype=np.float64)) for row in rows]


def insert_signal(
    conn: sa.Connection,
    signal: Signal,
    checkpoint_id: int,
    reference_checkpoint_id: int | None,
    ranked_articles: Iterable[RankedArticle],
) -> int:
    signal_id = conn.execute(
        sa.insert(signals)
        .values(
            checkpoint_id=checkpoint_id,
            last_checkpoint_id=checkpoint_id,
            reference_checkpoint_id=reference_checkpoint_id,
            topic_id=signal.topic_id,
            signal_type=signal.signal_type,
            score=signal.score,
            details=signal.details,
        )
        .returning(signals.c.id)
    ).scalar_one()
    article_rows = [
        {
            "signal_id": signal_id,
            "article_id": article.article_id,
            "rank": rank,
            "distance": article.distance,
            "displacement": article.displacement,
        }
        for rank, article in enumerate(ranked_articles, start=1)
    ]
    if article_rows:
        conn.execute(sa.insert(signal_articles), article_rows)
    if signal.keywords:
        conn.execute(
            sa.insert(signal_keywords), [_keyword_row(signal_id, k) for k in signal.keywords]
        )
    return signal_id


def _keyword_row(signal_id: int, change: KeywordChange) -> dict[str, Any]:
    return {
        "signal_id": signal_id,
        "term": change.term,
        "change": change.change,
        "weight_before": change.weight_before,
        "weight_after": change.weight_after,
        "rank_before": change.rank_before,
        "rank_after": change.rank_after,
    }


def extend_signal(
    conn: sa.Connection, signal: Signal, onset_checkpoint_id: int, last_checkpoint_id: int
) -> None:
    """Move the last period of a signal that is still going on."""
    conn.execute(
        sa.update(signals)
        .where(
            signals.c.checkpoint_id == onset_checkpoint_id,
            signals.c.topic_id == signal.topic_id,
            signals.c.signal_type == signal.signal_type,
        )
        .values(last_checkpoint_id=last_checkpoint_id)
    )


def mark_processed(conn: sa.Connection, checkpoint_id: int, params: dict[str, Any]) -> None:
    conn.execute(sa.insert(signal_checkpoints).values(checkpoint_id=checkpoint_id, params=params))


def list_signals(
    conn: sa.Connection, run_name: str, signal_types: Sequence[str] | None = None
) -> list[ListedSignal]:
    """Signals of a run by onset period, topic and type, with their attribution in brief."""
    onset = checkpoints.alias("onset")
    last = checkpoints.alias("last")
    query = (
        sa.select(
            signals.c.id,
            onset.c.period_start,
            last.c.period_start.label("last_period_start"),
            signals.c.topic_id,
            signals.c.signal_type,
            signals.c.score,
        )
        .join(onset, onset.c.id == signals.c.checkpoint_id)
        .join(last, last.c.id == signals.c.last_checkpoint_id)
        .where(onset.c.run_name == run_name)
        .order_by(onset.c.period_start, signals.c.topic_id, signals.c.id)
    )
    if signal_types:
        query = query.where(signals.c.signal_type.in_(signal_types))
    rows = conn.execute(query).all()
    ids = [row.id for row in rows]

    keywords: dict[int, list[tuple[str, str]]] = {}
    order = sa.case({"entered": 0, "rose": 1, "left": 2, "fell": 3}, value=signal_keywords.c.change)
    for row in conn.execute(
        sa.select(signal_keywords.c.signal_id, signal_keywords.c.change, signal_keywords.c.term)
        .where(signal_keywords.c.signal_id.in_(ids))
        .order_by(
            signal_keywords.c.signal_id,
            order,
            sa.func.abs(
                sa.func.coalesce(signal_keywords.c.weight_after, 0)
                - sa.func.coalesce(signal_keywords.c.weight_before, 0)
            ).desc(),
            signal_keywords.c.term,
        )
    ):
        keywords.setdefault(row.signal_id, []).append((row.change, row.term))

    titles = dict(
        conn.execute(
            sa.select(signal_articles.c.signal_id, articles.c.title)
            .join(articles, articles.c.id == signal_articles.c.article_id)
            .where(signal_articles.c.signal_id.in_(ids), signal_articles.c.rank == 1)
        ).all()
    )
    return [
        ListedSignal(
            period_start=row.period_start.date(),
            last_period_start=row.last_period_start.date(),
            topic_id=row.topic_id,
            signal_type=row.signal_type,
            score=row.score,
            keywords=keywords.get(row.id, []),
            article_title=titles.get(row.id),
        )
        for row in rows
    ]
