"""Reading model inputs and writing checkpoints, topic states and assignments."""

import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

from narrative_drift.topics.model import PeriodBatch, PeriodResult, TopicModelState
from narrative_drift.topics.periods import to_datetime

articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("published_at", sa.DateTime(timezone=True)),
    sa.column("clean_text", sa.Text),
    sa.column("keyword_text", sa.Text),
)
embeddings = sa.table(
    "article_embeddings",
    sa.column("article_id", sa.BigInteger),
    sa.column("model_name", sa.Text),
    sa.column("embedding", Vector()),
)
checkpoints = sa.table(
    "topic_checkpoints",
    sa.column("id", sa.BigInteger),
    sa.column("run_name", sa.Text),
    sa.column("period_start", sa.DateTime(timezone=True)),
    sa.column("period_end", sa.DateTime(timezone=True)),
    sa.column("params", JSONB),
    sa.column("model_state", sa.LargeBinary),
    sa.column("created_at", sa.DateTime(timezone=True)),
)
topic_states = sa.table(
    "topic_states",
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("topic_id", sa.Integer),
    sa.column("article_count", sa.Integer),
    sa.column("centroid", Vector()),
    sa.column("keywords", JSONB),
    sa.column("status", sa.Text),
    sa.column("macro_id", sa.Integer),
)
assignments = sa.table(
    "topic_assignments",
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("article_id", sa.BigInteger),
    sa.column("topic_id", sa.Integer),
    sa.column("distance", sa.Double),
)


@dataclass(frozen=True)
class Checkpoint:
    id: int
    period_start: datetime
    period_end: datetime
    params: dict[str, Any]
    state: TopicModelState


def serialize(state: TopicModelState) -> bytes:
    return pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)


class StateError(Exception):
    """A checkpoint's saved model state cannot be loaded."""


def deserialize(blob: bytes) -> TopicModelState:
    # Checkpoints are written by this package into the user's own database.
    try:
        return pickle.loads(blob)
    except Exception as error:  # unpickling a damaged or incompatible state can raise anything
        raise StateError(f"{type(error).__name__}: {error}") from error


def _in_range(start: date, end: date) -> sa.ColumnElement[bool]:
    return sa.and_(
        articles.c.published_at >= to_datetime(start), articles.c.published_at < to_datetime(end)
    )


def _embedded(model_name: str) -> sa.Exists:
    return sa.exists().where(
        embeddings.c.article_id == articles.c.id, embeddings.c.model_name == model_name
    )


def _ready(model_name: str) -> sa.ColumnElement[bool]:
    return sa.and_(articles.c.keyword_text.is_not(None), _embedded(model_name))


def ready_range(conn: sa.Connection, model_name: str) -> tuple[date, date] | None:
    """First and last publication day of articles with keyword text and an embedding."""
    query = sa.select(
        sa.func.min(articles.c.published_at), sa.func.max(articles.c.published_at)
    ).where(_ready(model_name))
    first, last = conn.execute(query).one()
    if first is None:
        return None
    return first.date(), last.date()


def count_unready(conn: sa.Connection, model_name: str, start: date, end: date) -> int:
    """Cleaned articles in `[start, end)` that lack keyword text or an embedding."""
    query = (
        sa.select(sa.func.count())
        .select_from(articles)
        .where(_in_range(start, end), articles.c.clean_text.is_not(None), ~_ready(model_name))
    )
    return conn.execute(query).scalar_one()


def load_period(conn: sa.Connection, model_name: str, start: date, end: date) -> PeriodBatch:
    """Articles published in `[start, end)` with keyword text and an embedding, oldest first."""
    query = (
        sa.select(articles.c.id, articles.c.keyword_text, embeddings.c.embedding)
        .join(embeddings, embeddings.c.article_id == articles.c.id)
        .where(_in_range(start, end), embeddings.c.model_name == model_name)
        .where(articles.c.keyword_text.is_not(None))
        .order_by(articles.c.published_at, articles.c.id)
    )
    rows = conn.execute(query).all()
    return PeriodBatch(
        article_ids=[row.id for row in rows],
        embeddings=np.array([row.embedding for row in rows], dtype=np.float64),
        keyword_texts=[row.keyword_text for row in rows],
    )


def _to_checkpoint(row: sa.Row) -> Checkpoint:
    return Checkpoint(
        id=row.id,
        period_start=row.period_start,
        period_end=row.period_end,
        params=row.params,
        state=deserialize(row.model_state),
    )


def latest_checkpoint(conn: sa.Connection, run_name: str) -> Checkpoint | None:
    query = (
        sa.select(checkpoints)
        .where(checkpoints.c.run_name == run_name)
        .order_by(checkpoints.c.period_end.desc())
        .limit(1)
    )
    row = conn.execute(query).one_or_none()
    return None if row is None else _to_checkpoint(row)


def latest_params(conn: sa.Connection, run_name: str) -> tuple[date, dict[str, Any]] | None:
    """End (exclusive) and parameters of a run's latest checkpoint, without its model state."""
    query = (
        sa.select(checkpoints.c.period_end, checkpoints.c.params)
        .where(checkpoints.c.run_name == run_name)
        .order_by(checkpoints.c.period_end.desc())
        .limit(1)
    )
    row = conn.execute(query).one_or_none()
    return None if row is None else (row.period_end.date(), row.params)


def iter_checkpoints(conn: sa.Connection, run_name: str) -> Iterator[Checkpoint]:
    """Every checkpoint of a run in period order, loaded one at a time."""
    ids = conn.execute(
        sa.select(checkpoints.c.id)
        .where(checkpoints.c.run_name == run_name)
        .order_by(checkpoints.c.period_end)
    ).scalars()
    for checkpoint_id in list(ids):
        row = conn.execute(sa.select(checkpoints).where(checkpoints.c.id == checkpoint_id)).one()
        yield _to_checkpoint(row)


def load_assignments(
    conn: sa.Connection, checkpoint_id: int, model_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Topic labels (-1 for outliers) and embeddings of the articles assigned at a checkpoint."""
    query = (
        sa.select(assignments.c.topic_id, embeddings.c.embedding)
        .join(
            embeddings,
            sa.and_(
                embeddings.c.article_id == assignments.c.article_id,
                embeddings.c.model_name == model_name,
            ),
        )
        .where(assignments.c.checkpoint_id == checkpoint_id)
        .order_by(assignments.c.article_id)
    )
    rows = conn.execute(query).all()
    labels = np.array([-1 if row.topic_id is None else row.topic_id for row in rows], dtype=int)
    return labels, np.array([row.embedding for row in rows], dtype=np.float64)


def save_period(
    conn: sa.Connection,
    run_name: str,
    start: date,
    end: date,
    params: dict[str, Any],
    state: TopicModelState,
    result: PeriodResult,
) -> int:
    """Write the checkpoint of one period with its topic states and assignments."""
    checkpoint_id = conn.execute(
        sa.insert(checkpoints)
        .values(
            run_name=run_name,
            period_start=to_datetime(start),
            period_end=to_datetime(end),
            params=params,
            model_state=serialize(state),
        )
        .returning(checkpoints.c.id)
    ).scalar_one()
    if result.topics:
        conn.execute(
            sa.insert(topic_states),
            [
                {
                    "checkpoint_id": checkpoint_id,
                    "topic_id": topic.topic_id,
                    "article_count": topic.article_count,
                    "centroid": topic.centroid,
                    "keywords": [{"term": t, "weight": w} for t, w in topic.keywords],
                    "status": topic.status,
                    "macro_id": topic.macro_id,
                }
                for topic in result.topics
            ],
        )
    if result.assignments:
        conn.execute(
            sa.insert(assignments),
            [
                {
                    "checkpoint_id": checkpoint_id,
                    "article_id": a.article_id,
                    "topic_id": a.topic_id,
                    "distance": a.distance,
                }
                for a in result.assignments
            ],
        )
    return checkpoint_id
