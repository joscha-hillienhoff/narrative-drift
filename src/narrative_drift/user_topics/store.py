"""User topics in the database: their definitions, the matching queries and their results."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

from narrative_drift.signals.detect import RankedArticle, Signal
from narrative_drift.signals.store import keyword_row
from narrative_drift.topics.store import assignments, checkpoints, embeddings

articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("title", sa.Text),
    sa.column("clean_text", sa.Text),
    sa.column("keyword_text", sa.Text),
)
user_topics = sa.table(
    "user_topics",
    sa.column("id", sa.BigInteger),
    sa.column("name", sa.Text),
    sa.column("description", sa.Text),
    sa.column("keywords", ARRAY(sa.Text)),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)
user_topic_runs = sa.table(
    "user_topic_runs",
    sa.column("user_topic_id", sa.BigInteger),
    sa.column("run_name", sa.Text),
    sa.column("keyword_articles", sa.Integer),
    sa.column("matched_articles", sa.Integer),
    sa.column("threshold", sa.Double),
    sa.column("params", JSONB),
    sa.column("computed_at", sa.DateTime(timezone=True)),
)
user_topic_articles = sa.table(
    "user_topic_articles",
    sa.column("user_topic_id", sa.BigInteger),
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("article_id", sa.BigInteger),
    sa.column("distance", sa.Double),
    sa.column("keyword_hit", sa.Boolean),
)
user_topic_states = sa.table(
    "user_topic_states",
    sa.column("user_topic_id", sa.BigInteger),
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("article_count", sa.Integer),
    sa.column("window_articles", sa.Integer),
    sa.column("mean_distance", sa.Double),
    sa.column("keywords", JSONB),
)
user_signals = sa.table(
    "user_topic_signals",
    sa.column("id", sa.BigInteger),
    sa.column("user_topic_id", sa.BigInteger),
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("last_checkpoint_id", sa.BigInteger),
    sa.column("reference_checkpoint_id", sa.BigInteger),
    sa.column("signal_type", sa.Text),
    sa.column("score", sa.Double),
    sa.column("details", JSONB),
)
user_signal_articles = sa.table(
    "user_topic_signal_articles",
    sa.column("signal_id", sa.BigInteger),
    sa.column("article_id", sa.BigInteger),
    sa.column("rank", sa.Integer),
    sa.column("distance", sa.Double),
    sa.column("displacement", sa.Double),
)
user_signal_keywords = sa.table(
    "user_topic_signal_keywords",
    sa.column("signal_id", sa.BigInteger),
    sa.column("term", sa.Text),
    sa.column("change", sa.Text),
    sa.column("weight_before", sa.Double),
    sa.column("weight_after", sa.Double),
    sa.column("rank_before", sa.Integer),
    sa.column("rank_after", sa.Integer),
)
user_interpretations = sa.table(
    "user_topic_shift_interpretations",
    sa.column("signal_id", sa.BigInteger),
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
user_interpretation_articles = sa.table(
    "user_topic_shift_interpretation_articles",
    sa.column("signal_id", sa.BigInteger),
    sa.column("article_id", sa.BigInteger),
    sa.column("summary", sa.Text),
)


@dataclass(frozen=True)
class UserTopic:
    id: int
    name: str
    description: str
    keywords: list[str]
    created_at: datetime
    updated_at: datetime


class DuplicateName(Exception):
    """Another user topic already has this name."""


def _topic(row: sa.Row) -> UserTopic:
    return UserTopic(
        row.id, row.name, row.description, list(row.keywords), row.created_at, row.updated_at
    )


def list_topics(conn: sa.Connection, ids: Sequence[int] | None = None) -> list[UserTopic]:
    """The user topics by name, or only those with the given IDs."""
    query = sa.select(user_topics).order_by(user_topics.c.name, user_topics.c.id)
    if ids is not None:
        query = query.where(user_topics.c.id.in_(ids))
    return [_topic(row) for row in conn.execute(query)]


def get_topic(conn: sa.Connection, topic_id: int) -> UserTopic | None:
    row = conn.execute(sa.select(user_topics).where(user_topics.c.id == topic_id)).one_or_none()
    return None if row is None else _topic(row)


_UNIQUE_VIOLATION = "23505"


def _write(conn: sa.Connection, statement: sa.Executable, name: str) -> sa.Row | None:
    """Run an insert or update of a definition; a name already taken raises `DuplicateName`."""
    try:
        return conn.execute(statement).one_or_none()
    except sa.exc.IntegrityError as error:
        if getattr(error.orig, "sqlstate", None) == _UNIQUE_VIOLATION:
            raise DuplicateName(name) from error
        raise


def create_topic(
    conn: sa.Connection, name: str, description: str, keywords: Sequence[str]
) -> UserTopic:
    statement = (
        sa.insert(user_topics)
        .values(name=name, description=description, keywords=list(keywords))
        .returning(*user_topics.c)
    )
    row = _write(conn, statement, name)
    assert row is not None
    return _topic(row)


def update_topic(
    conn: sa.Connection, topic_id: int, name: str, description: str, keywords: Sequence[str]
) -> UserTopic | None:
    """Replace a user topic's definition; None when there is no such topic.

    The interpretations of its shifts are deleted, since their prompts showed the old
    definition; its results stay until they are recomputed."""
    conn.execute(
        sa.delete(user_interpretations).where(
            user_interpretations.c.signal_id.in_(
                sa.select(user_signals.c.id).where(user_signals.c.user_topic_id == topic_id)
            )
        )
    )
    statement = (
        sa.update(user_topics)
        .where(user_topics.c.id == topic_id)
        .values(
            name=name,
            description=description,
            keywords=list(keywords),
            updated_at=sa.func.clock_timestamp(),
        )
        .returning(*user_topics.c)
    )
    row = _write(conn, statement, name)
    return None if row is None else _topic(row)


def delete_topic(conn: sa.Connection, topic_id: int) -> bool:
    """Delete a user topic with all its results; False when there is no such topic."""
    deleted = conn.execute(sa.delete(user_topics).where(user_topics.c.id == topic_id))
    return deleted.rowcount > 0


def _run_articles(checkpoint_ids: Sequence[int], model_name: str) -> sa.Join:
    return assignments.join(
        embeddings,
        sa.and_(
            embeddings.c.article_id == assignments.c.article_id,
            embeddings.c.model_name == model_name,
        ),
    )


def keyword_hits(
    conn: sa.Connection, checkpoint_ids: Sequence[int], model_name: str, pattern: str
) -> list[tuple[int, np.ndarray]]:
    """Articles of the given checkpoints whose title or text matches `pattern` (a regular
    expression, ignoring case), with their embedding, by article ID."""
    text = sa.func.concat_ws(" ", articles.c.title, articles.c.clean_text)
    rows = conn.execute(
        sa.select(assignments.c.article_id, embeddings.c.embedding)
        .select_from(_run_articles(checkpoint_ids, model_name))
        .join(articles, articles.c.id == assignments.c.article_id)
        .where(assignments.c.checkpoint_id.in_(checkpoint_ids), text.op("~*")(pattern))
        .order_by(assignments.c.article_id)
    ).all()
    return [(row.article_id, np.asarray(row.embedding, dtype=np.float64)) for row in rows]


def seed_distances(
    conn: sa.Connection, checkpoint_ids: Sequence[int], model_name: str, seed: np.ndarray
) -> list[tuple[int, int, float]]:
    """(article ID, checkpoint ID, cosine distance to `seed`) of every article of the given
    checkpoints with an embedding, by article ID."""
    distance = embeddings.c.embedding.cosine_distance(seed.tolist())
    rows = conn.execute(
        sa.select(assignments.c.article_id, assignments.c.checkpoint_id, distance.label("d"))
        .select_from(_run_articles(checkpoint_ids, model_name))
        .where(assignments.c.checkpoint_id.in_(checkpoint_ids))
        .order_by(assignments.c.article_id)
    ).all()
    return [(row.article_id, row.checkpoint_id, float(row.d)) for row in rows]


def article_details(
    conn: sa.Connection, article_ids: Sequence[int], model_name: str
) -> dict[int, tuple[np.ndarray, str]]:
    """Embedding and keyword text (empty when missing) of the given articles."""
    rows = conn.execute(
        sa.select(articles.c.id, embeddings.c.embedding, articles.c.keyword_text)
        .join(
            embeddings,
            sa.and_(
                embeddings.c.article_id == articles.c.id, embeddings.c.model_name == model_name
            ),
        )
        .where(articles.c.id.in_(article_ids))
    ).all()
    return {
        row.id: (np.asarray(row.embedding, dtype=np.float64), row.keyword_text or "")
        for row in rows
    }


@dataclass(frozen=True)
class MatchRow:
    article_id: int
    checkpoint_id: int
    distance: float
    keyword_hit: bool


@dataclass(frozen=True)
class StateRow:
    checkpoint_id: int
    article_count: int
    window_articles: int
    mean_distance: float | None
    keywords: list[tuple[str, float]]


@dataclass(frozen=True)
class SignalRow:
    signal: Signal
    checkpoint_id: int
    last_checkpoint_id: int
    reference_checkpoint_id: int | None
    articles: list[RankedArticle]


@dataclass(frozen=True)
class Results:
    """Everything computed for one user topic in one run."""

    keyword_articles: int
    threshold: float | None
    params: dict[str, Any]
    matches: list[MatchRow]
    states: list[StateRow]
    signals: list[SignalRow]


@dataclass(frozen=True)
class RunResult:
    """The figures of a user topic's results in a run."""

    keyword_articles: int
    matched_articles: int
    threshold: float | None
    computed_at: datetime
    shifts: int


def run_results(conn: sa.Connection, run_name: str) -> dict[int, RunResult]:
    """The results of every user topic computed in a run, by user topic ID."""
    r = user_topic_runs.c
    shifts = (
        sa.select(sa.func.count())
        .select_from(
            user_signals.join(checkpoints, checkpoints.c.id == user_signals.c.checkpoint_id)
        )
        .where(user_signals.c.user_topic_id == r.user_topic_id, checkpoints.c.run_name == run_name)
        .scalar_subquery()
    )
    rows = conn.execute(
        sa.select(
            r.user_topic_id,
            r.keyword_articles,
            r.matched_articles,
            r.threshold,
            r.computed_at,
            shifts.label("shifts"),
        ).where(r.run_name == run_name)
    ).all()
    return {
        row.user_topic_id: RunResult(
            row.keyword_articles, row.matched_articles, row.threshold, row.computed_at, row.shifts
        )
        for row in rows
    }


def stale_topics(conn: sa.Connection, run_name: str, params: dict[str, Any]) -> list[int]:
    """User topics whose results in a run are missing, older than the run's latest checkpoint or
    than their own definition, or computed with other parameters."""
    r = user_topic_runs.c
    latest = (
        sa.select(sa.func.max(checkpoints.c.created_at))
        .where(checkpoints.c.run_name == run_name)
        .scalar_subquery()
    )
    rows = conn.execute(
        sa.select(
            user_topics.c.id,
            user_topics.c.updated_at,
            r.computed_at,
            r.params,
            latest.label("latest"),
        )
        .select_from(
            user_topics.outerjoin(
                user_topic_runs,
                sa.and_(r.user_topic_id == user_topics.c.id, r.run_name == run_name),
            )
        )
        .order_by(user_topics.c.id)
    ).all()
    return [
        row.id
        for row in rows
        if row.computed_at is None
        or row.computed_at < max(row.latest, row.updated_at)
        or row.params != params
    ]


def lock_topic(conn: sa.Connection, topic_id: int, updated_at: datetime) -> bool:
    """Lock a user topic's row for writing its results; False when it was deleted or changed
    since `updated_at`, so that results of an older definition are never written."""
    current = conn.execute(
        sa.select(user_topics.c.updated_at).where(user_topics.c.id == topic_id).with_for_update()
    ).scalar_one_or_none()
    return current == updated_at


def replace_results(
    conn: sa.Connection,
    topic_id: int,
    run_name: str,
    checkpoint_ids: Sequence[int],
    results: Results,
) -> None:
    """Replace a user topic's results in a run; the interpretations of its replaced signals are
    deleted with them."""
    for table in (user_signals, user_topic_states, user_topic_articles):
        conn.execute(
            sa.delete(table).where(
                table.c.user_topic_id == topic_id, table.c.checkpoint_id.in_(checkpoint_ids)
            )
        )
    conn.execute(
        sa.delete(user_topic_runs).where(
            user_topic_runs.c.user_topic_id == topic_id, user_topic_runs.c.run_name == run_name
        )
    )
    conn.execute(
        sa.insert(user_topic_runs).values(
            user_topic_id=topic_id,
            run_name=run_name,
            keyword_articles=results.keyword_articles,
            matched_articles=len(results.matches),
            threshold=results.threshold,
            params=results.params,
        )
    )
    if results.matches:
        conn.execute(
            sa.insert(user_topic_articles),
            [
                {
                    "user_topic_id": topic_id,
                    "checkpoint_id": m.checkpoint_id,
                    "article_id": m.article_id,
                    "distance": m.distance,
                    "keyword_hit": m.keyword_hit,
                }
                for m in results.matches
            ],
        )
    if results.states:
        conn.execute(
            sa.insert(user_topic_states),
            [
                {
                    "user_topic_id": topic_id,
                    "checkpoint_id": s.checkpoint_id,
                    "article_count": s.article_count,
                    "window_articles": s.window_articles,
                    "mean_distance": s.mean_distance,
                    "keywords": [{"term": t, "weight": w} for t, w in s.keywords],
                }
                for s in results.states
            ],
        )
    for row in results.signals:
        _insert_signal(conn, topic_id, row)


def _insert_signal(conn: sa.Connection, topic_id: int, row: SignalRow) -> None:
    signal = row.signal
    signal_id = conn.execute(
        sa.insert(user_signals)
        .values(
            user_topic_id=topic_id,
            checkpoint_id=row.checkpoint_id,
            last_checkpoint_id=row.last_checkpoint_id,
            reference_checkpoint_id=row.reference_checkpoint_id,
            signal_type=signal.signal_type,
            score=signal.score,
            details=signal.details,
        )
        .returning(user_signals.c.id)
    ).scalar_one()
    if row.articles:
        conn.execute(
            sa.insert(user_signal_articles),
            [
                {
                    "signal_id": signal_id,
                    "article_id": article.article_id,
                    "rank": rank,
                    "distance": article.distance,
                    "displacement": article.displacement,
                }
                for rank, article in enumerate(row.articles, start=1)
            ],
        )
    if signal.keywords:
        conn.execute(
            sa.insert(user_signal_keywords), [keyword_row(signal_id, k) for k in signal.keywords]
        )
