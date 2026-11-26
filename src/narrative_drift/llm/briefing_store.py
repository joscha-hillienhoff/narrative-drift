"""Reading the inputs of daily briefings and writing the briefings."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import sqlalchemy as sa

from narrative_drift.llm.store import interpretations, topic_keywords, topic_labels
from narrative_drift.signals.store import signals
from narrative_drift.topics.periods import to_datetime
from narrative_drift.topics.store import assignments, checkpoints
from narrative_drift.user_topics.store import (
    user_interpretations,
    user_signal_keywords,
    user_signals,
    user_topic_articles,
    user_topics,
)

articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("title", sa.Text),
    sa.column("published_at", sa.DateTime(timezone=True)),
)
briefings = sa.table(
    "daily_briefings",
    sa.column("id", sa.BigInteger),
    sa.column("checkpoint_id", sa.BigInteger),
    sa.column("day", sa.Date),
    sa.column("headline", sa.Text),
    sa.column("news_overview", sa.Text),
    sa.column("shifts_summary", sa.Text),
    sa.column("outliers_summary", sa.Text),
    sa.column("article_count", sa.Integer),
    sa.column("outlier_count", sa.Integer),
    sa.column("unknown_references", sa.Integer),
    sa.column("low_grounding", sa.Boolean),
    sa.column("llm_call_id", sa.BigInteger),
    sa.column("created_at", sa.DateTime(timezone=True)),
)
briefing_items = sa.table(
    "daily_briefing_items",
    sa.column("briefing_id", sa.BigInteger),
    sa.column("kind", sa.Text),
    sa.column("rank", sa.Integer),
    sa.column("topic_id", sa.Integer),
    sa.column("user_topic_id", sa.BigInteger),
    sa.column("signal_id", sa.BigInteger),
    sa.column("shift_checkpoint_id", sa.BigInteger),
    sa.column("signal_type", sa.Text),
    sa.column("article_id", sa.BigInteger),
    sa.column("article_count", sa.Integer),
    sa.column("cited", sa.Boolean),
)

TOPIC = "topic"
USER_TOPIC = "user_topic"
SHIFT = "shift"
USER_SHIFT = "user_shift"
OUTLIER = "outlier"
_GAINED = ("entered", "rose")
_LOST = ("left", "fell")


@dataclass(frozen=True)
class RunPeriod:
    checkpoint_id: int
    start: date
    end: date
    """Exclusive."""


@dataclass(frozen=True)
class DayCounts:
    articles: int
    outliers: int
    per_topic: list[tuple[int, int]]
    """(topic, articles on the day), most articles first."""


@dataclass(frozen=True)
class WindowShift:
    signal_id: int
    topic_id: int
    signal_type: str
    period_start: date
    details: dict[str, Any]
    summary: str | None
    before_summary: str | None
    after_summary: str | None
    classification: str | None


@dataclass(frozen=True)
class WindowUserShift:
    user_topic_id: int
    checkpoint_id: int
    """The onset checkpoint."""
    signal_type: str
    period_start: date
    details: dict[str, Any]
    gained: list[str]
    lost: list[str]
    before_summary: str | None = None
    """Set, with `after_summary` and `classification`, when the signal is interpreted."""
    after_summary: str | None = None
    classification: str | None = None


@dataclass(frozen=True)
class Item:
    kind: str
    rank: int
    cited: bool
    topic_id: int | None = None
    user_topic_id: int | None = None
    signal_id: int | None = None
    shift_checkpoint_id: int | None = None
    signal_type: str | None = None
    article_id: int | None = None
    article_count: int | None = None


def run_periods(conn: sa.Connection, run_name: str) -> list[RunPeriod]:
    """The checkpoints of a run in period order."""
    c = checkpoints.c
    rows = conn.execute(
        sa.select(c.id, c.period_start, c.period_end)
        .where(c.run_name == run_name)
        .order_by(c.period_end)
    ).all()
    return [RunPeriod(row.id, row.period_start.date(), row.period_end.date()) for row in rows]


def stored_days(conn: sa.Connection, checkpoint_ids: Sequence[int]) -> set[date]:
    return set(
        conn.execute(
            sa.select(briefings.c.day).where(briefings.c.checkpoint_id.in_(checkpoint_ids))
        ).scalars()
    )


def _on_day(day: date) -> list[sa.ColumnElement[bool]]:
    return [
        articles.c.published_at >= to_datetime(day),
        articles.c.published_at < to_datetime(day + timedelta(days=1)),
    ]


def day_counts(conn: sa.Connection, checkpoint_id: int, day: date) -> DayCounts:
    """The articles a checkpoint processed that were published on `day`, by topic."""
    s = assignments.c
    source = assignments.join(articles, articles.c.id == s.article_id)
    where = [s.checkpoint_id == checkpoint_id, *_on_day(day)]
    totals = conn.execute(
        sa.select(
            sa.func.count().label("articles"),
            sa.func.count().filter(s.topic_id.is_(None)).label("outliers"),
        )
        .select_from(source)
        .where(*where)
    ).one()
    per_topic = conn.execute(
        sa.select(s.topic_id, sa.func.count().label("articles"))
        .select_from(source)
        .where(*where, s.topic_id.is_not(None))
        .group_by(s.topic_id)
        .order_by(sa.func.count().desc(), s.topic_id)
    ).all()
    return DayCounts(
        totals.articles, totals.outliers, [(row.topic_id, row.articles) for row in per_topic]
    )


def topic_titles(
    conn: sa.Connection, checkpoint_id: int, topic_id: int, day: date, limit: int
) -> list[str]:
    """Titles of a topic's articles published on `day`, nearest the topic's centre first."""
    s = assignments.c
    return list(
        conn.execute(
            sa.select(articles.c.title)
            .join(assignments, s.article_id == articles.c.id)
            .where(s.checkpoint_id == checkpoint_id, s.topic_id == topic_id, *_on_day(day))
            .order_by(s.distance, articles.c.id)
            .limit(limit)
        ).scalars()
    )


def outliers(
    conn: sa.Connection, checkpoint_id: int, day: date, limit: int
) -> list[tuple[int, str]]:
    """(article, title) of the outliers published on `day`, in publication order."""
    s = assignments.c
    rows = conn.execute(
        sa.select(articles.c.id, articles.c.title)
        .join(assignments, s.article_id == articles.c.id)
        .where(s.checkpoint_id == checkpoint_id, s.topic_id.is_(None), *_on_day(day))
        .order_by(articles.c.published_at, articles.c.id)
        .limit(limit)
    ).all()
    return [(row.id, row.title) for row in rows]


def topic_names(
    conn: sa.Connection,
    run_name: str,
    checkpoint_id: int,
    topic_ids: Sequence[int],
    keywords: int,
) -> dict[int, str]:
    """Each topic's label in effect at a checkpoint, else `Topic N` with its keywords there."""
    at = checkpoints.alias("at")
    rows = conn.execute(
        sa.select(topic_labels.c.topic_id, topic_labels.c.label)
        .join(checkpoints, checkpoints.c.id == topic_labels.c.checkpoint_id)
        .join(at, at.c.id == checkpoint_id)
        .where(checkpoints.c.run_name == run_name)
        .where(checkpoints.c.period_end <= at.c.period_end)
        .where(topic_labels.c.topic_id.in_(topic_ids))
        .order_by(checkpoints.c.period_end)
    ).all()
    names = {row.topic_id: row.label for row in rows}
    for topic_id in topic_ids:
        if topic_id not in names:
            terms = topic_keywords(conn, checkpoint_id, topic_id, keywords)
            names[topic_id] = f"Topic {topic_id}" + (
                f" (keywords: {', '.join(terms)})" if terms else ""
            )
    return names


def window_shifts(
    conn: sa.Connection, run_name: str, first_day: date, last_day: date
) -> list[WindowShift]:
    """The interpreted signals of a run whose onset period overlaps `first_day` to `last_day`,
    by onset."""
    i = interpretations.c
    rows = conn.execute(
        sa.select(
            signals.c.id,
            signals.c.topic_id,
            signals.c.signal_type,
            signals.c.details,
            checkpoints.c.period_start,
            i.summary,
            i.before_summary,
            i.after_summary,
            i.classification,
        )
        .join(checkpoints, checkpoints.c.id == signals.c.checkpoint_id)
        .join(interpretations, i.signal_id == signals.c.id)
        .where(checkpoints.c.run_name == run_name)
        .where(checkpoints.c.period_start < to_datetime(last_day + timedelta(days=1)))
        .where(checkpoints.c.period_end > to_datetime(first_day))
        .order_by(checkpoints.c.period_start, signals.c.topic_id, signals.c.signal_type)
    ).all()
    return [
        WindowShift(
            signal_id=row.id,
            topic_id=row.topic_id,
            signal_type=row.signal_type,
            period_start=row.period_start.date(),
            details=row.details,
            summary=row.summary,
            before_summary=row.before_summary,
            after_summary=row.after_summary,
            classification=row.classification,
        )
        for row in rows
    ]


def user_topic_counts(conn: sa.Connection, checkpoint_id: int, day: date) -> list[tuple[int, int]]:
    """(user topic, articles on the day) of the user topics matched in a checkpoint, most
    articles first."""
    u = user_topic_articles.c
    rows = conn.execute(
        sa.select(u.user_topic_id, sa.func.count().label("articles"))
        .join(articles, articles.c.id == u.article_id)
        .where(u.checkpoint_id == checkpoint_id, *_on_day(day))
        .group_by(u.user_topic_id)
        .order_by(sa.func.count().desc(), u.user_topic_id)
    ).all()
    return [(row.user_topic_id, row.articles) for row in rows]


def user_topic_titles(
    conn: sa.Connection, checkpoint_id: int, user_topic_id: int, day: date, limit: int
) -> list[str]:
    """Titles of a user topic's articles published on `day`, nearest its seed first."""
    u = user_topic_articles.c
    return list(
        conn.execute(
            sa.select(articles.c.title)
            .join(user_topic_articles, u.article_id == articles.c.id)
            .where(u.checkpoint_id == checkpoint_id, u.user_topic_id == user_topic_id)
            .where(*_on_day(day))
            .order_by(u.distance, articles.c.id)
            .limit(limit)
        ).scalars()
    )


def user_topic_names(conn: sa.Connection, user_topic_ids: Sequence[int]) -> dict[int, str]:
    rows = conn.execute(
        sa.select(user_topics.c.id, user_topics.c.name).where(user_topics.c.id.in_(user_topic_ids))
    ).all()
    return {row.id: row.name for row in rows}


def window_user_shifts(
    conn: sa.Connection, run_name: str, first_day: date, last_day: date, keywords: int
) -> list[WindowUserShift]:
    """The user-topic signals of a run whose onset period overlaps `first_day` to `last_day`,
    by onset, with up to `keywords` gained and lost keywords each and their interpretation if
    there is one."""
    s, k, i = user_signals.c, user_signal_keywords.c, user_interpretations.c
    rows = conn.execute(
        sa.select(
            s.id,
            s.user_topic_id,
            s.checkpoint_id,
            s.signal_type,
            s.details,
            checkpoints.c.period_start,
            i.before_summary,
            i.after_summary,
            i.classification,
        )
        .join(checkpoints, checkpoints.c.id == s.checkpoint_id)
        .join(user_topics, user_topics.c.id == s.user_topic_id)
        .outerjoin(user_interpretations, i.signal_id == s.id)
        .where(checkpoints.c.run_name == run_name)
        .where(checkpoints.c.period_start < to_datetime(last_day + timedelta(days=1)))
        .where(checkpoints.c.period_end > to_datetime(first_day))
        .order_by(checkpoints.c.period_start, user_topics.c.name, s.signal_type)
    ).all()
    terms: dict[int, list[sa.Row]] = {}
    for row in conn.execute(
        sa.select(k.signal_id, k.term, k.change, k.weight_before, k.weight_after).where(
            k.signal_id.in_([row.id for row in rows])
        )
    ):
        terms.setdefault(row.signal_id, []).append(row)

    def ranked(signal_id: int, changes: tuple[str, ...], weight: str) -> list[str]:
        found = [t for t in terms.get(signal_id, []) if t.change in changes]
        found.sort(key=lambda t: (-(getattr(t, weight) or 0.0), t.term))
        return [t.term for t in found[:keywords]]

    return [
        WindowUserShift(
            user_topic_id=row.user_topic_id,
            checkpoint_id=row.checkpoint_id,
            signal_type=row.signal_type,
            period_start=row.period_start.date(),
            details=row.details,
            gained=ranked(row.id, _GAINED, "weight_after"),
            lost=ranked(row.id, _LOST, "weight_before"),
            before_summary=row.before_summary,
            after_summary=row.after_summary,
            classification=row.classification,
        )
        for row in rows
    ]


def replace_briefing(
    conn: sa.Connection,
    checkpoint_id: int,
    day: date,
    values: dict[str, Any],
    items: Sequence[Item],
    llm_call_id: int,
) -> None:
    """Store the briefing of a day with its inputs, replacing one stored before."""
    conn.execute(
        sa.delete(briefings).where(
            briefings.c.checkpoint_id == checkpoint_id, briefings.c.day == day
        )
    )
    briefing_id = conn.execute(
        sa.insert(briefings)
        .values(checkpoint_id=checkpoint_id, day=day, llm_call_id=llm_call_id, **values)
        .returning(briefings.c.id)
    ).scalar_one()
    if items:
        conn.execute(
            sa.insert(briefing_items),
            [
                {
                    "briefing_id": briefing_id,
                    "kind": item.kind,
                    "rank": item.rank,
                    "topic_id": item.topic_id,
                    "user_topic_id": item.user_topic_id,
                    "signal_id": item.signal_id,
                    "shift_checkpoint_id": item.shift_checkpoint_id,
                    "signal_type": item.signal_type,
                    "article_id": item.article_id,
                    "article_count": item.article_count,
                    "cited": item.cited,
                }
                for item in items
            ],
        )
